"""Resolving `${...}` in the values of the composed tree."""

from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Any

from ._errors import ConfigError
from ._overrides import read_scalar
from ._schema import RESERVED_KEY, FieldInfo, Kind
from ._tree import Node, format_path
from ._tree import Path as KeyPath

__all__ = ["JobInfo", "StartValues", "job_path", "job_subdir_name", "resolve"]

_REFERENCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)*")
_JOB_SUBDIR: KeyPath = (RESERVED_KEY, "job_subdir")
_RUN_VALUES = ("job.num", "job.dir", "job.log_level")


_FITTING_TYPES = {"int": (int,), "float": (int, float), "bool": (bool,)}
"""The types that the text of a variable can have, for the type of the field.

As in a config file, an int is fine for a `float`.
"""


@dataclass(frozen=True)
class StartValues:
    """What `${now:...}` and `${env:...}` read, fixed when the program starts.

    Every job of a multirun gets the same values. Reading `os.environ` for
    each job would not do that: with the `basic` launcher, a job can change
    the environment before the next batch of jobs is composed.
    """

    now: datetime
    environment: Mapping[str, str]


@dataclass(frozen=True)
class JobInfo:
    """What `${nematocyte:...}` needs to know about the job.

    `log_level` is the level of `logging` that `run.log` sets. `start`
    returns the directory of the program start. In a run it is the
    directory that was created; for `--cfg` and the validator, a stand-in
    that is not created. With `flat`, the directory of the job is that
    directory itself: a single run with the option `flat_single_run`, in
    which `run.job_subdir` is ignored and not resolved.
    """

    number: int
    start: Callable[[], Path]
    log_level: int
    flat: bool = False


class _Reference:
    __slots__ = ("body",)

    def __init__(self, body: str) -> None:
        self.body = body


def _split(text: str) -> list[str | _Reference]:
    """Split a string into literal text and the bodies of its interpolations."""
    parts: list[str | _Reference] = []
    pos = 0
    while True:
        start = text.find("${", pos)
        if start == -1:
            if pos < len(text):
                parts.append(text[pos:])
            return parts
        if start > pos:
            parts.append(text[pos:start])
        end = text.find("}", start)
        if end == -1:
            raise ConfigError(f"The interpolation in {text!r} is not closed with '}}'.")
        body = text[start + 2 : end]
        if "${" in body:
            raise ConfigError(
                f"{text!r} has an interpolation inside an interpolation, which "
                "is not supported."
            )
        parts.append(_Reference(body))
        pos = end + 1


class _Resolver:
    def __init__(self, root: Node, at_start: StartValues, job: JobInfo | None) -> None:
        self.root = root
        self.at_start = at_start
        self.job = job
        self.done: set[tuple[int, str]] = set()
        self.active: list[tuple[int, str, str, KeyPath]] = []

    def resolve_all(self, node: Node, *, skip: str | None = None) -> None:
        """Resolve every value under `node`, except under its child `skip`."""
        for name in list(node.values):
            if (self.job is None or self.job.flat) and (
                *node.path,
                name,
            ) == _JOB_SUBDIR:
                # The name of a job's directory only has a meaning in a run
                # that has subdirectories.
                continue
            self.resolved_value(node, name)
        for name, child in node.children.items():
            if name != skip:
                self.resolve_all(child)

    def resolved_value(self, node: Node, name: str) -> Any:
        """Resolve the value that was set for `name`, in place."""
        key = (id(node), name)
        if key in self.done:
            return node.values[name]
        path = (*node.path, name)
        where = format_path(path)
        if any(entry[:2] == key for entry in self.active):
            cycle = " -> ".join([*(entry[2] for entry in self.active), where])
            raise ConfigError(
                f"The interpolations refer to each other in a cycle: {cycle}"
            )
        is_job_subdir = path == _JOB_SUBDIR
        self.active.append((*key, where, path))
        try:
            info = node.fields[name]
            variable = _single_variable(node.values[name])
            if variable is not None and _is_number_or_bool(info):
                node.values[name] = self._typed_variable(variable, node, info)
            else:
                node.values[name] = self._resolve(
                    node.values[name], as_text=is_job_subdir
                )
            if is_job_subdir and isinstance(node.values[name], str):
                _check_job_subdir(node.values[name])
        except ConfigError as exc:
            if len(self.active) > 1 or str(exc).startswith("Error in"):
                raise
            raise ConfigError(
                f"Error in the value of {where!r}, set in {node.sources[name]}:\n{exc}"
            ) from None
        finally:
            self.active.pop()
        self.done.add(key)
        return node.values[name]

    def _resolve(self, value: Any, *, as_text: bool = False) -> Any:
        """Resolve the interpolations in a value.

        With `as_text`, a string that is a single interpolation is formatted
        into text as well, instead of taking the type of its target.
        """
        if isinstance(value, str):
            if "${" not in value:
                return value
            parts = _split(value)
            if len(parts) == 1 and isinstance(parts[0], _Reference) and not as_text:
                # Exactly one interpolation: the value keeps the type of its target.
                return self._evaluate(parts[0].body, whole=True)
            return "".join(
                part if isinstance(part, str) else str(self._evaluate(part.body))
                for part in parts
            )
        if isinstance(value, list):
            return [self._resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self._resolve(item) for key, item in value.items()}
        return value

    def _evaluate(self, body: str, *, whole: bool = False) -> Any:
        """The value of an interpolation; `whole` if there is no text around it."""
        expression = "${" + body + "}"
        if ":" in body:
            name, _, argument = body.partition(":")
            name = name.strip()
            if name == "now":
                return self.at_start.now.strftime(argument)
            if name == "nematocyte":
                return self._run_value(argument.strip(), expression)
            if name == "env":
                text, is_set = self._variable(argument, expression)
                # A default of `null` is None in analogy to the command line,
                # where `key=null` is None for a field of any type. The text
                # of a variable that is set comes from outside, and is kept.
                if whole and not is_set and read_scalar(text) is None:
                    return None
                return text
            raise ConfigError(
                f"{expression}: there is no resolver called {name!r}. The "
                "resolvers are 'now', as in ${now:%Y-%m-%d}, "
                "'env', as in ${env:NAME} or ${env:NAME,default}, and "
                "'nematocyte', as in ${nematocyte:job.num}."
            )
        target = body.strip()
        if target.startswith("."):
            raise ConfigError(
                f"{expression}: relative references are not supported. Write "
                "the full path from the root of the config, such as ${dm.root}."
            )
        if _REFERENCE.fullmatch(target) is None:
            raise ConfigError(
                f"{expression} is not a valid interpolation. A reference is a "
                "dotted path to a value, such as ${dm.root}, and the "
                "resolvers are ${now:FORMAT}, ${env:NAME} and "
                "${nematocyte:NAME}."
            )
        path = tuple(target.split("."))
        if path[0] == RESERVED_KEY:
            self._check_reference_to_settings(path, expression)
        return self._lookup(path, expression)

    def _variable(self, argument: str, expression: str) -> tuple[str, bool]:
        """The text that `${env:NAME,default}` stands for, and if the variable is set.

        The default is only for a variable that is not set, and not for one
        that is empty.
        """
        name, comma, default = argument.partition(",")
        name = name.strip()
        if not name:
            raise ConfigError(
                f"{expression} does not name an environment variable, as in "
                "${env:NAME}."
            )
        text = self.at_start.environment.get(name)
        if text is not None:
            return text, True
        if comma:
            return default.strip(), False
        raise ConfigError(
            f"{expression}: the environment variable {name!r} is not set, and "
            f"there is no default, as in ${{env:{name},default}}."
        )

    def _typed_variable(self, argument: str, node: Node, info: FieldInfo) -> Any:
        """The value of `${env:...}` for a field that is a number or a bool.

        The text is read as the value of an override is.
        """
        expression = "${env:" + argument + "}"
        text, is_set = self._variable(argument, expression)
        value = read_scalar(text.strip())
        inner = info.type.without_none()
        tp = inner or info.type
        # A validator can take text that is no number, such as `4k`, so that
        # is left to pydantic.
        validated = tp.validated or info.type.validated
        fits = type(value) in _FITTING_TYPES[tp.kind] or (
            value is None and inner is not None
        )
        if fits or validated:
            return value
        path = format_path((*node.path, info.name))
        name = argument.partition(",")[0].strip()
        origin = "is" if is_set else "is not set, and the default is"
        raise ConfigError(
            f"{expression}: the environment variable {name!r} {origin} {text!r}, which does not fit the type "
            f"of {path!r}.\n"
            f"Field: {node.class_name}.{info.attribute} ({info.type.text()})"
        )

    def _check_reference_to_settings(
        self, path: tuple[str, ...], expression: str
    ) -> None:
        """Only nematocyte's run settings can refer to them."""
        referrer = self.active[-1][3]
        if referrer[:1] != (RESERVED_KEY,):
            raise ConfigError(
                f"{expression} refers to nematocyte's run settings, which only "
                "the settings themselves can refer to, not the config. "
                + _instead_of_setting(path)
            )
        if path == _JOB_SUBDIR:
            raise ConfigError(
                f"{expression} cannot be used in {format_path(referrer)!r}: "
                "nematocyte's run settings are resolved once, before any job "
                "exists, and the name of a job's directory is resolved for "
                "each job."
            )

    def _run_value(self, name: str, expression: str) -> Any:
        """The value of `${nematocyte:NAME}`: the number, directory or log level."""
        if name not in _RUN_VALUES:
            raise ConfigError(
                f"{expression}: nematocyte has no value called {name!r}. "
                f"It has {', '.join(_RUN_VALUES[:-1])} and {_RUN_VALUES[-1]}."
            )
        outermost = self.active[0][3] if self.active else ()
        if outermost[:1] == (RESERVED_KEY,):
            if name == "job.log_level":
                raise ConfigError(
                    f"{expression} cannot be used in "
                    f"{format_path(outermost)!r}, one of nematocyte's run "
                    "settings. Refer to the setting itself, ${run.log}."
                )
            if outermost != _JOB_SUBDIR:
                raise ConfigError(
                    f"{expression} cannot be used in "
                    f"{format_path(outermost)!r}: nematocyte's run settings "
                    "are resolved once, before any job exists, and "
                    f"{expression} is a value of each job. Only "
                    "'run.job_subdir' can use ${nematocyte:job.num}."
                )
            if name == "job.dir":
                raise ConfigError(
                    f"{expression} cannot be used in 'run.job_subdir', "
                    "since the directory of the job is built from it."
                )
        if self.job is None:
            raise ConfigError(
                f"{expression} is a value of the run, and there is no run: "
                "nematocyte.compose() composes a config without one. Set this "
                "key with an override."
            )
        if name == "job.num":
            return self.job.number
        if name == "job.log_level":
            return self.job.log_level
        subdir = None if self.job.flat else self._job_subdir_name()
        return str(job_path(self.job.start(), subdir))

    def _job_subdir_name(self) -> str:
        settings = self.root.children[RESERVED_KEY]
        self.resolved_value(settings, _JOB_SUBDIR[1])
        value = settings.value_as_built(settings.fields[_JOB_SUBDIR[1]])
        if not isinstance(value, str):
            raise ConfigError(
                f"'run.job_subdir' has to be a string, not {value!r}, "
                f"set in {settings.sources[_JOB_SUBDIR[1]]}."
            )
        return value

    def _lookup(self, path: tuple[str, ...], expression: str) -> Any:
        node = self.root
        for index, segment in enumerate(path):
            info = node.fields.get(segment)
            if info is None:
                raise ConfigError(
                    f"{expression} refers to a key that does not exist: "
                    f"{segment!r} is not a field of {node.describe()}.\n"
                    f"Available fields: {', '.join(node.fields)}"
                )
            if info.kind is not Kind.VALUE:
                child = node.children.get(segment)
                here = format_path(path[: index + 1])
                if node.is_off(info):
                    raise ConfigError(
                        f"{expression} refers to a key under {here!r}, which "
                        "is switched off (null)."
                    )
                if child is None:
                    raise ConfigError(
                        f"{expression}: no option is selected for the group {here!r}."
                    )
                if index == len(path) - 1:
                    raise ConfigError(
                        f"{expression} refers to {here!r}, which is a subconfig "
                        "and not a value."
                    )
                node = child
                continue
            if segment in node.values:
                value = self.resolved_value(node, segment)
            else:
                value = node.value(info)
            if value is MISSING:
                # Nothing set it, or `~key` left it out.
                left_out = (
                    f" It was left out by {node.sources[segment]}."
                    if segment in node.sources
                    else ""
                )
                raise ConfigError(
                    f"{expression} refers to "
                    f"{format_path(path[: index + 1])!r}, which has no value."
                    f"{left_out}"
                )
            return self._descend(value, path[index + 1 :], expression)
        raise ConfigError(f"{expression} is empty.")

    @staticmethod
    def _descend(value: Any, rest: tuple[str, ...], expression: str) -> Any:
        """Follow the rest of a path into the keys of a dict value."""
        for segment in rest:
            if isinstance(value, dict):
                if segment in value:
                    value = value[segment]
                    continue
                if segment.isdigit() and int(segment) in value:
                    value = value[int(segment)]
                    continue
            raise ConfigError(
                f"{expression}: there is no key {segment!r} in the value that "
                "the path leads to."
            )
        return value


def _single_variable(value: Any) -> str | None:
    """What is after `env:`, if the value is exactly one `${env:...}`."""
    if not isinstance(value, str) or "${" not in value:
        return None
    parts = _split(value)
    if len(parts) != 1 or not isinstance(parts[0], _Reference):
        return None
    name, colon, argument = parts[0].body.partition(":")
    return argument if colon and name.strip() == "env" else None


def _is_number_or_bool(info: FieldInfo) -> bool:
    """Whether the type is `int`, `float` or `bool`, or one of them or `None`."""
    return (info.type.without_none() or info.type).is_number_or_bool


def _instead_of_setting(path: tuple[str, ...]) -> str:
    """What the config can use instead of a reference to a setting."""
    if path[1:2] in {("output_dir",), ("job_subdir",)}:
        return "The directory of the job is ${nematocyte:job.dir}."
    if path[1:2] == ("log",):
        return "The level of log messages is ${nematocyte:job.log_level}."
    return (
        "To share a value, put it into the config and refer to it from the "
        "setting, such as run.launcher.cpus_per_task: ${workers}."
    )


def _check_job_subdir(name: str) -> None:
    """Check that `run.job_subdir` is a single name, at the same depth."""
    if not name:
        raise ConfigError("The name of the directory of a job is empty.")
    if "/" in name:
        raise ConfigError(
            f"The name of the directory of a job, {name!r}, contains '/'. It "
            "has to be a single name, so that every job is at the same depth."
        )
    if name.startswith("."):
        raise ConfigError(
            f"The name of the directory of a job, {name!r}, starts with '.'. "
            "A hidden directory is not found by a glob such as "
            "outputs/*/*/*/, and '.submitit' is taken."
        )


def resolve(
    root: Node,
    at_start: StartValues,
    *,
    job: JobInfo | None = None,
    only: Node | None = None,
    settings: bool = True,
) -> None:
    """Resolve every interpolation in the tree, in place.

    This runs after all files are merged and all overrides are applied, and
    before any value is validated. With `only`, just the values under that
    node are resolved, and the values that they refer to. With
    `settings=False`, as in `compose`, nematocyte's run settings are left
    as they are: the config cannot refer to them, so it does not need them.

    `at_start` is what `${now:...}` and `${env:...}` read. `job` is what
    `${nematocyte:...}` refers to. Without it, as in
    `compose`, those are an error, and `run.job_subdir` is left as it is.
    """
    resolver = _Resolver(root, at_start, job)
    if not settings:
        resolver.resolve_all(root, skip=RESERVED_KEY)
        return
    _take_setting_defaults(root)
    resolver.resolve_all(root if only is None else only)


def _take_setting_defaults(root: Node) -> None:
    """Put the defaults of nematocyte's run settings that have `${` into the tree.

    The defaults of the program's classes are not resolved, but these are,
    so that a setting such as `run.output_dir` is the directory that
    it stands for, also for a reference to it from another setting.
    """
    todo = [root.children[RESERVED_KEY]] if RESERVED_KEY in root.children else []
    while todo:
        node = todo.pop()
        todo.extend(node.children.values())
        for info in node.fields.values():
            if info.kind is not Kind.VALUE or info.name in node.values:
                continue
            value = node.value(info)
            if isinstance(value, str) and "${" in value:
                node.values[info.name] = value
                node.sources[info.name] = (
                    f"the default of {node.class_name}.{info.name}"
                )


def job_path(start: Path, subdir: str | None) -> Path:
    """The directory of a job: `subdir` inside the directory of the program start.

    Without `subdir`, in a single run with the option `flat_single_run`, it
    is the directory of the program start itself.
    """
    return start if subdir is None else start / subdir


def job_subdir_name(root: Node) -> str:
    """The name of the directory of a job, from its resolved tree."""
    settings = root.children[RESERVED_KEY]
    # As it goes to pydantic, so that an int is the name it becomes.
    value = settings.value_as_built(settings.fields[_JOB_SUBDIR[1]])
    if not isinstance(value, str):
        raise ConfigError(
            f"'run.job_subdir' has to be a string, not {value!r}, "
            f"set in {settings.sources[_JOB_SUBDIR[1]]}."
        )
    return value
