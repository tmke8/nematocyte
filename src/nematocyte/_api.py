"""The public functions: the entry point, `compose` and `from_run_config`."""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
import functools
import json
import os
from pathlib import Path
import sys
from typing import Any, Protocol, cast
from typing_extensions import TypeForm

from ._build import build, build_with_json, validate
from ._check import Job
from ._cli import run_cli
from ._compose import Composer
from ._interpolation import StartValues, resolve
from ._options import Options, check_options
from ._overrides import split_arguments
from ._run import ENTRY_ATTRIBUTE, Entry
from ._schema import RESERVED_KEY, class_fields, config_class, validate_schema
from ._settings import Settings
from ._tree import Node, has_only_known_keys, node_from_json_tree
from ._types import JSONValue

__all__ = ["EntryPoint", "compose", "compose_with_dict", "from_run_config", "main"]


class EntryPoint(Protocol):
    """The decorated function: it reads the command line and runs the program."""

    def __call__(self, args: Sequence[str] | None = None) -> None:
        """Run the program.

        `args` replaces the arguments of the command line, which is useful
        in tests.
        """
        ...


def _defining_dir(function: Callable[..., Any]) -> Path:
    """The directory of the file that defines `function`."""
    module = sys.modules.get(function.__module__)
    filename = getattr(module, "__file__", None)
    if filename is None:
        code = getattr(function, "__code__", None)
        filename = code.co_filename if code is not None else None
    if filename is None or not Path(filename).parent.is_dir():
        return Path.cwd()
    return Path(filename).resolve().parent


def main[C](
    config_cls: TypeForm[C],
    *,
    config_path: str | os.PathLike[str],
    config_name: str | None = None,
    options: Options | None = None,
    check: Callable[[C, Job], None] | None = None,
) -> Callable[[Callable[[C], object]], EntryPoint]:
    """Turn a function that takes the config into the entry point of a program.

    Args:
        config_cls: The root config class, a dataclass or a TypedDict.
            Every config is checked against it, and the function receives an
            instance of it.
        config_path: The directory with the config files, relative to the
            file that defines the function. It has to exist, even if it is empty.
        config_name: The primary config to use if `--config-name` is not
            given. Without it, the config comes from the root config class alone.
        options: How the program wants nematocyte to behave, such as
            `nematocyte.Options(existing_output_dir="error")`. A key that is
            left out takes its default.
        check: A check of the whole config, with what it cannot see itself:
            the directory and the number of the job, as a `nematocyte.Job`.
            It is called once the config object is built, before the
            directory of the job is created: for a single run, for each job
            of a multirun, and for `--cfg`. An exception that it raises is
            an error in the config, as one from a `__post_init__` is: the
            run stops before any job runs, and leaves nothing behind.

    The return value of the function is the objective for a sweeper, and is
    ignored otherwise.
    """

    cls = config_class(config_cls)
    checked = check_options(options if options is not None else {})

    def decorator(function: Callable[[C], object]) -> EntryPoint:
        directory = _defining_dir(function) / Path(config_path)
        entry = Entry(function, cls, directory, config_name, checked, check)

        @functools.wraps(function)
        def wrapper(args: Sequence[str] | None = None) -> None:
            run_cli(entry, wrapper, args)

        vars(wrapper)[ENTRY_ATTRIBUTE] = entry
        return wrapper

    return decorator


def compose[C](
    config_cls: TypeForm[C],
    config_dir: str | os.PathLike[str] | None = None,
    *,
    config_name: str | None = None,
    overrides: Sequence[str] = (),
) -> C:
    """Compose a config without the command line, for tests and notebooks.

    Args:
        config_cls: The root config class, a dataclass or a TypedDict.
        config_dir: The directory with the config files. A relative path is
            relative to the working directory.
        config_name: The primary config, as `--config-name` takes it.
        overrides: The arguments as they are written on the command line:
            `key=value`, `+KEY=value` for a key in a dict, `~KEY`, and
            `+NAME` for a primary config to apply on top.

    Returns:
        An instance of `config_cls`; a dict for a TypedDict.
    """
    root = _composed_tree(config_cls, config_dir, config_name, overrides)
    return cast("C", build(root, skip=RESERVED_KEY))


def compose_with_dict[C](
    config_cls: TypeForm[C],
    config_dir: str | os.PathLike[str] | None = None,
    *,
    config_name: str | None = None,
    overrides: Sequence[str] = (),
) -> tuple[C, dict[str, JSONValue]]:
    """Compose a config as `compose` does; also return it as plain dicts.

    The dict is what `nematocyte.run_config()` would return in a run with
    the same config: the resolved tree that the object was built from, with
    the option of each group in it, and the values of `InitVar` fields, as JSON
    values. The object and the dict come from one composition, so a
    `${now:...}` has the same value in both.

    The arguments are those of `compose`.

    Returns:
        An instance of `config_cls`, as `compose` returns it, and the dict.
        The dict is a new one, which can be changed freely.
    """
    root = _composed_tree(config_cls, config_dir, config_name, overrides)
    instance, text = build_with_json(root, skip=RESERVED_KEY)
    return cast("C", instance), cast("dict[str, JSONValue]", json.loads(text))


def _composed_tree(
    config_cls: TypeForm[Any],
    config_dir: str | os.PathLike[str] | None,
    config_name: str | None,
    overrides: Sequence[str],
) -> Node:
    """Compose and resolve the tree for `compose` and `compose_with_dict`."""
    directory = Path(config_dir) if config_dir is not None else None
    composer = Composer(config_class(config_cls), directory, Settings)
    added, parsed = split_arguments(overrides)
    root = composer.compose(config_name, parsed, added)
    at_start = StartValues(datetime.now(), os.environ)
    resolve(root, at_start, settings=False)
    return root


def from_run_config[C](config_cls: TypeForm[C], data: Mapping[str, JSONValue]) -> C:
    """Build the config object from plain dicts, such as a saved `config.json`.

    This is how a run's `.nematocyte/config.json` becomes the object that the
    function of the run received:

        config = nematocyte.from_run_config(Config, json.loads(path.read_text()))

    It reads what `config.json` holds, the resolved tree of the run.

    The mapping of a group names its option, under the key ``_option_`` for
    TypedDicts and ``_tag_`` for dataclasses and tuples. A key that is left
    out takes the default in the class. Every value is checked as a value from
    a config file is, but no interpolation is resolved and no config file is
    read.

    A group of dataclasses can also name its option under ``_option_``, and a
    group of tuples can be a list, ``["name", {...}]``, as in a `config.json`
    that was saved before nematocyte 0.7.

    Args:
        config_cls: The root config class, a dataclass or a TypedDict.
        data: The config, as plain dicts, lists and scalars.

    Returns:
        An instance of `config_cls`; a dict for a TypedDict.
    """
    cls = config_class(config_cls)
    validate_schema(cls)
    # pydantic accepts an unknown key if the class has `extra="ignore"`. That is
    # for a class inside a value, and not for a part of the config.
    if has_only_known_keys(class_fields(cls), data):
        try:
            return cast("C", validate(cls, data))
        except Exception:  # noqa: BLE001
            # The tree finds out what is wrong, and names the key. It also reads
            # what pydantic alone does not, such as an int for a text field.
            pass
    root = node_from_json_tree(cls, data, source="the dict given to from_run_config()")
    return cast("C", build(root))
