"""Running a job: the config object, the function, and the directory of the job."""

from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Literal, cast
import warnings
from warnings import deprecated

from pydantic import ValidationError

from . import _check
from ._build import build, build_settings, build_with_json
from ._check import Check, run_check
from ._core import class_adapter
from ._errors import PACKAGE_DIR, ConfigError, DroppedValueWarning
from ._globals import GlobalSettings, apply_globals
from ._interpolation import JobInfo, StartValues, job_path, job_subdir_name, resolve
from ._options import Options
from ._schema import RESERVED_KEY
from ._settings import LEVELS, Settings
from ._tree import Node, node_from_json_tree
from ._types import JSONValue

__all__ = [
    "ENTRY_ATTRIBUTE",
    "JOB_DIR_VARIABLE",
    "Entry",
    "Job",
    "JobResult",
    "StartDir",
    "attached_job",
    "check_job",
    "check_stand_in",
    "configure_logging",
    "job",
    "overrides",
    "resolve_settings",
    "run_attached",
    "run_config",
    "run_job",
    "ignore_job_subdir",
    "warn_about_rank_without_job",
]

_INTERNAL_DIR = ".nematocyte"
JOB_DIR_VARIABLE = "NEMATOCYTE_JOB_DIR"
"""Set to the directory of the job while its function runs.

The processes that PyTorch Lightning starts for further GPUs inherit it, and
run the job of rank 0 from the files in that directory.
"""
ENTRY_ATTRIBUTE = "_nematocyte_entry"
"""The attribute of the decorated function that holds its `Entry`."""


@dataclass(frozen=True)
class Entry:
    """What the decorator of the entry point was given."""

    function: Callable[[Any], Any]
    config_cls: type
    config_dir: Path
    config_name: str | None
    options: Options = field(default_factory=Options)
    check: Check | None = None
    """The check of the whole config and its job, run once it is built."""


@dataclass(frozen=True)
class Job:
    """One job: a number, and the config that was composed for it.

    The config is the resolved tree as JSON text, the text that was
    validated when the job was made. The job builds the config object from
    it and does not read any config file.
    """

    number: int
    overrides: list[str]
    config: str
    directory: str | None
    """The name of the job's directory, from `run.job_subdir`.

    `None` in a single run with the option `flat_single_run`, whose
    directory is that of the program start.
    """
    log_level: int = logging.INFO
    """The level of `logging` that `run.log` sets, the same for every job."""


@dataclass(frozen=True)
class JobResult:
    """The return value of a job, or the exception that it raised."""

    job: Job
    value: Any = None
    error: BaseException | None = None


class StartDir:
    """The directory of one start of the program, which holds a directory per job.

    If the path already exists when it is created, a number is added to the
    name, so that a directory is never shared; with `existing="error"`, an
    existing one is an error instead.
    """

    def __init__(
        self,
        requested: Path,
        *,
        created: bool = False,
        existing: Literal["number", "error"] = "number",
    ) -> None:
        self.requested = requested.absolute()
        self.existing = existing
        self._path: Path | None = self.requested if created else None
        self._made: list[Path] = []
        """The directories that `create` made, the deepest first."""

    def __getstate__(self) -> dict[str, Any]:
        # In another process, the directory is the one that this process made.
        return {
            "requested": self.requested,
            "existing": self.existing,
            "_path": self.create(),
            "_made": [],
        }

    def create(self) -> Path:
        if self._path is None:
            candidate = self.requested
            number = 1
            while True:
                missing: list[Path] = []
                parent = candidate.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                try:
                    candidate.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    if self.existing == "error":
                        raise ConfigError(
                            f"The output directory {candidate} already exists. "
                            f"This program sets the option "
                            f"existing_output_dir='error', so no number is added "
                            f"to the name. Set 'run.output_dir' to "
                            f"another directory."
                        ) from None
                    number += 1
                    candidate = self.requested.with_name(
                        f"{self.requested.name}-{number}"
                    )
                else:
                    break
            self._path = candidate
            self._made = [candidate, *missing]
        return self._path

    def discard(self) -> None:
        """Remove the directory again if nothing was written into it.

        The parent directories that `create` made go too, if they are empty.
        For a run whose config has an error, which leaves nothing behind.
        """
        for directory in self._made:
            try:
                directory.rmdir()
            except OSError:
                break
        self._made = []


def ignore_job_subdir(root: Node) -> None:
    """In a flat single run, `run.job_subdir` is ignored, with a warning.

    What was set is left out of the tree, so that a value that the field
    does not take, such as null, is not an error either.
    """
    settings = root.children[RESERVED_KEY]
    if "job_subdir" in settings.steps:
        warnings.warn(
            f"'{RESERVED_KEY}.job_subdir' is set in "
            f"{settings.sources['job_subdir']}, but this program sets the "
            f"option flat_single_run=True: a single run has no subdirectory, "
            f"and its files are in '{RESERVED_KEY}.output_dir' itself. The "
            f"setting is ignored; it is used with --multirun.",
            DroppedValueWarning,
            skip_file_prefixes=(PACKAGE_DIR,),
        )
        del settings.values["job_subdir"]
        del settings.sources["job_subdir"]
        del settings.steps["job_subdir"]


def resolve_settings(root: Node, at_start: StartValues) -> Settings:
    """Resolve and build nematocyte's run settings, and nothing else.

    No job is known here, so `run.job_subdir` is left for the job, and
    `${nematocyte:...}` in the other settings is an error.
    """
    resolve(root, at_start, only=root.children[RESERVED_KEY])
    return build_settings(root)


def check_job(
    root: Node, at_start: StartValues, check: Check | None, job: JobInfo
) -> tuple[str, str | None]:
    """Resolve the tree for a job, build its config object, and run the check.

    Return the JSON text that was validated, and the name of the job's
    directory: `None` with `job.flat`. The config object is thrown away; the
    job builds it again from the text.
    """
    resolve(root, at_start, job=job)
    instance, config = build_with_json(root, skip=RESERVED_KEY)
    subdir = None if job.flat else job_subdir_name(root)
    directory = job_path(job.start(), subdir)
    run_check(
        check,
        instance,
        _check.Job(dir=directory, num=job.number, log_level=job.log_level),
    )
    return config, subdir


def check_stand_in(
    root: Node, at_start: StartValues, check: Check | None, *, flat: bool
) -> Settings:
    """Resolve, build and check the tree as a single run would, without a run.

    For `--cfg` and the validator: `${nematocyte:...}` gets job 0, and a
    stand-in for the directory of the program start, which is not created.
    Return nematocyte's run settings.
    """
    if flat:
        ignore_job_subdir(root)
    settings = resolve_settings(root, at_start)
    stand_in = settings.output_dir.absolute()
    check_job(
        root,
        at_start,
        check,
        JobInfo(0, lambda: stand_in, LEVELS[settings.log], flat=flat),
    )
    return settings


@dataclass
class _Context:
    directory: Path
    job: Job
    log_file: logging.FileHandler | None = None
    """The handler for `run.log`, if `logging` was set up with a file."""


def _entry_name(entry: Entry) -> str:
    """The module and the name of the decorated function, as `job.json` has it."""
    function = entry.function
    name = getattr(function, "__qualname__", type(function).__qualname__)
    module = function.__module__
    if module == "__mp_main__":
        # What `multiprocessing` calls the main module in a process it spawned.
        module = "__main__"
    return f"{module}:{name}"


def _create_job_dir(entry: Entry, job: Job, start: StartDir) -> Path:
    """Create the directory of a job, and write the files that are missing in it.

    Every task of a SLURM job with several tasks does this for the same job,
    and a job that SLURM runs again finds the files of its first attempt, so
    a file that is there is left as it is.
    """
    directory = job_path(start.create(), job.directory)
    internal = directory / _INTERNAL_DIR
    internal.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {
        "config.json": json.loads(job.config),
        "overrides.json": job.overrides,
        # The `nematocyte.Job` that the check got, and the function.
        "job.json": {
            "dir": str(directory),
            "num": job.number,
            "log_level": job.log_level,
            "entry": _entry_name(entry),
        },
    }
    for name, content in files.items():
        if not (internal / name).exists():
            _write_json(internal / name, content)
    return directory


def _write_json(path: Path, content: Any) -> None:
    """Write `content` atomically: no other process can read it half-written."""
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(json.dumps(content, indent=2) + "\n")
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


_current: _Context | None = None


def _context(function: str) -> _Context:
    if _current is None:
        raise ConfigError(
            f"nematocyte.{function}() was called outside a run. It can only "
            "be called while the function decorated with @nematocyte.main is "
            "running."
        )
    return _current


def job() -> _check.Job:
    """Return the current job: its directory, its number and its level of logging.

    It is the `nematocyte.Job` that the check of the entry point got, now
    for the job that runs: `job()["dir"]` is the directory of the job, as an
    absolute path, and exists. It is `run.job_subdir` inside
    `run.output_dir`; in a single run of a program with the option
    `flat_single_run`, it is `run.output_dir` itself. The config and
    the overrides of the job are saved in it, under `.nematocyte/`.
    `job()["num"]` is the number of the job: the jobs of a multirun are
    numbered from 0, and a single run is job 0. `job()["log_level"]` is the level
    of `logging` that `run.log` sets: `logging.DEBUG`, `logging.INFO`
    or `logging.WARNING`, for `debug`, `info` and `warn`.

    In the config, `${nematocyte:job.dir}`, `${nematocyte:job.num}` and
    `${nematocyte:job.log_level}` give the same values. The result is a new dict on every call,
    which can be changed freely. Outside a run, such as after
    `nematocyte.compose(...)`, this is an error.
    """
    context = _context("job")
    return _check.Job(
        dir=context.directory,
        num=context.job.number,
        log_level=context.job.log_level,
    )


def run_config() -> dict[str, JSONValue]:
    """Return the config of the current job, as it is saved in `config.json`.

    It is the resolved tree as plain dicts, lists and scalars, with the
    option of each group under ``_option_``, or as ``["name", {...}]`` for a
    group of tuples: what the job's `.nematocyte/config.json` holds, whether
    or not that file has been written. `from_run_config` turns it back into the config object. The
    result is a copy, which can be changed freely. Outside a run this is an
    error; `compose_with_dict` gives the same dict there, with the config
    object.

    The values are typed as `JSONValue`, so a nested value has to be narrowed
    before it is used, or the result cast to `dict[str, Any]`.
    """
    config = _context("run_config").job.config
    return cast("dict[str, JSONValue]", json.loads(config))


def overrides() -> list[str]:
    """Return the command-line overrides of the current job, as they are typed.

    They are the arguments that its config was composed with: the added
    configs (`+NAME`), then the overrides, which in a multirun include the
    values of the sweep for this job. The overrides of nematocyte's run
    settings, such as `run.launcher=slurm`, are left out, as `run_config()`
    leaves out the settings; the job's `.nematocyte/overrides.json` has them
    too. The config that `--config-name` selects is not an override, and is
    not in the list.

    The result is a new list on every call, which can be changed freely.
    Outside a run this is an error.
    """
    arguments = _context("overrides").job.overrides
    return [text for text in arguments if not _is_run_setting(text)]


def _is_run_setting(argument: str) -> bool:
    """Whether an argument of the command line is an override of a key under `run`.

    It has been parsed before, so only the forms that are allowed can occur:
    `key=value`, `+key=value`, `~key`, and `+NAME`, which is a config.
    """
    if argument.startswith("+") and "=" not in argument:
        return False
    key = argument.partition("=")[0].lstrip("+~ \t").rstrip(" \t")
    return key.split(".")[0] == RESERVED_KEY


LOG_FILE = "run.log"
LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"


def _set_up_logging(context: _Context, *, stdout: bool, file: bool) -> None:
    """Set up `logging` for a job, and replace any earlier setup of the root logger.

    Without the replacement, the jobs of a multirun that run in one process
    would all log into the file of the first.
    """
    handlers: list[logging.Handler] = []
    if stdout:
        handlers.append(logging.StreamHandler(sys.stdout))
    context.log_file = None
    if file:
        context.log_file = logging.FileHandler(
            context.directory / LOG_FILE, encoding="utf-8"
        )
        handlers.append(context.log_file)
    logging.basicConfig(
        level=context.job.log_level,
        format=LOG_FORMAT,
        handlers=handlers,
        force=True,
    )


@deprecated(
    "nematocyte.configure_logging() is replaced by an option of "
    '@nematocyte.main: options=nematocyte.Options(logging={"stdout", "file"}), '
    'or logging={"stdout"} for file=False.'
)
def configure_logging(*, file: bool = True) -> None:
    """Set up `logging` for the current job, with the level of `run.log`.

    Deprecated: the option `logging` of `nematocyte.Options` does this before
    the function is called. If that is set too, this call replaces its setup.

    The root logger gets the level, and a handler that writes to standard
    output. With `file`, a second handler writes to `run.log` in the
    directory of the job. Any earlier setup of
    the root logger is replaced, so that each job of a multirun gets its own.
    If the function raises an exception later, its traceback is written to
    `run.log` too. Outside a run this is an error.

    Args:
        file: Whether to write the messages to `run.log` as well. On SLURM
            the file can be left out, since submitit keeps the output of
            each job.
    """
    _set_up_logging(_context("configure_logging"), stdout=True, file=file)


def _config_object(
    entry: Entry, job: Job, source: str = "the config of the job"
) -> object:
    """The config object of a job, validated from its JSON text.

    The text was checked when the job was made, so it fails here only if a
    constructor depends on where or when it runs. Then the tree is rebuilt,
    so that the error names the keys, as `build` does.
    """
    try:
        return class_adapter(entry.config_cls).validate_json(job.config, strict=True)
    except ValidationError:
        # Outside the handler, so that pydantic's error is not chained to it.
        pass
    root = node_from_json_tree(entry.config_cls, json.loads(job.config), source=source)
    return build(root)


def run_job(entry: Entry, job: Job, start: StartDir) -> Any:
    """Build the config object of a job, create its directory, and call the function."""
    config = _config_object(entry, job)
    directory = _create_job_dir(entry, job, start)
    with _running(entry, directory, job), _announced(directory):
        return entry.function(config)


def run_remote_job(
    wrapper: Callable[..., Any], job: Job, start: StartDir, settings: GlobalSettings
) -> Any:
    """What a job in another process runs. Module-level, so that it can be pickled.

    `settings` are those of the launching process. The script may not set
    them again here, since the entry point can be pickled.
    """
    apply_globals(settings)
    entry = vars(wrapper)[ENTRY_ATTRIBUTE]
    assert isinstance(entry, Entry)
    return run_job(entry, job, start)


def log(message: str) -> None:
    """Print a message of a multirun, such as which jobs are launched."""
    print(f"[nematocyte] {message}", file=sys.stderr, flush=True)


def job_label(job: Job) -> str:
    """The overrides of a job, without nematocyte's run settings."""
    return " ".join(o for o in job.overrides if not _is_run_setting(o))


@contextmanager
def _running(entry: Entry, directory: Path, job: Job) -> Generator[None]:
    """Make `job()` and the other functions answer for this job.

    `logging` is set up first, if the options of the entry point ask for it.
    An exception of the job is written to its log file, if it has one.
    """
    global _current  # noqa: PLW0603
    previous = _current
    context = _Context(directory, job)
    _current = context
    destinations = entry.options.get("logging", ())
    try:
        if destinations:
            _set_up_logging(
                context,
                stdout="stdout" in destinations,
                file="file" in destinations,
            )
        yield
    except Exception as exc:
        if context.log_file is not None:
            _log_failure(context.log_file, exc)
        raise
    finally:
        _current = previous


def _log_failure(handler: logging.FileHandler, error: Exception) -> None:
    """Write the traceback of a job that failed to its log file.

    The record goes to the handler and not to a logger, since the terminal
    shows the traceback anyway, and since the program may have changed the
    root logger. A handler that was closed opens its file again.
    """
    record = logging.LogRecord(
        name="nematocyte",
        level=logging.ERROR,
        pathname=__file__,
        lineno=0,
        msg="Job failed",
        args=(),
        exc_info=(type(error), error, error.__traceback__),
    )
    # A file that cannot be opened must not hide the exception of the job.
    with suppress(OSError):
        handler.handle(record)


@contextmanager
def _announced(directory: Path) -> Generator[None]:
    """Put the directory of the job into the environment, for the processes it starts."""
    previous = os.environ.get(JOB_DIR_VARIABLE)
    os.environ[JOB_DIR_VARIABLE] = str(directory)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(JOB_DIR_VARIABLE, None)
        else:
            os.environ[JOB_DIR_VARIABLE] = previous


def _rank(name: str) -> int:
    """The rank in the environment variable `name`; 0 if it is not set."""
    try:
        return int(os.environ.get(name, ""))
    except ValueError:
        return 0


@dataclass(frozen=True)
class AttachedJob:
    """The job of rank 0, which a process for a further GPU runs."""

    directory: Path
    job: Job


def attached_job(entry: Entry) -> AttachedJob | None:
    """The job of rank 0, if this process was started by it for a further GPU.

    That is the case if `NEMATOCYTE_JOB_DIR` is set, `LOCAL_RANK` is above 0,
    and the `job.json` in the directory names the decorated function of
    `entry`. Otherwise the variable is ignored.
    """
    value = os.environ.get(JOB_DIR_VARIABLE)
    if value is None or value == "" or _rank("LOCAL_RANK") <= 0:
        return None
    directory = Path(value)
    internal = directory / _INTERNAL_DIR
    where = (
        f"This process has LOCAL_RANK={os.environ['LOCAL_RANK']}, and "
        f"{JOB_DIR_VARIABLE}={value}, so it runs the job of rank 0 in that "
        f"directory, with the config of {entry.config_cls.__name__}."
    )
    info_path = internal / "job.json"
    info = _read_json(info_path, where)
    if (
        not isinstance(info, dict)
        or not isinstance(info.get("num"), int)
        or not _is_level(info.get("log_level"))
        or not isinstance(info.get("entry"), str)
    ):
        raise ConfigError(
            f"{where} But {info_path} does not describe a job: it has to hold "
            '"num", "log_level" and "entry", with "log_level" one of '
            f"{', '.join(str(level) for level in LEVELS.values())}."
        )
    if info["entry"] != _entry_name(entry):
        # A job of another program, which started this one.
        return None
    config_path = internal / "config.json"
    config = _read_json(config_path, where)
    overrides_path = internal / "overrides.json"
    arguments = _read_json(overrides_path, where)
    if not isinstance(arguments, list) or not all(
        isinstance(argument, str) for argument in arguments
    ):
        raise ConfigError(
            f"{where} But {overrides_path} does not hold the overrides of a "
            "job: it has to be a list of strings."
        )
    job = Job(
        number=info["num"],
        overrides=arguments,
        config=json.dumps(config),
        directory=None,
        log_level=info["log_level"],
    )
    return AttachedJob(directory, job)


def _is_level(value: object) -> bool:
    """Whether `value` is one of the levels that `run.log` can set.

    Not a `bool` or a `float`, which compare equal to an `int`.
    """
    return type(value) is int and value in LEVELS.values()


def _read_json(path: Path, where: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise ConfigError(f"{where} But {path} cannot be read: {reason}.") from None
    except ValueError as exc:
        raise ConfigError(f"{where} But {path} is not valid JSON: {exc}.") from None


def run_attached(entry: Entry, attached: AttachedJob) -> Any:
    """Run the job of rank 0 in a process for a further GPU.

    Nothing is composed, created, checked or written: the job is that of
    rank 0, which did all of that.
    """
    config_path = attached.directory / _INTERNAL_DIR / "config.json"
    try:
        config = _config_object(entry, attached.job, source=str(config_path))
    except ConfigError as exc:
        raise ConfigError(
            f"The job of rank 0 in {JOB_DIR_VARIABLE}={attached.directory} "
            f"does not fit {entry.config_cls.__name__}:\n{exc}"
        ) from None
    with _running(entry, attached.directory, attached.job):
        return entry.function(config)


_RANK_VARIABLES = ("RANK", "LOCAL_RANK", "SLURM_PROCID")


def warn_about_rank_without_job() -> None:
    """Warn if this process is a further rank that composes a job of its own.

    That happens with `torchrun` and with `srun` without submitit, which start
    every rank themselves, so that no rank can take on the job of rank 0.
    """
    for name in _RANK_VARIABLES:
        if _rank(name) > 0:
            warnings.warn(
                f"This process has {name}={os.environ[name]}, but no job of "
                f"rank 0 to run (through {JOB_DIR_VARIABLE}), so it composes "
                "a config of its own and creates a directory of its own. To "
                "give every rank the same job, "
                "start the program with 'python main.py' and let PyTorch "
                "Lightning start the other ranks, or use the launcher "
                "'slurm' with 'tasks_per_node'.",
                UserWarning,
                skip_file_prefixes=(PACKAGE_DIR,),
            )
            return
