"""Running a job: the config object, the function, and the directory of the job."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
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
from ._errors import PACKAGE_DIR, ConfigError, DroppedValueWarning
from ._interpolation import JobInfo, job_path, job_subdir_name, resolve
from ._options import Options
from ._schema import RESERVED_KEY, class_adapter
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
    "job_dir",
    "job_num",
    "log_level",
    "output_dir",
    "requested_start_dir",
    "resolve_settings",
    "run_attached",
    "run_config",
    "run_job",
    "warn_about_job_subdir",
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
    """The name of the job's directory, from `nematocyte.job_subdir`.

    `None` in a single run with the option `flat_single_run`, whose
    directory is that of the program start.
    """
    log_level: int = logging.INFO
    """The level of `logging` that `nematocyte.log` sets, the same for every job."""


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
                            f"to the name. Set 'nematocyte.output_dir' to "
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


def default_start_dir(now: datetime) -> Path:
    return Path("outputs") / now.strftime("%Y-%m-%d") / now.strftime("%H-%M-%S")


def requested_start_dir(settings: Settings, now: datetime) -> Path:
    """The directory of the program start that the settings ask for."""
    requested = settings.output_dir
    return requested if requested is not None else default_start_dir(now)


def warn_about_job_subdir(root: Node) -> None:
    """In a flat single run, `nematocyte.job_subdir` is ignored, with a warning."""
    settings = root.children[RESERVED_KEY]
    if "job_subdir" in settings.values:
        warnings.warn(
            f"'{RESERVED_KEY}.job_subdir' is set in "
            f"{settings.sources['job_subdir']}, but this program sets the "
            f"option flat_single_run=True: a single run has no subdirectory, "
            f"and its files are in '{RESERVED_KEY}.output_dir' itself. The "
            f"setting is ignored; it is used with --multirun.",
            DroppedValueWarning,
            skip_file_prefixes=(PACKAGE_DIR,),
        )


def resolve_settings(root: Node, now: datetime) -> Settings:
    """Resolve and build nematocyte's own settings, and nothing else.

    No job is known here, so `nematocyte.job_subdir` is left for the job, and
    `${nematocyte:...}` in the other settings is an error.
    """
    resolve(root, now, only=root.children[RESERVED_KEY])
    return build_settings(root)


def check_job(
    root: Node, now: datetime, check: Check | None, job: JobInfo, log_level: int
) -> tuple[str, str | None]:
    """Resolve the tree for a job, build its config object, and run the check.

    Return the JSON text that was validated, and the name of the job's
    directory: `None` with `job.flat`. The config object is thrown away; the
    job builds it again from the text.
    """
    resolve(root, now, job=job)
    instance, config = build_with_json(root, skip=RESERVED_KEY)
    subdir = None if job.flat else job_subdir_name(root, job.number)
    directory = job_path(job.start(), subdir)
    run_check(
        check, instance, _check.Job(dir=directory, num=job.number, log_level=log_level)
    )
    return config, subdir


def check_stand_in(
    root: Node, now: datetime, check: Check | None, *, flat: bool
) -> Settings:
    """Resolve, build and check the tree as a single run would, without a run.

    For `--cfg` and the validator: `${nematocyte:...}` gets job 0, and a
    stand-in for the directory of the program start, which is not created.
    Return nematocyte's own settings.
    """
    if flat:
        warn_about_job_subdir(root)
    settings = resolve_settings(root, now)
    stand_in = requested_start_dir(settings, now).absolute()
    check_job(
        root, now, check, JobInfo(0, lambda: stand_in, flat=flat), LEVELS[settings.log]
    )
    return settings


@dataclass(frozen=True)
class _Context:
    directory: Path
    job: Job


def _entry_name(entry: Entry) -> str:
    """The module and the name of the decorated function, as `job.json` has it."""
    function = entry.function
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{function.__module__}:{name}"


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
    absolute path, and exists. It is `nematocyte.job_subdir` inside
    `nematocyte.output_dir`; in a single run of a program with the option
    `flat_single_run`, it is `nematocyte.output_dir` itself. The config and
    the overrides of the job are saved in it, under `.nematocyte/`.
    `job()["num"]` is the number of the job: the jobs of a multirun are
    numbered from 0, and a single run is job 0. `job()["log_level"]` is the level
    of `logging` that `nematocyte.log` sets: `logging.DEBUG`, `logging.INFO`
    or `logging.WARNING`, for `debug`, `info` and `warn`.

    In the config, `${nematocyte:job_dir}` and `${nematocyte:job_num}` give
    the same directory and number. The result is a new dict on every call,
    which can be changed freely. Outside a run, such as after
    `nematocyte.compose(...)`, this is an error.
    """
    context = _context("job")
    return _check.Job(
        dir=context.directory,
        num=context.job.number,
        log_level=context.job.log_level,
    )


@deprecated('nematocyte.job_dir() is replaced by nematocyte.job()["dir"].')
def job_dir() -> Path:
    """Return the directory of the current job; replaced by `job()["dir"]`."""
    return _context("job_dir").directory


@deprecated('nematocyte.output_dir() is replaced by nematocyte.job()["dir"].')
def output_dir() -> Path:
    """Return the directory of the current job; replaced by `job()["dir"]`.

    It was renamed to `job_dir` first: the name was confusing next to the
    setting `nematocyte.output_dir`, which is the directory of the program
    start.
    """
    return _context("output_dir").directory


def run_config() -> dict[str, JSONValue]:
    """Return the config of the current job, as it is saved in `config.json`.

    It is the resolved tree as plain dicts, lists and scalars, with the
    option of each group under ``_option_``: what the job's
    `.nematocyte/config.json` holds, whether or not that file has been
    written. `from_run_config` turns it back into the config object. The
    result is a copy, which can be changed freely. Outside a run this is an
    error.

    The values are typed as `JSONValue`, so a nested value has to be narrowed
    before it is used, or the result cast to `dict[str, Any]`.
    """
    config = _context("run_config").job.config
    return cast("dict[str, JSONValue]", json.loads(config))


@deprecated('nematocyte.job_num() is replaced by nematocyte.job()["num"].')
def job_num() -> int:
    """Return the number of the current job; replaced by `job()["num"]`."""
    return _context("job_num").job.number


LOG_FILE = "run.log"
LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"


@deprecated('nematocyte.log_level() is replaced by nematocyte.job()["log_level"].')
def log_level() -> int:
    """Return the level of `logging` of the current job; replaced by `job()["log_level"]`."""
    return _context("log_level").job.log_level


def configure_logging(*, file: bool = True) -> None:
    """Set up `logging` for the current job, with the level of `nematocyte.log`.

    The root logger gets the level, and a handler that writes to standard
    output. With `file`, a second handler writes to `run.log` in the
    directory of the job. Any earlier setup of
    the root logger is replaced, so that each job of a multirun gets its own.
    Outside a run this is an error.

    Args:
        file: Whether to write the messages to `run.log` as well. On SLURM
            the file can be left out, since submitit keeps the output of
            each job.
    """
    context = _context("configure_logging")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if file:
        handlers.append(
            logging.FileHandler(context.directory / LOG_FILE, encoding="utf-8")
        )
    logging.basicConfig(
        level=context.job.log_level,
        format=LOG_FORMAT,
        handlers=handlers,
        force=True,
    )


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
    with _running(directory, job), _announced(directory):
        return entry.function(config)


@contextmanager
def _running(directory: Path, job: Job) -> Generator[None]:
    """Make `job()` and the other functions answer for this job."""
    global _current  # noqa: PLW0603
    previous = _current
    _current = _Context(directory, job)
    try:
        yield
    finally:
        _current = previous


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
    job = Job(
        number=info["num"],
        # The process writes no file, so the overrides are not needed.
        overrides=[],
        config=json.dumps(config),
        directory=None,
        log_level=info["log_level"],
    )
    return AttachedJob(directory, job)


def _is_level(value: object) -> bool:
    """Whether `value` is one of the levels that `nematocyte.log` can set.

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
    with _running(attached.directory, attached.job):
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
                "'submitit_slurm' with 'tasks_per_node'.",
                UserWarning,
                skip_file_prefixes=(PACKAGE_DIR,),
            )
            return
