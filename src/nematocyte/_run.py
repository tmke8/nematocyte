"""Running a job: the config object, the function, and the directory of the job."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Any, Literal, cast
import warnings
from warnings import deprecated

from pydantic import ValidationError

from ._build import build, build_settings
from ._check import Check
from ._errors import PACKAGE_DIR, ConfigError, DroppedValueWarning
from ._interpolation import job_path, resolve
from ._options import Options
from ._schema import RESERVED_KEY, class_adapter
from ._settings import LogLevel, Settings
from ._tree import Node, node_from_json_tree
from ._types import JSONValue

__all__ = [
    "ENTRY_ATTRIBUTE",
    "Entry",
    "Job",
    "JobResult",
    "StartDir",
    "configure_logging",
    "job_dir",
    "job_num",
    "log_level",
    "output_dir",
    "requested_start_dir",
    "resolve_settings",
    "run_config",
    "run_job",
    "warn_about_job_subdir",
]

_INTERNAL_DIR = ".nematocyte"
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
    log: LogLevel = "info"
    """The value of `nematocyte.log`, which is the same for every job."""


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


@dataclass
class _Context:
    start: StartDir
    job: Job

    def directory(self) -> Path:
        directory = job_path(self.start.create(), self.job.directory)
        internal = directory / _INTERNAL_DIR
        if not internal.is_dir():
            internal.mkdir(parents=True, exist_ok=True)
            _write_json(internal / "config.json", json.loads(self.job.config))
            _write_json(internal / "overrides.json", self.job.overrides)
        return directory


def _write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


_current: _Context | None = None


def _context(function: str) -> _Context:
    if _current is None:
        raise ConfigError(
            f"nematocyte.{function}() was called outside a run. It can only "
            "be called while the function decorated with @nematocyte.main is "
            "running."
        )
    return _current


def job_dir() -> Path:
    """Return the directory of the current job.

    It is `nematocyte.job_subdir` inside `nematocyte.output_dir`, as an
    absolute path; in a single run of a program with the option
    `flat_single_run`, it is `nematocyte.output_dir` itself. The directory is created when the job starts, and the
    config and the overrides of the job are saved in it, under
    `.nematocyte/`. In the config, `${nematocyte:job_dir}` gives the same
    directory. Outside a run, such as after `nematocyte.compose(...)`, this
    is an error.
    """
    return _context("job_dir").directory()


@deprecated("nematocyte.output_dir() is renamed to nematocyte.job_dir().")
def output_dir() -> Path:
    """Return the directory of the current job; renamed to `job_dir`.

    The name was confusing next to the setting `nematocyte.output_dir`,
    which is the directory of the program start.
    """
    return _context("output_dir").directory()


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


def job_num() -> int:
    """Return the number of the current job.

    The jobs of a multirun are numbered from 0, and a single run is job 0.
    The number is also the name of the job's directory, unless
    `nematocyte.job_subdir` names it otherwise. In the config,
    `${nematocyte:job_num}` gives the same number. Outside a run this is an
    error.
    """
    return _context("job_num").job.number


_LEVELS: dict[LogLevel, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warn": logging.WARNING,
}

LOG_FILE = "run.log"
LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"


def log_level() -> int:
    """Return the level that `nematocyte.log` sets, as a level of `logging`.

    `logging.DEBUG`, `logging.INFO` or `logging.WARNING`, for the values
    `debug`, `info` and `warn`. Outside a run this is an error.
    """
    return _LEVELS[_context("log_level").job.log]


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
            logging.FileHandler(context.directory() / LOG_FILE, encoding="utf-8")
        )
    logging.basicConfig(
        level=_LEVELS[context.job.log],
        format=LOG_FORMAT,
        handlers=handlers,
        force=True,
    )


def _config_object(entry: Entry, job: Job) -> object:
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
    root = node_from_json_tree(
        entry.config_cls, json.loads(job.config), source="the config of the job"
    )
    return build(root)


def run_job(entry: Entry, job: Job, start: StartDir) -> Any:
    """Build the config object of a job, create its directory, and call the function."""
    global _current  # noqa: PLW0603
    config = _config_object(entry, job)
    previous = _current
    _current = _Context(start, job)
    try:
        _current.directory()
        return entry.function(config)
    finally:
        _current = previous
