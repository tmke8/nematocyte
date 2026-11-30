"""The check of the entry point: a test of the whole config and its job."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from ._errors import ConfigError
from ._settings import LogLevel

__all__ = ["Check", "Job", "run_check"]


class Job(TypedDict):
    """The job that a config is checked for, as the `check` of the entry point gets it.

    In `--cfg` and in `nematocyte.Validator`, which run no job, these are
    the stand-ins that `${nematocyte:job_dir}` and `${nematocyte:job_num}`
    get there.

    Keys:
        dir: The directory of the job, as an absolute path, as
            `nematocyte.job_dir()` will return it. It does not exist yet
            when the check runs.
        num: The number of the job, as `nematocyte.job_num()` will return
            it: `0` in a single run.
        log: The value of `nematocyte.log`: `"debug"`, `"info"` or `"warn"`.
            `nematocyte.log_level()` will return it as a level of `logging`.

    The job's `.nematocyte/job.json` holds the same, with the directory as a
    string.
    """

    dir: Path
    num: int
    log: LogLevel


type Check = Callable[[Any, Job], None]
"""The type of the `check` of the entry point, for any config class."""


def run_check(check: Check | None, config: object, job: Job) -> None:
    """Call the check of the entry point; what it raises is a `ConfigError`.

    As for a `__post_init__`, any exception counts: a `ValueError`, an
    `AssertionError` or a `ConfigError` with its message, anything else
    with the name of its type as well.
    """
    if check is None:
        return
    try:
        check(config, job)
    except Exception as exc:
        name = getattr(check, "__qualname__", None) or repr(check)
        if isinstance(exc, ConfigError | ValueError | AssertionError):
            detail = str(exc) or type(exc).__name__
        else:
            detail = f"{type(exc).__name__}: {exc}"
        raise ConfigError(
            f"Error in the configuration:\nThe check {name}() of the entry "
            f"point rejects it: {detail}"
        ) from exc
