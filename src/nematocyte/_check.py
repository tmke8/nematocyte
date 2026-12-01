"""The check of the entry point: a test of the whole config and its job."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from ._errors import ConfigError

__all__ = ["Check", "Job", "run_check"]


class Job(TypedDict):
    """A job: its directory, its number and its level of logging.

    The `check` of the entry point gets it for the job that a config is
    checked for, and `nematocyte.job()` returns it for the job that runs.

    In `--cfg` and in `nematocyte.Validator`, which run no job, these are
    the stand-ins that `${nematocyte:job.dir}` and `${nematocyte:job.num}`
    get there.

    Keys:
        dir: The directory of the job, as an absolute path. It does not
            exist yet when the check runs.
        num: The number of the job: `0` in a single run.
        log_level: The level of `logging` that `nematocyte.log` sets:
            `logging.DEBUG`, `logging.INFO` or `logging.WARNING`, for
            `debug`, `info` and `warn`.

    The job's `.nematocyte/job.json` holds the same, with the directory as a
    string.
    """

    dir: Path
    num: int
    log_level: int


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
