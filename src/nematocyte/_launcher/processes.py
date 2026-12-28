"""The `subprocess` launcher: each job of a multirun runs in a new interpreter."""

from collections import deque
from collections.abc import Callable
import multiprocessing
from multiprocessing.context import SpawnProcess
import os
from pathlib import Path
import pickle
import queue
import signal
import sys
import tempfile
import threading
import traceback
from typing import Any

from .._errors import ConfigError
from .._globals import GlobalSettings, global_settings
from .._run import Job, JobResult, StartDir, job_label, log, run_remote_job
from .._settings import SubprocessLauncher

__all__ = ["check_not_importing_main", "launch_subprocess"]


def check_not_importing_main(function: Callable[..., Any]) -> None:
    """Refuse to run while a new process imports the main module again.

    A process that `multiprocessing` starts with `spawn` or `forkserver`
    imports the main script again, as `__mp_main__`. If the script calls the
    entry point outside `if __name__ == "__main__":`, the call would start
    the whole run again in the process of each job. The attribute is the one
    that `multiprocessing` itself checks for its own error about this.
    """
    if not getattr(multiprocessing.current_process(), "_inheriting", False):
        return
    script = sys.argv[0] if sys.argv and sys.argv[0] else "The main script"
    name = getattr(function, "__qualname__", type(function).__qualname__)
    raise ConfigError(
        f"{script} calls the entry point {name}() when it is "
        "imported, and a new process that multiprocessing started is "
        "importing it, such as a job of the launcher 'subprocess'. Call the "
        'entry point under `if __name__ == "__main__":`, so that the call '
        "only runs when the script is started."
    )


class _JobProcessError(Exception):
    """A job failed in its own process. The message says how."""


def _end_with_launching_process() -> None:
    """Ask this process to stop, as `kill` does, once the launching process is gone."""
    parent = multiprocessing.parent_process()
    assert parent is not None
    parent.join()
    os.kill(os.getpid(), signal.SIGTERM)


def _job_process(
    result: Path,
    wrapper: Callable[..., Any],
    job: Job,
    start: StartDir,
    settings: GlobalSettings,
) -> None:
    """What the process of a job runs: it writes the value or the error to `result`.

    The error is written as text: an exception would lose its traceback, and
    not every exception can be pickled.
    """
    # `multiprocessing` sets the start method of a new process to that of the
    # launching one, and a second `set_start_method()` is an error. The job
    # gets to set it, as in a single run.
    multiprocessing.set_start_method(None, force=True)
    threading.Thread(target=_end_with_launching_process, daemon=True).start()
    value: Any = None
    error: str | None = None
    try:
        value = run_remote_job(wrapper, job, start, settings)
    except Exception:
        error = f"The job failed in its process:\n{traceback.format_exc()}"
    try:
        content = pickle.dumps((value, error))
    except Exception as exc:
        error = (
            "The function returned, but its return value cannot be sent to the "
            f"launching process: {exc}"
        )
        content = pickle.dumps((None, error))
    result.write_bytes(content)


def _job_process_result(job: Job, process: SpawnProcess, result: Path) -> JobResult:
    """The result of a job whose process has ended."""
    try:
        value, error = pickle.loads(result.read_bytes())
    except FileNotFoundError:
        value, error = (
            None,
            f"The process of the job ended with exit code {process.exitcode} "
            "before the function returned.",
        )
    except Exception as exc:
        value, error = (
            None,
            f"The return value of the function cannot be read: {exc}",
        )
    if error is not None:
        return JobResult(job, error=_JobProcessError(error))
    return JobResult(job, value=value)


def _report_end(process: SpawnProcess, ended: queue.SimpleQueue[SpawnProcess]) -> None:
    """Put `process` on `ended` once it has ended.

    `join()` without a timeout waits for the process itself (`waitpid` on
    POSIX). A pipe, such as `process.sentinel`, would stay open as long as
    any process that the job forked.
    """
    process.join()
    ended.put(process)


def launch_subprocess(
    wrapper: Callable[..., Any],
    start: StartDir,
    launcher: SubprocessLauncher,
    jobs: list[Job],
) -> list[JobResult]:
    """Run each job in a process of its own, at most `parallelism` at once."""
    log(
        f"Launching {len(jobs)} job{'s' if len(jobs) != 1 else ''} locally, "
        f"each in its own process, at most {launcher.parallelism} at once"
    )
    # A new interpreter for each job, which inherits nothing but the
    # environment; a forked one would share the state of this process.
    context = multiprocessing.get_context("spawn")
    results: dict[int, JobResult] = {}
    waiting = deque(jobs)
    running: dict[SpawnProcess, Job] = {}
    ended: queue.SimpleQueue[SpawnProcess] = queue.SimpleQueue()
    with tempfile.TemporaryDirectory(prefix="nematocyte-") as directory:
        try:
            while waiting or running:
                while waiting and len(running) < launcher.parallelism:
                    job = waiting.popleft()
                    log(f"       #{job.number} : {job_label(job)}")
                    # Not a daemon, which could not start processes of its
                    # own, such as the workers of a data loader.
                    process = context.Process(
                        target=_job_process,
                        args=(
                            _result_file(directory, job),
                            wrapper,
                            job,
                            start,
                            global_settings(),
                        ),
                        daemon=False,
                    )
                    _start(process)
                    running[process] = job
                    threading.Thread(
                        target=_report_end, args=(process, ended), daemon=True
                    ).start()
                process = ended.get()
                job = running.pop(process)
                results[job.number] = _job_process_result(
                    job, process, _result_file(directory, job)
                )
        finally:
            # After Ctrl-C, the jobs may still be shutting down.
            for process in running:
                process.join()
    return [results[job.number] for job in jobs]


def _result_file(directory: str, job: Job) -> Path:
    return Path(directory) / f"{job.number}.pickle"


def _start(process: SpawnProcess) -> None:
    try:
        process.start()
    except pickle.PicklingError as exc:
        raise ConfigError(
            "The launcher 'subprocess' needs a decorated function that "
            "another process can import by its name, at the top level "
            f"of a module: {exc}"
        ) from exc
