"""The `basic` launcher: the jobs of a multirun run one after another, in this process."""

from .._run import Entry, Job, JobResult, StartDir, job_label, log, run_job

__all__ = ["launch_basic"]


def launch_basic(entry: Entry, start: StartDir, jobs: list[Job]) -> list[JobResult]:
    """Run each job in the launching process, one after another."""
    log(f"Launching {len(jobs)} job{'s' if len(jobs) != 1 else ''} locally")
    results: list[JobResult] = []
    for job in jobs:
        log(f"       #{job.number} : {job_label(job)}")
        try:
            value = run_job(entry, job, start)
        except Exception as exc:
            results.append(JobResult(job, error=exc))
        else:
            results.append(JobResult(job, value=value))
    return results
