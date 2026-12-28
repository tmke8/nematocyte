"""The `slurm` launcher: the jobs of a multirun are a job array of SLURM, via submitit."""

from collections.abc import Callable
from typing import Any

from .._errors import ConfigError
from .._globals import global_settings
from .._run import Job, JobResult, StartDir, job_label, log, run_remote_job
from .._settings import SubmititSlurmLauncher

__all__ = ["launch_slurm", "slurm_parameters"]


def slurm_parameters(launcher: SubmititSlurmLauncher, program: str) -> dict[str, Any]:
    """The arguments for `SlurmExecutor.update_parameters`.

    submitit shares a few names between its executors and translates them
    for SLURM; the translation is done here, since the SLURM executor is
    used directly.
    """
    parameters: dict[str, Any] = {
        "job_name": launcher.name if launcher.name is not None else program,
        "time": launcher.timeout_min,
        "nodes": launcher.nodes,
        "cpus_per_task": launcher.cpus_per_task,
        "gpus_per_node": launcher.gpus_per_node,
        "ntasks_per_node": launcher.tasks_per_node,
        "stderr_to_stdout": launcher.stderr_to_stdout,
        "partition": launcher.partition,
        "qos": launcher.qos,
        "comment": launcher.comment,
        "constraint": launcher.constraint,
        "exclude": launcher.exclude,
        "gres": launcher.gres,
        "cpus_per_gpu": launcher.cpus_per_gpu,
        "gpus_per_task": launcher.gpus_per_task,
        "mem_per_gpu": launcher.mem_per_gpu,
        "mem_per_cpu": launcher.mem_per_cpu,
        "account": launcher.account,
        "signal_delay_s": launcher.signal_delay_s,
        "additional_parameters": launcher.additional_parameters,
        "array_parallelism": launcher.array_parallelism,
        "setup": launcher.setup,
        "srun_args": launcher.srun_args,
        "use_srun": launcher.use_srun,
    }
    if launcher.mem_gb is not None:
        gb = launcher.mem_gb
        parameters["mem"] = f"{int(gb)}GB" if gb == int(gb) else f"{int(gb * 1024)}MB"
    return parameters


def launch_slurm(
    wrapper: Callable[..., Any],
    start_dir: StartDir,
    launcher: SubmititSlurmLauncher,
    jobs: list[Job],
    program: str,
) -> list[JobResult]:
    """Submit the jobs to SLURM as one job array, and wait for all of them."""
    try:
        import submitit  # noqa: PLC0415
    except ImportError as exc:
        raise ConfigError(
            "The launcher 'slurm' needs the package submitit. "
            "Install it with the extra: nematocyte[submitit]."
        ) from exc

    start = start_dir.create()
    folder = launcher.submitit_folder
    if folder is None:
        folder = str(start / ".submitit" / "%j")
    try:
        executor = submitit.SlurmExecutor(
            folder=folder,
            max_num_timeout=launcher.max_num_timeout,
            python=launcher.python,
        )
        executor.update_parameters(**slurm_parameters(launcher, program))
    except (RuntimeError, ValueError) as exc:
        raise ConfigError(f"The SLURM launcher cannot be set up: {exc}") from exc

    log(f"Submitting {len(jobs)} job{'s' if len(jobs) != 1 else ''} to SLURM")
    log(f"The files of submitit are in {folder}")
    for job in jobs:
        log(f"       #{job.number} : {job_label(job)}")
    submitted = executor.map_array(
        run_remote_job,
        [wrapper] * len(jobs),
        jobs,
        [start_dir] * len(jobs),
        [global_settings()] * len(jobs),
    )
    results: list[JobResult] = []
    # The launching process waits for the whole array. A job with several
    # tasks (`nodes` times `tasks_per_node`) runs the same job in every task;
    # `results()` raises the error of any task, and the job's value is task
    # 0's. `result()` would fail an assertion for such a job.
    for job, handle in zip(jobs, submitted, strict=True):
        try:
            value = handle.results()[0]
        except Exception as exc:
            results.append(JobResult(job, error=exc))
        else:
            results.append(JobResult(job, value=value))
    return results
