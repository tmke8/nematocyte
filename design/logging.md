# Logging

What happens to messages a program writes with Python's `logging` module.

## How Hydra does it

Before each job, Hydra configures `logging` from the config group
`hydra/job_logging`. The config is a `logging.config.dictConfig` dictionary
in YAML. The default:

- sets the level of the root logger to `INFO`;
- adds a console handler that writes to standard output;
- adds a file handler that writes to `NAME.log` in the output directory of
  the job;
- uses the format `[time][logger name][level] - message` for both.

If the job raises an exception, Hydra writes `Job failed` and the traceback
to the log file, and only there.

`hydra.verbose=true` switches every logger to `DEBUG`, and
`hydra.verbose=[train]` only the named ones. A second group,
`hydra/hydra_logging`, configures Hydra's own messages.

The same four calls, in plain Python and under Hydra 1.4.0rc1:

| Call | Plain Python | Under Hydra |
| --- | --- | --- |
| `log.debug(...)` | Dropped | Dropped, unless `hydra.verbose=true` |
| `log.info(...)` | Dropped | Shown, and written to the log file |
| `log.warning(...)` | Printed to standard error as the bare message | Shown, and written to the log file |
| `info` from the logger of a library | Dropped | Shown, and written to the log file |

Output of `print` is not captured by either.

## Decided

### The level is a setting of nematocyte, and the setup is opt-in

The level of log messages is not part of the experiment; it is orthogonal
to it, like the launcher or the output directory. So it is one of
nematocyte's run settings ([cli.md](cli.md)):

| Key | Values | Default |
| --- | --- | --- |
| `run.log` | `debug`, `info`, `warn` | `info` |

`python main.py run.log=debug` is then an ordinary override, the key
is shown by `--help` with its doc ([helptext.md](helptext.md)), and a
config file can set it under `run:`. Like the other settings, it is
the same for every job of a multirun and cannot be swept.

nematocyte does not set up `logging` by itself. A program that wants the
setup that Hydra makes calls a function for it, inside the decorated
function:

```python
@nematocyte.main(Config, config_path="configs")
def main(config: Config) -> float:
    nematocyte.configure_logging()
    ...
```

`nematocyte.configure_logging()` does what this does:

```python
job = nematocyte.job()
logging.basicConfig(
    level=job["log_level"],
    format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(job["dir"] / "run.log"),
    ],
    force=True,
)
```

- The root logger gets the level, so the messages of libraries are shown at
  that level too.
- The messages go to standard output, as in Hydra, and to `run.log` in the
  directory of the job ([outputs.md](outputs.md)).
  `configure_logging(file=False)` leaves the file out,
  for example on SLURM, where submitit keeps the output of each job.
- In the processes that PyTorch Lightning starts for further GPUs, and in
  the tasks of a SLURM job with several tasks, the file is the same as in
  rank 0, and every process appends to it
  ([outputs.md](outputs.md#the-processes-that-pytorch-lightning-starts-for-more-gpus)).
  A message that every rank logs is in the file once for every rank.
- **`force=True` is needed for multiruns.** With the basic launcher the jobs
  run one after another in the same process ([multirun.md](multirun.md)).
  Without `force=True` the second call to `basicConfig` does nothing. Tested
  with two jobs: the messages of the second job went into the log file of
  the first, and its level was ignored.

A program that sets up `logging` in its own way reads the level with
`nematocyte.job()["log_level"]`. It is a level of `logging`: `logging.DEBUG`,
`logging.INFO` or `logging.WARNING`, for `debug`, `info` and `warn`
([api.md](api.md#the-current-job)). In the config the same level is
`${nematocyte:job.log_level}`, for a library that takes the level in its
own config; the config cannot refer to the setting `run.log` itself
([interpolation.md](interpolation.md#the-nematocyte-resolver)). It was `nematocyte.log_level()` up to
version 0.4.

`configure_logging()` only sets up `logging`. A program that logs with
[loguru](https://github.com/Delgan/loguru) sets up loguru as well, with the
same level and the same file:

```python
nematocyte.configure_logging()  # For the libraries that use `logging`.
job = nematocyte.job()
logger.remove()
logger.add(sys.stdout, level=job["log_level"])
logger.add(job["dir"] / "run.log", level=job["log_level"])
```

Both append to the file. `logger.remove()` is needed for multiruns, as
`force=True` is above: without it, the messages of a job also go to the
files of the jobs before it.

`configure_logging()` works only while the decorated function is running,
as `nematocyte.job()` does; outside a run it is an error. The level
is not part of the config object that the function receives, which holds
only the program's own config. It is passed to each job next to the config,
also to a job on SLURM.

### The traceback of a failed job goes to `run.log`

If the decorated function raises an exception after it called
`configure_logging()`, nematocyte appends the traceback to `run.log`, and
passes the exception on:

```
[2026-12-30 14:00:00,000][nematocyte][ERROR] - Job failed
Traceback (most recent call last):
  ...
```

So the directory of a job shows that the job failed, and why.

- **Only the file gets it.** The terminal shows the traceback anyway: Python
  prints it in a single run, and nematocyte at the end of a multirun
  ([multirun.md](multirun.md)).
- **Without a file, there is nothing to write to.** That is the case if the
  program did not call `configure_logging()`, or if the last call in the job
  was `configure_logging(file=False)`.
- **Only an `Exception` counts**, as in Hydra. `KeyboardInterrupt` and
  `SystemExit`, which `sys.exit()` raises, are passed on and not logged.
- **It is the same for every launcher**, and in the further processes of a
  job that runs on several GPUs. Every rank that fails appends its own
  traceback.
- **It does not depend on the root logger.** The traceback is also written
  if the program has set up `logging` again after `configure_logging()`.
- A failure outside the function is not logged there, such as a process that
  is killed, or a return value that Optuna cannot use as the objective.

## Not in the first version

- **A logging setup configured through the config**, as with Hydra's
  `hydra/job_logging`: the format, the handlers and the name of the file.
  Perhaps later.
- **`DEBUG` for named loggers only**, as with `hydra.verbose=[train]`.
  `run.log=debug` also shows the debug messages of every library.
  A program that needs this can call `logging.getLogger(name).setLevel(...)`
  itself.
