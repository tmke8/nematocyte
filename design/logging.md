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

nematocyte does not set up `logging` unless it is asked to. A program that
wants the setup that Hydra makes asks for it with an option of the entry
point ([api.md](api.md#options-of-the-entry-point)):

```python
@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(logging={"stdout", "file"}),
)
def main(config: Config) -> float: ...
```

| `logging` | Where the messages go |
| --- | --- |
| Empty (default) | nematocyte leaves `logging` alone |
| `{"stdout"}` | Standard output |
| `{"file"}` | `run.log` in the directory of the job |
| `{"stdout", "file"}` | Both |

The setup is made for each job, right before the function is called. With
`{"stdout", "file"}` it is what this does:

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
- `{"stdout", "file"}` is what Hydra does by default: the messages go to
  standard output, and to `run.log` in the directory of the job
  ([outputs.md](outputs.md)).
- `{"file"}` is for programs whose log messages would disturb what else is in
  the terminal, such as a progress bar, or the output of other jobs that run
  at the same time.
- **The value is a collection of strings, best written as a set.** Any
  collection is accepted, such as a list or a tuple, but a tuple with one
  element needs a comma that is easy to forget: `("stdout")` is a string. A
  string is an error that shows the set, and type checkers report it too.
  The empty set is `set()`; it is only needed to override other options that
  are merged. `{}` is accepted for it, but any other dict is an error, since
  `{"file": False}` would turn the file on.
- **The default is empty**, since the setup replaces the handlers of the
  root logger, which a program may have set up itself before the run.
- **The option is fixed in the program**: it cannot depend on the config or
  on the launcher. On SLURM, where submitit keeps the output of each job,
  `run.log` holds the same messages a second time. A program that has to
  decide during the run sets up `logging` itself, as below; nematocyte then
  writes no traceback to its file.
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

The option only sets up `logging`. A program that logs with
[loguru](https://github.com/Delgan/loguru) sets up loguru as well, with the
same level and the same file, inside the decorated function:

```python
job = nematocyte.job()
logger.remove()
logger.add(sys.stdout, level=job["log_level"])
logger.add(job["dir"] / "run.log", level=job["log_level"])
```

With the option `logging={"stdout", "file"}` as well, the messages of the
libraries that use `logging` are in the same places. loguru and `logging`
both append to the file.

`logger.remove()` is needed for multiruns, as
`force=True` is above: without it, the messages of a job also go to the
files of the jobs before it.

The level is not part of the config object that the function receives, which
holds only the program's own config. It is passed to each job next to the
config, also to a job on SLURM.

### `configure_logging()` is deprecated

Up to version 0.6.0, the decorated function called
`nematocyte.configure_logging()` for the setup of `{"stdout", "file"}`, or
`nematocyte.configure_logging(file=False)` for that of `{"stdout"}`. With the
option, the setup is there from the start of the function, so the traceback
of a job is in `run.log` wherever the function fails, and no job of a
multirun can be left with the setup of the job before it.

The function is deprecated since 0.6.1, with a `DeprecationWarning` that
names the option, and will be removed in 0.7 or later. Until then it works
as before: only while the decorated function is running, and an error
outside a run. If the option is set too, the call replaces its setup for the
rest of the job.

### The traceback of a failed job goes to `run.log`

If the decorated function raises an exception, and the option `logging`
contains `"file"`, nematocyte appends the traceback to `run.log`, and passes
the exception on:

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
  option `logging` does not contain `"file"`.
- **Only an `Exception` counts**, as in Hydra. `KeyboardInterrupt` and
  `SystemExit`, which `sys.exit()` raises, are passed on and not logged.
- **It is the same for every launcher**, and in the further processes of a
  job that runs on several GPUs. Every rank that fails appends its own
  traceback.
- **It does not depend on the root logger.** The traceback is also written
  if the program has set up `logging` again in the function.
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
