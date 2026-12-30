# Multirun

How `--multirun` turns one command into several jobs, and how the jobs are
run.

## How Hydra does it

Read from the source of Hydra 1.4.0rc1, its submitit launcher and its Optuna
sweeper, and confirmed with small test runs.

### Two roles

- A **sweeper** turns the arguments into jobs. A job is a list of overrides.
- A **launcher** runs a batch of jobs and returns one result per job.

Both are plugins, selected with `hydra/sweeper=NAME` and
`hydra/launcher=NAME`. The sweeper owns the loop and calls the launcher once
per batch.

### The basic sweeper and launcher

- The basic sweeper takes the product of all discrete sweeps (`a,b`,
  `choice(...)`, `range(...)`). `interval(...)` is an error. It also reads
  sweeps from `hydra.sweeper.params`.
- Before launching, it composes the config of every job, so a wrong key is
  found before anything runs.
- The basic launcher runs the jobs one after another in the launching
  process.

### The submitit launcher

- A batch is submitted as one SLURM job array. The launching process waits
  until every job has finished.
- What is sent to a job is the launcher object, pickled, with the function
  and the list of overrides. The job composes its config again on the compute
  node, from the config files as they are at that moment.
- The launcher's settings are the arguments of `sbatch`, passed through
  submitit. Two defaults refer to Hydra's own config:
  `submitit_folder: ${hydra.sweep.dir}/.submitit/%j` and
  `name: ${hydra.job.name}`.
- A job with several tasks (`nodes` times `tasks_per_node`) runs the same
  job in every task. The result of the job is that of task 0
  (`j.results()[0]`). Each task catches the exception of the task function
  and returns it as its result, so an exception in another task is lost
  when task 0 succeeds.

### The Optuna sweeper

- It creates a study, then repeats: ask Optuna for `n_jobs` trials, launch
  them as one batch, wait, report the return values. It stops after
  `n_trials`.
- The search space comes from `params` in the sweeper config and from the
  command line:

  | Sweep | Optuna distribution |
  | --- | --- |
  | `a,b` and `choice(a, b)` | Categorical |
  | `range(1, 4)` | Integer, or float if the step is a float |
  | `interval(1e-5, 1e-3)` | Float; integer if both ends are integers |
  | `tag(log, interval(...))` | The same on a log scale |

  An override that is not a sweep is a fixed value for every trial.
- The sampler is a nested config group, `hydra/sweeper/sampler`, with `tpe`
  as the default and `random`, `cmaes`, `nsgaii`, `nsgaiii`, `grid`, `gp` and
  `qmc` as the other options. Each is a dataclass that mirrors the arguments
  of the Optuna class.
- `direction` is one direction or a list of them. With a list, the function
  returns one value per objective.

### Observed behaviour

| Situation | Hydra |
| --- | --- |
| Job 1 of 3 raises, basic launcher | All three jobs run. The error of job 1 is reported at the end |
| A failed trial, Optuna sweeper | Raised after the batch, if the share of failed trials in it exceeds `max_failure_rate` (default 0). Read from the source, not run |
| `hydra/launcher=NAME` without `--multirun` | The job runs locally. The launcher is ignored without a message |
| `${now:...}` in several jobs | The same or different, depending on the pattern ([interpolation.md](interpolation.md)) |

### Things `hydra-example` does not use

Each job gets an output directory (`multirun/DATE/TIME/N`) with the composed
config and a log file, optionally becomes the working directory, and can read
its own number and id from Hydra's config. `hydra-example` uses none of this
([FEATURES.md](../FEATURES.md)). Output directories are wanted all the same,
as the place for model checkpoints; see [outputs.md](outputs.md).

## Decided

### In other documents

| Decision | Where |
| --- | --- |
| `--multirun` enables sweeps; a sweep value without it is an error | [cli.md](cli.md) |
| Sweeps are written `a,b`, `choice(...)`, `range(...)`, `interval(...)` and `tag(log, ...)` | [cli.md](cli.md) |
| Launcher and sweeper are set with `run.launcher` and `run.sweeper` | [cli.md](cli.md) |
| Their named configs are in `configs/run/launcher/` and `configs/run/sweeper/` | [composition.md](composition.md) |
| The options are built in: `basic`, `subprocess` and `slurm`, and `basic` and `optuna`. There are no plugins | [unions.md](unions.md) |
| submitit and Optuna are optional extras | [unions.md](unions.md) |
| The return value of the entry point is the objective | [api.md](api.md) |
| `${now:...}` has the same value in every job | [interpolation.md](interpolation.md) |
| `${env:...}` reads the environment of the process that starts the program, not of the job | [interpolation.md](interpolation.md#the-env-resolver) |
| Keys and values under `params` are checked when config files are validated, and again at the start of a multirun | [validation.md](validation.md) |

### The same two roles, without a plugin interface

A sweeper produces batches of jobs. A launcher runs a batch and returns, for
each job, the return value or the exception. Since the options are built in,
this interface is internal and can change.

### A job is a composed config, not a list of overrides

The launching process does all the config work for every job:

1. Merge the files and apply the overrides of the job.
2. Resolve the interpolations.
3. Build the config object, to check it. The object is then thrown away.

What is sent to the job is the resolved tree as the JSON text that step 3
validated. The job builds the config object from that text with one call to
pydantic and calls the function. Only if that fails, which a constructor
that depends on where or when it runs can make happen, does the job rebuild
the tree from the text, so that the error names the keys, the classes and
the job's config as the source, as the check in step 3 would.

Consequences:

- A mistake in the config of any job is found before anything runs or is
  submitted. With the basic sweeper all jobs are known at the start. With
  Optuna the values of a trial are only known per batch, but the keys under
  `params` are checked at the start.
- A job does not read the config files, and the launching process reads
  each one once ([composition.md](composition.md#details-of-finding-and-reading-files)).
  A job that waits in the SLURM queue, or a later batch of Optuna trials,
  is not affected by edits made in the meantime. In Hydra it is.
- `${now:...}` is the same in every job without further work.
- Every `__post_init__` runs twice, once in the launching process and once
  in the job. That fits the convention that it only checks the config
  ([validation.md](validation.md)).

### Each job has an output directory

A multirun has a directory under `outputs/`, and each job has a numbered
directory in it. The working directory is not changed. The details are in
[outputs.md](outputs.md).

The function reads the number of its job with `nematocyte.job()["num"]`
([api.md](api.md)). It is also the name of the job's directory, unless
`run.job_subdir` names it otherwise.

### The `basic` sweeper

One field, `params`, with the same meaning as on the command line:

```yaml
params:
  seed: 42,43
  model.num_hidden: range(1, 4)
```

The jobs are the product of all discrete sweeps, from `params` and from the
command line. A key given on the command line replaces the same key in
`params`. A dict for a TypedDict on the command line is applied with the
selections, so a key under it in `params` applies on top of it
([cli.md](cli.md#a-dict-for-a-typeddict-replaces-it)). `interval(...)` is an
error that names the `optuna` sweeper.

A sweeper file that extends another replaces the parent's `params`, as with
the [`optuna` sweeper](#the-optuna-sweeper).

Hydra's `max_batch_size` is left out.

### The `optuna` sweeper

| Field | Default | Meaning |
| --- | --- | --- |
| `sampler` | `tpe` | A group; see below |
| `direction` | `minimize` | `minimize` or `maximize`, or a list of them |
| `study_name` | `null` | Name of the study |
| `storage` | `null` | URL of a database in which Optuna keeps the study |
| `n_trials` | `20` | Total number of trials |
| `n_jobs` | `2` | Number of trials per batch |
| `max_failure_rate` | `0.0` | Share of failed trials per batch that is tolerated |
| `params` | `null` | The search space |

The loop and the mapping of sweeps to distributions are Hydra's. Hydra's
`custom_search_space`, which names a Python function, is left out.

`params` is a dict, so a sweeper file that extends another replaces the
parent's `params`; with `_replace_: false` in `params` it adds to them
([composition.md](composition.md#_replace_-false-merges-a-dict-one-level)).
Hydra merges them.

The sampler is a group field of the `optuna` option, so it follows the
ordinary rules: `run.sweeper.sampler=random` selects one,
`run.sweeper.sampler.seed=1` sets a value, and named configs would be
in `configs/run/sweeper/sampler/`
([composition.md](composition.md)). In `fcn_params.yaml` from the example,
`sampler: {warn_independent_sampling: true}` sets a value of the default
sampler.

The options of `sampler` are `tpe`, the default, `random` and `qmc`. The
samplers are Optuna's classes, such as `optuna.samplers.TPESampler`. Each
option is a dataclass that copies the arguments of the class's constructor,
so that the sampler's settings are in the schema, and each copy has to be
kept in step with Optuna. The others that Hydra offers can be added as they
are needed.

`qmc` is `optuna.samplers.QMCSampler`, which takes the values from a Sobol or
a Halton sequence. Such a sequence covers the search space more evenly than
independent random samples:

```yaml
_defaults_:
  _self_: optuna
  sampler: qmc
sampler:
  seed: 0
  qmc_type: halton
  scramble: true
```

- It needs scipy, which Optuna does not install, so scipy is part of the
  extra `nematocyte[optuna]`. If scipy is missing, selecting `qmc` is an
  error before the first job runs.
- The first trial of a study is sampled at random. With Optuna 4 this
  applies to every trial of the first batch, and to every parameter with a
  categorical distribution in all trials. If `n_jobs` is as large as
  `n_trials`, no trial uses the sequence there.
- Optuna 5.1 still marks the class as experimental: its interface can change
  in any release, and creating the sampler gives an `ExperimentalWarning`,
  which nematocyte does not hide.

At the end the best parameters and the best value are printed. Hydra also
writes them to a file in the directory of the multirun, and nematocyte does
the same ([outputs.md](outputs.md)).

### `direction` can be a list

`direction` is `minimize` or `maximize`, or a list of them, as the example
writes it. With more than one entry the function returns a tuple with one
value per objective, as in Hydra.

### The `basic` launcher

No fields. The jobs run one after another in the launching process, so
global state carries over from one job to the next. This is Hydra's
behaviour, and the reason the example passes `reinit=True` to `wandb.init()`.

A multirun of PyTorch Lightning jobs with `strategy="ddp"` hangs in its
second job with this launcher. Lightning leaves `LOCAL_RANK` in the
environment of the process, and takes it in the next job as a sign that
something else starts the other ranks. Hydra's basic launcher does not
restore the environment between jobs either. The `subprocess` launcher is the
way to run such jobs.

### The `subprocess` launcher

Each job runs in a process of its own, on the machine where the program was
started. Nothing carries over from one job to the next: no environment
variables, no process group of `torch.distributed`, no memory on the GPU.

| Field | Default | Meaning |
| --- | --- | --- |
| `parallelism` | `1` | Maximum number of jobs that run at once |

- **The process is a new interpreter**, started with the `spawn` method of
  `multiprocessing`, on every platform. It gets the environment as it is when
  the job starts. A forked process would share the state of the launching
  process.
- **It is not a daemon**, so a job can start processes itself, such as the
  workers of a data loader, or Lightning's processes for further GPUs. Those
  take on the job as they do in a single run
  ([outputs.md](outputs.md#the-processes-that-pytorch-lightning-starts-for-more-gpus)).
- **The program has to be importable.** The process imports the main script
  again, so the call of the entry point has to be under
  `if __name__ == "__main__":`, and the decorated function has to be at the
  top level of a module. Otherwise it is an error. Without the guard, each
  job fails with an error that says so, before it creates anything: the
  entry point refuses to run while `multiprocessing` imports the main script
  in a new process. This also holds for processes that the program starts
  itself with `spawn`, with any launcher.
- **The job can set the start method of `multiprocessing`**, as in a single
  run: `multiprocessing.set_start_method()` works once in each job, since the
  job's process does not keep the one that it was started with.
- **The return value is pickled**, to be sent to the launching process in a
  temporary file. A job whose return value cannot be pickled counts as failed.
  It is the pickling of `pickle`, not that of `multiprocessing`, which sends
  the tensors of PyTorch through shared memory that ends with the job.
- **A process that ends before the function returns** is a failed job: it
  was killed, or the function called `sys.exit()`, even with the code 0. The
  other jobs still run, also when processes that the job started are left.
  Before Python 3.14.5, the launching process itself only exits once processes
  that such a job forked have ended (gh-146313 in CPython). By then every job
  has run, and the failures are printed.
- **A job is over when its process has ended**, not when the function returns,
  so the next job finds the GPU free. With a `parallelism` above 1, a job that
  is slow to end holds up no other.
- **Ctrl-C** reaches the running jobs as well, since the terminal sends it to
  all of them. No further job is started.
- **If the launching process is killed**, each running job gets a `SIGTERM`,
  so that it does not stay on the GPU.
- **GPUs are not distributed among the jobs.** With a `parallelism` above 1,
  all the jobs that run at once see the same ones.

This is not Hydra's `submitit_local`, which starts all jobs at once and has
no limit.

### The `slurm` launcher

Hydra's `submitit_slurm`, under a shorter name ([unions.md](unions.md)). A
batch is one job array, and the launching process waits for it, as in
Hydra. The Optuna sweeper needs the results, and the basic sweeper reports
them.

Hydra's `submitit_local` launcher is left out.

### A job with several tasks

With `nodes` times `tasks_per_node` greater than 1, SLURM starts several
tasks for a job, and every task runs the same job: the same config, the
same job directory. This is how to train on several GPUs; PyTorch
Lightning, for one, expects `tasks_per_node` to equal the number of GPUs
per node.

- The value of the job, the objective for the Optuna sweeper, is the return
  value of task 0, as in Hydra.
- An exception in any task is the error of the job, and the job counts as
  failed. In Hydra an exception in a task other than 0 is lost when task 0
  succeeds.

### The SLURM launcher has all of Hydra's settings

The 28 fields keep Hydra's names, so the launcher files of `hydra-example`
work with one change, the name and form of their `defaults` entry
([composition.md](composition.md)). The values are passed on to submitit, which takes them in
three places (submitit 1.5.4):

| Fields | Where submitit takes them |
| --- | --- |
| `submitit_folder`, `max_num_timeout`, `python` | Arguments of the constructor of `SlurmExecutor` |
| `name`, `timeout_min`, `mem_gb`, `nodes`, `cpus_per_task`, `gpus_per_node`, `tasks_per_node` | Names that submitit shares between its executors. For SLURM it translates them to `job_name`, `time`, `mem`, `nodes`, `cpus_per_task`, `gpus_per_node` and `ntasks_per_node` |
| The other 18, such as `partition`, `qos`, `gres`, `constraint`, `setup` and `additional_parameters` | Keyword arguments of `_make_sbatch_string` in `submitit/slurm/slurm.py`, the function that writes the `sbatch` script |

Hydra's dataclass is a hand-written copy of these, and nematocyte's will be
too. `_make_sbatch_string` is private to submitit, so the copy has to be
kept in step by hand.

The types are Hydra's as well. In particular `tasks_per_node` is an `int`,
and not `None`: submitit computes `max(1, tasks_per_node)` with it.

submitit accepts a few arguments that Hydra's dataclass does not have:
`teardown`, `mail_type`, `mail_user`, `nodelist`, `dependency`, `exclusive`
and `wckey`. They can be given through `additional_parameters`.

### The defaults of `submitit_folder` and `name`

Hydra's defaults refer to its output directory and its job name. In
nematocyte:

- `submitit_folder` is `.submitit/%j` in the directory of the multirun, as
  in Hydra, filled in by nematocyte ([outputs.md](outputs.md)).
- `name` is the name of the script without `.py`.

### A launcher without `--multirun` is an error

`python main.py run.launcher=slurm_kyiv` is an error that asks for
`--multirun`. The same goes for a sweeper. Hydra ignores both silently, and
the job that was meant for the cluster runs on the login node.

It is an error whenever anything is selected or set under
`run.launcher` or `run.sweeper`, by an override or by a config
file. That includes `run.launcher=basic`.

### A failed job does not stop the others

As in Hydra, the other jobs still run. At the end every failure is listed,
not only the first, and the exit code is not zero. For Optuna,
`max_failure_rate` keeps its meaning.

### Ctrl-C leaves submitted jobs running

Interrupting the launching process does not cancel jobs that are already in
the SLURM queue. This is how to stop waiting for a sweep of the basic
sweeper, once the jobs are submitted. There is no option to submit and exit.

An Optuna search does not survive it: the loop that asks for the next trials
is in the launching process.

### Details

- The messages of nematocyte go to standard error, with the prefix
  `[nematocyte]`.
- Order of the jobs: the product of the sweeps under `params`, then those on
  the command line, with the last one varying fastest.
- A value under `params` that is not a string (`seed: 1`) is a fixed value
  for every job.
- nematocyte's run settings cannot be swept (`run.launcher=a,b`).
- A key inside a dict, given with `+` on the command line
  ([cli.md](cli.md#keyvalue-sets-a-key-inside-a-dict)), can be swept as any
  value: `-m +opt.kwargs.eps=1e-8,1e-6`, or an `interval(...)` for Optuna.
  The exact check of the swept keys at the start composes it with its
  first value. The keys under `params` are those of declared fields, and
  take no `+`.
- An added config (`+presets/debug`, see [cli.md](cli.md)) is applied in
  every job, and its values under `run` count for the launcher and the
  sweeper. Added configs cannot be swept.
- Exit code of a multirun: with the basic sweeper, 1 if any job failed; the
  traceback of each is printed at the end, and is also in the `run.log` of
  the job if there is one ([logging.md](logging.md)). With Optuna, 0 while
  the failures stay within `max_failure_rate`, and 1 when a batch exceeds
  it, after which the search stops.
- Optuna: a return value that is not a number makes the trial a failed one.
  A trial whose config is not valid stops the whole search, since it is a
  mistake in the config and not a failed job. If no trial completes, no
  `optimization_results.yaml` is written.
- The exact check of the swept keys at the start leaves out keys under a
  group that is itself swept (`model=choice(fcn,cnn)` with
  `model.num_hidden=...`); those get the check that validation makes.
- A `range()` of floats becomes a float distribution with a step. Hydra
  falls back to a categorical one when the floats do not round cleanly; this
  is not copied.
- The sampler classes copy the arguments of Optuna 5.1. Every field defaults
  to null, which means "Optuna's default", so that the copy also works with
  Optuna 4. The arguments that take a Python function (`gamma`, `weights`,
  `constraints_func`) are left out, and so is `independent_sampler` of
  `QMCSampler`, which takes a sampler. Optuna's default for it is a
  `RandomSampler` with the same seed.
- submitit: `SlurmExecutor` is used directly, and the names that submitit
  shares between executors are translated by hand. `mem_gb` is a `float`.
  `submitit_folder` and `name` default to null and are filled in at launch.
- What is pickled for a job of the `slurm` or the `subprocess` launcher is
  the decorated function, the resolved tree as JSON text and the directory of
  the multirun. The job needs the program's modules to be importable, as with
  Hydra.
