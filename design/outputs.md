# Output directories

Where a run can put its files, such as model checkpoints.

## How Hydra does it

Observed with Hydra 1.4.0rc1.

### Layout

```text
outputs/2026-11-16/16-49-10/          a single run
    .hydra/config.yaml
    .hydra/hydra.yaml
    .hydra/overrides.yaml
    app.log

multirun/2026-11-16/16-49-10/         a multirun
    multirun.yaml
    .submitit/
    0/                                one directory per job
        .hydra/...
        app.log
    1/
```

The paths are settings: `hydra.run.dir` for a single run, and
`hydra.sweep.dir` with `hydra.sweep.subdir` for a multirun. The subdirectory
of a job is its number: the default of `hydra.sweep.subdir` is
`${hydra.job.num}`. The field is typed `str`, and OmegaConf converts the
`int` that the interpolation gives into the type of the field. A single run
has no subdirectory.

### What is in a directory

| File | Content |
| --- | --- |
| `.hydra/config.yaml` | The config of the job, with interpolations as written |
| `.hydra/overrides.yaml` | The overrides of the job |
| `.hydra/hydra.yaml` | Hydra's own config |
| `NAME.log` | What the program logs through `logging`. Empty if it logs nothing |
| `multirun.yaml` | In the directory of a multirun: the config before the sweep is applied |
| `optimization_results.yaml` | In the directory of a multirun: the best parameters found by Optuna |

### Observed behaviour

| Situation | Hydra |
| --- | --- |
| Finding the directory in Python | `HydraConfig.get().runtime.output_dir` |
| Finding it in the config | `${hydra:runtime.output_dir}/checkpoints` |
| The working directory | Not changed, unless `hydra.job.chdir=true` |
| A run that writes nothing | The directory is created anyway, with the files above |
| `--help` and `--cfg` | No directory is created |
| Two single runs started in the same second | They share one directory, and the second overwrites the files of the first |
| A single run and a multirun started in the same second | They get the same date and time. Only the two roots keep them apart |
| Starting again from the saved `config.yaml` (`--config-path DIR/.hydra --config-name config`) | It loads, but as plain dicts: the schema is not applied (`seed=abc` is accepted), the file does not say which option of a group was chosen, and `${now:...}` gets a new value |

Nothing in Hydra's source says why there are two roots. The last row is the
one effect that was found.

### What PyTorch Lightning does for more GPUs

Read in Lightning 2.6.6, `strategies/launchers/subprocess_script.py`. With
`strategy="ddp"` and the program started as `python main.py`, rank 0 starts
one process for each further GPU, from inside `trainer.fit()`. Each runs the
program's command line again (`[sys.executable, sys.argv[0], *sys.argv[1:]]`,
or `-m` with the module), in the same working directory, with a copy of
`os.environ` in which `LOCAL_RANK` is `1`, `2`, and so on.

Each of these processes would go through Hydra from the start, and could get
another directory, for example from `${now:...}`. So Lightning makes an
exception for Hydra: if `HydraConfig` is initialized, it adds
`hydra.run.dir=<the directory of rank 0>` and `hydra.output_subdir=null` to
the command line of each process. That pins the directory and stops the
processes from saving their config. The processes still compose the config
again from the files. In a multirun, the command line still has `-m` and the
sweep, and `hydra.run.dir` is not the directory of the job.

## Decided

### A run has an output directory, under one root

As in Hydra, a run has a directory for its files. Unlike in Hydra, there is
one root, `outputs/`, for single runs and multiruns.

### Every run is a numbered directory

```text
outputs/2026-11-16/
    16-49-10/                         a single run
        0/
            .nematocyte/
            checkpoints/              whatever the program writes
    17-02-33/                         a multirun
        .submitit/
        0/                            one directory per job
            .nematocyte/
            checkpoints/
        1/
```

`outputs/DATE/TIME` belongs to one start of the program, and holds one
directory per job, named after the number of the job unless
`run.job_subdir` names it otherwise. A single run is a start with one
job, `0`.

Every run is then at the same depth, and one glob finds the checkpoints of
all of them: `outputs/*/*/*/checkpoints/`. A program can ask for Hydra's
layout of a single run instead, without the `0/`
([below](#a-single-run-without-a-subdirectory-if-the-program-asks-for-it)).

### The directories are always created, as in Hydra

Every run creates its directory, whether or not the program writes into it,
as in Hydra:

- The directory of the program start is created once nematocyte's run
  settings are known, and before the config of a job is resolved, since
  `${nematocyte:job.dir}` needs its name.
- The directory of a job is created when the job starts, before the
  function is called, and nematocyte writes its files into it. On SLURM
  that happens on the compute node.
- A run whose config has an error leaves nothing behind: if the directory
  of the program start is still empty, it is removed again, with the
  parent directories that were created for it. A config that the check of
  the entry point rejects ([api.md](api.md#a-check-of-the-whole-config-and-its-job))
  is such an error.
- `--help` and `--cfg` create nothing.

An earlier version created a directory only when the program first asked for
it, so that a run that writes nothing would leave nothing behind. That made
every way of asking for the directory a special case, such as
`${nematocyte:job.dir}` in the config, and was dropped.

### Two settings

`run.output_dir` is the directory of the program start. Its default
is `outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}`, written on the field, which
`--help` and `--cfg all` show as it is written. The default is resolved like
a value that was set, as every default of nematocyte's run settings is
([interpolation.md](interpolation.md#the-defaults-of-nematocytes-run-settings-are-resolved)),
so another setting that refers to it, such as
`submitit_folder: ${run.output_dir}/slurm`, gets the directory that
the setting asks for, also when it is not set. The config itself cannot
refer to the settings, and uses `${nematocyte:job.dir}`
([interpolation.md](interpolation.md#the-config-cannot-refer-to-nematocytes-run-settings)).
The field is typed `Path`. It can be set like any other
value, with interpolations:

```bash
python main.py 'run.output_dir=outputs/${wandb.group}/${now:%H-%M-%S}'
```

`run.job_subdir` is the name of the directory of a job, inside it. It
plays the part of Hydra's `hydra.sweep.subdir`, and applies to a single run
as well, unless the program asks for a single run without a subdirectory
([below](#a-single-run-without-a-subdirectory-if-the-program-asks-for-it)).
Its default is the number of the job, `${nematocyte:job.num}`, written on
the field and resolved for each job like a value that was set. Neither the
config nor another setting can refer to it; the name of the job's directory
is `nematocyte.job()["dir"].name`. It can be set with
interpolations:

```bash
python main.py -m 'run.job_subdir=${nematocyte:job.num}-lr${opt.lr}' opt.lr=0.1,0.01
```

- It is resolved for each job, so it can refer to the values that the job
  sweeps, and to `${nematocyte:job.num}`
  ([interpolation.md](interpolation.md#the-nematocyte-resolver)). It
  cannot refer to `${nematocyte:job.dir}`, which is built from it.
- It is always a string. Its interpolations are formatted into the text
  even when the value is a single one, so `${nematocyte:job.num}` gives
  the name `3`, and not the number. As for any string field, an int is
  converted to text (`run.job_subdir=5` is the name `5`), and any
  other value that is not a string, such as `run.job_subdir=1.5`, is
  an error.
- It is a single name: a `/` in it is an error, so that every job stays at
  the same depth. So is a name that is empty or starts with `.`, which
  includes `.` and `..`: the glob above does not find a hidden directory,
  and `.submitit` is taken.

Hydra's `${hydra.job.override_dirname}`, the overrides of a job as one
name, has no counterpart.

### The names

| Name | What it is |
| --- | --- |
| `run.output_dir` | Setting: the directory of the program start |
| `run.job_subdir` | Setting: the name of the directory of each job, inside it |
| `nematocyte.job()["dir"]`, `${nematocyte:job.dir}` | The directory of the current job, as it was created |
| `nematocyte.job()["num"]`, `${nematocyte:job.num}` | The number of the current job |

The settings are what is asked for; `job()["dir"]` is where the job is, which
can differ by the number that keeps a directory from being shared.
`nematocyte.job()` returns everything about the current job; it replaces
the functions `nematocyte.job_dir()` and `nematocyte.job_num()` of version
0.4 ([api.md](api.md#the-functions-it-replaces)).

### Finding the directory

```python
checkpoint_dir = nematocyte.job()["dir"] / "checkpoints"
```

`nematocyte.job()["dir"]` is the directory of the current job as a
`Path`. Outside a run, such as after `nematocyte.compose(...)`, it is an
error.

In the config, `${nematocyte:job.dir}` gives the same directory, as a
string, in the role of Hydra's `${hydra:runtime.output_dir}`:

```yaml
checkpoint_dir: ${nematocyte:job.dir}/checkpoints
```

Where it can be used, and what it gives outside a run, is described in
[interpolation.md](interpolation.md#the-nematocyte-resolver).

The working directory is not changed, which is Hydra's default too. Relative
paths in the config, such as `dm.root`, keep their meaning. Hydra's setting
that changes it, `hydra.job.chdir`, is not implemented.

### What nematocyte writes

When the directory of a job is created, three files are written into
`.nematocyte/`:

| File | Content |
| --- | --- |
| `config.json` | The resolved config of the job, as `nematocyte.run_config()` returns it, with the option of each group, under `_option_` or in a list ([api.md](api.md#the-config-of-a-run-as-plain-dicts)) |
| `overrides.json` | The arguments of the job: the added configs (`+NAME`) in their order, then the overrides, including its values of the sweep. `nematocyte.overrides()` returns them without those of the run settings, `run.*` ([api.md](api.md#the-overrides-of-the-current-job)) |
| `job.json` | What else the job needs, which is not in the config: `{"dir": "/…/outputs/2026-11-16/16-49-10/3", "num": 3, "log_level": 20, "entry": "__main__:main"}`. That is the `nematocyte.Job` that the check of the entry point got ([api.md](api.md#a-check-of-the-whole-config-and-its-job)), with the directory as a string, and the module and name of the decorated function. The level is that of `logging`, `20` for `info` |

`job.json` is what the processes for more GPUs read
([below](#the-processes-that-pytorch-lightning-starts-for-more-gpus)),
together with `config.json` and `overrides.json`; they take the directory
from the environment, not from `dir`. It also records the number of a job
whose directory is named otherwise with `run.job_subdir`. `entry` is not in
`nematocyte.Job`, since `Validator` and `validate_configs` call the check
without a decorated function.

The files are JSON, not YAML as in Hydra. The saved config is a record of
what ran, not a config file: it cannot be passed back as a primary config,
since the choices are next to the values and not in `_defaults_`
([unions.md](unions.md)). `nematocyte.from_run_config(Config, data)` builds
the object that the function of the job received from it, with every choice
([api.md](api.md#reading-the-config-of-a-run-back)). If a flag to run a job
again is ever added, it can read this file, which holds every value and
every choice.

A log file, `run.log`, is only written if the program asks for it with the
option `logging={"file"}` or `logging={"stdout", "file"}`
([logging.md](logging.md)). If the job then fails, its traceback is in that
file too. On SLURM, the standard output of a job is in the files of
submitit, under `.submitit/JOBID/`.

### A directory is never shared

If `outputs/DATE/TIME` already exists when a program start wants to create
it, a number is added: `16-49-10-2`. With one root this matters more than
in Hydra, since a single run and a multirun can now meet as well.

Two jobs of one multirun cannot share a directory either. If
`run.job_subdir` gives two jobs the same name, such as
`lr${opt.lr}` in a sweep over `seed`, that is a `ConfigError` that names
both jobs, the name, and the setting `run.job_subdir`; Hydra lets the
second job write into the directory of the first.

- With the `basic` sweeper every job is composed before the first one
  runs, so the error comes before anything runs.
- With the `optuna` sweeper the jobs of a batch are composed when Optuna
  has proposed their values, so the error comes when a name repeats one
  of an earlier job, possibly after other jobs have run, and stops the
  search. A trial can repeat the values of another.

### Or an error, if the program asks for it

A program that sets its own directory, such as
`run.output_dir=runs/${name}`, may want an error instead of a
number, so that a second run with the same name does not start. It asks
for that with an option of the entry point ([api.md](api.md#options-of-the-entry-point)):

```python
@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(existing_output_dir="error"),
)
def main(config: Config) -> None: ...
```

With `existing_output_dir="error"`, a directory of the program start that
already exists is a `ConfigError`, and no number is added. The error names
the directory, the setting `run.output_dir`, and the option. Nothing
is run. It applies to the default directory as well, so two programs
started in the same second are an error. The default, `"number"`, adds the
number.

The option was called `reserve_output_dir`, a `bool`, before it was
released, when directories were only created when they were asked for, and
the option also created the directory at the start. Once every directory
was created at the start, only the choice between a number and an error
was left, and the option names both. Hydra's behaviour, using the existing
directory, could be a third value; it is not in the first version.

### A single run without a subdirectory, if the program asks for it

A program can ask for Hydra's layout of a single run, in which the files of
the run are in the directory of the program start, with another option of
the entry point:

```python
@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(flat_single_run=True),
)
def main(config: Config) -> None: ...
```

```text
outputs/2026-11-16/
    16-49-10/                         a single run
        .nematocyte/
        checkpoints/
    17-02-33/                         a multirun, as before
        .submitit/
        0/
        1/
```

- A single run is a start without `--multirun`, or with `--run`
  ([cli.md](cli.md#five-flags-to-start-with)). A multirun with one job,
  such as `-m seed=1`, keeps its `0/`, as in Hydra: with the `optuna`
  sweeper the number of jobs is not known before they run, and the
  directory of a multirun holds `.submitit/` next to the jobs.
- `nematocyte.job()["dir"]` and `${nematocyte:job.dir}` give the directory of
  the program start, with the number that keeps it from being shared.
  `nematocyte.job()["num"]` and `${nematocyte:job.num}` give `0`, as in any
  single run.
- `run.job_subdir` has no meaning in such a run. If anything sets
  it, an override or a config file, it is ignored, and not resolved, so a
  name that would be an error in a multirun is not one here, and neither is
  null: the value is left out, and the field keeps its default. The run gives
  a `nematocyte.DroppedValueWarning` that names the setting, where it was
  set, and the option ([composition.md](composition.md#a-value-that-a-selection-drops-is-warned-about)).
  `run.job_subdir=null` counts as setting it.
- It is a warning and not an error, unlike a launcher without
  `--multirun` ([multirun.md](multirun.md#a-launcher-without---multirun-is-an-error)),
  because `validate_configs` knows the options of the entry point only if
  the test passes them ([validation.md](validation.md#details)), and
  without them cannot report a config file that sets
  `run.job_subdir`: as an error, such a file would only be found
  when a single run fails. Ignoring the setting runs the job as asked,
  only in another directory.
- `--cfg` without `--multirun` gives the same warning, and resolves
  `${nematocyte:job.dir}` to the directory of the program start. So does
  `validate_configs` with the options.
- The single runs of such a program are one level above its multiruns, so
  one glob no longer finds both: `outputs/*/*/checkpoints/` finds the
  single runs, `outputs/*/*/*/checkpoints/` the jobs of the multiruns.
  This is why it is an option, and why the default, `False`, keeps the
  `0/`.

### What changes for multiruns

- The default of `submitit_folder` is `.submitit/%j` in the directory of the
  multirun, as in Hydra ([multirun.md](multirun.md)).
- The Optuna sweeper writes the best parameters to
  `optimization_results.yaml` in the directory of the multirun, as in Hydra.
- On SLURM the directory has to be on a file system that the compute nodes
  share with the machine that submits, as in Hydra.

### The processes that PyTorch Lightning starts for more GPUs

The processes that Lightning starts for further GPUs
([above](#what-pytorch-lightning-does-for-more-gpus)) take on the job of
rank 0. They do not compose a config of their own:

- **Rank 0 announces its job.** Once the directory of a job is created and
  its files are written, and before the decorated function is called,
  nematocyte sets `NEMATOCYTE_JOB_DIR` in `os.environ` to the directory, as
  an absolute path. When the function returns or raises, the variable gets
  its earlier value back, or is removed. In a multirun every job sets it
  for itself.
- **A process for a further GPU attaches to it.** At the start of the entry
  point, before the command line is read, nematocyte looks for
  `NEMATOCYTE_JOB_DIR` and a `LOCAL_RANK` above 0. If both are there, and the
  `entry` in `job.json` names the decorated function of this program, the
  process runs that job: it reads `config.json`, `overrides.json` and
  `job.json`, builds the config object, and calls the function. `job()`,
  `run_config()` and `overrides()` give what they give in rank 0.
- **It does nothing else.** It does not read the command line, not even
  `-m` and the sweep of a multirun, does not compose or resolve a config,
  does not create a directory, does not call the check of the entry point
  ([api.md](api.md#a-check-of-the-whole-config-and-its-job)), and writes no
  file of its own. The config files are not read, so an edit to them after
  rank 0 has started does not reach the process.
- **A job that cannot be read is an error.** If the variable and the rank
  are there, and the entry matches, but one of the three files is missing,
  `job.json` does not describe a job, such as a `log_level` that is not one
  of `10`, `20` and `30`, `overrides.json` is not a list of strings, or the
  config does not fit the class, that is a `ConfigError` that names the file,
  the variable `NEMATOCYTE_JOB_DIR` and the class. The process does not
  compose a config of its own instead, which would give it another directory.
- **Another program ignores the variable.** A nematocyte program that a job
  starts as a subprocess inherits the variable. Without a `LOCAL_RANK` above
  0, or with another `entry` in `job.json`, the variable is ignored, and the
  program runs as it would without it.
- With the option `logging`, such a process appends to the same `run.log` as
  rank 0 ([logging.md](logging.md)). A message that every rank logs is in
  the file once for every rank.

### Other ways to start the processes of a distributed run

- **`torchrun`, and `srun` without submitit.** These start every rank
  themselves, rank 0 among them, so no rank inherits the variable from
  another. Every rank composes its own config and creates its own directory
  of the program start, `16-49-10`, `16-49-10-2`, and so on. A process that
  runs the entry point with `RANK`, `LOCAL_RANK` or `SLURM_PROCID` above 0,
  and has no job to attach to, gives a `UserWarning` that says so, and
  names the two ways that work: starting the program with `python main.py`
  and letting Lightning start the other ranks, or the launcher
  `slurm` with `tasks_per_node` ([multirun.md](multirun.md)).
  It does not give the warning for `--help` and `--cfg`. Support for these
  launchers would need the ranks to agree on one job before any of them has
  composed one, and is not part of this design.
- **The launcher `slurm` with several tasks.** Every task runs the
  same job, which submitit unpickles in each of them, so their config and
  directory are the same without attaching. Every task creates the
  directory of the job and writes the missing files of `.nematocyte/`. The
  files have the same content in every task, and are written atomically, so
  it does not matter which task writes them.
- **The launcher `subprocess`.** Each job is a process that `multiprocessing`
  spawned, in which Lightning starts the further ranks as it does in a single
  run, with the command line of the program, and they attach to the job. The
  main module is called `__mp_main__` in the process of the job, and
  `__main__` in those of the further ranks; `entry` in `job.json` has
  `__main__` for both.
- **`torch.multiprocessing.spawn`, and Lightning's `strategy="ddp_spawn"`.**
  The processes do not run the entry point; they unpickle a function and
  call it. `nematocyte.job()` and the other functions are an error in
  them, as outside any run. A program passes the directory to such a
  function as an argument.

### Details

- `nematocyte.job()["dir"]` and `${nematocyte:job.dir}` give an absolute
  path.
- The number that keeps a directory from being shared is also added to a
  directory that was set with `run.output_dir`.
- A job that SLURM runs again, after a timeout, finds its directory and
  uses it. Each file of `.nematocyte/` is written only if it is not there
  yet, so a first attempt that stopped while writing them is completed.
- Each file of `.nematocyte/` is written to a temporary file next to it,
  which is then renamed, so that no process can find it half-written.
- `config.json` is written from the resolved tree; `run_config()` returns
  the same. A date is written as its ISO string, as the config was built from
  it, and a dict key that is not a string is written as its text.

## Not in the first version

- **Running a job again from its saved config.** Hydra's saved config cannot
  be used this way either, for a program that expects dataclass instances;
  see the table above.

## Rejected ideas

### `${run.output_dir}` instead of a resolver

A reference to the setting gives what was asked for, not the directory of
the job: the path without the number that keeps a directory from being
shared, so that two runs started in the same second would write into the
same place; and the directory of the program start, not of the job, which
would need `${run.job_subdir}` as well, and is still not the
directory of a single run with `flat_single_run`. `${nematocyte:job.dir}`
gives the directory as it was created. A reference from the config to the
settings is an error
([interpolation.md](interpolation.md#the-config-cannot-refer-to-nematocytes-run-settings)),
and the error points to `${nematocyte:job.dir}`.

### Composing again in the processes for more GPUs, with the directory pinned

This is what Lightning does for Hydra. The config is still composed again
from the files, so it can differ from that of rank 0, and in a multirun the
command line starts the sweep again. Reading the job of rank 0 avoids both.

### A file in a fixed place, to find the job of rank 0

A process for a further GPU has to find the directory before it can read
anything in it. A file in the working directory, or anywhere else that does
not depend on the job, would be shared by two programs started there and by
the jobs of a multirun. The environment is copied into the processes that
one process starts, and into no other.

### The whole job in the environment variable

`NEMATOCYTE_JOB` with the directory, the number, the level and the entry as
JSON would need no new file. `job.json` keeps the variable a plain path,
which a program or a shell script can read, and records the number of the
job in its directory.
