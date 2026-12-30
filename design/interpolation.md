# Interpolation

How `${...}` expressions in config values are resolved.

## Approach

Interpolation does not depend on the validation backend chosen in
[deserializer.md](deserializer.md). It is a pass over the raw tree, after all
files are merged and all overrides applied, and before any validation. Running
it last is what makes `${seed}` pick up a CLI override.

A 60-line prototype covered:

- `${a.b}` references. A value that is exactly one reference keeps the type of
  its target (`hidden_dim: ${dm.default_res}` is an `int`); a reference inside
  a longer string is formatted into it.
- `${name:arg}` resolvers from a registry, with `now` computed once at start-up
  (`${now:%Y-%m-%d}` is the only interpolation `hydra-example` uses).
- References to values that only exist as dataclass defaults. If the key is
  absent from the raw tree, the resolver follows the path through the schema,
  using the group choices (see [unions.md](unions.md)), and takes the field
  default. `seed${seed}-lr${opt.lr}` resolved with neither value set in YAML.
- Cycle detection and a clear error for unknown targets.

Because resolution happens before validation, an interpolated value is checked
against the type of the field it lands in, like any other value.

## Decided

### References between values are supported

`${a.b}` can refer to any value in the tree, as described above, although
`hydra-example` only uses the `now` resolver. Validation relies on this: a
named config is checked in the whole tree because it may refer to a value
outside its own node ([validation.md](validation.md)). The one exception
is nematocyte's run settings ([below](#the-config-cannot-refer-to-nematocytes-run-settings)).

### The config cannot refer to nematocyte's run settings

A reference into the reserved key `run` is only allowed from
other `run` settings, as in Hydra, where `${hydra.run.dir}` is an
error in the program's config but works in Hydra's own:

| From | To | Result |
| --- | --- | --- |
| The config | The config | Works |
| A setting | The config | Works: `run.output_dir: runs/${wandb.group}` |
| A setting | Another setting | Works: `submitit_folder: ${run.output_dir}/slurm`, also with the default of `run.output_dir` ([below](#the-defaults-of-nematocytes-run-settings-are-resolved)) |
| The config | A setting | Error, which names the key, the file, and what to use instead |

The error is the same in a run, in `nematocyte.compose(...)`, for `--cfg`
and in `validate_configs`, so that a config that composes in a test also
runs. A value of the config that a setting refers to cannot refer to a
setting either: `run.output_dir: runs/${wandb.name}` with
`wandb.name: ${run.log}` is an error in `wandb.name`.

The settings are for nematocyte, and their values are not what the config
needs from them. `${run.output_dir}` would be the directory that was
asked for, not the directory of the job, which has the number that keeps
it from being shared, and the job's subdirectory
([outputs.md](outputs.md#runoutput_dir-instead-of-a-resolver)); in
`compose` it would be a relative path that is never created. What the
config can use instead:

| Instead of | Use |
| --- | --- |
| `${run.output_dir}`, `${run.job_subdir}` | `${nematocyte:job.dir}`, the directory of the job ([below](#the-nematocyte-resolver)) |
| `${run.log}` | `${nematocyte:job.log_level}`, the level of `logging` |
| Any other setting, such as `${run.launcher.cpus_per_task}` | The reference turned around: the value goes into the config, and the setting refers to it, `run.launcher.cpus_per_task: ${workers}` |

A setting cannot refer to `run.job_subdir`: nematocyte's run
settings are resolved once, before any job exists, and the name of a job's
directory is resolved for each job ([below](#the-nematocyte-resolver)).
`run.output_dir: runs/${run.job_subdir}` would ask for one
directory of the program start that is named after each of the jobs in
it.

### The defaults of nematocyte's run settings are resolved

A default of one of nematocyte's run settings, under the reserved key
`run`, that has an interpolation is resolved like a value that was
set. This is what makes the default of `run.output_dir`,
`outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}`, a default of the field:
another setting that refers to it,
such as `submitit_folder: ${run.output_dir}/slurm`, gets the
directory that the setting asks for, at the same time as the directory that
is created, and `--help` and `--cfg all` show the default as it is written.
The same holds for the default of `run.job_subdir`,
`${nematocyte:job.num}`: it is resolved for each job, as when the setting
is set ([below](#the-nematocyte-resolver)).

The defaults of the program's own classes are not resolved
([below](#interpolation-strings-as-dataclass-defaults)). The settings are
nematocyte's, so it knows which of their defaults have interpolations, and
that their fields can hold them.

### `now` is computed once, also in a multirun

The launching process fixes the time, and every job of a multirun gets the
same value ([multirun.md](multirun.md)).

In Hydra this depends on the pattern. Tested with three jobs, with both the
basic and the submitit launcher:

| Pattern | Value in the jobs |
| --- | --- |
| `${now:%Y-%m-%d}`, `${now:%H-%M-%S}` | The same in every job |
| Any other, such as `${now:%M-%S.%f}` | Different in every job |

Hydra caches a resolved value per pattern and copies the cache to each job.
The two patterns in the first row are the ones Hydra uses for its own output
directory, so they are already in the cache when the jobs start. A sweep with
`wandb.group=${now:%Y-%m-%d_%H}` that runs for more than an hour ends up in
several groups.

### The `nematocyte` resolver

Three values come from the run, not from the config:

| Interpolation | Value | Hydra |
| --- | --- | --- |
| `${nematocyte:job.num}` | The number of the job, an `int`, as `nematocyte.job()["num"]` is | `${hydra:job.num}` |
| `${nematocyte:job.dir}` | The directory of the job, as an absolute path in a string, as `nematocyte.job()["dir"]` is | `${hydra:runtime.output_dir}` |
| `${nematocyte:job.log_level}` | The level of log messages, as `nematocyte.job()["log_level"]` is: the `int` of `logging` for the setting `run.log`, such as `20` for `info` ([logging.md](logging.md)) | `${hydra:verbose}`, which is the setting itself |

```yaml
checkpoint_dir: ${nematocyte:job.dir}/checkpoints
wandb:
  name: run${nematocyte:job.num}
```

Like `${now:...}`, a value that is exactly one of them keeps its type, so
`seed: ${nematocyte:job.num}` is an `int`. `${nematocyte:job.num}` is `0` in
a single run. Any other name after `nematocyte:` is an error that lists the
three.

Where they can be used:

| Where | Result |
| --- | --- |
| A value of the config, in a run | The values of the job |
| `run.job_subdir` | `${nematocyte:job.num}` only; `${nematocyte:job.dir}` is built from it, so it is an error ([outputs.md](outputs.md#two-settings)) |
| Any other of nematocyte's run settings, such as `run.output_dir`, also through a reference to a value that uses them | Error: those settings are resolved once, before any job exists, to create the directory of the program start and to start the jobs. For `${nematocyte:job.log_level}`, the error points to the setting itself, `${run.log}` |
| `nematocyte.compose(...)` | Error, which names the key and the file, as `nematocyte.job()` is an error outside a run. The value can be overridden |
| `--cfg`, and `validate_configs` | Stand-ins: job `0`, and the directory that the run would get, without the number that keeps a directory from being shared. Nothing is created. The log level is that of the setting |

In Hydra a config can be composed with `${hydra:...}` in it, and the error
only comes when the value is read. In nematocyte every value is resolved
when the config is composed ([the approach](#approach)), so the error comes
from `compose` itself. A test that composes such a config sets the value
with an override.

`run.job_subdir` is not resolved by `compose`: it only has a meaning in
a run.

### The `env` resolver

| Interpolation | Value |
| --- | --- |
| `${env:NAME}` | The environment variable `NAME`. If it is not set, an error that names the variable, the key and the file |
| `${env:NAME,default}` | The same, or the text `default` if the variable is not set |
| `${env:NAME,null}` | The same, or `None` if the variable is not set ([below](#a-default-of-null-is-none)) |

It is for values that are the same wherever the program is started, but
differ between users or machines:

```yaml
dm:
  root: ${env:DATA_ROOT,/data}
wandb:
  entity: ${env:WANDB_ENTITY,my-team}
```

- The default is everything after the first comma, without the whitespace
  around it. It can be empty (`${env:NAME,}`), and it cannot contain a `}`.
- The default is only for a variable that is not set, as with OmegaConf's
  `oc.env`. A variable that is set to the empty string gives the empty
  string, so that a user can choose it.
- A `${` in the variable is ordinary text, and is not resolved.
- The value is saved in the `config.json` of the run, like any other. So a
  secret, such as an API key, does not belong in the config.

#### It reads the environment of the process that starts the program

The environment is read once, when the program starts, as the time for `now`
is. Every job of a multirun gets the same values, also if a job that runs in
the launching process changes its environment.

A job gets its config resolved ([multirun.md](multirun.md)), so with
`run.launcher=slurm`, the environment is that of the login node. The
resolver is not meant for a value that depends on the machine or the job,
such as `SLURM_JOB_ID`, `SLURM_NODELIST` or `CUDA_VISIBLE_DEVICES`: on the
login node such a variable is not set, or has another value. Read it in the
code where it is used, inside the job. A `__post_init__` also runs in the
job, but it runs in the launching process as well, where the config is
checked. In Hydra, with the submitit launcher, `${oc.env:SLURM_NODELIST}` is
resolved in the job.

The processes that PyTorch Lightning starts for more GPUs use the saved
config of rank 0
([outputs.md](outputs.md#the-processes-that-pytorch-lightning-starts-for-more-gpus)),
so they get the values that rank 0 has.

`nematocyte.compose` and `Validator` read the environment when they are
called, and a variable that is not set and has no default is an error there
too. With `--cfg`, the error comes after the tree is printed, with the
interpolations as written; `--help` resolves nothing, and needs no variable.
A config that a test composes or validates, for example in CI, should
therefore give a default.

#### The text is read as a number or a bool if the field is one

A variable is always text. If the value of a field is exactly one
`${env:...}`, and the field is typed `int`, `float` or `bool`, or one of them
`| None`, the text is read by the rules for the value of an override
([cli.md](cli.md)), without the whitespace around it. The same holds for the
default. A constraint or a validator on the type, as in
`Annotated[int, Field(ge=1)]`, makes no difference. Everywhere else, the
value is the text, apart from a default of `null`
([below](#a-default-of-null-is-none)).

| Field | Text of the variable | Value |
| --- | --- | --- |
| `int` | `4` | `4` |
| `int` | `abc`, `1.0`, `007` | Error, which names the variable, its text, the key and the class |
| `int \| None` | `null` | `None` |
| `float` | `1e-3` | `0.001` |
| `bool` | `true` | `True` |
| `bool` | `yes`, `1` | Error |
| `str`, `str \| None`, `Any`, `int \| str` | `007`, `true`, `null` | The text, such as `'007'` |
| `Path` | `/data` | `Path('/data')` |
| `Literal[1, 2]`, or an item of a `list[int]` | `1` | Error: it stays text |
| A key in a `dict[str, Any]` | `1e-8` | The text `'1e-8'`, without an error |

For a number in a dict, put the variable into a typed field and refer to
that. The reference takes the type of the field:

```yaml
eps: ${env:EPS,1e-8} # a field typed `float`
opt:
  optimizer_kwargs:
    eps: ${eps}
```

#### A default of `null` is `None`

This is done in analogy to the command line, where an unquoted `null` is
`None` for a field of any type ([cli.md](cli.md#values-are-typed-by-the-grammar-as-in-a-yaml-file)):
`wandb.entity=${env:WANDB_ENTITY,null}` gives what `wandb.entity=null` gives
if the variable is not set. As there, `NULL` is the same as `null`, and it is
an error in a field that cannot be `None`, such as one typed `str`.

| Value of a field typed `str \| None` | `NAME` is not set | `NAME` is set to `null` |
| --- | --- | --- |
| `${env:NAME,null}` | `None` | `'null'` |
| `run-${env:NAME,null}` | `'run-null'` | `'run-null'` |
| `${env:NAME}` | Error | `'null'` |

- Only the default is read this way. It is written by the author of the
  config, like an override, while the text of a variable comes from outside
  and arrives as it is. (In an `int | None` field, `null` is `None` in both,
  [above](#the-text-is-read-as-a-number-or-a-bool-if-the-field-is-one).)
- It has to be the whole value, or a whole item of a list or a dict. Inside a
  longer string, it is text.
- The text `'null'` cannot be given as a default.

### A single interpolation is not converted to the type of the field

A value that is exactly one interpolation takes the value of its target,
with its type. That value is then checked against the field it lands in,
as any other value, so an int for a field typed `str` or `str | None` is
converted to text ([cli.md](cli.md#values-are-typed-by-the-grammar-as-in-a-yaml-file)),
and everything else is checked strictly. With `seed: int`, `lr: float` and
`group: str`:

| Value of `group` | Result |
| --- | --- |
| `lr-${lr}`, `${lr}-` | `'lr-0.001'`, `'0.001-'`: formatted into the text |
| `${seed}` | `'42'`: an int for a text field |
| `${lr}` | Error: `0.001` is not a string |
| `'${lr}'` | The same error: the quotes only make the text `${lr}` a string, and it is still a single interpolation |

The same holds between other types: `n: int` with `n: ${lr}` is an error.
In Hydra, OmegaConf converts the resolved value to the type of the field,
so `group=${lr}` gives `'0.001'`.

There are two exceptions:

- The interpolations of `run.job_subdir` are always formatted into text
  ([outputs.md](outputs.md#two-settings)).
- `${env:...}` has no type of its own, so its text is read as a number or a
  bool if the field is one
  ([above](#the-text-is-read-as-a-number-or-a-bool-if-the-field-is-one)).

### Details

- A reference can go into a dict value (`${opt.optimizer_kwargs.eps}`), but
  not into a list.
- Inside a longer string a value is formatted with `str()`, so `true`
  becomes `True` and null becomes `None`. A date, a datetime or a time from
  YAML is already its ISO string by then, as every value is kept in JSON
  form ([deserializer.md](deserializer.md#details-of-building)): `at ${dt}`
  becomes `at 2026-11-16T09:30:00`, the text that `dt` itself arrives as,
  and not the `str()` of the datetime, which has a space.
- There is no way to write a literal `${`.
- The argument of `now` is everything after the first colon, as it is.

## Not in the first version

### Interpolation strings as dataclass defaults

`name: str = "${seed}"` is not resolved. Interpolation is a pass over the raw
tree, and a dataclass default is not in it. nematocyte's run settings are the
exception ([above](#the-defaults-of-nematocytes-run-settings-are-resolved)).

Supporting this would mean filling the raw tree with the defaults before
resolving, and it only type-checks for `str` fields. Until then, the value can
be set in a config file or derived in `__post_init__`.

### Custom resolvers

`now`, `env` and `nematocyte` are the only resolvers. In Hydra a program can
register its own. That may be added later.

### Relative references and nested interpolations

`${.sibling}` and `${a.${b}}` are not supported, and the error says so.
`hydra-example` uses neither.

Relative references matter less than in Hydra. A file's place in the config
directory fixes where its content goes in the tree
([composition.md](composition.md)), so a file in `configs/dm/` can always
write `${dm.default_res}`.

## Rejected ideas

### `${env:...}` is always a string

`num_workers: ${env:NUM_WORKERS,4}` would then be an error in an `int`
field, whether the variable is set or not. A program would have to declare
the field as a `str` and convert it itself.

### An unset variable is `None` if the field allows it

`${env:NAME}` without a default could be `None` in a field typed
`str | None`. **Rejected because** a typo in the name of the variable would
give `None` without an error, and a config file could not require a variable
for such a field. Whether an unset variable is an error would also depend on
the type of the field, which the config file does not show.
`${env:NAME,null}` says it there.

### `${env:...}` is parsed as YAML

As with OmegaConf's `oc.decode`, the type would come from the text alone.
**Rejected because** the text of a `str` field, the most common use, would
not arrive as it is: `007` would become `'7'`, `1.50` and `true` would be
errors, and `null` would become `None`.

### pydantic converts `${env:...}` to the type of any field

In lax mode, pydantic converts text to the type of the field.
**Rejected because** it has rules of its own: `yes`, `on` and `1` would be
`True`, and `1.0` an `int`, which are errors everywhere else in nematocyte,
and no text would give `None`. Nor does every place have one type to convert
to: a value under `Any` has none, and for `int | str` the text `4` fits both.

### References to the settings, with an error only in `compose`

Up to version 0.4, the config could refer to the settings, such as
`${run.output_dir}` or `${run.log}`, in a run and in
`compose`. An error only in `compose` was considered, as
`${nematocyte:job.dir}` is one there. But `${nematocyte:job.dir}` has no
value without a run, and `${run.output_dir}` has one that is only
misleading in a run as well; an error only in `compose` would make a test
compose less than the program runs. The settings that the config needs are
reached by turning the reference around, or through the resolver
([above](#the-config-cannot-refer-to-nematocytes-run-settings)).
