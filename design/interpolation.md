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
is nematocyte's own settings ([below](#the-config-cannot-refer-to-nematocytes-own-settings)).

### The config cannot refer to nematocyte's own settings

A reference into the reserved key `nematocyte` is only allowed from
nematocyte's own settings, as in Hydra, where `${hydra.run.dir}` is an
error in the program's config but works in Hydra's own:

| From | To | Result |
| --- | --- | --- |
| The config | The config | Works |
| A setting | The config | Works: `nematocyte.output_dir: runs/${wandb.group}` |
| A setting | Another setting | Works: `submitit_folder: ${nematocyte.output_dir}/slurm`, also with the default of `nematocyte.output_dir` ([below](#the-defaults-of-nematocytes-own-settings-are-resolved)) |
| The config | A setting | Error, which names the key, the file, and what to use instead |

The error is the same in a run, in `nematocyte.compose(...)`, for `--cfg`
and in `validate_configs`, so that a config that composes in a test also
runs. A value of the config that a setting refers to cannot refer to a
setting either: `nematocyte.output_dir: runs/${wandb.name}` with
`wandb.name: ${nematocyte.log}` is an error in `wandb.name`.

The settings are for nematocyte, and their values are not what the config
needs from them. `${nematocyte.output_dir}` would be the directory that was
asked for, not the directory of the job, which has the number that keeps
it from being shared, and the job's subdirectory
([outputs.md](outputs.md#nematocyteoutput_dir-instead-of-a-resolver)); in
`compose` it would be a relative path that is never created. What the
config can use instead:

| Instead of | Use |
| --- | --- |
| `${nematocyte.output_dir}`, `${nematocyte.job_subdir}` | `${nematocyte:job.dir}`, the directory of the job ([below](#the-nematocyte-resolver)) |
| `${nematocyte.log}` | `${nematocyte:job.log_level}`, the level of `logging` |
| Any other setting, such as `${nematocyte.launcher.cpus_per_task}` | The reference turned around: the value goes into the config, and the setting refers to it, `nematocyte.launcher.cpus_per_task: ${workers}` |

A setting cannot refer to `nematocyte.job_subdir`: nematocyte's own
settings are resolved once, before any job exists, and the name of a job's
directory is resolved for each job ([below](#the-nematocyte-resolver)).
`nematocyte.output_dir: runs/${nematocyte.job_subdir}` would ask for one
directory of the program start that is named after each of the jobs in
it.

### The defaults of nematocyte's own settings are resolved

A default of one of nematocyte's own settings, under the reserved key
`nematocyte`, that has an interpolation is resolved like a value that was
set. This is what makes the default of `nematocyte.output_dir`,
`outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}`, a default of the field, and not a
`None` that nematocyte replaces later: another setting that refers to it,
such as `submitit_folder: ${nematocyte.output_dir}/slurm`, gets the
directory that the setting asks for, at the same time as the directory that
is created, and `--help` and `--cfg all` show the default as it is written.
The same holds for the default of `nematocyte.job_subdir`,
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
| `${nematocyte:job.log_level}` | The level of log messages, as `nematocyte.job()["log_level"]` is: the `int` of `logging` for the setting `nematocyte.log`, such as `20` for `info` ([logging.md](logging.md)) | `${hydra:verbose}`, which is the setting itself |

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
| `nematocyte.job_subdir` | `${nematocyte:job.num}` only; `${nematocyte:job.dir}` is built from it, so it is an error ([outputs.md](outputs.md#two-settings)) |
| Any other of nematocyte's own settings, such as `nematocyte.output_dir`, also through a reference to a value that uses them | Error: those settings are resolved once, before any job exists, to create the directory of the program start and to start the jobs. For `${nematocyte:job.log_level}`, the error points to the setting itself, `${nematocyte.log}` |
| `nematocyte.compose(...)` | Error, which names the key and the file, as `nematocyte.job()` is an error outside a run. The value can be overridden |
| `--cfg`, and `validate_configs` | Stand-ins: job `0`, and the directory that the run would get, without the number that keeps a directory from being shared. Nothing is created. The log level is that of the setting |

In Hydra a config can be composed with `${hydra:...}` in it, and the error
only comes when the value is read. In nematocyte every value is resolved
when the config is composed ([the approach](#approach)), so the error comes
from `compose` itself. A test that composes such a config sets the value
with an override.

`nematocyte.job_subdir` is not resolved by `compose`: it only has a meaning in
a run.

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

`nematocyte.job_subdir` is the one exception: its interpolations are always
formatted into text ([outputs.md](outputs.md#two-settings)).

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
tree, and a dataclass default is not in it. nematocyte's own settings are the
exception ([above](#the-defaults-of-nematocytes-own-settings-are-resolved)).

Supporting this would mean filling the raw tree with the defaults before
resolving, and it only type-checks for `str` fields. Until then, the value can
be set in a config file or derived in `__post_init__`.

### Custom resolvers and environment variables

`now` and `nematocyte` are the only resolvers. In Hydra a program can
register its own, and OmegaConf's `oc.env` reads an environment variable.
Both may be added later.

### Relative references and nested interpolations

`${.sibling}` and `${a.${b}}` are not supported, and the error says so.
`hydra-example` uses neither.

Relative references matter less than in Hydra. A file's place in the config
directory fixes where its content goes in the tree
([composition.md](composition.md)), so a file in `configs/dm/` can always
write `${dm.default_res}`.

## Rejected ideas

### References to the settings, with an error only in `compose`

Up to version 0.4, the config could refer to the settings, such as
`${nematocyte.output_dir}` or `${nematocyte.log}`, in a run and in
`compose`. An error only in `compose` was considered, as
`${nematocyte:job.dir}` is one there. But `${nematocyte:job.dir}` has no
value without a run, and `${nematocyte.output_dir}` has one that is only
misleading in a run as well; an error only in `compose` would make a test
compose less than the program runs. The settings that the config needs are
reached by turning the reference around, or through the resolver
([above](#the-config-cannot-refer-to-nematocytes-own-settings)).
