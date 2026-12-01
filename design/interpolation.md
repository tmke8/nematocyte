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
outside its own node ([validation.md](validation.md)).

### The defaults of nematocyte's own settings are resolved

A default of one of nematocyte's own settings, under the reserved key
`nematocyte`, that has an interpolation is resolved like a value that was
set. This is what makes the default of `nematocyte.output_dir`,
`outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}`, a default of the field, and not a
`None` that nematocyte replaces later: `${nematocyte.output_dir}` gives the
directory that the setting asks for, at the same time as the directory that
is created, and `--help` and `--cfg all` show the default as it is written.
The same holds for the default of `nematocyte.job_subdir`,
`${nematocyte:job_num}`: it is resolved for each job, so
`${nematocyte.job_subdir}` gives the name of the job's directory, and only
in a run, as when the setting is set
([below](#the-nematocyte-resolver)).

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

Two values come from the run, not from the config:

| Interpolation | Value | Hydra |
| --- | --- | --- |
| `${nematocyte:job_num}` | The number of the job, an `int`, as `nematocyte.job()["num"]` is | `${hydra:job.num}` |
| `${nematocyte:job_dir}` | The directory of the job, as an absolute path in a string, as `nematocyte.job()["dir"]` is | `${hydra:runtime.output_dir}` |

```yaml
checkpoint_dir: ${nematocyte:job_dir}/checkpoints
wandb:
  name: run${nematocyte:job_num}
```

Like `${now:...}`, a value that is exactly one of them keeps its type, so
`seed: ${nematocyte:job_num}` is an `int`. `${nematocyte:job_num}` is `0` in
a single run. Any other name after `nematocyte:` is an error that lists the
two.

Where they can be used:

| Where | Result |
| --- | --- |
| A value of the config, in a run | The values of the job |
| `nematocyte.job_subdir` | `${nematocyte:job_num}` only; `${nematocyte:job_dir}` is built from it, so it is an error ([outputs.md](outputs.md#two-settings)) |
| Any other of nematocyte's own settings, such as `nematocyte.output_dir`, also through a reference to a value that uses them | Error: those settings are the same for every job |
| `nematocyte.compose(...)` | Error, which names the key and the file, as `nematocyte.job()` is an error outside a run. The value can be overridden |
| `--cfg`, and `validate_configs` | Stand-ins: job `0`, and the directory that the run would get, without the number that keeps a directory from being shared. Nothing is created |

In Hydra a config can be composed with `${hydra:...}` in it, and the error
only comes when the value is read. In nematocyte every value is resolved
when the config is composed ([the approach](#approach)), so the error comes
from `compose` itself. A test that composes such a config sets the value
with an override.

`nematocyte.job_subdir` is not resolved by `compose`: it only has a meaning in
a run. A reference to it, `${nematocyte.job_subdir}`, is an error there.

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
