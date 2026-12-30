# Validation

How to check that every config file is still valid, without running an
experiment.

## Goal

Config files are not seen by the type checker. If a field of a dataclass is
renamed, a file that still uses the old name only fails when someone uses it.
A test should catch that.

Hydra has nothing for this. `hydra-example` uses `hydra-qol`
(`tests/test_configs.py`):

```python
validate_configs(
    main_cls,
    groups,
    *,
    schema_name,
    config_dir,
    config_with_defaults=None,
    primary_config_dirs=(),
) -> list[CheckResult]
```

It composes and instantiates every YAML file in `config_dir`.

## Design

### Run the real loader on every file

```python
nematocyte.validate_configs(Config, config_dir)
```

Each file goes through the same steps as at runtime: composition,
interpolation, and building the dataclass instances. The verdict is then the
one a real run would give. That includes `__post_init__` checks and
pydantic's conversions, which no separate description of the rules would
reproduce exactly.

Nothing is run beyond building the config object.

### Fewer arguments than `hydra-qol`

| `hydra-qol` argument | Why nematocyte does not need it |
| --- | --- |
| `groups` | The options are in the annotations of the root dataclass ([unions.md](unions.md)) |
| `schema_name` | The schema is always enforced; there is no schema entry ([composition.md](composition.md)) |
| `primary_config_dirs` | A directory that matches no field can only hold primary configs ([composition.md](composition.md)) |
| `config_with_defaults` | The rest of the tree comes from the defaults of the root dataclass; see below |

### What is checked for each kind of file

The kind follows from where the file is ([composition.md](composition.md)).

- **A primary config** is composed as if it had been passed to
  `--config-name`, or, if it matches `added_configs`, as if it had been
  added with `+NAME` ([below](#primary-configs-that-are-meant-for-name)).
- **A named config for a group** (`configs/dm/celeba_male_smiling.yaml`) is
  selected for its field, and its chain of `_self_` entries has to end at
  an option from the annotations.
- **A preset for a plain subconfig** (`configs/opt/weight_decay_adamw.yaml`)
  is selected for its field.
- **Files under `configs/run/`**, the launcher and sweeper configs,
  are checked the same way against the schema of nematocyte's run settings.

A file in the directory of an option of a group
(`configs/dm/celeba/male_blond.yaml`) is a named config for the group, with
the name `celeba/male_blond`, and is checked as one; it extends that option
when it has no `_self_`, and its chain of `_self_` has to end at that option
([composition.md](composition.md#the-configs-of-a-group-can-be-grouped-by-option)).

Files that belong nowhere are reported: a file in a directory named after a
field that is not a named config for it, a subdirectory of a group's
directory that matches neither a field nor an option, and a directory
inside the directory of an option. An option and a field of an option
cannot have the same name ([unions.md](unions.md)), so a directory is never
both.

### A named config is validated in the whole tree

A file such as `celeba_male_smiling.yaml` describes one node. To check it,
the whole tree is built with that one selection made, and everything else
left at its default.

The whole tree is needed because an interpolation can refer to any value in
it. A file in `configs/dm/` may use `${seed}` or `${opt.lr}`, which only
resolve in a complete tree. The `__post_init__` of the root dataclass also
only runs on a complete tree.

Since a primary config is optional ([composition.md](composition.md)), the
rest of the tree normally comes from the defaults of the root dataclass. If
some field has no default, a primary config that supplies it has to be named,
as with `config_with_defaults` in `hydra-qol`.

Building the tree once per file is more work than checking the node alone,
but the tree is small and nothing is run.

A named config for a nested field of a group, such as a file in
`configs/model/norm/`, is checked once for each option of the group that
has the field: with the option that is selected, if it has it, and with
every other one, selected by name. Two options can have a field of the same
name with different classes, and the file can be selected under either, so
it has to fit each of them. The error says which selection it failed with.

A primary config that drops a value with a selection gives the
`nematocyte.DroppedValueWarning` that a run would give. The selections that
the validator makes to check a named config give none: they are not in any
file ([composition.md](composition.md#a-value-that-a-selection-drops-is-warned-about)).

### Overrides for what the command line always sets

Some fields are set on the command line of every run and in no file, such
as a script's input:

```python
@dataclass
class RescoreConfig:
    config_file: Path
    scale: float = 1.0
```

No file in its config directory can be complete on its own. `overrides`
takes the arguments that such a run would have, and applies them on top of
every file that is checked:

```python
nematocyte.validate_configs(RescoreConfig, "conf/rescore", overrides=["config_file=x"])
```

- They are the arguments as on the command line, as `nematocyte.compose`
  takes them ([api.md](api.md)): `key=value`, `+KEY=value`, `~KEY` and
  `+NAME`.
- They are applied as the command line is: a primary config is composed as
  if it had been passed to `--config-name` with them, and a named config is
  selected on top of `config_name` and them. A value in them wins over the
  file, so it is not checked from the file.
- To check a named config, the validator selects it for its field, after
  the overrides. That selection wins where the overrides select for the same
  field; where they select an option of a group, the named configs for its
  nested fields are checked under that option, as under one that a primary
  config selects.
- A primary config gives the `nematocyte.DroppedValueWarning` that a run
  with these arguments would give, including for what a selection in the
  overrides drops.
- An override that cannot be parsed is not the fault of any one file, and is
  raised by the constructor. One that does not fit the schema is reported
  for every file, as each run with it would fail.

### Primary configs that are meant for `+NAME`

A primary config is checked in place of `config_name`, as if it had been
passed to `--config-name`. Where every field has a default, that is the
same as applying it on top of the defaults. But a preset such as
`presets/debug.yaml`, which only switches logging off, is used as
`+presets/debug` on top of an experiment, and is not complete on its own.
Checked in place of `config_name`, it would have to supply every field
without a default.

The file does not say how it is meant to be used, so the test says it.
`added_configs` takes globs for the paths of such files:

```python
nematocyte.validate_configs(
    Config, config_dir, config_name="base", added_configs=["presets/*"]
)
```

- A primary config whose path matches one of the globs is composed as
  `--config-name CONFIG_NAME +NAME` would compose it, on top of
  `config_name`, or of the defaults of the root dataclass without one.
- The globs are matched against the path of the file relative to the config
  directory, suffix included, with `pathlib.PurePath.full_match`: `*` does
  not cross a `/`, and `**` matches any number of directories.
  `presets/*` matches `presets/debug.yaml`; `presets/**` also matches
  `presets/slurm/big.yaml`.
- The added configs (`+NAME`) in `overrides` are applied after the file, as
  everything in `overrides` is applied on top of every file that is checked.
- The file gives the `nematocyte.DroppedValueWarning` that a run with it
  would give.
- A named config that matches a glob is reported as an error: only a
  primary config can be added with `+NAME`, and where a file is decides
  what it is.

### `__post_init__` runs, and checks the config only

Validation builds the full objects by default, so every `__post_init__`
runs. A check such as "`val_prop` is between 0 and 1" depends only on the
config, and a file that violates it is broken on every machine.

This relies on a convention:

- `__post_init__` checks the config only. Anything it tests follows from the
  field values.
- Checks against the environment go where the work starts, such as the
  beginning of `run()`.
- The same holds for the check of the entry point
  ([api.md](api.md#a-check-of-the-whole-config-and-its-job)): the directory
  and the number of the job follow from the config and the overrides, but
  what is in the directory does not, and it does not exist yet.

`Config` in `hydra-example` breaks the convention. It checks the GPU index
against `torch.cuda.device_count()`, which gives a different answer on the
test machine and fails in CI. The `gpu < -1` half belongs in
`__post_init__`; the device count belongs in `run()`.

There is no switch to skip the constructors: pydantic runs every
`__post_init__` as it validates the dataclass
([deserializer.md](deserializer.md)). A check like the device count has to
move out of `__post_init__` before the config files can be validated; see
[Rejected ideas](#skipping-the-constructors).

### One result per file

The function returns one result per file, with the path and the error if
there is one, so that a test can report each broken file separately.

For parametrised tests such as the one in `hydra-example`, with one test case
per file, a validator checks one file at a time:

```python
validator = nematocyte.Validator(Config, config_dir)
result = validator.validate(path)
```

The work that does not depend on the file is done once, when the validator is
made: the check of the config classes and the check of the files at the top
of the config directory. A test makes the validator once, in a fixture with
`scope="module"`, and calls `validate` in each test case. `validate_configs`
uses one validator for all the files.

Errors in that shared work are raised by the constructor, and by
`validate_configs`, instead of being returned as a result: a config class
declared in an unsupported way, a config directory that does not exist, or a
file at the top named after a field. They are not the fault of any one file.

### Sweeper parameters are checked

The values under `params` in a sweeper config are override expressions:

```yaml
params:
  opt.lr: tag(log, interval(1.e-5, 1.e-3))
  model.num_hidden: range(1, 4)
```

Validation checks two things:

- Each value is parsed with the override parser ([cli.md](cli.md)).
- Each key has to name a value in the schema. Where the path goes through a
  group, it is enough that one option of the group has the field. The file
  does not say which option of `model` will be selected, and
  `model.num_hidden` exists only for `fcn`.

The exact check, against the options that are selected, is made at the start
of a multirun, before any job is submitted ([multirun.md](multirun.md)).

### Details

- `validate_configs` and `Validator` take `config_name`, for the primary
  config that supplies the rest of the tree, `overrides`
  ([above](#overrides-for-what-the-command-line-always-sets)), and
  `added_configs` ([above](#primary-configs-that-are-meant-for-name)).
- A field whose type pydantic cannot read is an error in the config class
  ([deserializer.md](deserializer.md#details-of-building)), and so is raised
  by the constructor of `Validator`.
- `${nematocyte:job.num}` and `${nematocyte:job.dir}` get stand-ins, as
  for `--cfg`: job `0`, and the directory that a run would get
  ([interpolation.md](interpolation.md#the-nematocyte-resolver)). Nothing is
  created. `${nematocyte:job.log_level}` is the level of the setting.
  `run.job_subdir` is resolved for job `0` and checked.
- `${env:NAME}` reads the environment of the process that validates. If the
  variable is not set there, the file has an error unless the interpolation
  gives a default
  ([interpolation.md](interpolation.md#the-env-resolver)).
- `options` takes the options of the entry point, as `nematocyte.main`
  takes them ([api.md](api.md#options-of-the-entry-point)), and they are
  checked in the same way. Only `flat_single_run` changes what is checked:
  with it, each file is checked as a single run of the program, so the
  stand-in for `${nematocyte:job.dir}` is the directory of the program
  start, and `run.job_subdir` is ignored, with the warning that the
  run gives ([outputs.md](outputs.md#a-single-run-without-a-subdirectory-if-the-program-asks-for-it)).
  `existing_output_dir` changes nothing, since nothing is created.
- `check` takes the check of the entry point
  ([api.md](api.md#a-check-of-the-whole-config-and-its-job)). It is called
  for each tree that is built, with job `0` and the stand-in directory,
  and what it rejects is the error of the file. A check that reads the
  directory needs the options of the program, and the override of
  `run.output_dir` that its runs have, such as
  `overrides=["run.output_dir=runs/g${generation}"]`
  ([above](#overrides-for-what-the-command-line-always-sets)).

## Rejected ideas

### Skipping the constructors

`validate_configs(..., construct=False)` validated everything but skipped
the constructors, and with them every `__post_init__`, for code that checks
its environment there.

**Dropped because** pydantic validates the whole config in one call
([deserializer.md](deserializer.md)), and builds each dataclass as it
validates it. There is no point at which every value is checked but no
constructor has run.

### Building only the node a file describes

For a named config, build just the dataclass the file describes
(`CelebADataModule` for a file in `configs/dm/`) and leave the rest of the
tree out. This needs no defaults for the other fields.

**Rejected because** an interpolation that points outside the node, such as
`${seed}`, cannot be resolved, and the `__post_init__` of the root dataclass
does not run.

### Validating against JSON schemas from pydantic

pydantic can generate a JSON schema for a dataclass, and a YAML file can be
checked against it. A prototype with the `hydra-example` dataclasses:

| YAML | JSON schema | Real loader |
| --- | --- | --- |
| A valid `dm` file | ok | accepts |
| `superclas: Smiling` | "Additional properties are not allowed ('superclas' was unexpected)" | rejects |
| `superclass: Smilin` | "'Smilin' is not one of ['Blond_Hair', 'Male', 'Smiling']" | rejects |
| `lr: 1e-3` | "'1e-3' is not of type 'number'" | accepts |
| `lr: ${some.ref}` | "is not of type 'number'" | depends on the target |

**Rejected because** a schema is a second, approximate statement of the
rules, and it disagrees with the loader:

- PyYAML, which the prototype used, reads `1e-3` as a string. pydantic's lax
  mode converts it; the schema rejects it. This point no longer applies now
  that config files are read as YAML 1.2
  ([composition.md](composition.md)); the others do.
- An interpolation in a non-string field fails, unless every field is
  loosened to allow strings as well.
- `__post_init__` checks cannot be expressed.
- Unknown keys are not caught by default. pydantic leaves
  `additionalProperties` unset for a stdlib dataclass, and it had to be set
  to `false` by hand.
- Which schema applies depends on composition: the class a file's `_self_`
  chain ends at, or the option selected for a group in a primary config.
  nematocyte has to work that out first anyway.

Generated schemas may still be useful for editors, where the YAML language
server uses them for completion and inline errors. That would be a separate
feature and is not planned.
