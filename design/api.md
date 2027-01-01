# Python API

What a program imports from nematocyte.

## Decided

### The entry point

```python
@nematocyte.main(Config, config_path="configs")
def main(config: Config) -> float:
    return config.run()


if __name__ == "__main__":
    main()
```

- The root dataclass is passed to the decorator. It is the schema that every
  config is checked against ([composition.md](composition.md)), and a type
  checker can verify that the function takes that class. The root can also
  be a `TypedDict` ([deserializer.md](deserializer.md#typeddict-configs)).
  `main` and `compose` take the class as a `TypeForm[C]`
  (`typing_extensions`), which every checker accepts for a TypedDict as
  well as a dataclass; anything else is a `SchemaError` at run time.
- `config_path` is required, and is relative to the file that defines the
  function. Its name and its meaning are Hydra's. The directory has to
  exist, even if it is empty.
- `config_name` is optional and names the default primary config. Without
  it there is none, and the tree comes from the root dataclass alone
  ([composition.md](composition.md)).
- The return value is the objective for a sweeper
  ([multirun.md](multirun.md)). Otherwise it is ignored.

The decorated function takes an optional list of arguments, which replaces
`sys.argv[1:]`. It is for tests, which call the entry point directly:
`main(["seed=1", "model=cnn"])`. Without it, the arguments come from the
command line. The decorated function returns `None`: the return value of
the function inside is the objective, and in a multirun it is handed to the
sweeper inside nematocyte, one value per job. A test that needs the values
reads them from the function it decorates.

### Options of the entry point

```python
@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(existing_output_dir="error"),
)
def main(config: Config) -> None: ...
```

`options` takes how the program wants nematocyte to behave, as opposed to
nematocyte's run settings under the key `run`, which a user of the program sets
in a config file or on the command line ([cli.md](cli.md)). It plays the
part of pydantic's `ConfigDict`.

- `nematocyte.Options` is a `TypedDict` in which no key is required. A key
  that is left out takes its default, so options can be merged as dicts:
  `base | nematocyte.Options(existing_output_dir="error")`. A plain dict
  literal is accepted as well.
- The keys, and their defaults:

  | Key | Default | Meaning |
  | --- | --- | --- |
  | `existing_output_dir` | `"number"` | What happens if the directory of the program start already exists: `"number"` adds a number to its name, `"error"` stops the program ([outputs.md](outputs.md#or-an-error-if-the-program-asks-for-it)) |
  | `flat_single_run` | `False` | With `True`, a single run has no subdirectory: its directory is that of the program start, as in Hydra ([outputs.md](outputs.md#a-single-run-without-a-subdirectory-if-the-program-asks-for-it)) |
  | `logging` | Empty | Whether nematocyte sets up `logging` for each job, and where the messages go: a collection of `"stdout"` and `"file"`, best written as a set, such as `{"stdout", "file"}` ([logging.md](logging.md)) |

- The options are checked when the function is decorated: an unknown key,
  or a value of the wrong type or not among the allowed ones, is a
  `TypeError` that names the key.
- `compose` does not take options: it has no output directory.

### Settings for the whole process

```python
nematocyte.set_global(check_pydantic_format=False)
```

- `check_pydantic_format` is `True` by default. With `False`, nematocyte tries
  to run with a version of pydantic whose core schema it does not know,
  instead of stopping with an error
  ([deserializer.md](deserializer.md#reading-the-config-classes-from-pydantic)).
- It is not in `nematocyte.Options`, because the format depends on the version
  of pydantic that is installed, and not on the program. It also has to hold
  for `compose` and `from_run_config`, which have no entry point.
- It has to be called before the first config is composed or the entry point
  is called. It can come after the function is decorated, since the decorator
  does not read the core schema. A class that has been read is not read
  again if the setting changes.
- The launchers send the setting along with each job that runs in another
  process: the call in the script may not run again there.

### A check of the whole config and its job

```python
def check(config: Config, job: nematocyte.Job) -> None:
    if job["dir"].name != f"g{config.generation}":
        raise ValueError(
            f"the output directory {job['dir']} must be named "
            f"'g{config.generation}', because the next generation looks for "
            "the data of this one there"
        )


@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(flat_single_run=True),
    check=check,
)
def main(config: Config) -> None: ...
```

`check` takes a function that checks the config together with what a
`__post_init__` cannot see: the job it is for. It is a `__post_init__` for
the whole composition, and is for a check that depends on the directory or
the number of the job. Before it, such a check needed a field set to
`${nematocyte:job.dir}`, a second copy of the directory, which a config
file or an override could set to something else.

- `nematocyte.Job` is a `TypedDict` with three keys, all required: `dir`,
  the directory of the job as a `Path`; `num`, its number as an `int`; and
  `log_level`, the level of `logging` that `run.log` sets, as an
  `int`: `logging.DEBUG`, `logging.INFO` or `logging.WARNING`, for `debug`,
  `info` and `warn`. The job's `.nematocyte/job.json` holds the same, with
  the directory as a string, and the decorated function as well
  ([outputs.md](outputs.md#what-nematocyte-writes)). `Job` and `job.json`
  are kept in step: a key or a value that one has, the other has as well.
- `log_level` is typed as `int`, as `logging` takes a level, and not as
  `Literal[10, 20, 30]`, which would show the levels as bare numbers in
  signatures and in the errors of a type checker.
- The check is typed as `Callable[[C, Job], None]`, with the `C` of the
  config class, so a type checker verifies that it takes `Config`, as for
  the function.
- It is called once the config object of a job is built, every
  `__post_init__` has run, and before the directory of the job is created:
  for a single run, for each job of a multirun as the job is made
  ([multirun.md](multirun.md)), and for `--cfg`, with the stand-ins of
  [interpolation.md](interpolation.md#the-nematocyte-resolver). It is not
  called again when the job builds its config object from the JSON, for
  example on a SLURM node: the job and its directory are the same there.
  `--help` builds nothing, and does not call it.
- `nematocyte.job()` returns the same once the job runs
  ([below](#the-current-job)), but is still an error inside the check: no
  job is running yet, and the directory may not exist. The check reads its
  argument `job`.
- An exception that it raises is an error in the config, as one that a
  `__post_init__` raises: a `ValueError`, an `AssertionError` or a
  `ConfigError` with its message, anything else with the name of its type
  as well. The error names the function. The run stops before any job
  runs, and leaves nothing behind
  ([outputs.md](outputs.md#the-directories-are-always-created-as-in-hydra)).
  In a multirun the error names the job, as other errors in its config do.
- `Validator` and `validate_configs` take the same check, and the options
  of the entry point, so that the stand-in directory has the layout of a
  run of the program ([validation.md](validation.md#details)). `compose`
  takes neither: there is no job.

### Composing without the command line

```python
config = nematocyte.compose(Config, config_dir, overrides=["model=cnn", "seed=1"])
```

Returns the config object, for tests and notebooks. It takes the same
`config_name` as the entry point. `overrides` takes the arguments as they
are written on the command line, `+NAME` included
([cli.md](cli.md#name-applies-a-primary-config-on-top)).

Unlike `config_path` in the entry point, `config_dir` is optional here;
without it there are no config files. A relative path is relative to the working directory.

```python
config, data = nematocyte.compose_with_dict(Config, config_dir, overrides=["seed=1"])
```

Composes as `compose` does, and returns the config object together with the
config as plain dicts: what `run_config()` would return in a run with the
same config ([below](#the-config-of-a-run-as-plain-dicts)), with everything
said there about it, apart from being called in a run.

- It is a function of its own, not a flag of `compose`: a flag needs three
  overloads, each with the whole signature, for the checkers to know what
  is returned, and the result of a flag that is not a literal has to be
  narrowed by hand.
- It returns both, not only the dict: the object and the dict come from one
  composition, so `${now:...}` has the same value in both, and every
  `__post_init__` runs once.
- It is typed as `tuple[C, dict[str, JSONValue]]` for `compose_with_dict(C,
  ...)`.

### The config of a run, as plain dicts

```python
wandb.init(config=nematocyte.run_config())
```

Returns the config of the current job as plain dicts, lists and scalars, for
logging to a tool such as W&B: exactly what its `.nematocyte/config.json`
holds ([outputs.md](outputs.md#what-nematocyte-writes)), whether or not the
file has been written yet. It is the resolved tree that the job's config
object was built from, not a conversion of that object.

The mapping of a group records its option next to the fields, here under the
key `_tag_`:

```python
{
    "model": {"_tag_": "fcn", "num_hidden": 1, "activation": "gelu"},
    "opt": {"lr": 5e-05},
    "seed": 42,
}
```

- The key depends on how the group is declared:

  | Group of | In the dict | In the config object |
  | --- | --- | --- |
  | dataclasses | `{"_tag_": "fcn", "num_hidden": 1}` | `Fcn(num_hidden=1)`, which does not hold the name |
  | TypedDicts with `_option_` | `{"_option_": "BN", "momentum": 0.2}` | The same dict |
  | tuples | `{"_tag_": "BN", "momentum": 0.2}` | `("BN", {"momentum": 0.2})` |

  So `_option_` in the dict always means that the key is in the config object
  as well, and `_tag_` that it is not. Before version 0.7, a group of
  dataclasses had `_option_` too.
- A group is always a dict, so that tools can look up its option and its
  fields by their keys: in W&B, a list cannot be filtered by them. A tuple
  inside a value, such as an item of a list, is not a group, and is a list.
- The name is that of the option, not of a named config of the group: after
  `model=single_linear_layer`, a file of the group built on `fcn`, it is
  `fcn`.
- A plain subconfig such as `opt` gets no such key, and neither does the
  root.
- No config class can have a field with the name of one of these keys
  ([deserializer.md](deserializer.md#reserved-names)).
- The root can be a dataclass or a TypedDict, and a TypedDict can hold
  subconfigs and groups. A TypedDict option holds its `_option_` as a key of
  its own ([unions.md](unions.md#typeddicts-as-options)). A `NotRequired`
  key that was not set is not there.
- It has the values of `InitVar` fields, and leaves out the fields with
  `init=False`.
- nematocyte's run settings, the key `run`, are not part of it.
- It is typed as `dict[str, JSONValue]`, which says just that. A nested
  value has to be narrowed before it is used, or the result cast to
  `dict[str, Any]`.
- It returns a new copy on every call, which can be changed freely. Changing
  it changes neither the config of the job nor `config.json`, even if the
  file is written later.
- Outside a run it is an error, as for `job()`. There, `compose_with_dict`
  returns the same dict together with the config object
  ([above](#composing-without-the-command-line)).

It holds only JSON values. A value that JSON does not have is converted:

| Value | In the dict |
| --- | --- |
| `Path` | `str` |
| `tuple` | `list` |
| `set` | `list`, sorted if it can be |
| `frozendict` | `dict` |
| Enum member | Its value |
| `date`, `datetime`, `time` | Its ISO string, from `isoformat()` |
| A dict key that is not a string | Its text |
| A dataclass inside a list or a dict | A dict of its fields. In a default, the name of the option is not known; see [unions.md](unions.md#unions-of-dataclasses-inside-a-value) |

The rule is that the dict holds what a config file would hold. For an enum
that is the value, because pydantic reads enums by value
([deserializer.md](deserializer.md)). `hydra-qol` uses the name instead,
because Hydra reads enums by name.

### Reading a saved config with pydantic

```python
data = json.loads((run_dir / ".nematocyte" / "config.json").read_text())
text = json.dumps(nematocyte.for_pydantic(data["model"]))
model = TypeAdapter(Model).validate_json(text, strict=True)
```

`from_run_config` ([below](#reading-the-config-of-a-run-back)) is the way to
read a whole config. `for_pydantic` is for a program that calls pydantic
itself, to do what `from_run_config` does not:

- **Reading a part of a config**, as above, where `Model` is the type of the
  group, a union. `from_run_config` takes only a dataclass or a TypedDict.
- **Ignoring unknown keys**, with `extra="ignore"` in the call of pydantic,
  for a config that was saved when its class had other fields.
  `from_run_config` makes every unknown key an error.

pydantic does not read the option of a group where `config.json` has it
([deserializer.md](deserializer.md#handing-over-the-option)). The function
returns a copy in the form that pydantic reads.

- It takes any JSON value, the whole config or a part of it, and does not need
  the config classes. It is typed as `JSONValue`, both ways.
- The form of the result is not specified, and can change in any release. It is
  only to be given to pydantic, with classes that use the `Option` of the
  same nematocyte.
- pydantic has to read the result as JSON, with `validate_json`. In strict
  mode, `validate_python` does not take a list for a tuple.
- It is right for every config that nematocyte saved, because the key `_tag_`
  is reserved, also inside a value such as a `dict[str, Any]`
  ([deserializer.md](deserializer.md#reserved-names)).
- In a `config.json` from before version 0.7, a group of dataclasses has the
  key `_option_`, as a group of TypedDicts does. Without the classes, the two
  cannot be told apart, so the function leaves the key as it is.
  `from_run_config` reads such a file.

The function is part of the library, and not a few lines to copy from here,
because the form has to fit what `Option` tells pydantic. The classes import
nematocyte for `Option` anyway.

### The overrides of the current job

```python
command = shlex.join(["python", "main.py", *nematocyte.overrides()])
```

Returns the command-line overrides that the config of the current job was
composed with, as a `list[str]`, for example to log the command that repeats
the job. It plays the part of Hydra's `HydraConfig.get().overrides.task`.

- The added configs (`+NAME`) come first, in their order, and then the
  overrides. In a multirun these include the values of the sweep for the
  job, such as `opt.lr=0.00026`, also those that come from the `params` of
  the sweeper. A key that is given more than once is there once, with its
  last value.
- The overrides of nematocyte's run settings, the key `run`, are left out,
  as `run_config()` leaves out the settings. They say how the job was
  started and not what its config is, and with `run.launcher` or
  `run.sweeper` in it the list could not be used to repeat a job of a
  multirun as a single run, where they are an error
  ([multirun.md](multirun.md#a-launcher-without---multirun-is-an-error)).
  The job's `.nematocyte/overrides.json` is the complete record, and has
  them too ([outputs.md](outputs.md#what-nematocyte-writes)).
- An added config stays in the list, whatever it sets. If its file selects a
  launcher or a sweeper, the job can only be repeated with `--multirun`.
- The config that `--config-name` selects is not an override, and is not in
  the list.
- It is a function of its own and not a key of `Job`. The check of the entry
  point gets a `Job` too, and `Validator` calls the check without a command
  line; and a check should depend on the values in the config, not on
  whether an override or a file set them.
- It returns a new list on every call, which can be changed freely.
- Outside a run it is an error, as for `job()`. `compose` takes the
  overrides from its caller, who has them already, so there is no
  counterpart for it. Calling `compose` inside a run does not change what
  `overrides()` returns. `compose` takes the list as its argument
  `overrides`.

### Leaving out parts of the config

```python
data = nematocyte.filter_config(
    nematocyte.run_config(), exclude=("device_settings", "dm.num_workers")
)
```

Returns a copy of the plain dicts without the keys in `exclude`, for
example to log the config without the settings that do not change the
result.

- Each key in `exclude` is a dotted path: `"dm.num_workers"` leaves out the
  value `num_workers` of `dm`, and `"device_settings"` the whole subconfig. The
  name of an option can be left out as `"dm._tag_"`. The path is split at
  every dot, so a key that holds a dot cannot be named.
- A key that is not there is a `ValueError`, so that a typo does not go
  unnoticed. So is a path that runs into a value that is not a mapping; lists
  are not indexed. The error names each such key and the part of it that is
  not there, all of them at once, and nothing is left out. The options of a
  group have different fields, so a list of keys that names a field of one
  option fits only configs with that option.
- Every key is checked against `config` as it was given, so a key and one
  inside it, such as `"dm"` and `"dm.num_workers"`, can be given together,
  and a key can be given twice.
- `exclude` is keyword-only, and takes any iterable of strings. A single
  string is a `TypeError`: it is an iterable of strings as well, but its
  letters are not the keys.
- `config` is a `Mapping[str, JSONValue]`, as for `from_run_config`, and is
  not changed. Anything that is not a mapping, such as the config object
  itself, is a `TypeError` that names its class and says to pass what
  `run_config()` or `compose_with_dict` returns. The result is a deep copy, typed as `dict[str, JSONValue]`,
  in which every mapping is a `dict`; it shares nothing with `config`, and
  can be changed freely.
- It works on what `run_config()` and `compose_with_dict` return, or on a
  `config.json` read back, and can be called outside a run.

### Reading the config of a run back

```python
data = json.loads((run_dir / ".nematocyte" / "config.json").read_text())
config = nematocyte.from_run_config(Config, data)
```

Returns the config object that the function of the run received, from the
`config.json` that the run saved, or from what `run_config()` or
`compose_with_dict` returned, for
example to load a checkpoint with the model it was trained with. A value
that JSON holds as text can come back as text (see below).

- `data` is a `Mapping[str, JSONValue]`, where
  `type JSONValue = Mapping[str, JSONValue] | list[JSONValue] | str | int |
  float | bool | None` is `nematocyte.JSONValue`. A mapping need not be a
  `dict`, so a `frozendict` or a `MappingProxyType` is accepted.
- It takes the parsed data, not the path of the file.
- The mapping of a group names its option under `_tag_` or `_option_`,
  next to the fields, as `run_config()` returns it. A mapping without the
  key, or with a name that is not an option of the group, is an error that
  names the key, the class and the options. In a plain subconfig or at the
  root, each of the two is an unknown key.
- For a group of dataclasses, `_option_` is accepted in the place of
  `_tag_`, and for a group of tuples the list `["BN", {"momentum": 0.2}]`, so
  that a `config.json` from before version 0.7 can still be read. This does
  not include an item of a `list[Model]` with the key `_option_`, or an
  optional subconfig that was on, which was saved without a name.
- A key that the mapping leaves out takes the default in the class, as it
  would without any config file: a value its class default, and a subconfig
  or a group the default of the field. A group that is left out and has no
  default is an error. An unknown key is an error, as in a
  config file, and so is the key `run`: the settings are not part of
  the saved config.
- Every value is checked and converted as a value from a config file is, and
  every `__post_init__` runs. The values that the JSON file holds as text,
  such as a path, a date, or a key of `dict[int, int]`, are read back by
  pydantic. Nothing is resolved: a `${...}` in a value is kept as it is.
- The run builds its config from the same JSON as `from_run_config`, so
  the two agree. A value that JSON holds as text stays text where the type
  of the field does not say what to build from it: under `Any` or
  `object`, also inside `list[Any]` or as a key of `dict[Any, ...]`, and in
  a union with a member that takes a string, such as `date | str`. An
  unquoted `2026-11-16` in a config file under `Any` is `'2026-11-16'`,
  and an int key of `dict[Any, int]` is a string, in the run as well. A
  default that loses its type in JSON form is an error
  ([deserializer.md](deserializer.md#details-of-building)). Give the field
  the type it holds, such as `date`, and the value survives.
- Errors in the structure (an unknown key, a group without an option, a
  subconfig that is not a mapping) are collected and reported together, and
  before any value is checked; the errors in the values are then collected
  as in `compose`.
- The root can be a dataclass or a TypedDict, as for `compose`.
- The job of a multirun is built from its resolved tree, as JSON text,
  with the same call to pydantic; that tree always has every key. Only if
  that fails does the job rebuild the tree in the same way as here, for the
  error messages ([multirun.md](multirun.md)).

### The current job

```python
job = nematocyte.job()
checkpoint_dir = job["dir"] / "checkpoints"
number = job["num"]
```

Returns the current job as a `nematocyte.Job`, the `TypedDict` that the
check of the entry point gets
([above](#a-check-of-the-whole-config-and-its-job)): the directory, the
number and the level of logging of the job that runs.

- `job()["dir"]` is the directory of the job as a `Path`:
  `run.job_subdir` inside `run.output_dir`, as an absolute
  path. The directory exists: it is created when the job starts; see
  [outputs.md](outputs.md). In the config the same directory is
  `${nematocyte:job.dir}`
  ([interpolation.md](interpolation.md#the-nematocyte-resolver)).
- `job()["num"]` is the number of the job as an `int`. The jobs of a
  multirun are numbered from 0, in the order described in
  [multirun.md](multirun.md), and a single run is job 0. The number is the
  name of the job's directory, unless `run.job_subdir` names it
  otherwise ([outputs.md](outputs.md#two-settings)). It plays the part of
  Hydra's `HydraConfig.get().job.num`. In the config the same number is
  `${nematocyte:job.num}`.
- `job()["log_level"]` is the level of `logging` that `run.log` sets:
  `logging.DEBUG`, `logging.INFO` or `logging.WARNING`
  ([below](#logging)). In the config the same level is
  `${nematocyte:job.log_level}`.
- It is the same as the check got for the job, and as the job's
  `.nematocyte/job.json` holds, without the decorated function.
- It returns a new dict on every call, which can be changed freely.
  Changing it changes nothing about the job.
- Outside a run, such as after `nematocyte.compose(...)`, it is an error.

While the function runs, the directory is also in the environment variable
`NEMATOCYTE_JOB_DIR`. The processes that PyTorch Lightning starts for
further GPUs read the job from it, and run the same job, with the same
directory, number and config
([outputs.md](outputs.md#the-processes-that-pytorch-lightning-starts-for-more-gpus)).

#### The functions it replaces

In version 0.4, the directory, the number and the level had a function
each: `job_dir()` for `job()["dir"]`, `job_num()` for `job()["num"]` and
`log_level()` for `job()["log_level"]`. The
directory had been `output_dir()` before that; it was renamed because the
setting `run.output_dir` is a different directory, the one of the
program start, which holds the directories of the jobs. One function that
returns the `Job` replaces them, so the check and the function read the job
in the same way. They were deprecated aliases in 0.4, and are removed in
0.5.

In the config the names follow the keys of the `Job` in the same way:
`${nematocyte:job.dir}` is `job()["dir"]`. They were
`${nematocyte:job_dir}`, `${nematocyte:job_num}` and
`${nematocyte:job_log_level}` up to version 0.4, which read as if they were
the functions; they were renamed in 0.5 without a deprecation period.

### Logging

The option `logging` sets up `logging` for each job, before the function is
called, with the level of `run.log`:

```python
@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(logging={"stdout", "file"}),
)
def main(config: Config) -> None: ...
```

`job()["log_level"]` is that level as a level of `logging`, for a program
that sets up `logging` itself. See [logging.md](logging.md).

`nematocyte.configure_logging(*, file=True)`, which the function calls
itself, is the older way to get the same setup. It is deprecated since 0.6.1
and will be removed in 0.7 or later.

### Declaring a group

`nematocyte.Option("fcn")`, in `Annotated[Fcn, Option("fcn")]`, names a
dataclass as an option of a group; see [unions.md](unions.md).

### Validating config files

```python
nematocyte.validate_configs(Config, config_dir)
nematocyte.Validator(Config, config_dir).validate(path)
nematocyte.validate_configs(Config, config_dir, options=options, check=check)
```

See [validation.md](validation.md).

### Details

- The names that the other documents do not give: `nematocyte.ConfigError`
  for every error in a configuration, `nematocyte.SchemaError` (a subclass)
  for a config class that is declared in an unsupported way,
  `nematocyte.DroppedValueWarning` for a value that a selection drops
  ([composition.md](composition.md)), or that is ignored, as
  `run.job_subdir` in a single run with `flat_single_run`
  ([outputs.md](outputs.md#a-single-run-without-a-subdirectory-if-the-program-asks-for-it)),
  `nematocyte.ValidationResult` with `path`, `error` and `ok`,
  and `nematocyte.EntryPoint` for the type of the decorated function.
