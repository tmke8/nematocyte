# Differences from Hydra

What works differently in nematocyte, for someone who knows Hydra. Each
entry says what changes in a config file or on the command line, and links
to the design document that explains why.

## Values

### Enums are read by value, not by name

With an enum such as

```python
class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"
```

a field of type `Color` is set to `BLUE` like this:

| Written | Hydra (OmegaConf 2.4) | nematocyte |
| --- | --- | --- |
| `color=BLUE`, the name | Accepted | Error: "Input should be 'red' or 'blue'" |
| `color=Color.BLUE` | Accepted | Error |
| `color=blue`, the value | Accepted | Accepted |
| Printed by `--cfg`, saved with the config | `BLUE` | `blue` |

For an enum with integer values (`LOW = 1`), nematocyte accepts `1` and
not `LOW`.

nematocyte checks values with pydantic, which reads enums by value
([deserializer.md](design/deserializer.md)). `--help` lists the values that
a field accepts, and `nematocyte.run_config()` and the saved config hold
the value, so that they hold what a config file would hold
([api.md](design/api.md)).

To keep config files that use the names, give the members their names as
values:

```python
class Color(enum.StrEnum):
    RED = "RED"
    BLUE = "BLUE"
```

For a fixed set of strings, a `Literal["red", "blue"]` works as well, and
needs no class.

### A float or a bool is not a string

A float or a bool given for a `str` field is an error, in a config file and
on the command line alike. OmegaConf converts it. An int is converted, as in
Hydra, but only for a field typed `str` or `str | None`, and not inside a
list or a union such as `int | str`.

| Written, for `name: str \| None` | Hydra | nematocyte |
| --- | --- | --- |
| `wandb.name=123` | `'123'` | `'123'` |
| `wandb.name=1.50` | `'1.5'` | Error |
| `wandb.name='1.50'` | `'1.50'` | `'1.50'` |
| `wandb.name=true` | `'True'` | Error |

The shell removes the quotes, so on the command line they have to be
protected: `"wandb.name='1.50'"`. See [cli.md](design/cli.md).

### A string is not a number or a bool

A quoted number is a string, and a string is rejected for an `int`, a
`float` or a `bool` field, as is a number for a `bool`. OmegaConf 2.4
converts them, with a warning that this is deprecated.

| Written | Hydra (OmegaConf 2.4) | nematocyte |
| --- | --- | --- |
| `seed='123'`, for `int` | `123`, with a `FutureWarning` | Error |
| `lr='1e-3'`, for `float` | `0.001`, with a `FutureWarning` | Error |
| `flag='false'` or `flag=0`, for `bool` | `False`, with a `FutureWarning` | Error |

As in OmegaConf, `true` and `1.0` are rejected for an `int`. nematocyte
validates in pydantic's strict mode on JSON input; see
[deserializer.md](design/deserializer.md#strict-validation-through-json).

### Config files are read as YAML 1.2

Hydra reads config files with PyYAML, which implements YAML 1.1. A file
carried over from Hydra can change its meaning:

| Text | Hydra | nematocyte |
| --- | --- | --- |
| `yes`, `on`, `No` | bool | string |
| `1e-3` | string | float |
| `010` | `8` | `10` |
| `1:30` | `90` | string |
| A key given twice | The second one wins | Error |

On the command line nothing changes; there, `yes` was a string and `1e-3` a
float before too. See [composition.md](design/composition.md).

### Config files can also be JSON5

A config file can be written in JSON5, as `cnn.json5` in place of
`cnn.yaml`, with the extra `nematocyte[json5]` installed. Hydra reads only
YAML. A name that has both a YAML and a JSON5 file, such as `cnn.yaml` and
`cnn.json5` in the same directory, is an error, as are `cnn.yaml` and
`cnn.yml`. See [composition.md](design/composition.md#config-files-can-also-be-json5).

### `???` does not mark a required value

A dataclass field without a default is required, and a missing value is
reported with its path. In a config file, `???` is an ordinary string.
In order to have fields without defaults after fields with defaults,
use `@dataclass(kw_only=True)`.

See [deserializer.md](design/deserializer.md).

### A default has to keep its type in a config file

A default that would lose its type when written in a config file is an
error. This happens where the type of the field does not say what to build:

| Field and default | Hydra (OmegaConf 2.4) | nematocyte |
| --- | --- | --- |
| `color: Any = Color.RED` | `Color.RED` | Error |
| `root: Any = Path("/data")` | `Path("/data")` | Error |
| `opt: Any = field(default_factory=Adam)` | `Adam(lr=0.1)`, after `OmegaConf.to_object` | Error |
| `sizes: Any = (1, 2)` | `(1, 2)` | `[1, 2]` |

Give the field the type it holds (`color: Color`), or, for a choice between
config classes, make it a group ([unions.md](design/unions.md)). See
[deserializer.md](design/deserializer.md).

### A value under `Any` keeps only what JSON holds

nematocyte builds the config object from JSON. Where the type of a field
does not say what to build, as with `Any`, a value from a config file or the
command line arrives as JSON holds it. The keys of a mapping in JSON are
strings, so a key that is an int in the YAML file becomes a string, without
an error or a warning:

| Field | In a config file | Hydra | nematocyte |
| --- | --- | --- | --- |
| `props: Any` | `props: {3: 1.0}` | `{3: 1.0}` | `{'3': 1.0}` |
| `props: dict[Any, float]` | `props: {3: 1.0}` | `{3: 1.0}` | `{'3': 1.0}` |
| `props: dict[int, Any]` | `props: {0: {1: 0.3}}` | `{0: {1: 0.3}}` | `{0: {'1': 0.3}}` |
| `props: dict[int, dict[int, float]]` | `props: {0: {1: 0.3}}` | `{0: {1: 0.3}}` | `{0: {1: 0.3}}` |
| `start: Any` | `start: 2026-11-16` | `'2026-11-16'` | `'2026-11-16'` |
| `start: Any` | `start: 2026-11-16 12:30:00` | `'2026-11-16 12:30:00'` | `'2026-11-16T12:30:00'` |

In the third row, the outer key is an int because the type says so, and the
inner key is a string because its type is `Any`. Code that uses such a key
as a number only fails later, when the program runs.

Give the field the full type of what it holds, as in the fourth row. If a
value can be a number or a mapping, use a union, such as
`dict[int, dict[int, float] | float]`. See
[api.md](design/api.md#reading-the-config-of-a-run-back).

### Dict fields are open, and replaced

For a field typed `dict[...]`, such as
`optimizer_kwargs: dict[str, Any] | None`:

| Written | Hydra | nematocyte |
| --- | --- | --- |
| `opt.optimizer_kwargs={eps:1e-6}` | Error, asks for `+` | Sets the dict |
| ... when the field already holds `{amsgrad: true}` | Merges the two | Replaces it: only `eps` is left |
| `opt: {optimizer_kwargs: {eps: 1.0e-6}}` in a config file, when a lower layer set `{amsgrad: true}` | Merges the two | Replaces it: only `eps` is left |
| `opt: {optimizer_kwargs: {}}` in a config file | Changes nothing | Makes the dict empty |
| `opt: {optimizer_kwargs: {_replace_: false, eps: 1.0e-6}}` in a config file, when a lower layer set `{amsgrad: true}` | Merges, and keeps `_replace_` as a key: `{amsgrad: true, _replace_: false, eps: 1.0e-6}` | Merges one level: `{amsgrad: true, eps: 1.0e-6}` |
| `opt.optimizer_kwargs.eps=1e-6`, when the field holds a dict with `eps` | Sets `eps` | Error, which shows the whole dict and `+opt.optimizer_kwargs.eps=1e-6` |

Whether a mapping is merged is decided per key: a key that a dataclass or a
TypedDict declares is merged, as in Hydra, and a key that is not declared,
such as any key of a dict, is replaced, in a config file as on the command
line. The same holds for a field typed `Any` that holds a mapping. Hydra
merges every mapping in a config file into a mapping.

In a config file, `_replace_: false` in the mapping for a dict merges it
into what was there, one level: the keys that it gives replace what was
under them, and the others stay. A mapping inside it is merged too only if
it has `_replace_: false` as well; Hydra merges at every depth.

On the command line, `+opt.optimizer_kwargs.eps=1e-6` sets one key of the
dict and keeps the others
([below](#-adds-a-primary-config-or-sets-a-key-inside-a-dict)). If
possible, use `TypedDict` instead. Its keys are merged in a config file,
and you can set `opt.optimizer_kwargs.eps=1e-6` on the command line.

See [composition.md](design/composition.md#a-declared-key-is-merged-any-other-key-is-replaced)
and [cli.md](design/cli.md).

### Unknown keys inside a value are ignored

A config class inside a value, such as an item of `items: list[Point]`, is
not a node of the config, and a key that is not one of its fields is
dropped, so that the field takes its default:

| Written | Hydra | nematocyte |
| --- | --- | --- |
| `items=[{x:1,yy:2}]` | Error | `[Point(x=1, y=0)]` |

To make it an error, opt in through the pydantic config of the class:

```python
from pydantic import ConfigDict, with_config


@with_config(ConfigDict(extra="forbid"))
@dataclass
class Point:
    x: int = 0
    y: int = 0
```

A key that is not a field of a subconfig or an option of a group is always
an error, with the file or override that set it. See
[deserializer.md](design/deserializer.md#unknown-keys).

## Schema and config groups

### Groups are declared in the type of the field

There is no `ConfigStore`. A group is a field whose type is a union of
dataclasses, each named with pydantic's `Tag`:

```python
@dataclass(kw_only=True)
class Config:
    model: Annotated[
        Annotated[FcnFactory, Tag("fcn")] | Annotated[CnnFactory, Tag("cnn")],
        Discriminator(nematocyte.pick),
    ] = field(default_factory=FcnFactory)
```

- Every option is listed where the field is declared. Another module cannot
  add one later.
- The default option can be the field's default, as above. In Hydra a group
  field gets no default, and the primary config chooses one.
- With such a default, `model=cnn` works. In Hydra a default instance fixes
  the class, and selecting another option is an error.

If the options are only keyword arguments for a function or a class, a group
can also be a union of tuples, each with a name and a `TypedDict`:

```python
norm: tuple[Literal["BN"], BatchNormKwargs] | tuple[Literal["LN"], LayerNormKwargs]
```

It is used in the same way, `model.norm=BN model.norm.momentum=0.2`, and the
config object holds `("BN", {"momentum": 0.2})`.

YAML files in `configs/model/` add options, as in Hydra. See
[unions.md](design/unions.md).

### A field can have another name in the config

With pydantic's `Field(alias=...)`, the key in the config differs from the
name of the field in Python. A structured config of Hydra has no such thing:

```python
@dataclass
class Config:
    learning_rate: Annotated[float, Field(alias="lr")]
```

The key is `lr` in every place, such as `lr=0.1` on the command line and
`${lr}` in a config file, and `learning_rate=0.1` is an error. See
[deserializer.md](design/deserializer.md#aliases).

### No `_target_` and no `instantiate`

The class of every node comes from the schema, and `_target_` is an unknown
key like any other. A config file can name a class only as the value of a
field whose type allows it. For such a field, use pydantic's `ImportString`
with the base class that the class must have:

```python
from pydantic import ImportString
from torch.optim import Optimizer


@dataclass
class OptimizerCfg:
    optimizer_cls: ImportString[type[Optimizer]]
```

With `optimizer_cls: torch.optim.AdamW` in a config file, the field holds
the class `AdamW`, and the program calls it itself. A path that cannot be
imported, or that leads to something other than a subclass of `Optimizer`,
is an error when the config is composed. A default for such a field has to be
the import path as a string, not the class. See
[unions.md](design/unions.md#no-_target_).

### Switched off and on under `_defaults_` in a file

An optional subconfig, `ema: EmaCfg | None`, and an optional group,
`model: Model | None` with `None` outside the union of the group, are
switched off under `_defaults_` in a file, next to the selections:

```yaml
_defaults_:
  model: null
```

An optional subconfig is switched on in the same place, with `_some_`,
which Hydra does not have. On the command line it is `ema=_some_`. If the
subconfig is off, it starts from the defaults of its class; if it is on, it
stays as it is:

```yaml
_defaults_:
  ema: _some_

ema:
  decay: 0.5
```

In Hydra, `- model: null` in the defaults list means something else: it
selects nothing, and the field keeps the default of the dataclass, so a
default of `Fcn()` stays on. Hydra switches the group off with
`model: null` or `ema: null` in the body of a file, for a field typed
`Optional[...]`, and gives an error there for any other field ("field
'model' is not Optional").

In nematocyte, null in the body of a file is an error for anything that
holds a mapping and does not take `None`: any subconfig or group, and a
dict without `| None`. The error shows what may have been meant: the entry
under `_defaults_`, leaving out the key, or, for a TypedDict,
`{_replace_: true}`, and for a dict, `{}`, which make it empty.

| In the body of a file | Hydra | nematocyte |
| --- | --- | --- |
| `ema: null`, for `ema: EmaCfg \| None` | `None` | Error, which shows the entry under `_defaults_` |
| `ema:` with only comments under it | `None` | The same error |
| `plain: null`, for `plain: Plain` | Error | Error |
| `counts: null`, for `counts: dict[str, int]` | Error | Error, which shows `counts: {}` |
| `maybe: null`, for `maybe: dict[str, int] \| None` | `None` | `None` |
| `ema: {decay: 0.5}` or `ema: {}`, with `ema` off | Switches it on | Error, which shows `ema: _some_` under `_defaults_` |

The Hydra column was tested by merging into the structured config with
OmegaConf, as Hydra does.

On the command line, `model=null` switches it off, where Hydra crashes
("Config group override must be a string or a list"). A group is switched
on by selecting an option, as in `model=cnn`, and a subconfig by `_some_`
or a named config. A mapping among the values does not switch either on,
and neither does a dotted key: `model.kernel=2` while the group is off is
an error that points to `model=NAME`, and `ema.decay=0.5` while `ema` is
off one that points to `ema=_some_ ema.decay=0.5`. On the command line, a dataclass is not given a dict
([below](#a-dict-replaces-and-a-dataclass-takes-none)). See
[unions.md](design/unions.md#optional-subconfigs).

### A hand-written `__init__` is not called

pydantic builds the config objects: it sets the fields and calls
`__post_init__`, but not an `__init__` written in the class. OmegaConf's
`to_object` calls the constructor. Put that work in `__post_init__`. See
[deserializer.md](design/deserializer.md#details-of-building).

### Selecting an option or a preset starts the node again

When an option of a group, or a preset of a plain subconfig, is selected,
by a config file or on the command line, the node starts from the class
defaults: of the option, or of the subconfig's class. Whatever lower layers
set under it is dropped, and so is the default instance of the field.

With a primary config `good_run.yaml` that sets `model.activation: selu` and
`opt.weight_decay: 0.001`:

| Command | Hydra | nematocyte |
| --- | --- | --- |
| `--config-name good_run model=fcn` | An FCN with `activation: selu` | An FCN with its class defaults (`activation: gelu`) |
| `--config-name good_run model=cnn`, where `good_run` also sets `model.num_hidden`, which the CNN lacks | Error | A CNN with its class defaults |
| `--config-name good_run opt=only_lr`, a preset that sets only `lr` | `weight_decay: 0.001` | `weight_decay` at its class default |
| `opt=only_lr`, where the field is `opt: Opt = field(default_factory=lambda: Opt(wd=0.1))` | `wd: 0.1` | `wd` at its class default |

`opt=NAME` means the same whether `opt` is a group or a plain subconfig.
To keep a value, set it again after the selection. nematocyte warns, with a
`nematocyte.DroppedValueWarning`, when a selection drops a value that a
lower layer set and nothing sets it again. `opt=_some_`, which switches on
an optional subconfig, is not a selection, and keeps what was set. See
[composition.md](design/composition.md#layers).

## Config files

### `_replace_: true` replaces instead of merging

A mapping for a TypedDict in a config file is merged into what was set
before, in Hydra and in nematocyte. In Hydra, a file cannot take out a key
that a lower layer set: `key: null` sets `None`, and `key: ???` leaves the
value as it was. In nematocyte, a mapping for a TypedDict can replace what
was there instead:

```yaml
opt:
  _replace_: true
  lr: 0.001
```

`opt` is then `{"lr": 0.001}`, whatever the field default, the primary
config or a preset set under it. On the command line, a dict replaces
anyway, so the same is `opt={lr:0.001}`
([below](#a-dict-replaces-and-a-dataclass-takes-none)); `~opt.wd` takes out
a single key. A
dataclass cannot be replaced this way, and `_replace_` is not allowed at
the top level of a file: a named config is applied by selecting it, which
starts the field again from its class anyway
([above](#selecting-an-option-or-a-preset-starts-the-node-again)). A dict is replaced anyway
([above](#dict-fields-are-open-and-replaced)), so `_replace_: true` is
allowed in it but changes nothing, and `_replace_: false` merges it one
level instead. For a TypedDict, `_replace_: false` changes nothing. A dict
that is to hold a key `_replace_` of its own cannot be written. See
[composition.md](design/composition.md#_replace_-true-replaces-instead-of-merging).

### `_defaults_` is a mapping

The key is called `_defaults_`, not `defaults`, so that `defaults` can be the
name of a field. Each key says where a config is loaded; the order of the
entries has no meaning. `_self_` names the config that the file extends.

```yaml
# Hydra
defaults:
  - base_config
  - override dm: cmnist
  - override model: cnn
  - _self_
```

```yaml
# nematocyte
_defaults_:
  dm: cmnist
  model: cnn
```

```yaml
# configs/dm/celeba_male_smiling.yaml
_defaults_:
  _self_: celeba
```

- What is applied before what follows from the keys: first the config named
  by `_self_`, then the other entries, shortest path first, then the values
  in the file. Hydra applies the list in order.
- There is no `override` keyword.
- An entry can be nested, where Hydra writes a path with a slash,
  `- model/norm: my_batchnorm`. In the nested mapping, `_self_` selects
  for the field itself: `model: {_self_: my_cnn, norm: my_batchnorm}`.
  A dotted key, `model.norm: my_batchnorm`, is an error that shows the
  nested form.
- `- opt: null`, which Hydra needs so that `opt=NAME` works without `+`, is
  not needed, and is an error. Under `_defaults_`, null only switches off
  an optional subconfig or group, `model: null`, which is not what it
  means in Hydra, and `_some_` switches on an optional subconfig
  ([above](#switched-off-and-on-under-_defaults_-in-a-file)).
- A key `defaults`, as in Hydra, is an error that suggests `_defaults_`,
  unless the node has a field of that name. A list is an error that shows
  the mapping form.
- A primary config can extend another one with `_self_: good_run`.

See [composition.md](design/composition.md).

### `_doc_` describes a file

A key `_doc_` at the top level of a config file describes the file.
`--help` shows the first paragraph next to the name of the file, and also
lists the primary configs with their docs. `_doc_` is not a config value,
and no config class can have a field of that name. In Hydra, `--help`
lists the files by name only, and `_doc_` would be an ordinary key. See
[helptext.md](design/helptext.md#docs-of-config-files).

### The schema is always applied

Every primary config is checked against the root dataclass that is given to
the entry point. There is no `- base_config` entry; in Hydra a primary config
without it is not checked at all. See [composition.md](design/composition.md).

### No `# @package` and no `group@package`

A file's content always goes to the place in the tree that matches where the
file is. A primary config in a subdirectory, such as
`configs/experiments/cmnist_cnn.yaml`, needs no `# @package _global_` header,
and its `_defaults_` need no leading slash (`dm: cmnist`, not `/dm: cmnist`).
See [composition.md](design/composition.md).

### Where a file is says what it is

- A directory named after a dataclass field or group, such as
  `configs/model/`, holds named configs for that field and nothing else.
  `--config-name model/small` is an error.
- A file at the top named after such a field, such as `configs/model.yaml`,
  is an error.
- A directory named after a field that is a plain value, such as
  `configs/seed/`, or `configs/counts/` for `counts: dict[str, int]`, is an
  error. In Hydra every directory is a config group, so `counts=heavy` puts
  the file's content into the dict and merges it with the default. In
  nematocyte, a primary config such as `configs/counts_heavy.yaml`, which
  writes `counts:` at the top, can be applied with `+counts_heavy`; it
  replaces the dict ([above](#dict-fields-are-open-and-replaced)). For
  presets that go straight into the field, use a `TypedDict` instead; such
  a preset replaces what the field held too
  ([above](#selecting-an-option-or-a-preset-starts-the-node-again)).
- In a group's directory, a subdirectory named after an option, such as
  `configs/dm/celeba/`, holds further configs for the group, selected as
  `dm=celeba/male_blond`. Each of them extends that option, without
  `_self_`; a `_self_` that leads to another option is an error. In Hydra
  a name with a slash loads a file from any subdirectory, and the file can
  extend anything; in nematocyte a subdirectory that is neither an option
  nor a field is an error, and a name with a slash is an error for a plain
  subconfig.
- Any other directory holds primary configs.

See [composition.md](design/composition.md).

### A primary config is optional

Without one, the config comes from the dataclass defaults. The entry point
does not have to name a default primary config, and `--config-name ''`
selects none. See [composition.md](design/composition.md).

## Command line

### `+` adds a primary config, or sets a key inside a dict

In Hydra, `+` adds a key, or a config group that is not in the defaults
list. In nematocyte, a group or a declared key needs no `+`:

| Hydra | nematocyte |
| --- | --- |
| `+opt=weight_decay_adamw` | `opt=weight_decay_adamw`, without a `_defaults_` entry for `opt` |
| `+opt.optimizer_kwargs={eps:1e-6}` | `opt.optimizer_kwargs={eps:1e-6}` |

Whether `key=name` selects a config or sets a value follows from the type of
the field: a dataclass or a group is a selection. Two uses of `+` are left.
`+NAME`, without `=`, applies a primary config on top of the tree
([below](#a-preset-for-the-whole-config-is-presetsdebug)). And
`+KEY=value` sets one key inside a dict, a key that no dataclass or
TypedDict declares, and keeps the other keys of the dict. It works
differently from Hydra's `+`:

| Written, for `kw: dict[str, Any]` holding `{eps: 1.0, sched: {gamma: 0.1}}` | Hydra | nematocyte |
| --- | --- | --- |
| `+opt.kw.new=2` | Adds `new` | Adds `new` |
| `+opt.kw.eps=2`, a key that is there | Error; `++` sets it | Sets `eps` |
| `+opt.kw.a.b=5`, where `a` is not there | Creates `a: {b: 5}` | Error, which shows `+opt.kw.a={b:5}` |
| `+opt.kw.sched={step:5}` | Merges: `{gamma: 0.1, step: 5}` | Replaces: `{step: 5}` |
| `+opt.kw.x=1`, when `kw` is null | Error | Error, which shows `opt.kw={x:1}` |
| `+opt.lr=0.5`, a field of the dataclass | Error | Error, which shows `opt.lr=0.5` |
| `+opt.newfield=1`, `opt` a dataclass | Adds the field | Error: not a field of `Opt` |
| `opt.kw={z:1} +opt.kw.y=2` | Error | `{z: 1, y: 2}` |
| `+opt.kw.y=2 +opt.kw.y=3` | Error | `y: 3`; the last one wins |

Hydra's `+presets=debug` is read the same way, as a key `presets` of the
root config, which has no such key; the error says so, and shows
`+presets/debug`. See
[cli.md](design/cli.md#keyvalue-sets-a-key-inside-a-dict).

### A dict replaces, and a dataclass takes none

In Hydra, a dict on the command line is merged into what the key holds, as
a mapping in a file is. In nematocyte, a dict on the command line replaces
it, and is only for a TypedDict and for a value:

| Written | Hydra | nematocyte |
| --- | --- | --- |
| `wandb={name:foo}`, for a TypedDict `wandb` | Merges `name` into it | Replaces it: only `name` is set |
| `optimizer={beta1:0.5}`, for a group of TypedDicts | Merges into the selected option | Replaces what is set in the selected option, which stays selected |
| `opt={lr:0.1}`, for a dataclass `opt` | Merges into it | Error, which shows `opt.lr=0.1` |
| `model={num_hidden:2}`, for a group of dataclasses | Merges into the selected option | Error, which shows `model.num_hidden=2` |
| `ema={decay:0.5}`, for `ema: EmaCfg \| None = None`, a dataclass | Switches it on | Error, which shows `ema=_some_ ema.decay=0.5` |

To change one key of a TypedDict and keep the others, use a dotted key,
`wandb.name=foo`, as for a dataclass. A dict is the same key as `wandb=NAME`
and `wandb=null`, so the last one wins, and dotted keys under it are applied
after it, in either order. To switch on an optional dataclass with values
of your own, use `_some_` and dotted keys: `ema=_some_ ema.decay=0.5`. See [cli.md](design/cli.md#a-dict-for-a-typeddict-replaces-it).

### `~` only leaves out a TypedDict key

In Hydra, `~key` deletes any key, and `~key=value` deletes it only if it
has that value. In nematocyte, `~KEY` only leaves out a `NotRequired` key of
a TypedDict, so that it is not in the dict, even if a default or a config
file set it. Leaving out a key that nothing set is not an error.

`~key=value` is an error, and so is `~KEY` on a required key, on a field of
a dataclass, and on a subconfig or a group. Such a field is set to `null`
instead, if it takes `None`, and the error says so. This includes an
optional subconfig: `~ema` does not switch it off, but is an error that
points to `ema=null`. It does not switch it off in Hydra either, where the
key is deleted and the default of the dataclass comes back, without a
warning:

| Written, where the default is `EmaCfg()` | Hydra | nematocyte |
| --- | --- | --- |
| `~ema` | Still on | Error, which points to `ema=null` |
| `ema=null` | Off | Off |

See [cli.md](design/cli.md#key-leaves-out-an-optional-key-of-a-typeddict).

### No `++`

In Hydra, `++key=value` sets a key whether or not it is in the config. In
nematocyte, `key=value` sets any key that the schema has, and an unknown
key is an error, with or without a prefix. `++key=value` is an error that
says to write `key=value`. A key inside a dict is set with `+`, whether or
not the dict has it
([above](#-adds-a-primary-config-or-sets-a-key-inside-a-dict)).

### A preset for the whole config is `+presets/debug`

Hydra's `+presets=debug`, with `# @package _global_` in
`configs/presets/debug.yaml`, applies a file on top of the experiment. In
nematocyte the file needs no header, and is named as `--config-name` names
it, with a slash and no `=`:

```sh
python main.py --config-name good_run +presets/debug
```

This composes as if `debug.yaml` had `_self_: good_run`. The values on the
command line still win, as in Hydra. Several of them are applied in the
order given. `+NAME` only exists on the command line; in a file, `_self_`
says what it builds on. See [cli.md](design/cli.md).

### No slash in keys, and `hydra` is `run`

A selection is written with dots at every depth, and nematocyte's run
settings are under the key `run`:

| Hydra | nematocyte |
| --- | --- |
| `hydra/launcher=slurm_kyiv` | `run.launcher=slurm_kyiv` |
| `hydra/sweeper=fcn_params` | `run.sweeper=fcn_params` |
| `hydra.launcher.partition=general` | `run.launcher.partition=general` |
| `configs/hydra/launcher/` | `configs/run/launcher/` |

In Hydra, `hydra.launcher=slurm_kyiv` silently sets the string; in
nematocyte it is the selection. See [cli.md](design/cli.md).

### What Hydra keeps under `hydra` is in three places

Hydra keeps all of its settings, and what it knows about the job, under
the key `hydra`. nematocyte splits them into three places:

1. **The key `run`** holds the settings for one particular run or
   multirun, which a user sets in a config file or on the command line:
   the launcher, the sweeper, the output directory and the level of log
   messages, such as `run.launcher=slurm_kyiv`.
2. **The `nematocyte` resolver**, `${nematocyte:job.*}`, gives what
   nematocyte has worked out about the current job, such as its number
   and its directory. These are not settings, so they cannot be set. In
   Python, `nematocyte.job()` gives the same values
   ([below](#referring-to-the-run-in-the-config)).
3. **`nematocyte.Options`**, given to `@nematocyte.main`, holds settings
   that the program fixes for every run, because changing them for one run
   makes no sense, such as `existing_output_dir="error"`
   ([api.md](design/api.md#options-of-the-entry-point)).

### Less grammar

Not supported: `key@package`, list indices (`a[0]`), the casts `int()`,
`float()`, `str()`, `bool()` and `json_str()`, and `glob()`, `sort()`,
`shuffle()` and `extend_list()`. See [cli.md](design/cli.md).

### Fewer flags

`--help`, `--run`, `--multirun`, `--config-name` and `--cfg {job,all}` are
the only flags, with Hydra's short forms. Unlike in Hydra, `--run` and
`--multirun` can be combined with `--cfg`. Among the flags that are
missing:

- `--config-path` and `--config-dir`
- `--cfg hydra`, `--resolve` and `--package`
- `--info`, `--hydra-help` and `--version`
- `--shell-completion`
- `--experimental-rerun`

See [cli.md](design/cli.md).

## Interpolation

### `now`, `env` and `nematocyte` are the only resolvers

`${a.b}`, `${now:...}`, `${env:NAME}`, `${env:NAME,default}`,
`${nematocyte:job.num}`, `${nematocyte:job.dir}` and
`${nematocyte:job.log_level}` work. There are no custom resolvers, none of
the `oc.*` resolvers but `oc.env`, which is called `env`, and no other values
of `${hydra:...}`. See [interpolation.md](design/interpolation.md).

### `${env:...}` reads the environment where the program is started

`${env:NAME}` replaces `${oc.env:NAME}`, and differs from it:

| | Hydra | nematocyte |
| --- | --- | --- |
| Which environment is read | That of the process that reads the value. With the submitit launcher, that is the job on the compute node | That of the process that starts the program, such as the one on the login node, once for all jobs |
| `${oc.env:N,4}` or `${env:N,4}` in an `int`, `float` or `bool` field | Converted to the type of the field | Read as `n=4` on the command line is. `yes` or `1` for a `bool` is an error |
| In a field typed `Any`, or inside a dict | Text | Text |
| A default of `null` | `None` | `None`, as for `n=null` on the command line |

So a config that uses `${oc.env:SLURM_JOB_ID}`, or another variable that
depends on the job or its machine, gets a different value or an error. Read
such a variable in the code, inside the job. See
[interpolation.md](design/interpolation.md#the-env-resolver).

### `now` has the same value in every job

In a multirun, Hydra gives every job the same `${now:%Y-%m-%d}` and
`${now:%H-%M-%S}`, but computes any other pattern again in each job.
nematocyte computes the time once, for all jobs. See
[interpolation.md](design/interpolation.md).

### A single interpolation keeps the type of its target

OmegaConf converts the value of an interpolation to the type of the field
it lands in. nematocyte does not: a value that is exactly one interpolation
is checked with the type of its target, and only an int for a text field is
converted, as it is for any value. (The text of `${env:...}` is the
exception, [above](#env-reads-the-environment-where-the-program-is-started).)
With `seed: int`, `lr: float` and
`group: str`:

| Value of `group` | Hydra | nematocyte |
| --- | --- | --- |
| `${seed}` | `'42'` | `'42'` |
| `${lr}` | `'0.001'` | Error |
| `lr-${lr}` | `'lr-0.001'` | `'lr-0.001'` |

To get a string, put the interpolation into a longer text. Quoting it,
`group='${lr}'`, does not help. See
[interpolation.md](design/interpolation.md#a-single-interpolation-is-not-converted-to-the-type-of-the-field).

### Not supported in references

- Relative references, `${.sibling}`
- Nested interpolations, `${a.${b}}`
- A reference into a list
- An escaped `\${`, for a literal `${`
- An interpolation as a dataclass default, `name: str = "${seed}"`, which is
  kept as written. Set it in a config file, or derive it in `__post_init__`.

See [interpolation.md](design/interpolation.md).

## Multirun

### Launchers and sweepers are built in

There are no plugins. submitit and Optuna are installed as extras of
nematocyte (`nematocyte[submitit]`, `nematocyte[optuna]`). The options are
`basic`, `subprocess` and `slurm` for the launcher, and `basic` and `optuna`
for the sweeper. Hydra calls the SLURM launcher `submitit_slurm`.

A launcher file extends one with `_self_`, or without it from the
directory of the option:

```yaml
# configs/run/launcher/slurm/kyiv.yaml, selected with run.launcher=slurm/kyiv
partition: kyiv
```

A sweeper file extends another in the same way. `params` of both sweepers
is a dict, so a sweeper that extends another replaces its `params`
([above](#dict-fields-are-open-and-replaced)): the search space holds only
the keys the child gives. In Hydra the child adds them to the parent's. To
add to the parent's search space, write `_replace_: false` in `params`:

```yaml
# configs/run/sweeper/fs_gdro.yaml, which extends fs_erm.yaml
_defaults_:
  _self_: fs_erm
study_name: gdro
params:
  _replace_: false
  alg.alpha: interval(0.1, 10)
```

Missing: the `submitit_local` launcher, `max_batch_size` of the basic
sweeper, `custom_search_space` of the Optuna sweeper, and every Optuna
sampler but `tpe`, `random` and `qmc`. See [multirun.md](design/multirun.md).

### A launcher that gives each job a process of its own

`run.launcher=subprocess` runs each job in a new process on the same machine,
one at a time, or up to `run.launcher.parallelism` at once. Use it when the
jobs of a multirun disturb each other, such as PyTorch Lightning jobs with
`strategy="ddp"`, where the second job hangs with the `basic` launcher.
Hydra's `submitit_local` also has a process for each job, but
starts all of them at once. See
[multirun.md](design/multirun.md#the-subprocess-launcher).

### A launcher or sweeper without `--multirun` is an error

Hydra ignores `hydra/launcher=...` without `--multirun`, and runs the job on
the machine it was started on. See [multirun.md](design/multirun.md).

### A job does not read the config files

The config of every job is composed and checked before anything runs. A job
that waits in the SLURM queue is not affected by edits to the config files
in the meantime; in Hydra it is. The config files are read once, so a later
batch of Optuna trials is not affected by such edits either. See
[multirun.md](design/multirun.md).

### A job fails if any of its tasks fails

A SLURM job with several tasks (`nodes` times `tasks_per_node`) runs the
same job in every task. Its value is that of task 0, as in Hydra, but an
exception in any task makes the job fail. Hydra only looks at task 0, so an
exception in another task is lost when task 0 succeeds. See
[multirun.md](design/multirun.md).

### nematocyte's run settings cannot be swept

`run.launcher=a,b` is an error. See
[multirun.md](design/multirun.md).

## Output directories

### One root, and a numbered directory for every run

```text
outputs/2026-11-16/
    16-49-10/          a single run
        0/
    17-02-33/          a multirun
        0/
        1/
```

There is no `multirun/` root. A single run is a run with one job, `0`. Two
programs started in the same second get separate directories. With
`options=nematocyte.Options(flat_single_run=True)` in
`@nematocyte.main(...)`, a single run has no `0/`, as in Hydra. See
[outputs.md](design/outputs.md).

### An existing directory gets a number, or is an error if asked for

If the directory already exists, Hydra uses it, and a second run overwrites
the files of the first. nematocyte adds a number instead: `16-49-10-2`.
With `options=nematocyte.Options(existing_output_dir="error")` in
`@nematocyte.main(...)`, an existing directory is an error instead. See
[outputs.md](design/outputs.md).

### Two settings

`run.output_dir` replaces `hydra.run.dir` and `hydra.sweep.dir`.
`run.job_subdir` replaces `hydra.sweep.subdir`, and differs from it:

| | Hydra | nematocyte |
| --- | --- | --- |
| A single run | Has no subdirectory, `hydra.sweep.subdir` is not used | Is job `0`, and its directory is named by `run.job_subdir` too. With `flat_single_run`, it has no subdirectory, and `run.job_subdir` is ignored with a warning |
| `/` in the name, or a name that starts with `.` | Allowed | Error |
| Two jobs that get the same name | Share the directory | Error |
| The job number in the name | `${hydra.job.num}` | `${nematocyte:job.num}` |
| The overrides of the job as a name | `${hydra.job.override_dirname}` | No counterpart; refer to the swept values, such as `lr${opt.lr}` |

The working directory is never changed; `hydra.job.chdir` has no
counterpart. See [outputs.md](design/outputs.md).

### Referring to the run in the config

`${nematocyte:job.dir}` and `${nematocyte:job.num}` replace
`${hydra:runtime.output_dir}` and `${hydra:job.num}`, as
`nematocyte.job()["dir"]` and `nematocyte.job()["num"]` replace
`HydraConfig.get().runtime.output_dir` and `HydraConfig.get().job.num`
in Python. `${nematocyte:job.log_level}` is the level of `logging`, an
`int`, where `${hydra:verbose}` is the setting itself.

In Hydra, `${hydra:...}` reads any of Hydra's settings in a run, such as
`${hydra:launcher.cpus_per_task}`. The `nematocyte` resolver has only these
three values. As in Hydra, where `${hydra.run.dir}` is an error in the
program's config, `${run.output_dir}` or any other reference from the
config to nematocyte's run settings is an error; the settings can refer to
the config, and to each other. Turn such a reference around:
`run.launcher.cpus_per_task: ${workers}`. Hydra composes a
config that uses them with its compose API, and the error only comes when
the value is read. `nematocyte.compose(...)` is an error, since every value
is resolved when the config is composed; override the value in a test. See
[interpolation.md](design/interpolation.md#the-nematocyte-resolver).

### What is saved

`.nematocyte/config.json`, `.nematocyte/overrides.json` and
`.nematocyte/job.json`, in place of
`.hydra/config.yaml`, `.hydra/overrides.yaml` and `.hydra/hydra.yaml`. The
saved config is resolved, and records the option of each group, under
`_option_` or, for a group of tuples, in front of the fields. It cannot be passed back as a primary config, but
`nematocyte.from_run_config(Config, data)` turns it back into the config
object of the run, with the schema applied. Hydra's saved config only loads
as plain dicts. See [outputs.md](design/outputs.md).

### The processes for more GPUs run the job of rank 0

With `strategy="ddp"`, PyTorch Lightning starts a process for each further
GPU with the command line of rank 0. With Hydra, Lightning adds
`hydra.run.dir` and `hydra.output_subdir=null` to it, and the process
composes the config again from the files. With nematocyte, the process
finds the job of rank 0 through the environment variable
`NEMATOCYTE_JOB_DIR`, and runs it with its saved config: it does not read
the command line or the config files, so `${now:...}` and the directory are
those of rank 0, also in a multirun. `.nematocyte/job.json` is saved for
this. Under `torchrun`, every rank composes its own config, with a warning.
See [outputs.md](design/outputs.md#the-processes-that-pytorch-lightning-starts-for-more-gpus).

## Logging

### `logging` is not set up unless asked for

Hydra configures `logging` before each job. nematocyte does so only if the
program asks for it in `@nematocyte.main`, with
`options=nematocyte.Options(logging={"stdout", "file"})`, and then:

- the log file is `run.log`, not `NAME.log`;
- the level is set with `run.log=debug`, in place of
  `hydra.verbose=true`. There is no level for named loggers only
  (`hydra.verbose=[train]`).

The traceback of a failed job is written to the log file, as with Hydra.
`logging={"stdout"}` leaves out the file, and `logging={"file"}` leaves out
standard output.

The setup cannot be changed from the config, as `hydra/job_logging` does. A
program that sets up `logging` itself reads the level with
`nematocyte.job()["log_level"]`. See [logging.md](design/logging.md).

## Python API

### The function receives the dataclass

```python
@nematocyte.main(Config, config_path="configs")
def main(config: Config) -> float: ...
```

The function gets an instance of `Config`, not a `DictConfig`, so there is
no `OmegaConf.to_object`. The root dataclass is passed to the decorator, and
there is no `version_base`. `config_path` keeps Hydra's name and meaning.

The decorated function takes an optional list of arguments, in place of the
command line, and returns `None`. See [api.md](design/api.md).

### Composing in a test or notebook

```python
config = nematocyte.compose(Config, "configs", overrides=["model=cnn"])
```

There is no `initialize` and no `GlobalHydra`. `compose` returns the
dataclass instance. See [api.md](design/api.md).

### No `HydraConfig`

There is no `HydraConfig.get()`. In its place:

| Hydra | nematocyte |
| --- | --- |
| `HydraConfig.get().runtime.output_dir` | `nematocyte.job()["dir"]` |
| `HydraConfig.get().job.num` | `nematocyte.job()["num"]` |
| `HydraConfig.get().verbose` | `nematocyte.job()["log_level"]` |
| `HydraConfig.get().overrides.task` | `nematocyte.overrides()` |

As in Hydra's `overrides.task`, the values of a sweep for the job are in
`nematocyte.overrides()`, and the overrides of nematocyte's own settings,
`run.*`, are not. `HydraConfig.get().overrides.hydra` has no counterpart; the
job's `.nematocyte/overrides.json` holds both kinds.

The rest of Hydra's runtime information, such as the job's name and id, has
no counterpart. See [api.md](design/api.md).

### A plain dict for logging

Inside a run, `nematocyte.run_config()` replaces
`OmegaConf.to_container(cfg)`. It returns the job's resolved tree, as it is
saved in `config.json`, with the option of each group under `_option_` (a
group of tuples is a list, `["BN", {"momentum": 0.2}]`),
enums as their values and paths as strings. Hydra's `compose` returns a
`DictConfig`, which `OmegaConf.to_container` turns into dicts;
`nematocyte.compose` returns the config object, and
`nematocyte.compose_with_dict` returns the object together with the dict
that `run_config()` would give. See [api.md](design/api.md).
