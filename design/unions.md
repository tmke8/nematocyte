# Unions and config groups

How the concrete class is chosen for a field that can hold one of several
config classes.

## Declaring a group

A group is declared in the type of the field, as a union whose members carry
their names. It is written as pydantic's own tagged union: each member has a
`Tag` with its name, and the union has `nematocyte.pick` as its
`Discriminator`.

```python
@dataclass
class Config:
    data: Annotated[
        Annotated[WikiDataConfig, Tag("wiki")]
        | Annotated[HelpSteerDataConfig, Tag("helpsteer")],
        Discriminator(nematocyte.pick),
    ]
```

The members are the options of the group, the word Hydra uses
(`group=option`, "Available options in 'model'").

pydantic validates the whole config in one call
([deserializer.md](deserializer.md)), and so has to know which member a node
of the group is. In this spelling it needs no help from nematocyte beyond
`pick`, which reads the option that composition selected. The spelling is
longer than tyro's `Annotated[X, option("x")]`, which nematocyte used before,
but it is standard pydantic, and `TypeAdapter(Config)` understands it.

This replaces the registry in `hydra-example` (`CONFIG_GROUPS`, passed to
`register_hydra_config`), where the field is typed as an abstract base and the
allowed classes are listed somewhere else.

The names and classes are read from the core schema that pydantic makes for
the class
([deserializer.md](deserializer.md#reading-the-config-classes-from-pydantic)).
This covers:

- **A reusable alias.**
  `type Model = Annotated[Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")], Discriminator(nematocyte.pick)]`
  can be used for several fields.
- **No common base class.** The members only have to be dataclasses. A base
  class is still possible, and useful for sharing an interface.
- **Telling a group from an ordinary union.** `str | None` has no named
  dataclass members and stays a value.

There are two other spellings, for options that are TypedDicts: each
TypedDict names itself in a key `_option_`
([TypedDicts as options](#typeddicts-as-options)), or the name is next to the
TypedDict in a tuple ([Tuples as options](#tuples-as-options)).

The union reaches pydantic as it is written. nematocyte hands over the node
of a group as a mapping that holds the name of the selected option under
the key `_option_`, next to the fields, as `run_config()` returns it. `pick`
returns that name, and the member ignores the key, so an option of a
group of dataclasses cannot forbid unknown keys in its pydantic config
(see [deserializer.md](deserializer.md#unknown-keys)).

The names in the annotations are the built-in options. YAML files in the
group's directory add further options on top, as before (see
[composition.md](composition.md)).

### Every member needs a name

A union of dataclasses with a member without a `Tag`, such as a plain
`WikiDataConfig | HelpSteerDataConfig`, is an error. Names are not derived
from the class names, unlike in tyro.

### The union is closed

Every option is listed where the field is declared. Another module cannot
add one later, as it could with a registry, so there are no plugins.

This is accepted. It also settles how launchers and sweepers are provided:
what Hydra ships as plugins (submitit, Optuna) is built into nematocyte, and
the `launcher` and `sweeper` fields under the reserved key are ordinary
closed unions.

The built-in options ([multirun.md](multirun.md)):

| Field | Options |
| --- | --- |
| `run.launcher` | `basic` (the default), `subprocess`, `slurm` |
| `run.sweeper` | `basic` (the default), `optuna` |

They keep Hydra's names, except `subprocess`, which Hydra does not have, and
`slurm`, which is `submitit_slurm` in Hydra. Hydra needs the prefix to tell
it from `submitit_local`, which nematocyte does not have. The short name lets
the launcher files of a project be grouped in `configs/run/launcher/slurm/`,
where they extend `slurm` without `_self_`
([composition.md](composition.md)). A further option that submits to SLURM in
another way would get a longer name, such as `slurm_xxx`.

submitit and Optuna are optional extras of the nematocyte package. They are
imported only when their option is selected. The extra for Optuna also
installs scipy, which the sampler `qmc` needs.

## Optional groups

A group can be switched off: `None` goes outside the union that carries the
`Discriminator`. A subconfig with only one class can be switched off too. It
is then a group with one option, and needs a name, which switches it on.

```python
@dataclass
class Config:
    model: Model | None = None
    """Off unless a config selects an option."""
    decoder: Model | None = field(default_factory=Cnn)
    """On unless a config switches it off."""
    ema: Annotated[EmaCfg, Tag("some")] | None = None
    """One option: `ema=some` switches it on."""
```

### How Hydra does it

A subconfig with one class, tested with hydra-core, with
`ema: Optional[EmaCfg] = None` and
`ema_on: Optional[EmaCfg] = field(default_factory=EmaCfg)`, where `EmaCfg`
has `decay: float = 0.99` and `every: int = 1`:

| Where | Written | Result |
| --- | --- | --- |
| File | `ema_on: null` | `None` |
| Command line | `ema_on=null` | `None` |
| Command line | `~ema_on` | `EmaCfg(decay=0.99, every=1)`: the key is deleted, and `OmegaConf.to_object` puts the default of the dataclass back |
| File | `ema: {}` | `EmaCfg()` |
| File | `ema: {decay: 0.5}` | `EmaCfg(decay=0.5, every=1)` |
| Command line | `ema={}`, `ema={decay:0.5}` | The same as in a file |
| Command line | `ema.decay=0.5`, with `ema` at `None` | "Cannot set 'ema.decay' because 'ema' is None" |
| File | `plain: null`, or `plain:` with nothing under it, for `plain: EmaCfg` | "field 'plain' is not Optional" |
| File | The same for a group field typed as its base class, `model: ModelCfg = MISSING` | "field 'model' is not Optional"; with `Any` as the type, `None` |

What Hydra does with null for a group:

| Where | Hydra |
| --- | --- |
| Defaults list, `- model: null` | Loads no file for the group |
| Body of a file, `model: null`, field typed as its base class (`model: ModelCfg = MISSING`) | "field 'model' is not Optional" |
| Body of a file, field typed `Any` | `None` |
| Command line, `model=null` | Crashes: "Config group override must be a string or a list" |

With the field typed `Optional[ModelCfg]`, and its default either `None` or
`Fcn(width=5)`:

| Written | Default `None` | Default `Fcn(width=5)` |
| --- | --- | --- |
| Defaults list, `- model: null` | `None` | `Fcn(width=5)` |
| `- override model: null`, after a config that selected `fcn` | `None` | `Fcn(width=5)` |
| Body of a file, `model: null`, after `fcn` was selected | `None` | `None` |

So `- model: null` in Hydra does not switch the group off: it selects
nothing, and the field keeps the default of the dataclass, which is `None`
only if the default is. `hydra-example` uses it for that, in
`- opt: null`, so that `opt=NAME` works on the command line without `+`
([cli.md](cli.md)). Only null in the body of a file switches the group off.

### How pydantic reads it

Tested with pydantic 2.14, with `Model` the alias from
[Declaring a group](#declaring-a-group):

| Type | pydantic |
| --- | --- |
| `Model \| None`, or `Annotated[A \| B, Discriminator(pick)] \| None` | `None` gives `None`; the rest goes to the tagged union, as without `None` |
| `None` as an untagged member inside the union of `Discriminator(pick)` | Refused when the schema is built: "`Tag` not provided for choice" |
| `Annotated[None, Tag("none")]` inside it | `pick` would have to return `"none"` for `None`, which looks like an option |
| `None` inside a union of TypedDicts with `Discriminator("_option_")` | Accepted: pydantic takes `None` out of a union with a field discriminator |
| `None` inside a union of tuples, which has no discriminator | The same as outside: pydantic takes `None` out of the union |

With `None` outside, pydantic checks for `None` before the discriminator,
so `pick` never sees it, and the location of an error inside the group is
the same as without `None`.

### Which types can be optional

- **The type.** `Model | None` (or `Optional[Model]`), where `Model` is a
  group of one or more options, of dataclasses, TypedDicts or tuples, as an
  alias or inline: `Annotated[A | B, Discriminator(...)] | None`. Its
  default is `None` (off), an instance of an option (on), or there is
  none.
- **`None` inside the union of a group of dataclasses is an error**, which
  shows the spelling with `| None` outside. For TypedDicts, it is the same as
  `| None` outside: pydantic takes the `None` out of the union, and
  nematocyte, which reads pydantic's core schema, cannot tell the two apart.
  For tuples, there is no `Discriminator`, and `None` is a member of the
  union like any other.
- **One option is enough.** `Annotated[A, Tag("a")] | None`, a TypedDict
  with the key `_option_` and `| None`, and `tuple[Literal["a"], A] | None`
  are optional groups with one option, which `model=a` switches on. No
  `Discriminator` is needed. A second option can be added later. The only
  configs that then have to change are those in the group's directory that
  do not say which option they extend
  ([below](#a-config-for-a-group-with-one-option)).
- **A class without a name cannot be optional.** `EmaCfg | None`, where
  `EmaCfg` is a dataclass or a TypedDict without the key `_option_`, is an
  error that names the field and the class, and shows the spelling with a
  name: `Annotated[EmaCfg, Tag("some")] | None`, or, for a TypedDict,
  `tuple[Literal["some"], EmaCfg] | None`. nematocyte does not choose a name:
  it is up to the program, and `some` in the error is only an example. This
  is about a field that holds a config class. Inside a value, as in
  `list[EmaCfg | None]`, nothing is selected, and no name is needed.
- A subconfig or a group cannot be a `NotRequired` key of a TypedDict
  ([deserializer.md](deserializer.md#typeddict-configs)).

### Switching a group off

- **`null` switches it off**: `model=null` on the command line, and
  `model: null` under `_defaults_` in a file. Being off is one of the
  choices for the group, so it is written where the options are selected,
  next to `model: cnn`. A nested entry such as `outer: {model: null}` works
  too. What lower layers selected or set under the group is dropped,
  without a `DroppedValueWarning`: that is what `null` asks for. This is not
  what `- model: null` means in Hydra, where it selects nothing and keeps
  the default of the field ([above](#how-hydra-does-it)); nematocyte has no
  use for that, since a field is a group by its type, without an entry in
  the defaults list.
- **Null for anything else.** For a subconfig, or a group that is not
  optional, null under `_defaults_` or on the command line is an error that
  shows the type with `| None`, as in Hydra ("field 'plain' is not
  Optional").
- **Among the values of a file, null is an error**, for a subconfig or a
  group, optional or not: `model: null` outside `_defaults_`, and a key with
  nothing under it (`model:` and then only comments), which YAML reads as
  null. Among the values, `model` holds the fields of the option that is
  selected. Hydra switches the group off there, so ignoring it would
  surprise, and a key whose lines were all commented out may have been meant
  to leave the field as it is. The error shows what may have been meant: the
  entry under `_defaults_`, with the path from the node of the file, for an
  optional group; leaving out the key; and, for a TypedDict,
  `model: {_replace_: true}`, which drops what was set in it before
  ([composition.md](composition.md#_replace_-true-replaces-instead-of-merging)).
  In a dict for a TypedDict on the command line, null switches it off:
  `outer={model:null}`.
- **In the file that switches the group off** under `_defaults_`, any value
  for it among the values is an error: the file says two things about the
  field. A file above it can switch it on again by selecting an option.

### Switching a group on

- **Selecting an option switches it on**: `model=cnn` on the command line,
  `model: cnn` under `_defaults_`, or a config in the group's directory.
  The node starts from the class defaults of the option, as for any
  selection ([Defaults](#defaults)). This is also so if the group is on
  already, and has one option: `ema=some` then starts the node again, and
  what lower layers set under it is dropped, with a `DroppedValueWarning`.
  `model=null model=cnn` are the same key, and the last one wins.
- **A mapping does not switch it on.** With `model` off, a mapping names
  no class: `model.kernel=2`, `model={kernel:2}` on the command line (for
  a group of TypedDicts; for one of dataclasses it is an error anyway),
  `model: {kernel: 2}`, `model: {}` or `model: {_replace_: true}` in a file,
  and a nested entry under `_defaults_` such as `model: {norm: small}` are
  errors, also for a group with one option. The error names the key and the
  options, and shows `model=fcn`. For a mapping in a file, it also names the
  file, and shows the entry under `_defaults_` with the path from the node
  of the file. Hydra switches a field on there. While the group is on, a
  mapping goes into the selected option, as for any group.
- **No default, nothing selected.** As for any group, it is an error that
  lists the options. It also says that `model=null` switches the group off.
- **The order on the command line**
  ([cli.md](cli.md#group-or-value-from-the-fields-type)). `model=null` is
  applied with the selections, so `model=null model.kernel=2` is an error in
  either order.
- **Nothing else changes for the node.** An interpolation that refers to a
  key under a group that is off is an error, as for a key that has no value
  ([interpolation.md](interpolation.md)). `nematocyte.run_config()` holds
  `null`, and `from_run_config` reads it back. `--help` shows `model=null`
  with the options, and `--cfg` shows `model: null` with "Selected: null"
  ([helptext.md](helptext.md)). `-m model=null,fcn,cnn` sweeps over the
  three. The validator checks the configs in the group's directory by
  selecting their options, as for any group that has no option selected.

### Rejected ideas

- **An optional subconfig without a name**, typed `EmaCfg | None`, which the
  reserved name `_some_` switched on: `ema=_some_` on the command line, and
  `ema: _some_` under `_defaults_`. nematocyte had this at first. Such a
  field is a group in all but name, since one has to choose between `None`
  and the class before setting a value, and a group with one option does the
  same. With both, there were two sets of rules for being on or off, and a
  reserved name that worked for one of them only. What is lost is small: a
  field without a default needs a selection, where the optional subconfig
  started on; `_some_` left a subconfig that was on as it was, where
  selecting the option starts it again; and a dict on the command line no
  longer switches a TypedDict on.
- **`~model` switches it off.** In Hydra, `~ema` deletes the key, and the
  default of the dataclass comes back, which is "off" only when the default
  is `None`. In nematocyte, `~` leaves out a key of a TypedDict
  ([cli.md](cli.md#key-leaves-out-an-optional-key-of-a-typeddict)); on a
  field of a dataclass it is an error, which points to `model=null`.
- **A mapping in a file switches on a group with one option**, as in Hydra.
  Being on or off is said under `_defaults_`, where the options of any
  other group are selected, and the values only set fields; a file that sets
  a value should not also switch the group on. It also has no form on the
  command line for a dataclass.
- **A dotted key switches on a group with one option**, as a mapping would.
  It would make `ema.decay=0.5` bring back every other value of `EmaCfg`
  from its class defaults, which is too surprising for a change to one
  value.

## Defaults

### A group field can have a default

```python
decoder: Model = field(default_factory=Cnn)
```

The default option (`cnn`) follows from the type of the default value. The
primary config then does not have to choose one.

### A default instance is the config used when nothing is selected

```python
decoder: Model = field(default_factory=lambda: Cnn(kernel_size=3))
```

The default is one specific config. It is not a change to what `cnn` means.

- With nothing selected, the field holds the default instance. Values set in
  a config file or on the command line apply on top of it:
  `decoder.stride=1` gives `Cnn(kernel_size=3, stride=1)`.
- Selecting an option by name starts from that option's class defaults.
  `decoder=cnn` gives `kernel_size=5`, the default on the class, and
  `decoder=fcn` gives an `Fcn`.

Observed with Hydra 1.4.0rc3, where the class default is `kernel_size=5`:

| Case | Hydra | nematocyte |
| --- | --- | --- |
| `model = Cnn(kernel_size=3)`, no selection | `kernel_size=3` | same |
| ... and `model.stride=1` on the command line | `kernel_size=3` | same |
| ... and the primary config selects `model: cnn` | `kernel_size=5` | same |
| ... and `fcn` is selected | Validation error while composing | `Fcn` with its class defaults |

The last row is the only difference, and it is why `hydra-example` gives its
group fields no default: in Hydra a default instance fixes the class.

### Class defaults are requested by selecting a config

The rule behind the two cases above: a node starts from the class defaults
when a config is selected for it, an option or named config of a group, or
a preset of a plain subconfig. Values set without a selection apply on top
of the field's default.

Selecting a config also drops whatever lower layers selected or set under
the node; see [composition.md](composition.md#layers).

An option is named either directly (`decoder=cnn`) or by `_self_` in a
file's `_defaults_` ([composition.md](composition.md)). A file in the
directory of a group with two or more options has to say which option it
extends, and the chain ends at an option from the annotations:

```yaml
# configs/decoder/small_cnn.yaml
_defaults_:
  _self_: cnn

stride: 1
```

`decoder=small_cnn` therefore gives `kernel_size=5`, the class default.

A preset for a plain subconfig names no option, because there is only one
class. Its `_self_`, if it has one, can only name another preset, and the
chain of presets ends at the class defaults of the subconfig, as a file in
`configs/dm/celeba/` ends at the option `celeba` without `_self_`
([composition.md](composition.md#the-configs-of-a-group-can-be-grouped-by-option)).
So `opt=preset` means the same whether `opt` is a group or a plain
subconfig: the default instance of the field, and what lower layers set
under it, are dropped.

Observed with Hydra 1.4.0rc3, with
`opt: Opt = field(default_factory=lambda: Opt(lr=0.1))` and class defaults
of `lr=5e-05` and `wd=0.0`, and a preset `opt/preset.yaml` that sets only
`wd: 0.1`:

| Case | Hydra | nematocyte |
| --- | --- | --- |
| Nothing else | `lr=0.1` | same |
| `opt.wd=0.5` on the command line | `lr=0.1` | same |
| The primary config sets `opt.wd` | `lr=0.1` | same |
| `opt=preset` or `+opt=preset`, or `- opt: preset` after the structured config in the defaults list | `lr=0.1`, `wd=0.1` | `lr=5e-05`, the class default, and `wd=0.1` |
| `- opt: preset` before the structured config in the defaults list | `lr=0.1`, `wd=0.0`: the structured config is merged on top, and the preset is lost | `opt: preset` under `_defaults_`, whose order has no meaning: `lr=5e-05`, `wd=0.1` |

The last two rows are differences. In Hydra a preset is a mapping merged
into what is there, in the order of the defaults list, and the structured
config holds every field of `opt`, from the default instance.

For the deserializer this means that a node is not always built from the
class alone. Unless a config is selected for the field, a key missing from
the config takes its value from the field's default instance, not from the
class definition.

### A config for a group with one option

If a group has only one option, a file in its directory extends that option
without `_self_`, whether the group is optional or not. With
`ema: Annotated[EmaCfg, Tag("some")] | None`, this is a complete config,
which `ema=fast` selects:

```yaml
# configs/ema/fast.yaml
decay: 0.5
```

There is nothing to choose: the file is selected by its name, and there is
only one class that it can be for, as for a preset of a plain subconfig. So
the presets of a plain subconfig stay valid when it becomes a group with one
option, for example to make it optional.

If a second option is added to the group, such a file is an error that names
the file and lists the options, as for any group with several options; it is
never taken for the first option. The validator reports every file that this
concerns. A file that names the option in `_self_`, or that is in the
directory of the option, stays valid.

This is only about what a config extends. It does not switch the group on:
that still takes a selection ([above](#switching-a-group-on)).

## Decided

### Details of declaring a group

- A union that mixes a dataclass with something else, such as `Sub | int`,
  is an error. A union with a dataclass in it is a group, and all of its
  members have to be named dataclasses.
- A union of two or more options needs exactly one `Discriminator`, and it
  has to be `nematocyte.pick`. Without one, pydantic would guess the member
  from the fields of the node, and a node of `Fcn` could be built as a
  `Cnn`. A missing or different discriminator is an error that names the
  field.
- A single `Annotated[X, Tag("x")]` is a group with one option. It needs no
  `Discriminator`, since there is nothing to choose; one is allowed.
- A class can be in a group only once, except in a group of tuples, where
  the name is not tied to the class.
- Every option needs a name of its own. For TypedDicts, a name that is used
  twice is an error. For dataclasses it is not noticed: pydantic keeps only
  the last member with that `Tag`, and the others are not in its core schema.
  In the same way, only the last `Tag` of a member with several counts.
- No option can have a field whose name is an option of the same group,
  since the directory with that name would be both the option's and the
  field's
  ([composition.md](composition.md#the-configs-of-a-group-can-be-grouped-by-option)).
- An option name, the string in the `Tag`, starts with a letter or an
  underscore, followed by letters, digits, `_` or `-`, so that it can be
  typed unquoted. A name that starts and ends with an underscore, such as
  `_some_`, is an error: those are reserved for nematocyte
  ([deserializer.md](deserializer.md#reserved-names)). `_some` and `some_`
  are allowed.
- The default of a plain dataclass field has to be an instance of exactly
  the declared class; an instance of a subclass is an error, since the node
  is built as the declared class. The default of a group field has to be an
  instance of exactly one of the option classes.

### TypedDicts as options

The options of a group can be TypedDicts
([deserializer.md](deserializer.md#typeddict-configs)). A dict does not
know its class, so a TypedDict that is an option names itself, in the key
`_option_`, and nematocyte fills it in:

```python
class BatchNorm(TypedDict):
    _option_: Literal["BN"]
    momentum: NotRequired[float]


class LayerNorm(TypedDict):
    _option_: Literal["LN"]
    eps: NotRequired[float]


@dataclass
class Model:
    norm: Annotated[BatchNorm | LayerNorm, Discriminator("_option_")] = field(
        default_factory=lambda: LayerNorm(_option_="LN")
    )
```

`model.norm=BN model.norm.momentum=0.2` gives
`{"_option_": "BN", "momentum": 0.2}`, and the program tells the options
apart by that key, which type checkers use to narrow the union:
`match norm: case {"_option_": "BN"}: ...`.

- The key is a `Literal` of one string, which is the option name and follows
  the rules for one. It cannot be `NotRequired`; `ReadOnly` is allowed.
- In the built dict, `_option_` is the first key, as it is in the output of
  `run_config()` for a dataclass option.
- A `Tag` is not used for a TypedDict; it is an error there. A union of two
  or more TypedDicts has pydantic's own `Discriminator("_option_")`, which
  reads the key; without it, the union is an error that names the field.
- A TypedDict in a group without the key is an error. A single TypedDict
  with the key, as the type of a field, is a group with one option, like a
  single `Annotated[X, Tag("x")]`; one without the key is a plain
  subconfig. The root cannot have the key.
- `_option_` is not a config key. A config file or an override cannot set
  it; the option is selected as for any group, and a file in the group's
  directory gets the name of the option its `_self_` chain ends at.
- A group's options are either all dataclasses or all TypedDicts. A mix is
  an error.
- A group field of TypedDicts can have a default in the class, a dict that
  names its option in `_option_`:
  `field(default_factory=lambda: LayerNorm(_option_="LN"))`. That option is
  used when nothing selects one, and the other keys of the dict are the
  default instance ([Defaults](#defaults)): they apply until an option is
  named. A default without the key, or with a name that is not an option,
  is an error. On Python 3.15 the dict can be a `frozendict`, without
  `default_factory`; that is experimental
  ([deserializer.md](deserializer.md#experimental-a-frozendict-as-the-default-of-a-typeddict-field)).

### Tuples as options

A TypedDict is a good way to declare the keyword arguments of a function or
a class. With `_option_` in it, as [above](#typeddicts-as-options), it
cannot be passed on with `**`: type checkers complain about the extra
argument. So an option can also be a tuple of its name and a TypedDict:

```python
class BatchNormKwargs(TypedDict):
    eps: NotRequired[float]
    momentum: NotRequired[float]


class LayerNormKwargs(TypedDict):
    eps: NotRequired[float]


type NormType = (
    tuple[Literal["BN"], BatchNormKwargs] | tuple[Literal["LN"], LayerNormKwargs] | None
)


@dataclass
class Model:
    norm: NormType = field(default_factory=lambda: ("LN", LayerNormKwargs()))
```

`model.norm=BN model.norm.momentum=0.2` gives `("BN", {"momentum": 0.2})`.
The name narrows the union for type checkers, and the dict has only the
keyword arguments:

```python
match norm:
    case ("BN", kwargs):
        return nn.BatchNorm1d(num_features, **kwargs)
    case ("LN", kwargs):
        return nn.LayerNorm(num_features, **kwargs)
    case None:
        return None
```

- **The rule.** A union whose members are all
  `tuple[Literal["name"], SomeTypedDict]`, with or without `| None`, is a
  group. A member can be an alias for such a union. If one member is
  anything else, such as `int`, a tuple with a dataclass or a
  `dict[str, float]` in it, or one with a `Literal` of two strings, the
  field is a value, as any other union is.
- **It works as any group does**: in config files, on the command line and in
  `--help`. The fields of the option are directly under the group, without
  a level for the tuple. `configs/model/norm/slow_bn.yaml` is

  ```yaml
  _defaults_:
    _self_: BN

  momentum: 0.01
  ```

- No `Tag` and no `Discriminator` is needed: only the tuple with the right
  name fits, so pydantic finds it without help.
- A single `tuple[Literal["name"], SomeTypedDict]` as the type of a field is
  a group with one option, as for the other spellings, and can be optional
  as well.
- The names follow the rules for option names, and each is used once. Two
  options can have the same TypedDict, for example one without keys.
- A TypedDict in the tuple with the key `_option_` is an error, since it
  would name the option twice.
- The default is a tuple of the name of an option and a dict, which is the
  default instance ([Defaults](#defaults)). Anything else is an error that
  names the field and the options.
- The tuple is not a value: `'model.norm=[BN,{momentum:0.2}]'`, or such a
  list among the values of a file, is an error that shows how to select the
  option instead.
- **In JSON, the group is a list**, `["BN", {"momentum": 0.2}]`, in what
  `run_config()` returns and in `config.json`
  ([api.md](api.md#the-config-of-a-run-as-plain-dicts)). There is no
  `_option_`: the dict that is logged has the same structure as the config
  object, and pydantic can read `config.json` without nematocyte. W&B shows
  the list, but a filter for one option has to be
  `model.norm CONTAINS BN`, which also finds runs where another value under
  `model.norm` has the text "BN" in it.
- **An error is only about the selected option.** If a value does not fit,
  pydantic reports the errors of every tuple in the union. nematocyte leaves
  out those of a tuple whose name does not fit.
- **pydantic tries every tuple**, also after the name did not fit. If a
  TypedDict holds a dataclass, its `__post_init__` can run although another
  option is selected, if the values fit both. A `ValueError` from it has no
  effect, but any other exception stops the validation. pydantic's
  `FailFast` prevents this:
  `Annotated[tuple[Literal["a"], A], FailFast()]`.

#### Not decided yet

`run_config()` could get an argument that gives a group of tuples as a dict,
such as `{"_tuple_option_": "BN", "momentum": 0.2}`, for tools that filter by
keys. The name would differ from `_option_`, so that the dict can be turned
back into the tuple without the config classes.

## No tagging

No tagging strategy is needed. In Hydra the choice of class never lives in the
data: it lives in the defaults list (`- model: cnn`), in a group file's
inheritance chain (`celeba_male_smiling_small` -> `celeba_male_smiling` ->
`celeba` -> `CelebADataModule`), or in a CLI override (`model=cnn`). All of
these are resolved during composition, so by the time values are validated
the composer holds a concrete class for every group node. Structuring never
has to guess which member of a union a dict belongs to.

Two things follow:

- The same group can appear at several paths with different choices
  (`encoder: Model`, `decoder: Model`); the choice is keyed by path, not by
  type. Tested with both cattrs and pydantic.
- The `_option_` key of a TypedDict option, the name in a tuple, and the
  `Tag` of a dataclass option, are not tags in this sense. nematocyte attaches the option to the
  data it hands to pydantic, after composition chose it, and pydantic's
  union reads it there. It is never read from a config file.
- Because the data carries no tag, a dumped config is not self-describing.
  Whatever is written out for reproducibility has to record the choices next
  to the values, e.g. in `_defaults_`, so that it can be loaded again.
  The dict for logging records each choice under the key `_option_`, or in
  front of the fields for a group of tuples ([api.md](api.md)).

How the chosen class is then handed to the validator is covered in
[deserializer.md](deserializer.md).

## No `_target_`

In Hydra a config can name a class or function by its import path under the
key `_target_`, and `hydra.utils.instantiate` calls it with the other keys
as arguments. nematocyte does not implement this.

The class of every node comes from the schema: the type of the field, or
the option of a group that is selected by name. A config file can name a
class only as the value of a field whose type allows it.

### A field that names a class

A program that wants to name a class in its config uses pydantic's
[`ImportString`](https://docs.pydantic.dev/latest/api/types/#pydantic.types.ImportString),
as `opt.optimizer_cls` does in the example:

```python
from pydantic import ImportString
from torch.optim import Optimizer


@dataclass
class OptimizerCfg:
    optimizer_cls: ImportString[type[Optimizer]] = field(  # ty: ignore[invalid-assignment]
        default="torch.optim.AdamW",
        doc="Import path of the optimizer class.",
    )
```

The config holds the import path, as in
`opt.optimizer_cls=torch.optim.SGD`, and the field of the config object
holds the class. nematocyte only builds the config object with the class; it
does not call it. This differs from `_target_` in that the config class
decides which field can name a class, and which base class it must have.

Compared with a `str` field and an import in the program:

- A path that cannot be imported is an error when the config is composed,
  also in the [`Validator`](validation.md). The error names the key and
  where the value was set.
- A class that is not a subclass of `Optimizer` is an error too.
- `run_config()` and the saved `config.json` still hold the import path, and
  `from_run_config` imports the class again.

What to know when using it:

- The default has to be the import path. The class itself, as in
  `optimizer_cls: ImportString[type[Optimizer]] = AdamW`, is an error when
  the config is composed, because JSON has no form for a class.
- Type checkers see the type of the field as `type[Optimizer]`, so they
  reject the string as a default, and the line needs a comment that turns
  the error off. The comment above is the one for ty. A field without a
  default, or with the default `None`, needs no comment.
- The default is imported only when nematocyte builds the config object. An
  `OptimizerCfg()` that the program or a test creates itself holds the string
  `"torch.optim.AdamW"`.
- Composing the config imports the module that the path names. This takes as
  long as that import, runs the code at the top level of the module, and
  needs the package to be installed, also where the config is only checked.
