# Deserializer

How the composed config tree becomes dataclass instances.

## Replacing OmegaConf: cattrs or pydantic?

### Conclusion

Use **pydantic**, and hand it the whole tree in one call. nematocyte itself
owns the config tree (plain `dict`/`list` until the very end) and the choice
of the option of every group, which it attaches to the tree for pydantic to
read.

Neither library replaces OmegaConf on its own. OmegaConf is three things: a
mergeable tree, an interpolation engine, and a type validator. cattrs and
pydantic only cover the third. The first two are small and have to be written
either way (see [interpolation.md](interpolation.md) for the second), so the
choice comes down to which library is the better last step: "turn this fully
merged, fully resolved raw tree into dataclass instances, or tell the user
what is wrong with it".

Both can do that for every type used in `hydra-example`. pydantic wins because
its defaults are already what a config library wants, whereas cattrs has to be
corrected first. cattrs wins on one point, external customisation, and that
point has a workable answer in pydantic.

### What was tested

Throwaway prototypes against a torch-free copy of the `hydra-example`
dataclasses, with cattrs 26.2.1 and pydantic 2.14.3 on Python 3.12. Everything
in the table was observed, not taken from documentation.

| Requirement | cattrs | pydantic |
| --- | --- | --- |
| Unmodified stdlib dataclasses: `kw_only`, `_: KW_ONLY`, `frozen`, `slots`, inheritance, ABCs, `default_factory`, `Path`, `X \| None`, `dict[int, int]`, PEP 695 `type A = Literal[...]` | Works | Works through `TypeAdapter`; the classes are not touched and the results are ordinary instances |
| `__post_init__` checks | Run. The message is replaced by "invalid value" unless a custom error formatter is supplied | Run. Reported with path and the original message |
| `InitVar` fields | Not supported (rejected as an unknown key) | Supported |
| Scalar coercion out of the box | Unsafe: `1.5` becomes `1` for `int`, `"false"` becomes `True`, `None` becomes `"None"`, `"abc"` becomes `["a", "b", "c"]` for `list[str]`. Every primitive hook has to be replaced (about 30 lines) | Lax mode is close to ideal: `1.5` is rejected for `int`, `"false"` is `False`, `123` is rejected for `str`, and `"1e-3"` is accepted for `float` (so the `1.e-3` workaround for YAML 1.1 goes away). Warts: `True` is accepted as `1`, `"123"` as `123` |
| Unions of plain values: `int \| str`, `int \| list[int]`, `float \| Literal["auto"]` | Unsupported until `configure_union_passthrough` is applied; then values pass through on an `isinstance` match with no coercion, and errors are confusing | Work, with one error line per union member |
| Unknown keys | `Converter(forbid_extra_keys=True)` | `validate_python(..., extra="forbid")`, per call, pydantic 2.12 or later; applies to nested dataclasses too. `TypeAdapter(config=...)` is refused for dataclasses |
| Error reporting | All errors collected, with paths. Wording is generic ("invalid value for type, expected int") and needs a custom formatter | All errors collected, with paths, specific wording and the offending input |
| Value constraints, e.g. `Annotated[float, Field(ge=0, le=1)]` | Ignored | Enforced |
| Picking the concrete class for a field typed as an abstract base | One hook on the converter. The composer hands over a `dict` subclass that carries the chosen class; single pass, error paths intact, works at any depth | No external hook. Either the node is instantiated first and passed in as an instance (accepted for a base-typed field; an instance of the wrong class is rejected), or the field is typed as a tagged union with a callable `Discriminator`, which can read the choice from a `dict` subclass; single pass, error paths intact, with the tag in them |
| Changing how a type is handled without editing user code (enum by name, `torch.device`, ...) | Yes: hooks live on the converter and also apply inside containers | No: behaviour is attached to annotations or class config. An unknown class inside a dataclass is a schema error; `arbitrary_types_allowed` can only be passed for non-dataclass adapters and then only does an `isinstance` check |
| Enums | By value only | By value only |
| Dumping to a plain dict (for logging) | **Silently drops subclass fields** of a base-typed field unless a hook dispatches on the runtime type | **Silently drops subclass fields** unless `serialize_as_any=True` |
| JSON schema | None | Generated, including for stdlib dataclasses |
| Footprint | Pure Python, 0.6 MB including attrs. Import 48 ms; first use of 4 classes 1 ms | Compiled core, 6.5 MB. Import about 90 ms; building 4 adapters 27 ms |

Validation uses pydantic's **strict mode on JSON input**: the tree is
dumped as JSON and validated with `validate_json(text, strict=True)`; see
[Strict validation through JSON](#strict-validation-through-json). Strict
mode on Python input (`validate_python(value, strict=True)`) is not usable:
it rejects `str` for `Path`, `list` for `tuple` and `set`, a value for its
enum member, and `dict` for a dataclass. YAML can produce none of the types
it insists on. Lax mode, which nematocyte used before, accepts too much:
`true` for an `int`, `"123"` for an `int`, `1.0` for an `int`.

### Why pydantic

- **Coercion is right by default.** With cattrs we would write and maintain
  the rules for every primitive, and the union story on top of that.
- **Error messages are the product.** For a config library, most of the
  perceived usability is what happens on a typo. pydantic's messages need
  light relabelling; cattrs's need to be written.
- **Constraints in the type** (`Annotated[float, Field(ge=0, le=1)]`) remove a
  lot of `__post_init__` boilerplate, and still work with plain dataclasses.
- **JSON schema** opens the door to editor completion for the YAML files,
  which Hydra cannot offer. It is not used to validate them; see
  [validation.md](validation.md).
- **`InitVar` works**, which matters if the library is meant to feel like
  "just dataclasses".

### What pydantic cannot do, and how to live with it

pydantic has no converter object that nematocyte could own and customise. Two
consequences:

1. **Config groups cannot be resolved by nematocyte inside pydantic.** There
   is no way to say "at path `model`, build a `SimpleCNNFactory`" without
   annotating the user's classes. So the user's annotation does it: each
   option of a group has an `Option` ([unions.md](unions.md)), and
   nematocyte hands over the name that composition chose together with the
   fields; see [Handing over the option](#handing-over-the-option).
2. **Per-type behaviour cannot be changed globally**, e.g. accepting enum
   members by name as Hydra does, or converting a string to `torch.device`.
   A type that pydantic cannot read is an error in the schema; a value made
   from the config, such as a `torch.device`, belongs in a property of the
   class (as `Config.device` in the example).

With that, the whole tree goes to pydantic in one call:

```text
build(cls, node):
    data = node in JSON form, each node of a group as [option, fields],
           or with its option in `_option_` for a group of TypedDicts
    validator = the validator of cls, in which unknown keys are an error
    instance = validator.validate_json(json.dumps(data), strict=True)
        # checks every value and runs every constructor and __post_init__
    on errors: map each location back to its node and field, skipping the
               tag of a group and the errors of options that are not selected,
               and report it with where the value was set
    check the defaults that nothing set, each against its field alone
```

A field without a default has to be given a value, and a missing one is
reported with its path. Hydra's marker for a mandatory value, `???`, is not
implemented: a dataclass field without a default already says the same. In
a config file, `???` is an ordinary string.

nematocyte still walks the tree: to hand it over, to map pydantic's errors
back to the file or override that set a value and to the doc of the field,
and for the checks pydantic does not make. The same schema traversal is
needed anyway for `--help`, for checking that a CLI override names a real
key, and for interpolation ([interpolation.md](interpolation.md)).

Costs of this approach, to be aware of:

- A key missing from the config does not always fall back to the class
  default. Unless an option of a group is named for the field, the value
  comes from the field's default instance (see
  [unions.md](unions.md#defaults)). nematocyte fills in every value before
  the tree goes to pydantic.
- Group fields are only recognised as direct fields of a dataclass, not
  nested inside `list[...]` or `dict[...]`. Hydra has the same limitation.
  For a union of dataclasses there, see
  [unions.md](unions.md#unions-of-dataclasses-inside-a-value).
- Enum by name needs a validator in the annotation, such as pydantic's
  `BeforeValidator`. Using `Literal` or `StrEnum` avoids the problem.
- A bool is rejected for a number, as OmegaConf does, and so are `1.0` for
  an `int` and `"false"` for a `bool`. Where the type allows a bool
  (`int | bool`, `Any`), it stays a bool. See
  [Strict validation through JSON](#strict-validation-through-json).
- Every value has to have a JSON form. A value that a config file cannot
  hold, such as a `torch.device`, belongs in a field with `init=False` or in
  a property.
- pydantic runs the constructors as it validates, so they cannot be
  skipped ([validation.md](validation.md#skipping-the-constructors)).
- A float or a bool is rejected for a `str` field, in config files and on
  the command line alike, and has to be quoted. An int is converted to text
  for a field typed `str` or `str | None`; see
  [cli.md](cli.md#values-are-typed-by-the-grammar-as-in-a-yaml-file).

nematocyte used to call pydantic once per field instead; see
[Rejected ideas](#validating-each-field-on-its-own).

### When cattrs would be the better choice

If a small pure-Python dependency matters more than error quality, or if
user-registered converters for arbitrary types turn out to be a central
feature. The cattrs route is entirely viable: about 30 lines of strict
primitive hooks, one hook for group bases, one custom error formatter, and one
unstructure hook. Its group handling is more elegant than anything pydantic
allows. It loses on constraints, JSON schema, `InitVar`, and the amount of
validation behaviour we would own.

## Decided

### Details of building

- The whole tree is dumped as JSON and validated in one call to
  `validate_json(text, strict=True)`, on a validator for the root class that
  nematocyte makes from pydantic's core schema ([below](#unknown-keys)).
  pydantic runs every constructor, and with it every
  `__post_init__`, as part of it. What strict mode accepts is in
  [Strict validation through JSON](#strict-validation-through-json).
- Default values are validated by pydantic as well. Every value goes through
  one path: the resolved tree in JSON form, then pydantic, which calls the
  constructor. A value that nothing set is the default, converted to JSON
  form (`Path` to `str` and so on) and validated like any other. This is
  what lets a job build its config from the resolved tree alone
  ([multirun.md](multirun.md)), and `from_run_config` rebuild the config
  object of a run from its saved `config.json`
  ([api.md](api.md#reading-the-config-of-a-run-back)). It also makes a
  single run behave exactly like a job. A sloppy default such as
  `size: int = None` is therefore an error, which pydantic itself would let
  through; OmegaConf rejects it too.
- A default that loses its type in JSON form is an error. Where the type
  of the field does not say what to build from the JSON form, pydantic
  keeps it as it is: under `Any` or `object`, also inside `list[Any]` or
  `dict[str, Any]`, and in a union with a member that takes the JSON form,
  such as `Color | str`. A default `Path("/tmp")`, `Color.RED`, `Adam()`
  or `date(2026, 1, 1)` would silently become `'/tmp'`, `'red'`,
  `{'lr': 0.1}` or `'2026-01-01'`. Building every value from its JSON form is what makes a
  single run, a job of a multirun and `from_run_config` agree; this error
  keeps that from changing a default without a word. The error names the
  field, the class, the default and what it becomes. A default that
  pydantic validates to the same result from both forms is fine. Both
  forms are validated against the type of the field alone, so a
  constructor that changes the field later, such as a `__post_init__` that
  resolves a path, does not count.

  | Field | Default | Result |
  | --- | --- | --- |
  | `Any` | `Color.RED`, `Path("/tmp")`, `Adam()` | Error |
  | `list[Any]` | `[Path("/tmp")]` | Error |
  | `Any` | `date(2026, 1, 1)` | Error |
  | `Color \| str` | `Color.RED` | Error |
  | `Level \| int` | `Level.LOW` (an `IntEnum`) | Error |
  | `Path \| str` | `Path("/tmp")` | Unchanged: strict mode builds the `Path` |
  | `Any` | `(1, 2)`, `{1, 2}` | `[1, 2]` |
  | `Sequence[int]` | `(1, 2)` | `[1, 2]` |
  | `Color`, `Path`, `list[Adam]`, `date` | `Color.RED`, `Path("/tmp")`, `[Adam()]`, `date(2026, 1, 1)` | Unchanged |
  | `float` | `1` | `1.0`, as pydantic converts the default itself |

  A tuple, list, set and frozenset count as the same, as do a dict and a
  frozendict, since a config file cannot tell them apart: a tuple default
  for `Sequence[int]`, a common way to avoid `default_factory`, stays
  allowed and arrives as a list. Only a default that nothing sets is
  checked; a value from a file or an override is what that source says.
  The rule is not limited to `Any`, because which unions lose the type
  depends on how pydantic matches their members, which the annotation does
  not show.

  A default that the conversion to JSON form changes only in the kinds of
  its containers and the order of a set is not checked. Only an enum
  member, a path, a date, a datetime, a time, a dataclass instance and a
  subclass of a container, such as a `NamedTuple`, are converted; any other
  value, such as a `str`, an `int` or `None`, goes into both forms
  unchanged, inside lists, tuples, sets, frozensets, dicts and frozendicts. Validating the field
  twice on its own, once for each form, and comparing the results would be
  wasted on almost every default. The price is a contrived union, where
  the kind of container changes which member pydantic picks:
  `list[Path] | set[str]` with the default `{"x"}` builds `{"x"}` from the
  default but `[Path("x")]` from its JSON form, and the field arrives as
  `[Path("x")]` without an error. The exception is a field whose type has a
  TypedDict with an alias in it: its default is always checked, because the
  name of a key means something else in the two forms
  ([below](#aliases)).
- A date, a datetime and a time are written in JSON as their ISO strings,
  with `isoformat()`, whether they come from a default or from YAML, where
  an unquoted `2026-11-16` is a `date`. A `date` field gets its date back;
  under `Any`, a date from YAML arrives as the string `'2026-11-16'`, as it
  does from JSON5, and a `str` field accepts it. A value from a file or an
  override is converted when it is set, so interpolation and `--cfg` see
  the ISO string as well. A date as a key, such as `2026-11-16: first`,
  becomes its ISO string too.
- A value that has no JSON form is an error that names the field, the
  class, the value and where it was set, with the part of the value at
  fault: an object such as a `Decimal` or a `torch.device` as a default,
  `bytes` from YAML's `!!binary`, or a key that JSON cannot have, such as
  the tuple from a YAML complex key. A value made from the config belongs
  in a field with `init=False`, set in `__post_init__`, or in a property.
- An `InitVar` is not kept on an instance, so under a default instance its
  value falls back to the default in the class.
- `init=False` fields are not config keys. They cannot be set, and
  `run_config()` leaves them out, since a config file could not hold them.
- A field whose type pydantic cannot handle, such as `torch.device` or a
  sentinel from `typing_extensions`, is an error in the config class, which
  names the field. It could not be set from a config file anyway. It is
  found when the classes are checked, before any config file is read. A
  value made from the config, such as a `torch.device`, belongs in a
  property of the class.
- This includes a field with `init=False` that has a default: pydantic
  reads its type too, although it is not a config key. Without a default,
  pydantic leaves the field out, and `__post_init__` can set it.
- The pydantic config of a class (`__pydantic_config__`, or
  `pydantic.with_config`) applies to its fields, also in the check for a
  default that loses its type, except for `strict`, which the call sets.
  With `arbitrary_types_allowed=True`, a field of any type is accepted by
  the schema, but its value has no JSON form, so a field of such a type
  that is a config key is an error when the config is built. The check for
  a default that loses its type skips a field whose type pydantic can only
  read with that setting.
- pydantic does not call a hand-written `__init__` of a config dataclass:
  it creates the instance, sets the fields and calls `__post_init__`. Work
  that has to run when the config is built belongs in `__post_init__`.
- A `ValueError` or an `AssertionError` from a constructor is reported with
  the path and the class of its node, next to the other errors in the tree.
  pydantic passes any other exception on: it stops the validation, and is
  reported with its type and message, but without its path and without the
  other errors.
- An invalid value names the class and the type of the field in its error,
  next to the doc: `Field: Opt.lr (float). Learning rate.`

### Handing over the option

pydantic and `config.json` have different forms for a group of dataclasses or
of tuples. For one of dataclasses:

| | Form |
| --- | --- |
| `run_config()` and `config.json` | `{"_tag_": "fcn", "num_hidden": 1}` |
| What pydantic reads | `["fcn", {"num_hidden": 1}]` |
| The config object | `Fcn(num_hidden=1)` |

`Annotated[Fcn, Option("fcn")]` is a `tuple[Literal["fcn"], Fcn]` to
pydantic, with a function after it that keeps only the second item:

```python
pair = core_schema.tuple_schema(
    [core_schema.literal_schema([self.name]), handler(source)], fail_fast=True
)
return core_schema.no_info_after_validator_function(lambda pair: pair[1], pair)
```

- **The class gets its own fields and nothing else.** So unknown keys can be
  an error ([below](#unknown-keys)), and the class can have any pydantic
  config.
- **The function runs after the validation**, so everything in the tuple is
  still validated as JSON in strict mode. A function that runs before it, to
  take the name out of a dict, would turn the JSON into Python input
  ([below](#picking-the-option-without-a-key-in-the-data)).
- **No other option is looked at.** With `fail_fast`, pydantic stops at a name
  that does not fit, and no constructor of another option runs.
- **The form of `config.json` is for people and for tools such as W&B**, where
  `model._tag_` and `model.num_hidden` are keys that a run can be found by.
  The list would have no keys.
- **One form is turned into the other without the config classes**, by
  looking only for the key `_tag_`. `nematocyte.for_pydantic` does this, also
  for a part of a config
  ([api.md](api.md#reading-a-saved-config-with-pydantic)). This is why
  dataclasses do not share the key `_option_` with TypedDicts, where the key
  has to stay in the dict.

A group of tuples has the same form as this in `config.json` and for pydantic,
and is a tuple in the config object. A group of TypedDicts is one and the same
dict in all three.

`from_run_config` and the start of a job hand the saved config to pydantic in
this way. Only if that fails is the tree of nodes built from it, to find out
what to say about the error, and to read what pydantic alone does not, such as
an int for a text field.

### Reading the config classes from pydantic

nematocyte does not read the annotations of a config class. What it knows
about the fields, which are their names, aliases, types, defaults, docs and
groups, is from the core schema that pydantic makes for the class
(`TypeAdapter(Config).core_schema`). So nematocyte and pydantic cannot
disagree about what a field is, and features of pydantic such as
[aliases](#aliases) and generic classes need little code.

- **The format is not stable by any promise of pydantic, so it is read
  strictly.** Only `_core.py` knows the format. A type that is not known, or
  a key that is not known in a part that nematocyte interprets, is a
  `SchemaError` that names the version of pydantic. A new version of
  pydantic can therefore break nematocyte, but with an error, and not with a
  wrong config.
- **What is optional is checked too.** A doc, an alias, an `Option` or a default
  that pydantic keeps in another place would only seem not to be there, and
  a group of tuples would seem to be a value.
  So the first time that a class is read, nematocyte reads a small class of
  its own whose fields are known, and it is an error if anything is missing.
- **A program can turn off both checks**, with
  `nematocyte.set_global(check_pydantic_format=False)`
  ([api.md](api.md#settings-for-the-whole-process)), to run with a new version of
  pydantic before there is a version of nematocyte for it. Then the small
  class is not read, a key that is not known is ignored, and a type that is
  not known is a value, which only pydantic looks into. What nematocyte
  cannot do without is still an error, such as the fields of a class. pydantic
  checks the values as always, but what nematocyte does not find is missing
  without a word, such as a doc in `--help`. The errors of both checks name
  the call.
- CI tests the lowest version of pydantic that is allowed, the locked one,
  and the latest prerelease, also once a week.
- **The fields of a class depend on where it is used.** `Box[int]` and
  `Box[str]` are the same class with other fields, and a class without a
  pydantic config of its own takes that of the class around it, such as an
  `alias_generator`. So the fields of a subconfig are read from the core
  schema of the root, and not from one of its own.
- **The annotations are read only for an error.** There is no core schema for
  a class that pydantic cannot read, and the error of pydantic does not name
  the field. nematocyte then goes through the annotations to find it, for the
  text of the error only.
- **The text of an error of pydantic is never parsed or cut.** It is shown in
  full or not at all, since its wording can change in any release. What
  nematocyte needs to know about an error is from its structured parts, the
  `type`, `loc` and `ctx`, or from the annotations. If a text is not good
  enough to show, such as the one for a union of dataclasses with a
  `Discriminator`, which has a whole core schema in it, nematocyte finds the
  cause itself and writes its own message.
- A `default_factory` that takes the other fields, as in
  `Field(default_factory=lambda data: ...)`, is an error in the schema: the
  values are not known when the defaults are read.

### Aliases

A field can have another name in the config than in Python, with pydantic's
`Field(alias=...)`:

```python
@dataclass
class Config:
    learning_rate: Annotated[float, Field(alias="lr")]
```

- **The alias is the key**, wherever a key is written or shown: in config
  files, on the command line (`lr=0.1`), in `${lr}`, in `--help` and `--cfg`,
  in `run_config()` and `config.json`, and as the name of the directory for
  the named configs of a subconfig or a group. The name of the field is not a
  key: `learning_rate=0.1` is an error that lists `lr`.
- In Python, the field keeps its name: `config.learning_rate`. For a
  TypedDict, the key of the built dict is the name too,
  `config["learning_rate"]`, as pydantic does it. A default instance is
  written in Python, so it has the names: `Opt(learning_rate=0.1)`.
- An error names the key, and the field next to its type:
  `Field: Config.learning_rate (float)`.
- `Field(validation_alias=...)` and an `alias_generator` in the pydantic
  config work as well. A `serialization_alias` has no effect.
- With `validate_by_alias=False` in the pydantic config, the name is the key.
  With only `validate_by_name=True`, where pydantic accepts both, the alias is
  the key, and the name is not one: a field has one key.
- `AliasChoices` and `AliasPath` are errors in the schema, for the same
  reason.
- An alias has to differ from the keys of the other fields, and cannot be a
  [reserved name](#reserved-names). A name that is reserved can be the name of
  a field with an alias.
- An alias that is not a name, such as `my-key`, can be used in a config file,
  but not as a key on the command line or in a reference, whose grammars
  do not have it.
- **A TypedDict inside a value**, such as an item of `list[Opt]`, takes its
  aliases in a config file. A default is written with the names of the keys,
  but it is read as a config file is, where `learning_rate` is an unknown
  key, which pydantic ignores. If the value of the key gets lost that way,
  it is an error, found by the check for a default that loses its type: for
  the default itself, that check lets pydantic accept the names as well
  (`by_name=True`). The error says that the name cannot be used, and not that
  a type is lost, if nothing is lost when the names are accepted in the JSON
  form as well. A dict that pydantic does not read as that TypedDict,
  such as one for the `dict[str, float]` in `dict[str, float] | list[Opt]`,
  can have any key. A dataclass inside a value can have aliases also in a
  default.

### Strict validation through JSON

pydantic's strict mode behaves differently on JSON input:
`validate_json(json.dumps(value), strict=True)`. JSON has no paths, tuples or
enums, so in this mode pydantic allows exactly the conversions that strict
mode on Python input refuses, and still rejects everything else. nematocyte
validates the tree this way.

| Value | Lax | Strict, JSON input |
| --- | --- | --- |
| `True` for `int` or `float` | accepted as `1` | rejected |
| `"123"` for `int` | accepted | rejected |
| `1.0` for `int` | accepted | rejected |
| `"false"` or `0` for `bool` | accepted | rejected |
| `1` for `float` | accepted | accepted |
| `"1e-3"` for `float` | accepted | rejected |
| `str` for `Path`, `list` for `tuple`/`set`, value for enum | accepted | accepted |
| Unions, `Literal`, `dict[int, int]`, `dict[str, Any]` | accepted | accepted |

These are cleaner rules than lax mode, closer to OmegaConf's, and they
reject `seed: true` without a special case. A config that is run and a
config that is read back from the `config.json` of a run go through the
same JSON, so they cannot differ.

This was rejected at first, because every value takes a round trip through
`json.dumps` just to reach the validator, and a YAML parser gives values
that JSON does not have. It is used for its rules, which pydantic offers in
no other way; [pydantic#11154](https://github.com/pydantic/pydantic/issues/11154)
might make the round trip unnecessary one day. Dates are written as ISO strings, and any
other value without a JSON form is an error
([Details of building](#details-of-building)). Since config files are read
as YAML 1.2 ([composition.md](composition.md)), `lr: 1e-3` is a float, and
the rejection of the string `"1e-3"` does not matter in a config file.

### Unknown keys

- Composition rejects a key that is not a field of a config class, in a
  config file, an override, a key of `_defaults_` and the dict given to
  `from_run_config`, with the file or override and a suggestion
  ([composition.md](composition.md)). This covers every node of the tree.
- Composition does not look into a value, such as an item of `list[Point]`.
  There, pydantic reports an unknown key, with the field, the item and where
  the value was set.
- **A class inside a value can say what happens to unknown keys.** What it
  says for itself takes precedence over the default:

  | The class has | An unknown key |
  | --- | --- |
  | Nothing, or `closed=False` | Is an error |
  | `extra="forbid"`, or a TypedDict with `closed=True` | Is an error |
  | A TypedDict with `extra_items=int` | Is kept, and has to be an int |
  | `extra="allow"` or `extra="ignore"` | Does what it does in pydantic |

  `extra` is the setting in the pydantic config of the class. pydantic gives
  the config of a class to the dataclasses and TypedDicts inside it that have
  no config of their own, so `extra` holds for them too.
- **For a subconfig or an option of a group, this has no effect**: an unknown
  key is always an error there, also in `from_run_config`, which compares the
  keys with the classes before it calls pydantic. Open TypedDicts are planned
  ([#72](https://github.com/tmke8/nematocyte/issues/72)).
- **How the default is changed.** pydantic ignores an unknown key unless the
  class says something, and has no setting to change only that
  ([below](#forbidding-unknown-keys-in-the-call)). So nematocyte copies the
  core schema of the root class, sets `extra_behavior` to `"forbid"` for each
  class that says nothing, and makes the validator from the copy. It does so
  with the argument `_use_prebuilt=False` of `SchemaValidator`; otherwise,
  pydantic would use the validator that a `BaseModel` or a dataclass of
  pydantic already has, and not the changed schema. Neither is documented by
  pydantic, so nematocyte checks both when it reads the first config class, as
  it checks the rest of the format
  ([above](#reading-the-config-classes-from-pydantic)).
- `_replace_` in an item of a list
  ([composition.md](composition.md#_replace_-true-replaces-instead-of-merging))
  is an unknown key too. Composition takes it out of the mappings of a value,
  but not out of the items of a list, where it is a key of the item. The list
  replaces what was there anyway.
- A default that gives a key of a TypedDict by its name, where the key has an
  alias, would be an unknown key to pydantic. The error says what is wrong
  instead ([Aliases](#aliases)).

Between the switch to JSON and version 0.7, an unknown key inside a value was
dropped without an error, unless its class had `extra="forbid"`. The option of
a dataclass was then in the data under `_option_`, next to the fields, and the
class had to ignore it. In version 0.7.0, it was an error for every class,
whatever the class said.

### Reserved names

A name that is reserved below the root starts and ends with an underscore,
so that it cannot get in the way of a field that a user would want to
write. A name that is reserved only at the root may go without.

| Name | Where it is reserved | Why |
| --- | --- | --- |
| `_defaults_` | Every config class | The key of every config file that says what the file builds on ([composition.md](composition.md)) |
| `_self_` | Every config class | A key in `_defaults_`, next to the names of fields |
| `_tag_` | Every config class, and every mapping in a value | The key that names the option of a group where the config object does not have it as a key: of a group of dataclasses or of tuples, in `run_config()` and `config.json`. One key is enough for both, since both become the same list for pydantic. Inside a value, it names the option of a dataclass in a union, such as an item of `list[Model]` ([unions.md](unions.md#unions-of-dataclasses-inside-a-value)). In a value whose type has no `Option` in it, such as `dict[str, Any]`, it is an error: turning the config into the form for pydantic would take the mapping for an option |
| `_option_` | Every config class | The key that names the option of a group, in a TypedDict option. Reserved on every class, not only on options: one rule is simpler, and it keeps the name free |
| `_doc_` | Every config class | The key of a config file that describes the file, for `--help` ([helptext.md](helptext.md#docs-of-config-files)) |
| `_replace_` | Every config class, and every mapping in a value | The key of a mapping for a TypedDict that replaces what was set before, instead of merging into it ([composition.md](composition.md#_replace_-true-replaces-instead-of-merging)). In a value, `true` changes nothing, since a dict is replaced anyway, and `false` merges the mapping one level into the dict that was there ([composition.md](composition.md#_replace_-false-merges-a-dict-one-level)). For a TypedDict, `false` changes nothing. Reserved on dataclasses too, so that it can be allowed there later |
| `run` | The root config class | nematocyte's run settings ([cli.md](cli.md)) |

- A field with a reserved name is an error that names the class and the
  field. A TypedDict option declares its option in its `_option_` key, and
  that key is not a field ([TypedDicts as options](unions.md#typeddicts-as-options)).
- `defaults`, Hydra's name for the key, is not reserved.
- For the name of an option, every name that starts and ends with an
  underscore is reserved, and not only those in the table. A name with a
  special meaning can then be added later, next to the names of options,
  without a clash with one in a program. For a field, only the names in the
  table are reserved, since the keys of a TypedDict can be those of an API
  that the program does not control.

### TypedDict configs

A config class can also be a `TypedDict`. Its keys are config keys, as the
fields of a dataclass are.

```python
class Opt(TypedDict):
    """The optimizer."""

    lr: float
    wd: NotRequired[float]
```

- A TypedDict can be used wherever a dataclass can: as the root, as a plain
  subconfig, or as an option of a group. Dataclasses and TypedDicts can be
  mixed in one tree, but not within a group. An option of a group names
  itself in a key `_option_`, not with an `Option`, or is named next to it in a
  tuple; see [unions.md](unions.md#typeddicts-as-options).
- `typing.TypedDict` and `typing_extensions.TypedDict` are both accepted;
  the second is a class of its own, which `typing.is_typeddict` does not
  recognise, and is needed for features such as `closed=True`.
- A TypedDict node is built as a plain `dict`. There is no constructor and
  no `__post_init__` to run.
- A key of a TypedDict has no default, unless it is given one with
  `Annotated[int, Field(default=3)]`. A `Required` key that nothing sets is an
  error ("a value is required"), as for a dataclass field without a
  default. A `NotRequired` key that nothing sets is left out of the dict,
  and `~KEY` on the command line leaves it out even if something set it
  ([cli.md](cli.md#key-leaves-out-an-optional-key-of-a-typeddict)). In a
  config file, `_replace_: true` in the mapping for the TypedDict drops
  every key that was set before
  ([composition.md](composition.md#_replace_-true-replaces-instead-of-merging)),
  and on the command line a dict for the TypedDict does the same
  ([cli.md](cli.md#a-dict-for-a-typeddict-replaces-it)).
  A key with a default can be left out in the same ways, and then has its
  default.
- `NotRequired` is only for values. A subconfig or a group cannot be
  `NotRequired`: leaving a whole subconfig out of the dict is not
  supported. A group that can be switched off is typed `X | None` instead,
  and is `None` when it is off. For a subconfig, that is a group with one
  option, `Annotated[X, Option("some")] | None`
  ([unions.md](unions.md#optional-groups)).
- pydantic reads `Required`, `NotRequired` and `ReadOnly`. `ReadOnly` has no
  effect: pydantic warns that it does not enforce it, and nematocyte
  silences that warning.
- A key gets its doc from `Field(description=...)`; see
  [helptext.md](helptext.md).
- The default of a dataclass field typed as a TypedDict is a dict, such as
  `field(default_factory=lambda: Opt(lr=0.1))`, or, as an experimental
  feature, a `frozendict`
  ([below](#experimental-a-frozendict-as-the-default-of-a-typeddict-field)).
  It is the default instance of the node ([unions.md](unions.md#defaults)):
  a key it leaves out is not set, so it is an error if the key is
  `Required` and has no default.
- A program whose TypedDicts have `Required` keys, or a group of TypedDicts,
  that no default fills in needs a primary config (`config_name`) or
  overrides to run.

### Experimental: a `frozendict` as the default of a TypedDict field

**This feature is experimental.** It can change or go away in any release,
without a deprecation period.

On Python 3.15, the default of a dataclass field typed as a TypedDict can be
a `frozendict` ([PEP 814](https://peps.python.org/pep-0814/)), written
without `default_factory`. A dataclass takes it, because the class of a
`frozendict` is hashable, while a `dict` is refused as a mutable default:

```python
@dataclass
class Config:
    opt: Opt = cast("Opt", frozendict(lr=0.1))
```

- No type checker accepts a `frozendict` where a TypedDict is declared, so
  the default is written with `cast`, which every checker understands.
  ty still warns about it (`disjoint-cast`), because a TypedDict is a
  `dict` at runtime and a `frozendict` is not one.
- A `frozendict` default works as a `dict` default does: it is the default
  instance of the node, a key it leaves out is not set, and the default of
  a group of TypedDicts names its option in `_option_`
  ([unions.md](unions.md#typeddicts-as-options)). Inside it, a `frozendict`
  can be the default of a nested TypedDict, or the value of a key, such as
  one typed `dict[str, float]`.
- The built node is a plain `dict`, as always, never a `frozendict`.
- Only `dict` and `frozendict` are accepted. Another mapping, such as a
  `MappingProxyType`, is still an error that names the field and the class.
- On Python 3.14 there is no `frozendict`, and nothing changes.

Why experimental: the typing of a frozen TypedDict is not settled. PEP 814
defers it, with `class TD(TypedDict, frozen=True)` and `Frozen[TD]` as the
spellings proposed so far. If the typing spec adds one, nematocyte will
require it, so that the default can be written without `cast`, and a
`frozendict` default of a TypedDict declared without it will become an
error.

## Rejected ideas

### Validation from strings

`TypeAdapter.validate_strings(value, strict=True)` validates input made of
strings, as from environment variables.

**Rejected because** it takes only a string or a dict of strings: there is
no input for a list or for `None`, so `list[int]`, `tuple[...]` and
`X | None` cannot be validated at all. It would also throw away the types
that YAML already gives: `123` and `"123"` would be the same, a `str` field
would take a number, `"yes"` would be a `bool`, and a field typed `Any`
would hold `"0.1"` instead of `0.1`.

### Validating each field on its own

nematocyte walked the dataclass nodes itself, called pydantic with a
`TypeAdapter` for the type of each field, and called the constructor of
each node with the results. Groups needed nothing in pydantic, so they were
written in tyro's spelling, `Annotated[Fcn, option("fcn")] | ...`.

It allowed what whole-class validation cannot:

- skipping the constructors (`construct=False` in
  [validation.md](validation.md#skipping-the-constructors)),
- a field whose type pydantic cannot read, with a default that was checked
  with `isinstance`, without opting in through the pydantic config of the
  class,
- a hand-written `__init__`, which was called like any constructor,
- the path of a node in the error from any exception its constructor
  raised, and the other errors next to it.

**Rejected in favour of** one call for the whole tree. The groups are then
pydantic's own tagged unions, so `TypeAdapter(Config)` validates and
describes a whole config without nematocyte, and nematocyte keeps no
validation machinery of its own beyond mapping the errors back and the
check for a default that loses its type, which pydantic does not make. That
check still validates a field on its own, but only for a default that is
not in JSON form, or whose type has a TypedDict with an alias in it.

### Rejecting a bool for a number

nematocyte rejected `seed: true` for an `int` or `float` field, also inside
a list, tuple or dict, as OmegaConf does. Since pydantic's lax mode accepts
it, every value that held a bool was validated a second time against the
type of its field alone, and the result was searched for a bool that had
become a number.

**Rejected because** a `bool` is an `int` in Python, and a check that works
against the language is not worth what it costs. With one pydantic call for
the whole tree, the second validation was spent on every `bool` field that
a config set, on the chance that the field was a number.

[Strict validation through JSON](#strict-validation-through-json) rejects
a bool for a number since, as part of the one call, at no cost.

### Picking the option without a key in the data

With JSON input, the option of a group has to be in the JSON. `Option` puts
it in front of the fields
([Handing over the option](#handing-over-the-option)). Other ways to keep it
out of the fields:

- **`Discriminator("_option_")` with a `BeforeValidator` on each member
  that removes the key.** A string discriminator needs a `Literal` field of
  that name in every member, so pydantic refuses the schema for a
  dataclass. With a function as the discriminator, the validator works, but
  pydantic hands it a Python object and validates what it returns as Python
  input: below the group, strict mode rejects `[1, 2]` for a
  `tuple[int, int]`. A `WrapValidator` has the same problem.
- **The `context` of `validate_json`.** A discriminator is called with the
  value alone, and never sees the context. A validator sees it, but turns
  the value into Python input, as above.
- **A queue of the options in a `ContextVar`**, which the discriminator takes
  from in the order that pydantic visits the groups. It works, but that order
  is pydantic's, not the order of the fields: the fields of `__init__` come
  first, the `kw_only` fields after them. One option out of place gives the
  wrong option to every group after it, and a saved `config.json` could no
  longer be validated without nematocyte.

**Rejected because** each either loses what the switch to JSON is for, or
rests on how pydantic works inside.

### The option next to the fields, as a key that the class ignores

Before version 0.7, pydantic read the same dict that `config.json` holds, with
the option under `_option_`, and every option class ignored the key as an
unknown one.

**Rejected because** pydantic could then not forbid unknown keys, so a typo
inside a value went unnoticed, and an option could not set `extra` in its own
pydantic config.

### Adding the key to the schema of each option

nematocyte could change the core schema that pydantic makes: each option gets
a field `_option_`, and a function between the fields and the constructor
removes it. pydantic could then read `config.json` as it is, and forbid
unknown keys. A prototype of this worked.

**Rejected because** it takes about 100 lines that write pydantic's core
schema, whose format is not stable. nematocyte changes only one setting in it
([Unknown keys](#unknown-keys)).
An annotation cannot do it, because pydantic asks for the schema of a
recursive class before it is complete. And `TypeAdapter(Config)` without
nematocyte would still ignore the key.

### Forbidding unknown keys in the call

`validate_json(..., extra="forbid")` makes an unknown key an error without any
change to the core schema. Version 0.7.0 did this.

**Rejected because** it applies to every class in the call, and takes
precedence over what a class says for itself. So a `list[Opt]` could not hold
other keys, even if `Opt` is a TypedDict with `extra_items`. Leaving the
argument out only for a config with such a class would let typos in all its
other values go unnoticed.

### Another form for the JSON that pydantic reads

- **`{"fcn": {...}}`**, which serde calls externally tagged. It works as well
  as the list. For a bad value, pydantic then describes every option in the
  same way in the location of the error, so the errors of the options that
  are not selected are harder to leave out.
- **`{"_option_": "fcn", "_value_": {...}}`**, adjacently tagged. It works too,
  but each option needs a union of its own around it, or pydantic runs the
  constructors of the other options.

**Rejected because** only pydantic reads this form, so what counts is that
nematocyte handles the list already, for groups of tuples. As the form of
`config.json`, either would lose `model.num_hidden` as the key of a field.
