"""Reading pydantic's core schema, the only source for the fields of a class.

This is the only module that knows the format of the core schema. pydantic
gives no guarantee that the format is stable, so everything here is strict: a
type or a key that is not known is a `SchemaError`, and never skipped. What
could go missing without a trace, since it is optional, is covered by
`_check_format`, which reads a class whose fields are known. A program can
turn off both with `set_global(check_pydantic_format=False)`.

`class_validator` makes the validator for a config, from a copy of the core
schema in which unknown keys are an error. `_check_unknown_keys` checks that
this works.
"""

from collections.abc import Iterator, Mapping
from dataclasses import MISSING, dataclass, field
import functools
import pathlib
from typing import Annotated, Any, Literal, NoReturn, TypedDict, cast
import warnings

import pydantic
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    GetCoreSchemaHandler,
    SecretStr,
    Tag,
    TypeAdapter,
    ValidationError,
    with_config,
)
from pydantic_core import CoreSchema, SchemaValidator, core_schema

from ._diagnose import PYDANTIC_ERRORS, explain, read_type
from ._errors import SchemaError
from ._globals import global_settings
from ._overrides import format_value

__all__ = [
    "CoreClass",
    "CoreField",
    "CoreType",
    "Option",
    "class_adapter",
    "class_validator",
    "core_class",
]

type _Schema = Mapping[str, Any]

_COMMON = frozenset({"type", "metadata", "ref", "serialization"})

_KNOWN_KEYS: dict[str, frozenset[str]] = {
    "definitions": _COMMON | {"schema", "definitions"},
    "definition-ref": _COMMON | {"schema_ref"},
    "default": _COMMON
    | {"schema", "default", "default_factory", "default_factory_takes_data"}
    | {"on_error", "validate_default", "strict"},
    "nullable": _COMMON | {"schema", "strict"},
    "function-after": _COMMON | {"schema", "function"},
    "function-before": _COMMON | {"schema", "function", "json_schema_input_schema"},
    "function-wrap": _COMMON | {"schema", "function", "json_schema_input_schema"},
    "union": _COMMON
    | {"choices", "auto_collapse", "mode", "strict"}
    | {"custom_error_type", "custom_error_message", "custom_error_context"},
    "tagged-union": _COMMON
    | {"choices", "discriminator", "strict", "from_attributes"}
    | {"custom_error_type", "custom_error_message", "custom_error_context"},
    "dataclass": _COMMON
    | {"cls", "cls_name", "generic_origin", "schema", "fields", "config", "strict"}
    | {"post_init", "frozen", "slots", "revalidate_instances"},
    "dataclass-args": _COMMON
    | {"dataclass_name", "fields", "computed_fields", "collect_init_only"}
    | {"extra_behavior"},
    "dataclass-field": _COMMON
    | {"name", "schema", "kw_only", "init", "init_only", "frozen"}
    | {"validation_alias", "serialization_alias"}
    | {"serialization_exclude", "serialization_exclude_if"},
    "typed-dict": _COMMON
    | {"cls", "cls_name", "fields", "config", "strict", "total"}
    | {"extra_behavior", "extras_schema", "computed_fields"},
    "typed-dict-field": _COMMON
    | {"schema", "required", "validation_alias", "serialization_alias"}
    | {"serialization_exclude", "serialization_exclude_if"},
}
"""The keys of the parts of a schema that nematocyte interprets."""

_VALUE_TYPES = frozenset(
    [
        "any",
        "none",
        "bool",
        "int",
        "float",
        "decimal",
        "fraction",
        "str",
        "bytes",
        "date",
        "time",
        "datetime",
        "timedelta",
        "literal",
        "missing-sentinel",
        "ellipsis",
        "enum",
        "is-instance",
        "is-subclass",
        "callable",
        "list",
        "deque",
        "tuple",
        "set",
        "frozenset",
        "generator",
        "dict",
        "frozendict",
        "ordered-dict",
        "counter",
        "function-plain",
        "chain",
        "lax-or-strict",
        "json-or-python",
        "model",
        "named-tuple",
        "arguments",
        "arguments-v3",
        "call",
        "custom-error",
        "json",
        "url",
        "multi-host-url",
        "uuid",
        "complex",
    ]
)
"""The types that are values to nematocyte: only pydantic looks into them."""

_CLASSES = frozenset({"dataclass", "typed-dict"})
_UNIONS = frozenset({"union", "tagged-union"})
_FUNCTIONS = frozenset({"function-after", "function-before", "function-wrap"})

_TAG_KEY = "pydantic_internal_union_tag_key"
_UPDATES_KEY = "pydantic_js_updates"
_OPTION_NAME_KEY = "nematocyte_option"
"""Where the schema that `Option` makes has the name, in its metadata."""


def _without_name(pair: tuple[str, Any]) -> Any:
    return pair[1]


@dataclass(frozen=True)
class Option:
    """Names a dataclass as an option of a group::

        model: Annotated[Fcn, Option("fcn")] | Annotated[Cnn, Option("cnn")]

    The field holds a plain instance of the dataclass. In the JSON that
    pydantic reads, the option is the list ``["fcn", {...}]``.
    """

    name: str

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """A tuple of the name and the dataclass, of which only the latter is kept.

        With `fail_fast`, pydantic does not look at the fields if the name is
        that of another option, so no constructor of another option runs.
        """
        pair = core_schema.tuple_schema(
            [core_schema.literal_schema([self.name]), handler(source)], fail_fast=True
        )
        return core_schema.no_info_after_validator_function(
            _without_name, pair, metadata={_OPTION_NAME_KEY: self.name}
        )


def _unknown(what: str) -> NoReturn:
    hint = (
        " A newer version of nematocyte may support this version of pydantic. To "
        "try to run anyway, call "
        "nematocyte.set_global(check_pydantic_format=False) first."
    )
    raise SchemaError(
        f"nematocyte cannot read the core schema of pydantic {pydantic.VERSION}: "
        f"{what}. This is a problem of nematocyte, not of the config class."
        f"{hint if global_settings().check_pydantic_format else ''}"
    )


def _get(schema: _Schema, key: str) -> Any:
    if key not in schema:
        _unknown(f"a schema of type {schema.get('type')!r} has no key {key!r}")
    return schema[key]


def _text_or_none(schema: _Schema, key: str) -> str | None:
    value = schema.get(key)
    if value is not None and not isinstance(value, str):
        _unknown(f"{key!r} is {value!r} in the place of a string")
    return value


def _checked(schema: Any) -> _Schema:
    """`schema`, if its type is known, and its keys too where they are read.

    Without the check of the format, a type that is not known is a value, and
    a key that is not known is ignored.
    """
    if not isinstance(schema, Mapping):
        _unknown(f"{type(schema).__name__} is in the place of a schema")
    schema = cast("_Schema", schema)
    kind = _get(schema, "type")
    if not global_settings().check_pydantic_format:
        return schema
    known = _KNOWN_KEYS.get(kind)
    if known is None:
        if kind not in _VALUE_TYPES:
            _unknown(f"the type {kind!r} is not known")
    elif unknown := schema.keys() - known:
        _unknown(f"a schema of type {kind!r} has the keys {sorted(unknown)}")
    return schema


def _expect(schema: Any, kind: str) -> _Schema:
    schema = _checked(schema)
    if schema["type"] != kind:
        _unknown(f"the type is {schema['type']!r} in the place of {kind!r}")
    return schema


@dataclass(frozen=True)
class CoreType:
    """The type of a field, or a part of one: a schema and its definitions."""

    schema: _Schema
    """The schema, without the default and the functions around it."""
    outer: _Schema
    """The schema with the functions around it."""
    definitions: Mapping[str, _Schema]
    # `MISSING` as the default of a field would mean that it has none.
    default: Any = field(default_factory=lambda: MISSING)
    default_factory: Any = None
    tag: str | None = None
    """The `Tag` of pydantic in the annotation, if there is one."""
    option: str | None = None
    """The name in the `Option` in the annotation, if there is one.

    `schema` is then that of the class, without the tuple around it.
    """
    validated: bool = False
    """Whether there is a function around the schema, such as a validator."""

    @staticmethod
    def read(schema: Any, definitions: Mapping[str, _Schema]) -> CoreType:
        """Take the default, the functions and the references off a schema."""
        default: Any = MISSING
        factory: Any = None
        tag: str | None = None
        option: str | None = None
        validated = False
        outer: _Schema | None = None
        while True:
            schema = _checked(schema)
            metadata = schema.get("metadata", {})
            tag = tag or _text_or_none(metadata, _TAG_KEY)
            name = _text_or_none(metadata, _OPTION_NAME_KEY)
            kind = schema["type"]
            if kind == "default":
                if default is MISSING and factory is None:
                    default = schema.get("default", MISSING)
                    factory = schema.get("default_factory")
                if schema.get("default_factory_takes_data"):
                    raise SchemaError(
                        "a default_factory that takes the other fields is not supported"
                    )
                schema = _get(schema, "schema")
                continue
            outer = outer or schema
            if kind == "definition-ref":
                ref = _get(schema, "schema_ref")
                if ref not in definitions:
                    _unknown(f"there is no definition for {ref!r}")
                schema = definitions[ref]
            elif name is not None:
                if option is not None:
                    raise SchemaError(
                        f"an option has one Option, not both {option!r} and {name!r}"
                    )
                option = name
                schema = _get(_expect(_get(schema, "schema"), "tuple"), "items_schema")
                schema = schema[1]
            elif kind in _FUNCTIONS:
                validated = True
                schema = _get(schema, "schema")
            else:
                return CoreType(
                    schema, outer, definitions, default, factory, tag, option, validated
                )

    @property
    def kind(self) -> str:
        return str(self.schema["type"])

    @property
    def has_default(self) -> bool:
        return self.default is not MISSING or self.default_factory is not None

    @property
    def is_class(self) -> bool:
        return self.kind in _CLASSES

    @property
    def is_text(self) -> bool:
        """Whether the type is `str`, without a constraint or a validator."""
        plain = self.schema.keys() <= {"type", "metadata", "ref"}
        return self.kind == "str" and plain and not self.validated

    @property
    def is_number_or_bool(self) -> bool:
        """Whether the type is `int`, `float` or `bool`.

        A constraint or a validator on it makes no difference.
        """
        return self.kind in {"int", "float", "bool"}

    def without_none(self) -> CoreType | None:
        """What is inside, if the type is `X | None`."""
        if self.kind != "nullable":
            return None
        return CoreType.read(_get(self.schema, "schema"), self.definitions)

    @property
    def discriminator(self) -> Any:
        """The discriminator of a union; `None` if it has none."""
        if self.kind != "tagged-union":
            return None
        return _get(self.schema, "discriminator")

    def literals(self) -> list[Any] | None:
        """The values of a `Literal`; `None` for any other type."""
        if self.kind != "literal":
            return None
        return _get(self.schema, "expected")

    def members(self) -> list[CoreType]:
        """The members of a union; any other type is one member.

        A union in the union, from an alias, counts as its members.
        """
        if self.kind == "tagged-union":
            choices = _get(self.schema, "choices").values()
        elif self.kind == "union":
            # A choice can come with a label, for the location of an error.
            choices = [
                choice[0] if isinstance(choice, tuple) else choice
                for choice in _get(self.schema, "choices")
            ]
        else:
            return [self]
        members = [CoreType.read(choice, self.definitions) for choice in choices]
        return [
            inner
            for member in members
            for inner in (
                member.members()
                if member.kind == "union" and member.option is None
                else [member]
            )
        ]

    def tuple_options(self) -> list[tuple[str, CoreType]] | None:
        """The options of a group of tuples: each a name and a `TypedDict`.

        Such a type is a union whose members are all
        ``tuple[Literal["name"], SomeTypedDict]``, or one such tuple; `None`
        for any other type. A union in the union, from an alias, counts as
        its members.
        """
        if self.kind not in _UNIONS:
            option = self._tuple_option()
            return None if option is None else [option]
        options: list[tuple[str, CoreType]] = []
        for member in self.members():
            found = member.tuple_options()
            if found is None:
                return None
            options += found
        return options

    def _tuple_option(self) -> tuple[str, CoreType] | None:
        """The name and the `TypedDict` of ``tuple[Literal["name"], SomeTypedDict]``."""
        if self.kind != "tuple" or self.schema.get("variadic_item_index") is not None:
            return None
        items = _get(self.schema, "items_schema")
        if len(items) != 2:
            return None
        names = CoreType.read(items[0], self.definitions).literals()
        if names is None or len(names) != 1 or not isinstance(names[0], str):
            return None
        config = CoreType.read(items[1], self.definitions)
        return (names[0], config) if config.kind == "typed-dict" else None

    def aliased_typeddict_keys(self) -> set[str]:
        """The names of the keys with an alias, of every `TypedDict` in the type.

        A key that can also be given by its name is left out.
        """
        found: set[str] = set()
        for part in self._parts():
            if part.get("type") == "typed-dict" and not part.get("config", {}).get(
                "validate_by_name"
            ):
                for name, field in _get(part, "fields").items():
                    if field.get("validation_alias") is not None:
                        found.add(name)
        return found

    def has_named_options(self) -> bool:
        """Whether there is an `Option` in the type, such as in a list."""
        return any(
            isinstance(metadata := part.get("metadata"), Mapping)
            and _OPTION_NAME_KEY in metadata
            for part in self._parts()
        )

    def _parts(self) -> Iterator[Mapping[Any, Any]]:
        """Every mapping in the schema of the type, with the definitions it uses."""
        seen: set[int] = set()
        todo: list[Any] = [self.outer]
        while todo:
            part = todo.pop()
            if isinstance(part, (list, tuple)):
                todo.extend(part)
            if not isinstance(part, Mapping) or id(part) in seen:
                continue
            seen.add(id(part))
            yield part
            todo.extend(part.values())
            if part.get("type") == "definition-ref":
                todo.append(self.definitions[_get(part, "schema_ref")])

    def text(self) -> str:
        """The type, the way `--help` shows it."""
        return _text(self, frozenset())

    def validator(self, owner: CoreClass) -> SchemaValidator:
        """A validator for the type on its own, with the config of its class."""
        schema = {
            "type": "definitions",
            "schema": self.outer,
            "definitions": list(self.definitions.values()),
        }
        return SchemaValidator(cast("Any", schema), cast("Any", owner.config))


def _text(tp: CoreType, seen: frozenset[str]) -> str:
    """The type as text: what a config file holds, so the JSON side of a type."""
    schema = tp.schema
    ref = _text_or_none(schema, "ref")
    if ref is not None:
        if ref in seen:
            # A type that refers to itself.
            return "..."
        seen |= {ref}

    def inner(schema: Any) -> str:
        return _text(CoreType.read(schema, tp.definitions), seen)

    match schema:
        case {"type": "nullable", "schema": item}:
            text = f"{inner(item)} | null"
        case {"type": "union" | "tagged-union"}:
            text = " | ".join(_text(member, seen) for member in tp.members())
        case {"type": "lax-or-strict", "strict_schema": item}:
            text = inner(item)
        case {"type": "json-or-python", "json_schema": item}:
            text = _special_text(schema) or inner(item)
        case {
            "type": "dict" | "frozendict" as kind,
            "keys_schema": keys,
            "values_schema": values,
        }:
            text = f"{kind}[{inner(keys)}, {inner(values)}]"
        case {"type": "tuple", "items_schema": items}:
            parts = [inner(item) for item in items]
            if (index := schema.get("variadic_item_index")) is not None:
                parts.insert(index + 1, "...")
            text = f"tuple[{', '.join(parts)}]"
        case {"type": kind, "items_schema": Mapping() as item}:
            # An `Iterable` is a generator to pydantic; a config file holds a list.
            name = "list" if kind == "generator" else kind
            text = f"{name}[{inner(item)}]"
        case _:
            text = _simple_text(schema)
    return text


def _special_text(schema: _Schema) -> str | None:
    """The text for a type whose JSON side, a string, says too little about it."""
    python = schema.get("python_schema", {})
    for part in (python, *python.get("choices", ())):
        cls = part.get("cls") if isinstance(part, Mapping) else None
        if isinstance(cls, type) and issubclass(cls, pathlib.PurePath):
            return "path"
        if isinstance(cls, type) and issubclass(cls, SecretStr):
            return cls.__name__
    return None


def _simple_text(schema: _Schema) -> str:
    """The text for a type that has no other types in it."""
    match schema:
        case {
            "type": "dataclass" | "typed-dict" | "model" | "is-instance",
            "cls": type() as cls,
        }:
            return cls.__name__
        case {"type": "none"}:
            return "null"
        case {"type": "literal", "expected": values}:
            return "|".join(format_value(value) for value in values)
        case {"type": "enum", "members": members}:
            return "|".join(format_value(member.value) for member in members)
        case _:
            return str(schema["type"])


@dataclass(frozen=True)
class CoreField:
    """A field of a config class, as pydantic reads it."""

    name: str
    """The name of the attribute, or of the key of the built dict."""
    alias: str | None
    """The name in the input, if it is another one."""
    type: CoreType
    doc: str
    required: bool
    """False for a key that a `TypedDict` can leave out."""
    initvar: bool


@dataclass(frozen=True)
class CoreClass:
    """A config class, as pydantic reads it: a dataclass or a `TypedDict`."""

    cls: type
    schema: _Schema
    definitions: Mapping[str, _Schema]

    @staticmethod
    def of(tp: CoreType) -> CoreClass:
        return CoreClass(_get(tp.schema, "cls"), tp.schema, tp.definitions)

    @property
    def config(self) -> _Schema:
        return self.schema.get("config", {})

    @functools.cached_property
    def _fields_schema(self) -> _Schema:
        if self.schema["type"] == "typed-dict":
            return self.schema
        # Validators of a pydantic dataclass can be around the arguments.
        arguments = _get(self.schema, "schema")
        while _checked(arguments)["type"] in _FUNCTIONS:
            arguments = _get(arguments, "schema")
        return _expect(arguments, "dataclass-args")

    def fields(self) -> Iterator[CoreField]:
        """The fields that are in the input, in the order of the class."""
        fields = _get(self._fields_schema, "fields")
        if self.schema["type"] == "typed-dict":
            for name, schema in fields.items():
                schema = _expect(schema, "typed-dict-field")
                required = schema.get("required", self.schema.get("total", True))
                yield self._field(name, schema, required=required)
            return
        for schema in self._in_order(fields):
            # A field with `init=False` is here if it has a default.
            if schema.get("init", True):
                yield self._field(_get(schema, "name"), schema, required=True)

    def _in_order(self, fields: list[Any]) -> list[_Schema]:
        """The fields of a dataclass as it declares them.

        pydantic puts the keyword-only fields last. The names in the class are
        in order, but without the `InitVar` fields: each stays behind the
        field that it follows.
        """
        order = {name: i for i, name in enumerate(_get(self.schema, "fields"))}
        positions: list[tuple[int, _Schema]] = []
        last = -1
        for schema in fields:
            schema = _expect(schema, "dataclass-field")
            name = _get(schema, "name")
            if name in order:
                last = order[name]
            elif not schema.get("init_only"):
                _unknown(f"the field {name!r} is not in the list of fields")
            positions.append((last, schema))
        return [schema for _, schema in sorted(positions, key=lambda item: item[0])]

    def _field(self, name: str, schema: _Schema, *, required: bool) -> CoreField:
        where = f"{self.cls.__name__}.{name}"
        updates = schema.get("metadata", {}).get(_UPDATES_KEY, {})
        try:
            tp = CoreType.read(_get(schema, "schema"), self.definitions)
        except SchemaError as exc:
            raise SchemaError(f"{where}: {exc}") from None
        return CoreField(
            name=name,
            alias=self._alias(schema.get("validation_alias"), where),
            type=tp,
            doc=_text_or_none(updates, "description") or "",
            required=required,
            initvar=schema.get("init_only", False),
        )

    def _alias(self, alias: Any, where: str) -> str | None:
        if alias is None or not self.config.get("validate_by_alias", True):
            return None
        if not isinstance(alias, str):
            raise SchemaError(
                f"{where}: the alias {alias!r} is not supported. A field has one "
                "key in the config, so an alias is a string, and not an "
                "AliasChoices or an AliasPath."
            )
        return alias


@functools.cache
def class_adapter(cls: type) -> TypeAdapter[Any]:
    """The adapter for a whole config class, with everything under it.

    A class that pydantic cannot read is a `SchemaError`.
    """
    try:
        with warnings.catch_warnings():
            # pydantic warns that it does not enforce `ReadOnly` in a
            # TypedDict, which nematocyte ignores anyway.
            warnings.filterwarnings("ignore", "Item .* `ReadOnly` qualifier")
            return read_type(cls)
    except PYDANTIC_ERRORS as exc:
        raise SchemaError(explain(cls, exc)) from exc


_WITH_CONFIG = frozenset({"dataclass", "model", "typed-dict"})
"""The schemas of classes, which can have a pydantic config."""

_NOT_SCHEMAS = frozenset(
    {"metadata", "serialization", "default", "expected", "members", "config"}
)
"""The keys of a schema whose values can look like a schema, but are not one."""


def _forbid_unknown_keys(part: Any, *, silent: bool = True) -> Any:
    """A copy of a schema in which unknown keys are an error by default.

    They stay as they are in a class that says what happens to them, with
    `extra` in its pydantic config, or a TypedDict with `closed` or
    `extra_items`. `silent` is whether the class around `part` says nothing.

    Unlike the rest of this module, it goes through every type of schema, also
    those that are only values to nematocyte, since a class can be in any.
    """
    if isinstance(part, (list, tuple)):
        items = (_forbid_unknown_keys(item, silent=silent) for item in part)
        return tuple(items) if isinstance(part, tuple) else list(items)
    if not isinstance(part, dict):
        return part
    schema = cast("dict[str, Any]", part)
    kind = schema.get("type")
    if not isinstance(kind, str):
        # A dict of schemas, such as the fields of a class by their names.
        return {
            name: _forbid_unknown_keys(item, silent=silent)
            for name, item in schema.items()
        }
    if kind in _WITH_CONFIG:
        silent = "extra_fields_behavior" not in (schema.get("config") or {})
    result = {
        key: item if key in _NOT_SCHEMAS else _forbid_unknown_keys(item, silent=silent)
        for key, item in schema.items()
    }
    # pydantic writes "ignore" for a TypedDict that says nothing.
    if silent and (
        (kind in ("dataclass-args", "model-fields") and "extra_behavior" not in schema)
        or (kind == "typed-dict" and schema.get("extra_behavior") in (None, "ignore"))
    ):
        result["extra_behavior"] = "forbid"
    return result


@functools.cache
def class_validator(cls: type) -> SchemaValidator:
    """The validator for a whole config class, with everything under it.

    An unknown key is an error, unless its class says something else. The
    argument `extra` of pydantic cannot do this: it applies to every class in
    the call, and takes precedence over what a class says.
    """
    schema = _forbid_unknown_keys(class_adapter(cls).core_schema)
    try:
        # A `BaseModel` or a dataclass of pydantic has a validator of its own,
        # which pydantic would use instead of the changed schema.
        return SchemaValidator(schema, _use_prebuilt=False)
    except TypeError:
        if global_settings().check_pydantic_format:
            _unknown("SchemaValidator has no argument _use_prebuilt")
        return SchemaValidator(schema)


def _core_class(cls: type) -> CoreClass:
    schema = _checked(class_adapter(cls).core_schema)
    definitions: dict[str, _Schema] = {}
    if schema["type"] == "definitions":
        for definition in _get(schema, "definitions"):
            definitions[_get(definition, "ref")] = definition
        schema = _get(schema, "schema")
    tp = CoreType.read(schema, definitions)
    if not tp.is_class:
        raise SchemaError(
            f"{cls.__name__}: pydantic does not read the class as a dataclass or "
            f"a TypedDict, but as {tp.schema['type']!r}."
        )
    return CoreClass.of(tp)


def core_class(cls: type) -> CoreClass:
    """Read the core schema that pydantic makes for a dataclass or a `TypedDict`."""
    if global_settings().check_pydantic_format:
        _check_format()
        _check_unknown_keys()
    return _core_class(cls)


class _ProbeDict(TypedDict):
    key: Annotated[int, Field(alias="k", description="doc")]


@dataclass
class _Probe:
    tagged: Annotated[_ProbeDict, Tag("tag")]
    group: Annotated[
        Annotated[_ProbeDict, Tag("x")] | Annotated[int, Tag("y")], Discriminator(len)
    ]
    aliased: Annotated[Literal["x"] | None, Field(alias="a")] = field(
        default=None, doc="doc"
    )
    made: list[int] = field(default_factory=list)
    pairs: tuple[Literal["x"], _ProbeDict] | tuple[Literal["y"], _ProbeDict] = field(
        default=("x", {"key": 0})
    )
    option: Annotated[_ProbeDict, Option("z")] = field(
        default_factory=lambda: _ProbeDict(key=0)
    )


@functools.cache
def _check_unknown_keys() -> None:
    """Check that `class_validator` finds an unknown key in each kind of class."""

    class Model(BaseModel):
        pass

    @with_config(ConfigDict(extra="ignore"))
    @dataclass
    class Silenced:
        pass

    @dataclass
    class Probe:
        typeddict: _ProbeDict | None = None
        model: Model | None = None
        silenced: Silenced | None = None

    validator = class_validator(Probe)
    data = {"typeddict": {"k": 1}, "model": {}, "silenced": {"unknown": 1}}
    validator.validate_python(data)
    for name, value in (
        ("dataclass", {"unknown": 1}),
        ("TypedDict", {"typeddict": {"k": 1, "unknown": 1}}),
        ("BaseModel", {"model": {"unknown": 1}}),
    ):
        try:
            validator.validate_python(value)
        except ValidationError:
            continue
        _unknown(f"it does not have the setting for unknown keys of a {name}")


@functools.cache
def _check_format() -> None:
    """Check that nothing is lost when a class with known fields is read.

    A key that pydantic renames is an error where it is required, but an
    alias, a doc, a tag or a default would only seem not to be there.
    """
    tagged, group, aliased, made, pairs, option = _core_class(_Probe).fields()
    (key,) = CoreClass.of(tagged.type).fields()
    options = pairs.type.tuple_options() or []
    found = {
        "the tag of a class": tagged.type.tag == "tag",
        "the discriminator": group.type.discriminator is len,
        "the tags of a union": [tp.tag for tp in group.type.members()] == ["x", "y"],
        "the alias of a dataclass field": aliased.alias == "a",
        "the alias of a TypedDict key": key.alias == "k",
        "the doc of a dataclass field": aliased.doc == "doc",
        "the doc of a TypedDict key": key.doc == "doc",
        "a default": aliased.type.default is None and key.type.default is MISSING,
        "a default_factory": made.type.default_factory is list,
        "the options of a union of tuples": [name for name, _ in options] == ["x", "y"],
        "the name in an Option": option.type.option == "z",
        "None in a type": aliased.type.without_none() is not None,
    }
    if missing := [what for what, ok in found.items() if not ok]:
        _unknown(f"it does not have {', '.join(missing)} where it is expected")
