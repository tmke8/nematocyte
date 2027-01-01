"""Reading the schema off the config classes: fields, groups and docs.

A config class is a dataclass or a `TypedDict`.
"""

import builtins
from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
import enum
import functools
import inspect
import re
import sys
from typing import Any, Literal, TypeIs, cast
from typing_extensions import TypeForm

from pydantic_core import SchemaValidator

from ._core import CoreClass, CoreType, core_class
from ._errors import (
    GROUP_SPELLING,
    OPTION_KEY,
    TAG_KEY,
    TYPEDDICT_GROUP_SPELLING,
    SchemaError,
)
from ._types import is_config_class, is_typeddict_class

__all__ = [
    "RESERVED_KEY",
    "FieldInfo",
    "Fields",
    "Kind",
    "OptionKind",
    "class_doc",
    "class_fields",
    "config_class",
    "field_validator",
    "first_paragraph",
    "input_keys",
    "is_dict_or_frozendict",
    "is_exact_dict_or_frozendict",
    "optional_hint",
    "subconfig",
    "validate_schema",
]

RESERVED_KEY = "run"
"""The top-level key under which nematocyte's run settings live."""

SELF_KEY = "_self_"
DEFAULTS_KEY = "_defaults_"
DOC_KEY = "_doc_"
"""The top-level key of a config file that describes the file."""
REPLACE_KEY = "_replace_"
"""The key of a mapping for a `TypedDict` that replaces what was set before."""

_OPTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


def _check_option_name(name: object, where: str) -> str:
    if not isinstance(name, str) or _OPTION_NAME.fullmatch(name) is None:
        raise SchemaError(
            f"{where}: {name!r} is not a valid name for an option. A name starts "
            "with a letter or an underscore, followed by letters, digits, '_' or '-'."
        )
    if name.startswith("_") and name.endswith("_"):
        raise SchemaError(
            f"{where}: {name!r} is not a valid name for an option: names that "
            f"start and end with an underscore, such as {SELF_KEY!r}, are reserved "
            f"for nematocyte."
        )
    return name


class Kind(enum.Enum):
    """What a field of a config class holds."""

    VALUE = "value"
    """A value, which is checked by pydantic."""
    CONFIG = "config"
    """A subconfig: one config class."""
    GROUP = "group"
    """A group: one of several config classes, selected by name."""


type OptionKind = Literal["dataclass", "typeddict", "tuple"]
"""How the options of a group are declared: each has another form in JSON."""

type Fields = dict[str, FieldInfo]


@dataclass(frozen=True)
class FieldInfo:
    """One config key of a config class."""

    name: str
    """The key in the config: the alias of the field, if it has one."""
    attribute: str
    """The name of the field in the class."""
    kind: Kind
    type: CoreType
    owner: CoreClass
    """The config class that the field belongs to."""
    options: Mapping[str, builtins.type] = dataclasses.field(default_factory=dict)
    """For a group: the classes of the options, by name.

    Two options of a group of tuples can have the same class.
    """
    config_cls: builtins.type | None = None
    """For a subconfig: its class."""
    nested: Mapping[str | None, CoreClass] = dataclasses.field(default_factory=dict)
    """The classes of the options by name, or that of the subconfig under `None`.

    The fields of a class depend on where it is used: it can be generic, and
    it takes the pydantic config of the class around it.
    """
    tagged: bool = False
    """For a group of TypedDicts: whether the union has a `Discriminator`.

    pydantic then puts the option into the location of an error, after the
    name of the field.
    """
    option_kind: OptionKind | None = None
    """For a group: what its options are.

    - ``dataclass``: a dataclass with an `Option`.
    - ``typeddict``: a `TypedDict` with the key `_option_`.
    - ``tuple``: a ``tuple[Literal["name"], SomeTypedDict]``.
    """
    initvar: bool = False
    required: bool = True
    """False for a `NotRequired` key of a `TypedDict`, which may be left out."""
    optional: bool = False
    """For a group: whether the type is `X | None`, so that it can be off."""
    own_doc: str = ""

    def class_default(self) -> Any:
        """The default from the class definition, or ``MISSING``."""
        if self.type.default_factory is not None:
            return self.type.default_factory()
        return self.type.default

    def fields_of(self, option: str | None = None) -> Fields:
        """The fields of the option called `option`, or of the subconfig."""
        return _fields(self.nested[option])

    @property
    def as_tuple(self) -> bool:
        """Whether this is a group of tuples."""
        return self.option_kind == "tuple"

    @property
    def is_pair(self) -> bool:
        """Whether pydantic reads the group as a pair of the name and the fields."""
        return self.option_kind in ("dataclass", "tuple")

    @property
    def option_key(self) -> str:
        """The key that names the option of this group in the config as JSON."""
        return TAG_KEY if self.is_pair else OPTION_KEY

    @property
    def is_text(self) -> bool:
        """Whether the type is `str` or `str | None`, and nothing more."""
        inner = self.type.without_none()
        return (inner or self.type).is_text

    @property
    def doc(self) -> str:
        """The first paragraph of the `doc` of the field; empty if it has none.

        The doc is looked up along the MRO, so that it is not lost when a
        subclass declares the field again.
        """
        if self.own_doc.strip():
            return first_paragraph(self.own_doc)
        for base in self.owner.cls.__mro__[1:]:
            if not dataclasses.is_dataclass(base):
                continue
            try:
                fields = core_class(base).fields()
                docs = [f.doc for f in fields if f.name == self.attribute]
            except SchemaError:
                # A base that is no config class on its own.
                continue
            if docs and docs[0].strip():
                return first_paragraph(docs[0])
        return ""

    def option_of(self, cls: builtins.type) -> str | None:
        """The name under which `cls` is an option of this group."""
        for name, option_cls in self.options.items():
            if option_cls is cls:
                return name
        return None


# A `frozendict` (Python 3.15) is hashable, so a dataclass takes it as the
# default of a TypedDict field without `default_factory`; that is experimental.
if sys.version_info >= (3, 15):
    from builtins import frozendict

    _DICT_TYPES: tuple[type, ...] = (dict, frozendict)
else:
    _DICT_TYPES: tuple[type, ...] = (dict,)


def is_dict_or_frozendict(value: object) -> TypeIs[Mapping[Any, Any]]:
    """Whether `value` is a dict or a `frozendict`.

    Either can be the default of a TypedDict node.
    """
    return isinstance(value, _DICT_TYPES)


def is_exact_dict_or_frozendict(value: object) -> TypeIs[Mapping[Any, Any]]:
    """Whether `value` is a dict or a `frozendict`, and not of a subclass."""
    return type(value) in _DICT_TYPES


def config_class(config_cls: TypeForm[Any]) -> type:
    """Check that `config_cls` is a dataclass or a `TypedDict`, and return it."""
    if not is_config_class(config_cls):
        raise SchemaError(
            f"The config class has to be a dataclass or a TypedDict, "
            f"not {config_cls!r}."
        )
    return cast("type", config_cls)


def _declared_option(member: CoreClass) -> str | None:
    """The option name that a `TypedDict` declares in its `_option_` key.

    `None` if it has no such key. The key has to be a required
    ``Literal["name"]`` with exactly one string.
    """
    if not is_typeddict_class(member.cls):
        return None
    found = next((f for f in member.fields() if f.name == OPTION_KEY), None)
    if found is None:
        return None
    where = f"{member.cls.__name__}.{OPTION_KEY}"
    names = found.type.literals()
    if names is None or len(names) != 1 or not isinstance(names[0], str):
        raise SchemaError(
            f"{where}: the key {OPTION_KEY!r} of a TypedDict names its option, and "
            f'has to be a Literal of one string, such as Literal["name"].'
        )
    if not found.required:
        raise SchemaError(f"{where}: the key {OPTION_KEY!r} cannot be NotRequired.")
    if found.alias is not None:
        raise SchemaError(f"{where}: the key {OPTION_KEY!r} cannot have an alias.")
    return _check_option_name(names[0], where)


@dataclass(frozen=True)
class _Analysis:
    kind: Kind
    options: dict[str, CoreClass] = dataclasses.field(default_factory=dict)
    config_cls: CoreClass | None = None
    tagged: bool = False
    option_kind: OptionKind | None = None
    optional: bool = False


def optional_hint(cls: type) -> str:
    """For an error: how to type a subconfig `cls` that can be switched off."""
    name = cls.__name__
    spelling = (
        f'tuple[Literal["some"], {name}] | None, or {name} | None if '
        f'{name} has the key {OPTION_KEY}: Literal["some"]'
        if is_typeddict_class(cls)
        else f'Annotated[{name}, Option("some")] | None'
    )
    return (
        f"A subconfig that can be switched off is a group with one option, "
        f"whose name you choose, here 'some': {spelling}."
    )


def _analyse(tp: CoreType, where: str) -> _Analysis:
    """Whether a type is a value, a subconfig or a group."""
    inner = tp.without_none()
    optional = inner is not None
    if inner is not None:
        # In `Annotated[X, Option("x")] | None`, the name is on the inside.
        tp = inner
    tuples = tp.tuple_options()
    if tuples is not None:
        options = _tuple_options(tuples, where)
        return _Analysis(
            Kind.GROUP, options=options, option_kind="tuple", optional=optional
        )
    members = tp.members()
    if not any(member.is_class or member.option is not None for member in members):
        return _Analysis(Kind.VALUE)
    discriminated = tp.discriminator is not None
    (first, *others) = members
    if not others and not discriminated and first.is_class:
        config_cls = CoreClass.of(first)
        unnamed = first.option is None and first.tag is None
        if unnamed and _declared_option(config_cls) is None:
            if optional:
                name = config_cls.cls.__name__
                raise SchemaError(
                    f"{where}: the type is {name} | None, but {name} has no name "
                    f"that could switch it on. {optional_hint(config_cls.cls)}"
                )
            return _Analysis(Kind.CONFIG, config_cls=config_cls)
    options = _options(members, where)
    typeddicts = any(is_typeddict_class(cls.cls) for cls in options.values())
    or_none = " | None" if optional else ""
    if typeddicts and len(options) > 1 and tp.discriminator != OPTION_KEY:
        # pydantic needs no discriminator to pick the only option.
        raise SchemaError(
            f"{where}: the union of a group of TypedDicts needs exactly one "
            f"Discriminator, as in {TYPEDDICT_GROUP_SPELLING}{or_none}."
        )
    if discriminated and not typeddicts:
        raise SchemaError(
            f"{where}: the union of a group of dataclasses has no Discriminator; "
            f"the Option of each member is enough: {GROUP_SPELLING}{or_none}."
        )
    return _Analysis(
        Kind.GROUP,
        options=options,
        tagged=discriminated,
        option_kind="typeddict" if typeddicts else "dataclass",
        optional=optional,
    )


def _tuple_options(
    members: list[tuple[str, CoreType]], where: str
) -> dict[str, CoreClass]:
    """The options of a group of tuples by name, each checked.

    The name is next to the class and not in it, so two options can have the
    same class.
    """
    options: dict[str, CoreClass] = {}
    for name, tp in members:
        member = CoreClass.of(tp)
        _check_option_name(name, where)
        if name in options:
            raise SchemaError(
                f"{where}: the option name {name!r} is used for two tuples of the "
                f"group, with {options[name].cls.__name__} and "
                f"{member.cls.__name__}."
            )
        if any(field.name == OPTION_KEY for field in member.fields()):
            raise SchemaError(
                f"{where}: the TypedDict {member.cls.__name__} has the key "
                f"{OPTION_KEY!r}, but the tuple already names its option, "
                f"{name!r}. Leave out the key."
            )
        options[name] = member
    return options


def _options(members: list[CoreType], where: str) -> dict[str, CoreClass]:
    """The options of a group by name, each checked."""
    options: dict[str, CoreClass] = {}
    for tp in members:
        if not tp.is_class:
            raise SchemaError(
                f"{where}: a union with a dataclass or a TypedDict in it is a "
                f"config group, and all of its members have to be dataclasses "
                f"or TypedDicts; {tp.text()} is not."
            )
        member = CoreClass.of(tp)
        if is_typeddict_class(member.cls):
            if tp.tag is not None or tp.option is not None:
                what = "Option" if tp.tag is None else "Tag"
                raise SchemaError(
                    f"{where}: a {what} is not used for a TypedDict "
                    f"({member.cls.__name__}). A TypedDict names its option in its "
                    f'own key instead: {OPTION_KEY}: Literal["..."].'
                )
            name = _declared_option(member)
            if name is None:
                raise SchemaError(
                    f"{where}: the TypedDict {member.cls.__name__} is a member of a "
                    f"group, and so has to name its option in the key "
                    f'{OPTION_KEY}: Literal["..."].'
                )
        else:
            if tp.option is None:
                tag = (
                    ", and pydantic's Tag is not used for it"
                    if tp.tag is not None
                    else ""
                )
                raise SchemaError(
                    f"{where}: the member {member.cls.__name__} of the group has no "
                    f"name. Every member needs a nematocyte.Option{tag}: "
                    f"{GROUP_SPELLING}."
                )
            name = _check_option_name(tp.option, where)
        for other_name, other in options.items():
            if other_name == name:
                raise SchemaError(
                    f"{where}: the option name {name!r} is used for both "
                    f"{other.cls.__name__} and {member.cls.__name__}."
                )
            if other.cls is member.cls:
                raise SchemaError(
                    f"{where}: the class {member.cls.__name__} is listed twice in "
                    f"the group."
                )
            if is_typeddict_class(other.cls) != is_typeddict_class(member.cls):
                raise SchemaError(
                    f"{where}: the options of a group are either all dataclasses or "
                    f"all TypedDicts, unlike {other.cls.__name__} and "
                    f"{member.cls.__name__}."
                )
        options[name] = member
    return options


def class_fields(cls: type) -> Fields:
    """The config keys of a root config class, in the order of its fields.

    For a dataclass, these are the arguments of its constructor: the fields
    with `init=True`, and the `InitVar` pseudo-fields. For a `TypedDict`,
    they are its keys. The fields of a class below the root are given by
    `FieldInfo.fields_of`.
    """
    return _fields(core_class(cls))


def _fields(owner: CoreClass) -> Fields:
    result: Fields = {}
    for field in owner.fields():
        if field.name == OPTION_KEY and is_typeddict_class(owner.cls):
            # Not a config key: nematocyte fills it in with the option's name.
            continue
        where = f"{owner.cls.__name__}.{field.name}"
        key = field.alias or field.name
        _check_name(key, where)
        if key in result:
            raise SchemaError(
                f"{where}: the key {key!r} is also that of the field "
                f"{result[key].attribute!r}."
            )
        analysis = _analyse(field.type, where)
        can_be_missing = not (field.required or field.type.has_default)
        if can_be_missing and analysis.kind is not Kind.VALUE:
            hint = (
                optional_hint(analysis.config_cls.cls)
                if analysis.config_cls is not None
                else "A group that can be switched off is typed X | None, where X "
                "is the type of the group."
            )
            raise SchemaError(
                f"{where}: a subconfig or a group cannot be NotRequired; only a "
                f"value can be left out. {hint}"
            )
        config_cls = analysis.config_cls
        nested: dict[str | None, CoreClass] = {**analysis.options}
        if config_cls is not None:
            nested[None] = config_cls
        result[key] = FieldInfo(
            name=key,
            attribute=field.name,
            kind=analysis.kind,
            type=field.type,
            owner=owner,
            options={name: option.cls for name, option in analysis.options.items()},
            config_cls=config_cls.cls if config_cls else None,
            nested=nested,
            tagged=analysis.tagged,
            option_kind=analysis.option_kind,
            initvar=field.initvar,
            required=field.required,
            optional=analysis.optional,
            own_doc=field.doc,
        )
    return result


@functools.cache
def input_keys(cls: type) -> dict[str, str]:
    """The key in the input for each attribute of a dataclass inside a value.

    A class that pydantic cannot read, such as that of a default for `Any`,
    has the names of its attributes; an alias in it cannot be known.
    """
    try:
        fields = [*core_class(cls).fields()]
    except SchemaError:
        return {f.name: f.name for f in dataclasses.fields(cast("Any", cls)) if f.init}
    return {f.name: f.alias or f.name for f in fields if not f.initvar}


def subconfig(name: str, cls: type) -> FieldInfo:
    """A field that holds the config class `cls`, and that no class declares."""
    core = core_class(cls)
    return FieldInfo(
        name=name,
        attribute=name,
        kind=Kind.CONFIG,
        type=CoreType(core.schema, core.schema, core.definitions),
        owner=core,
        config_cls=cls,
        nested={None: core},
    )


_RESERVED_NAMES = frozenset(
    {
        SELF_KEY,
        DEFAULTS_KEY,
        DOC_KEY,
        REPLACE_KEY,
        OPTION_KEY,
        TAG_KEY,
    }
)


def _check_name(name: str, where: str) -> None:
    if name in _RESERVED_NAMES:
        raise SchemaError(
            f"{where}: {name!r} is reserved and cannot be the name of a field."
        )


def validate_schema(cls: type, *, root: bool = True) -> None:
    """Check `cls` and every config class that can be reached from it."""
    core = core_class(cls)
    if root and _declared_option(core) is not None:
        raise SchemaError(
            f"{cls.__name__}.{OPTION_KEY}: the root config class is not an option "
            f"of a group, and cannot have the key {OPTION_KEY!r}."
        )
    if root and RESERVED_KEY in _fields(core):
        raise SchemaError(
            f"{cls.__name__}.{RESERVED_KEY}: {RESERVED_KEY!r} is reserved for "
            "nematocyte's run settings and cannot be the name of a field of the "
            "root config class."
        )
    seen: set[int] = set()
    todo = [core]
    while todo:
        current = todo.pop()
        if id(current.schema) in seen:
            continue
        seen.add(id(current.schema))
        for info in _fields(current).values():
            _check_option_directories(info, f"{current.cls.__name__}.{info.attribute}")
            todo.extend(info.nested.values())


def _check_option_directories(info: FieldInfo, where: str) -> None:
    """No option of a group has a field named after an option.

    The directory of an option, in the group's directory, has the name of the
    option, and a directory named after a field is the field's: for its named
    configs, or, for a value, an error.
    """
    for option_name, option_cls in info.options.items():
        for name in info.fields_of(option_name):
            if name in info.options:
                raise SchemaError(
                    f"{where}: {name!r} is an option of the group, and also a "
                    f"field of its option {option_name!r} "
                    f"({option_cls.__name__}.{name}). The directory {name}/ in "
                    f"the group's directory would then be both the option's "
                    f"and the field's. Rename the option or the field."
                )


_VALIDATORS: dict[tuple[int, int], tuple[FieldInfo, SchemaValidator]] = {}
"""The validators by the identity of the schemas of the field and its class.

The entry keeps both schemas alive, through the field.
"""


def field_validator(info: FieldInfo) -> SchemaValidator:
    """The validator for the type of one field on its own."""
    key = (id(info.type.outer), id(info.owner.schema))
    if key not in _VALIDATORS:
        _VALIDATORS[key] = (info, info.type.validator(info.owner))
    return _VALIDATORS[key][1]


def first_paragraph(text: str) -> str:
    """The first paragraph of a doc, on one line."""
    paragraph = inspect.cleandoc(text).split("\n\n", 1)[0]
    return " ".join(paragraph.split())


def class_doc(cls: type) -> str:
    """The first paragraph of the docstring of `cls`; empty if it wrote none.

    A dataclass without a docstring gets one generated from its signature,
    such as ``Name(x: int = 1)``. Those are ignored.
    """
    doc = cls.__dict__.get("__doc__")
    # Python 3.15 generates the docstring lazily, through an object that is
    # not a string; before that, it is a string that starts with the name.
    if not isinstance(doc, str) or doc.startswith(f"{cls.__name__}("):
        return ""
    return first_paragraph(doc)
