"""Finding the field at fault, when pydantic cannot read a config class.

The errors of pydantic do not name the field, and there is no core schema to
look at. So this module reads the annotations. It is the only one that does,
and it is used only after pydantic has failed: what it finds goes into the
error message, and nowhere else.
"""

from collections.abc import Iterator
import dataclasses
from dataclasses import MISSING, make_dataclass
import types
from typing import (
    Annotated,
    Any,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)
from typing_extensions import TypedDict, is_typeddict

from pydantic import Discriminator, PydanticUserError, TypeAdapter

from ._errors import GROUP_SPELLING, TYPEDDICT_GROUP_SPELLING

__all__ = ["PYDANTIC_ERRORS", "explain", "read_type"]

PYDANTIC_ERRORS = (PydanticUserError, NameError, TypeError)
"""What pydantic raises for a class that it cannot read.

A `NameError` is for an annotation that cannot be resolved, and a `TypeError`
for an option name that two TypedDicts share.
"""


def read_type(tp: Any) -> TypeAdapter[Any]:
    """Let pydantic read a type; it raises one of `PYDANTIC_ERRORS` if it cannot."""
    adapter = TypeAdapter(tp)
    # With an annotation that cannot be resolved, there is only a stand-in for
    # the core schema, which raises the error when it is used.
    adapter.core_schema["type"]
    return adapter


def explain(cls: type, exc: Exception) -> str:
    """The message for the error `exc` that pydantic raised for `cls`.

    It names the field at fault, or if that is not found, only the class.
    """
    try:
        found = _explain(cls, set())
    except Exception:  # noqa: BLE001
        # The error of pydantic is what counts, so nothing may hide it.
        found = None
    return found or f"{cls.__name__}: pydantic cannot handle the class:\n{exc}"


def _explain(cls: type, seen: set[type]) -> str | None:
    seen.add(cls)
    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception as exc:  # noqa: BLE001
        return f"The type annotations of {cls.__name__} cannot be resolved: {exc}"
    fields = getattr(cls, "__dataclass_fields__", {})
    for name, hint in hints.items():
        field = fields.get(name)
        if not is_typeddict(cls) and field is None:
            continue
        hidden = field is not None and not field.init
        if hidden and field.default is MISSING and field.default_factory is MISSING:
            # pydantic does not read the field.
            continue
        # The field of a class below is at fault before the field that holds it.
        for inner in _config_classes(hint):
            found = None if inner in seen else _explain(inner, seen)
            if found is not None:
                return found
        if (problem := _problem(cls, hint)) is not None:
            where = f"{cls.__name__}.{name}"
            return _field_message(where, hint, problem, hidden=hidden)
    return None


def _problem(cls: type, hint: Any) -> Exception | None:
    """The error of pydantic for a field on its own, in a class like `cls`."""
    config = getattr(cls, "__pydantic_config__", None)
    probe: Any
    if is_typeddict(cls):
        # A key can have a qualifier, such as `NotRequired`.
        probe = cast("Any", TypedDict)("Probe", {"field": hint})
    else:
        # A field can be an `InitVar`.
        probe = make_dataclass("Probe", [("field", hint)])
    if config is not None:
        setattr(probe, "__pydantic_config__", config)  # noqa: B010
    try:
        read_type(probe)
    except PYDANTIC_ERRORS as exc:
        return exc
    return None


def _field_message(where: str, hint: Any, problem: Exception, *, hidden: bool) -> str:
    members, metadata = _members(hint)
    classes = [member for member in members if _is_config_class(member)]
    discriminated = any(isinstance(m, Discriminator) for m in metadata)
    if classes and discriminated:
        typeddicts = all(is_typeddict(member) for member in classes)
        spelling = TYPEDDICT_GROUP_SPELLING if typeddicts else GROUP_SPELLING
        if type(None) in members:
            return (
                f"{where}: None is not allowed inside the union of a group. An "
                f"optional group has None outside the union that carries the "
                f"Discriminator: {spelling} | None."
            )
        # The first line, without the core schema that can be in it.
        text = str(problem).split("\n", 1)[0].split(" {", 1)[0]
        return (
            f"{where}: pydantic cannot handle the union of the group. It needs "
            f"exactly one Discriminator, and every option needs a name, as in "
            f"{spelling}.\nThe error of pydantic: {text}"
        )
    message = f"{where}: pydantic cannot handle the type {_type_name(hint)}"
    if hidden:
        return (
            f"{message}. It reads a field with init=False too, if the field has a "
            f"default. Leave out the default and set the field in __post_init__, or "
            f"make the value a property of the class."
        )
    return (
        f"{message}, so a config file could not set the field. A value that is made "
        f"from the config, such as a torch.device, can be a property of the class "
        f"instead."
    )


def _is_config_class(tp: object) -> bool:
    return isinstance(tp, type) and (dataclasses.is_dataclass(tp) or is_typeddict(tp))


def _members(tp: Any) -> tuple[list[Any], list[Any]]:
    """The members of a union, and all the metadata around and inside it."""
    if isinstance(tp, TypeAliasType):
        return _members(tp.__value__)
    if get_origin(tp) is Annotated:
        members, metadata = _members(tp.__origin__)
        return members, [*metadata, *tp.__metadata__]
    if get_origin(tp) not in (Union, types.UnionType):
        return [tp], []
    parts = [_members(arg) for arg in get_args(tp)]
    return [m for part, _ in parts for m in part], [
        m for _, part in parts for m in part
    ]


def _config_classes(tp: Any, aliases: frozenset[Any] = frozenset()) -> Iterator[type]:
    """Every config class in a type, also inside a list or another container."""
    if isinstance(tp, dataclasses.InitVar):
        tp = tp.type
    if isinstance(tp, TypeAliasType):
        if tp not in aliases:
            yield from _config_classes(tp.__value__, aliases | {tp})
    elif isinstance(tp, type) and _is_config_class(tp):
        yield tp
    else:
        for arg in (get_origin(tp), *get_args(tp)):
            if arg is not None and arg is not tp:
                yield from _config_classes(arg, aliases)


def _type_name(tp: Any) -> str:
    return tp.__name__ if isinstance(tp, type) else str(tp)
