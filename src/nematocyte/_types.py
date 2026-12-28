"""Types, and checks of types, that several modules share."""

from collections.abc import Mapping
import dataclasses
from typing import TypeIs

# Unlike `typing.is_typeddict`, this also recognises `typing_extensions.TypedDict`,
# which is a class of its own, for `closed=True` and other newer features.
from typing_extensions import is_typeddict

__all__ = ["JSONValue", "is_config_class", "is_typeddict_class"]

type JSONValue = (
    Mapping[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
)
"""A value as `json.load` returns it. A mapping need not be a `dict`."""


def is_typeddict_class(tp: object) -> bool:
    return isinstance(tp, type) and is_typeddict(tp)


def is_config_class(tp: object) -> TypeIs[type]:
    """Whether `tp` is a dataclass or a `TypedDict`."""
    return isinstance(tp, type) and (dataclasses.is_dataclass(tp) or is_typeddict(tp))
