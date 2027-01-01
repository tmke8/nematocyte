"""Turning values into what a JSON file would hold."""

from collections.abc import Collection, Iterable, Mapping
import dataclasses
import datetime
import enum
import math
from pathlib import PurePath
from typing import Any, cast

from ._errors import TAG_KEY
from ._schema import input_keys, is_dict_or_frozendict, is_exact_dict_or_frozendict
from ._types import JSONValue

__all__ = [
    "Location",
    "as_step",
    "find_key",
    "first_difference",
    "for_pydantic",
    "is_json_form",
    "to_json_form",
    "without_json_form",
]


def _json_set(value: set[Any] | frozenset[Any]) -> list[Any]:
    items = [to_json_form(item) for item in value]
    try:
        return sorted(items)
    except TypeError:
        return items


def _json_key(key: Any) -> Any:
    """A key in JSON form; one that would become a list, such as a tuple, is kept."""
    result = to_json_form(key)
    return key if isinstance(result, (list, dict)) else result


def to_json_form(value: Any) -> Any:
    """Convert a value to the types that JSON has.

    A path becomes a string, a date, a datetime or a time becomes its ISO
    string, a tuple or a set becomes a list, a `frozendict` becomes a dict,
    and an enum member becomes its value. Everything else is left as it is;
    a value that JSON has no form for stays as it is too, and is reported
    when the tree is built.
    """
    result = value
    if isinstance(value, enum.Enum):
        result = to_json_form(value.value)
    elif isinstance(value, PurePath):
        result = str(value)
    elif isinstance(value, _DATES):
        result = value.isoformat()
    elif is_dict_or_frozendict(value):
        result = {_json_key(key): to_json_form(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        result = [to_json_form(item) for item in value]
    elif isinstance(value, (set, frozenset)):
        result = _json_set(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        # A dataclass in the position of a value, such as an item of a list.
        result = {
            key: to_json_form(getattr(value, name))
            for name, key in input_keys(type(value)).items()
        }
    return result


def for_pydantic(value: JSONValue) -> JSONValue:
    """Turn a saved config, or a part of one, into the form that pydantic reads.

    `config.json` and `run_config()` name the option of a group in a way that
    pydantic does not read. `from_run_config` takes care of that for a whole
    config. This function is for calling pydantic yourself, such as to read
    only the group `model`, where `Model` is the type of that field::

        data = json.loads(path.read_text())
        text = json.dumps(nematocyte.for_pydantic(data["model"]))
        model = TypeAdapter(Model).validate_json(text, strict=True)

    What the result looks like can change in any release, so do not save it or
    look into it. `value` is not changed.

    A config that was saved before nematocyte 0.7 has another key for the
    option of a group of dataclasses, which this function leaves as it is.
    `from_run_config` reads it.
    """
    if isinstance(value, list):
        return [for_pydantic(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    fields: dict[str, JSONValue] = {
        key: for_pydantic(item) for key, item in value.items()
    }
    if TAG_KEY in fields:
        # `Option` and a tuple both read a list of the option and the fields.
        return [fields.pop(TAG_KEY), fields]
    return fields


_CONTAINERS = (list, tuple, set, frozenset)
_DATES = (datetime.date, datetime.time)


def is_json_form(value: Any) -> bool:
    """Whether `to_json_form` changes at most the kinds of the containers in `value`.

    It mirrors the branches of `to_json_form`: an enum member, a path, a date,
    a datetime, a time, a dataclass instance and a subclass of a container,
    such as a `NamedTuple`, are converted; any other value is kept as it is,
    inside a list, tuple, set, frozenset, dict or frozendict. A set may come
    out in another order.
    """
    if is_exact_dict_or_frozendict(value):
        return all(
            is_json_form(key) and is_json_form(item) for key, item in value.items()
        )
    if type(value) in _CONTAINERS:
        return all(is_json_form(item) for item in value)
    converted = isinstance(value, (enum.Enum, PurePath, *_DATES, *_CONTAINERS))
    instance = dataclasses.is_dataclass(value) and not isinstance(value, type)
    return not (converted or instance or is_dict_or_frozendict(value))


def find_key(value: Any, name: str) -> Location | None:
    """Where in a value in JSON form the first mapping with the key `name` is."""
    items: Iterable[tuple[Any, Any]] = ()
    if isinstance(value, dict):
        if name in value:
            return ()
        items = cast("dict[Any, Any]", value).items()
    elif isinstance(value, list):
        items = enumerate(cast("list[Any]", value))
    for key, item in items:
        found = find_key(item, name)
        if found is not None:
            return (as_step(key), *found)
    return None


_JSON_SCALARS = (str, int, float, bool, type(None))

type Location = tuple[int | str, ...]
"""Where something is inside a value: indices of lists and keys of dicts."""

type _Part = tuple[Location, Any]


def without_json_form(value: Any, seen: frozenset[int] = frozenset()) -> _Part | None:
    """The first part of a value in JSON form that JSON has no form for.

    The location is empty for the value itself. A container that holds
    itself has no JSON form either.
    """
    if isinstance(value, _JSON_SCALARS):
        return None
    if id(value) in seen or not isinstance(value, (dict, list)):
        return (), value
    inner = seen | {id(value)}
    items: Iterable[tuple[Any, Any]] = (
        cast("dict[Any, Any]", value).items()
        if isinstance(value, dict)
        else enumerate(cast("list[Any]", value))
    )
    for key, item in items:
        if not isinstance(key, _JSON_SCALARS):
            return (), key
        found = without_json_form(item, inner)
        if found is not None:
            location, part = found
            return (as_step(key), *location), part
    return None


type _Pairs = list[tuple[Location, Any, Any]]


def as_step(key: Any) -> int | str:
    """A key of a dict or an index of a list, as a step of a location."""
    return key if type(key) is int else str(key)


def first_difference(expected: Any, actual: Any) -> tuple[Location, Any, Any] | None:
    """The first place where `actual` differs from `expected`, with both values.

    A list, tuple, set and frozenset count as the same, as do a dict and a
    frozendict: a config file cannot tell them apart. The location is empty
    for the value itself.
    """
    if expected is actual:
        return None
    pairs = _parts(expected, actual)
    if pairs is None:
        return (), expected, actual
    for location, item, out in pairs:
        found = first_difference(item, out)
        if found is not None:
            inner, before, after = found
            return (*location, *inner), before, after
    return None


def _parts(expected: Any, actual: Any) -> _Pairs | None:
    """The parts of two values that are compared; `None` if they differ already."""
    if is_dict_or_frozendict(expected) and is_dict_or_frozendict(actual):
        return _mapping_parts(expected, actual)
    if isinstance(expected, _CONTAINERS) and isinstance(actual, _CONTAINERS):
        return _collection_parts(expected, actual)
    if type(expected) is not type(actual):
        return None
    if dataclasses.is_dataclass(expected) and not isinstance(expected, type):
        return [
            ((field.name,), getattr(expected, field.name), getattr(actual, field.name))
            for field in dataclasses.fields(expected)
            if field.init
        ]
    return [] if _equal(expected, actual) else None


def _mapping_parts(
    expected: Mapping[Any, Any], actual: Mapping[Any, Any]
) -> _Pairs | None:
    if len(expected) != len(actual):
        return None
    keys = {key: key for key in actual}
    pairs: _Pairs = []
    for key, item in expected.items():
        if key not in keys:
            return None
        pairs.append(((), key, keys[key]))
        pairs.append(((as_step(key),), item, actual[key]))
    return pairs


def _collection_parts(
    expected: Collection[Any], actual: Collection[Any]
) -> _Pairs | None:
    if len(expected) != len(actual):
        return None
    if isinstance(expected, (set, frozenset)) or isinstance(actual, (set, frozenset)):
        # Without an order, each item is matched with an equal one.
        remaining = list(actual)
        for item in expected:
            index = next(
                (
                    i
                    for i, out in enumerate(remaining)
                    if first_difference(item, out) is None
                ),
                None,
            )
            if index is None:
                return None
            del remaining[index]
        return []
    return [
        ((index,), item, out)
        for index, (item, out) in enumerate(zip(expected, actual, strict=True))
    ]


def _equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, float) and math.isnan(expected):
        return math.isnan(actual)
    return bool(expected == actual)
