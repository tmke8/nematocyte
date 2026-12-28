"""Types that several modules share."""

from collections.abc import Mapping

__all__ = ["JSONValue"]

type JSONValue = (
    Mapping[str, JSONValue] | list[JSONValue] | str | int | float | bool | None
)
"""A value as `json.load` returns it. A mapping need not be a `dict`."""
