"""`filter_config`: leaving out parts of the config in its plain-dict form."""

from collections.abc import Iterable, Mapping

from ._types import JSONValue

__all__ = ["filter_config"]


def _copy(value: JSONValue) -> JSONValue:
    """A deep copy in which every mapping is a `dict`."""
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def filter_config(
    config: Mapping[str, JSONValue], *, exclude: Iterable[str]
) -> dict[str, JSONValue]:
    """Return a copy of `config` without the keys in `exclude`.

    Each key in `exclude` is a dotted path, such as `"dm.num_workers"`, and
    leaves out that value or that whole subconfig. A key that is not in
    `config` is a `ValueError` that names it, so that a typo is not missed::

        data = nematocyte.filter_config(
            nematocyte.run_config(), exclude=("device_settings", "dm.num_workers")
        )

    `config` is not changed: the result is a new copy, with every mapping a
    `dict`.
    """
    if not isinstance(config, Mapping):
        msg = (
            f"filter_config takes the config as plain dicts, not an instance of "
            f"{type(config).__qualname__}: pass what nematocyte.run_config() "
            f"returns, or the dict that nematocyte.compose_with_dict() returns"
        )
        raise TypeError(msg)
    if isinstance(exclude, str):
        msg = (
            f"exclude takes a collection of dotted keys, not a single string: "
            f"write exclude=({exclude!r},)"
        )
        raise TypeError(msg)
    keys = list(exclude)
    problems = [
        f"  {key!r}: {problem}"
        for key in keys
        if (problem := _problem(config, key)) is not None
    ]
    if problems:
        msg = "cannot exclude keys that are not in the config:\n" + "\n".join(problems)
        raise ValueError(msg)
    result: dict[str, JSONValue] = {key: _copy(item) for key, item in config.items()}
    for key in keys:
        # Every key is there, unless a key before it left out a parent.
        *parents, last = key.split(".")
        node: JSONValue = result
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(last, None)
    return result


def _problem(config: Mapping[str, JSONValue], key: str) -> str | None:
    """Why the dotted `key` is not in `config`, or `None` if it is."""
    parts = key.split(".")
    node: JSONValue = config
    for depth, part in enumerate(parts):
        where = ".".join(parts[:depth])
        if isinstance(node, list):
            return f"{where!r} is a list, which is not indexed"
        if node is None or isinstance(node, (str, int, float)):
            return f"{where!r} is not a mapping"
        if part not in node:
            return f"{where!r} has no key {part!r}" if where else f"no key {part!r}"
        node = node[part]
    return None
