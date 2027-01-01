"""The composed config, as a tree of nodes that mirrors the config classes."""

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass
import difflib
import itertools
from typing import Any, cast

from ._errors import ConfigError, SchemaError
from ._files import defaults_entry
from ._json_form import to_json_form
from ._schema import (
    OPTION_KEY,
    RESERVED_KEY,
    FieldInfo,
    Fields,
    Kind,
    class_fields,
    is_dict_or_frozendict,
    subconfig,
)
from ._types import is_typeddict_class

__all__ = [
    "Node",
    "Path",
    "Selection",
    "did_you_mean",
    "format_path",
    "has_only_known_keys",
    "make_root",
    "next_step",
    "node_from_json_tree",
    "root_fields",
    "switched_off_message",
    "unknown_key_message",
]

type Path = tuple[str, ...]


def format_path(path: Path) -> str:
    return ".".join(path)


def did_you_mean(name: str, names: Sequence[str]) -> str:
    """A line that suggests the name in `names` closest to `name`, if any is close."""
    close = difflib.get_close_matches(name, names, n=1)
    return f"\nDid you mean {close[0]!r}?" if close else ""


_steps = itertools.count()


def next_step() -> int:
    """A number that is larger than every one before it, to order what was set."""
    return next(_steps)


@dataclass(frozen=True)
class Selection:
    """The selection that made a node: an option, or a named config or preset."""

    name: str
    """The option or the named config that was selected."""
    origin: str
    """The file that made the selection, or the override."""
    start: int
    end: int
    """The steps between which the selected config was applied."""

    def covers(self, step: int) -> bool:
        """Whether what was set at `step` came with the selected config."""
        return self.start <= step <= self.end


class Node:
    """One config class (a dataclass or a `TypedDict`) in the composed config.

    A node knows its class, the values that config files and overrides set
    on it, and where every other value comes from: the default instance of
    the field, if there is one, and the defaults of the class otherwise.
    """

    def __init__(
        self,
        cls: type,
        path: Path,
        fields: Fields,
        *,
        default: Any = MISSING,
        option: str | None = None,
        expand: bool = True,
    ) -> None:
        self.cls = cls
        self.path = path
        self.default = default
        """The default instance that missing values are taken from, if any."""
        self.option = option
        """For a node of a group: the name of the option that its class is."""
        self.fields = fields
        self.children: dict[str, Node] = {}
        self.off: dict[str, int] = {}
        """The optional groups that are switched off (null).

        Each with the step when it was switched off; -1 for a default. A field
        that is off has no node in `children`.
        """
        self.values: dict[str, Any] = {}
        """The values that were set, each as the last file or override gave it.

        ``MISSING`` for a key of a `TypedDict` that `~key` left out.
        """
        self.sources: dict[str, str] = {}
        """Where each of the values was set, for error messages."""
        self.steps: dict[str, int] = {}
        """When each of the values was set, from `next_step`."""
        self.selection: Selection | None = None
        """The selection that made the node; `None` for a default."""
        self.touched = False
        """Whether a config file or an override selected or set something here."""
        if expand:
            for info in self.fields.values():
                if info.kind is not Kind.VALUE and info.name not in self.children:
                    self.expand_field(info)

    def new_child(
        self,
        info: FieldInfo,
        option: str | None = None,
        *,
        default: Any = MISSING,
        expand: bool = True,
    ) -> Node:
        """Put a new node for the subconfig or group `info` in `children`.

        `option` is the name of the option, for a group.
        """
        path = (*self.path, info.name)
        cls = info.nested[option].cls
        fields = info.fields_of(option)
        child = Node(cls, path, fields, default=default, option=option, expand=expand)
        self.children[info.name] = child
        self.off.pop(info.name, None)
        return child

    def expand_field(self, info: FieldInfo) -> None:
        default = self.default_value(info)
        where = f"{self.class_name}.{info.name}"
        if default is None and info.optional:
            # An optional group that is off by default has no node.
            self.off[info.name] = -1
            return
        if info.kind is Kind.CONFIG:
            assert info.config_cls is not None
            if is_typeddict_class(info.config_cls):
                fits = is_dict_or_frozendict(default)
            else:
                fits = type(default) is info.config_cls
            if default is not MISSING and not fits:
                raise SchemaError(
                    f"{where}: the default is an instance of "
                    f"{type(default).__name__}, but the field is declared as "
                    f"{info.config_cls.__name__}."
                )
            self.new_child(info, default=default)
        elif default is not MISSING and info.as_tuple:
            name, inner = self._default_tuple(info, default, where)
            self.new_child(info, name, default=inner)
        elif default is not MISSING:
            name = self._default_option(info, default, where)
            self.new_child(info, name, default=default)

    @staticmethod
    def _default_tuple(
        info: FieldInfo, default: Any, where: str
    ) -> tuple[str, Mapping[Any, Any]]:
        """The option and the dict in the default of a group of tuples."""
        if isinstance(default, tuple) and len(default) == 2:
            name, inner = cast("tuple[Any, Any]", default)
            named = isinstance(name, str) and name in info.options
            if named and is_dict_or_frozendict(inner):
                return name, inner
        raise SchemaError(
            f"{where}: the default has to be a tuple of the name of an option and "
            f"a dict, such as ({next(iter(info.options))!r}, {{}}), not "
            f"{default!r}. Options: {', '.join(info.options)}."
        )

    @staticmethod
    def _default_option(info: FieldInfo, default: Any, where: str) -> str:
        """The option that the default of a group field is."""
        typeddicts = any(is_typeddict_class(cls) for cls in info.options.values())
        if typeddicts and is_dict_or_frozendict(default):
            # A TypedDict's dict names its option in its key `_option_`.
            name = default.get(OPTION_KEY)
            if not isinstance(name, str) or name not in info.options:
                raise SchemaError(
                    f"{where}: the default has to name one of the options in its "
                    f"key {OPTION_KEY!r}, not {name!r}. Options: "
                    f"{', '.join(info.options)}."
                )
            return name
        name = info.option_of(type(default))
        if name is None:
            raise SchemaError(
                f"{where}: the default is an instance of "
                f"{type(default).__name__}, which is not an option of the "
                f"group. Options: {', '.join(info.options)}."
            )
        return name

    @property
    def class_name(self) -> str:
        return self.cls.__name__

    def describe(self) -> str:
        """The class of the node and where it is, for error messages."""
        if not self.path:
            return self.class_name
        where = format_path(self.path)
        if self.option is not None:
            return f"{self.class_name} (the option {self.option!r} of {where!r})"
        return f"{self.class_name} (at {where!r})"

    def switch_off(self, info: FieldInfo) -> None:
        """Switch off the optional group `info`.

        What was set or selected under it is gone.
        """
        assert info.optional
        self.children.pop(info.name, None)
        self.off[info.name] = next_step()
        self.touched = True

    def is_off(self, info: FieldInfo) -> bool:
        """Whether `info` is an optional group that is switched off."""
        return info.name in self.off

    def default_value(self, info: FieldInfo) -> Any:
        """The value of a field that nothing has set, or ``MISSING``."""
        if is_dict_or_frozendict(self.default):
            # The default of a `TypedDict` node; a key it leaves out is not set.
            value = self.default.get(info.attribute, MISSING)
            return info.class_default() if value is MISSING else value
        if self.default is not MISSING and not info.initvar:
            return getattr(self.default, info.attribute)
        return info.class_default()

    def value(self, info: FieldInfo) -> Any:
        """The value of a field, or ``MISSING``.

        It is in JSON form, whether it was set or is the default, apart from
        a part that JSON has no form for.
        """
        if info.name in self.values:
            return self.values[info.name]
        return to_json_form(self.default_value(info))

    def value_as_built(self, info: FieldInfo) -> Any:
        """`value`, as it goes to pydantic: an int for a text field becomes text.

        Only a field typed `str` or `str | None` counts, and only an int; a
        float or a bool is left to pydantic, which rejects it.
        """
        value = self.value(info)
        if type(value) is int and info.is_text:
            return str(value)
        return value

    def set_value(self, name: str, value: Any, source: str) -> None:
        """Set a value, which replaces what was set before.

        A value has no declared keys, so a mapping in it is not merged into
        what was there. The value is stored in JSON form, so that a date
        from YAML is its ISO string from here on, also where an
        interpolation formats it into a longer string.
        """
        self.values[name] = to_json_form(value)
        self.sources[name] = source
        self.steps[name] = next_step()
        self.touched = True

    def unset_value(self, name: str, source: str) -> None:
        """Leave the key out, whatever set it before, the default included."""
        self.set_value(name, MISSING, source)

    def changed_since(self, step: int) -> bool:
        """Whether anything under the node was set or selected at `step` or later."""
        return (
            any(value >= step for value in self.steps.values())
            or any(value >= step for value in self.off.values())
            or self.selected_since(step)
            or any(child.changed_since(step) for child in self.children.values())
        )

    def selected_since(self, step: int) -> bool:
        """Whether the node was made by a selection at `step` or later."""
        return self.selection is not None and self.selection.start >= step

    def replace(self, since: int) -> None:
        """Drop what was set or selected under the node before `since`.

        That is what `_replace_` does, from the start of its layer. The
        default of the field goes too, and what is not kept is as if the node
        had no default. A group that was selected at `since` or later is kept
        as it is: its node is new. The option of the node itself stays.
        """
        self.default = MISSING
        for name, step in list(self.steps.items()):
            if step < since:
                del self.values[name], self.sources[name], self.steps[name]
        self.touched = True
        for info in self.fields.values():
            if info.kind is Kind.VALUE:
                continue
            child = self.children.get(info.name)
            if child is None:
                if self.off.get(info.name, -1) >= since:
                    continue
            elif info.kind is Kind.GROUP and child.selected_since(since):
                continue
            elif child.changed_since(since):
                child.replace(since)
                continue
            self.children.pop(info.name, None)
            self.off.pop(info.name, None)
            self.expand_field(info)

    def to_json_tree(self) -> dict[str, Any]:
        """The fields of the node in JSON form, with the option of each group in it.

        The option is in the mapping of the group, under ``_option_`` for a
        `TypedDict`, and under ``_tag_`` for a dataclass or a tuple. A value
        that is missing is left out. A value that JSON has no form for is kept
        as it is.
        """
        result: dict[str, Any] = {}
        for info in self.fields.values():
            if info.kind is Kind.VALUE:
                value = self.value_as_built(info)
                if value is not MISSING:
                    result[info.name] = value
            elif info.name in self.children:
                child = self.children[info.name]
                tree = child.to_json_tree()
                if info.kind is Kind.GROUP:
                    result[info.name] = {info.option_key: child.option, **tree}
                else:
                    result[info.name] = tree
            elif self.is_off(info):
                result[info.name] = None
        return result

    def any_touched(self) -> bool:
        return self.touched or any(c.any_touched() for c in self.children.values())


def _fill_from_json_tree(
    node: Node, tree: Mapping[Any, Any], rebuild: _Rebuild
) -> None:
    """Fill `node`, which was made without its children, from its mapping."""
    path = node.path
    for key, value in tree.items():
        info = node.fields.get(key) if isinstance(key, str) else None
        if info is None:
            where = format_path((*path, str(key)))
            message = unknown_key_message(node, str(key)).replace("\n", "\n    ")
            rebuild.errors.append(f"{where}: {message}")
            continue
        where = format_path((*path, info.name))
        if info.kind is Kind.VALUE:
            node.set_value(info.name, value, rebuild.source)
            continue
        if value is None and info.optional:
            # An optional group that is off: it has no node.
            node.off[info.name] = -1
            continue
        try:
            name, fields = _split_option(node, info, value)
        except ConfigError as exc:
            rebuild.errors.append(f"{where}: {exc}")
            continue
        child = node.new_child(info, name, expand=False)
        _fill_from_json_tree(child, fields, rebuild)
    for info in node.fields.values():
        if info.kind is Kind.VALUE or info.name in tree:
            continue
        # A subconfig or a group that the mapping leaves out takes the
        # default of the field, as it would without any config file.
        node.expand_field(info)
        if info.name not in node.children and not node.is_off(info):
            rebuild.errors.append(
                f"{format_path((*path, info.name))}: the mapping has no key for "
                f"this group of {node.describe()}, and the field has no default. "
                f"Options: {', '.join(info.options)}."
            )


def _split_option(
    node: Node, info: FieldInfo, value: Any
) -> tuple[str | None, Mapping[Any, Any]]:
    """The option and the fields in the JSON form of a subconfig or group.

    The option of a subconfig is `None`.
    """
    if info.as_tuple and isinstance(value, list):
        pair = cast("list[Any]", value)
        if len(pair) == 2 and isinstance(pair[0], str) and isinstance(pair[1], Mapping):
            # Before version 0.7, such a tuple was a value, and saved as a list.
            value = {**cast("Mapping[Any, Any]", pair[1]), info.option_key: pair[0]}
    if not isinstance(value, Mapping):
        what = "a group" if info.kind is Kind.GROUP else "a subconfig"
        raise ConfigError(
            f"this is {what} of {node.describe()}, so its value has to be a "
            f"mapping of its fields, not {value!r}."
        )
    fields = cast("Mapping[Any, Any]", value)
    if info.kind is Kind.CONFIG:
        return None, fields
    key = info.option_key
    if key not in fields and info.option_kind == "dataclass":
        # A config that was saved before version 0.7 has `_option_`.
        key = OPTION_KEY
    name = fields.get(key)
    if name is None:
        raise ConfigError(
            f"this is a group of {node.describe()}, so its mapping has to "
            f"name the option under the key {info.option_key!r}. "
            f"Options: {', '.join(info.options)}."
        )
    fields = {other: item for other, item in fields.items() if other != key}
    if not isinstance(name, str) or name not in info.options:
        raise ConfigError(
            f"{name!r} is not an option of this group of {node.describe()}. "
            f"Options: {', '.join(info.options)}."
        )
    return name, fields


@dataclass(frozen=True)
class _Rebuild:
    source: str
    errors: list[str]


def has_only_known_keys(fields: Fields, tree: Mapping[Any, Any]) -> bool:
    """Whether every key of a config class in `tree` is a field of the class.

    What is inside a value is not looked at. For a group or a subconfig in a
    form that is out of date or wrong, the answer is no.
    """
    for key, value in tree.items():
        info = fields.get(key) if isinstance(key, str) else None
        if info is None:
            return False
        if info.kind is Kind.VALUE or (value is None and info.optional):
            continue
        if not isinstance(value, Mapping):
            return False
        inner = dict(cast("Mapping[Any, Any]", value))
        option = inner.pop(info.option_key, None) if info.kind is Kind.GROUP else None
        if info.kind is Kind.GROUP and (
            not isinstance(option, str) or option not in info.options
        ):
            return False
        if not has_only_known_keys(info.fields_of(option), inner):
            return False
    return True


def node_from_json_tree(cls: type, tree: Mapping[Any, Any], *, source: str) -> Node:
    """Rebuild the tree from plain dicts, such as `Node.to_json_tree` gives.

    The mapping of a group names its option, under ``_option_`` for TypedDicts
    and ``_tag_`` for dataclasses and tuples. A key that a mapping leaves out
    takes the default in the class. `source` says where the values were set,
    for error messages.

    An unknown key, a missing or unknown option, and a subconfig that is not
    a mapping are errors, which are collected and raised together.
    """
    rebuild = _Rebuild(source, [])
    node = Node(cls, (), class_fields(cls), expand=False)
    _fill_from_json_tree(node, tree, rebuild)
    if rebuild.errors:
        raise ConfigError("Error in the configuration:\n" + "\n".join(rebuild.errors))
    return node


def root_fields(config_cls: type, settings_cls: type) -> Fields:
    """The fields of the root: the user's config, and nematocyte's run settings."""
    return {
        **class_fields(config_cls),
        RESERVED_KEY: subconfig(RESERVED_KEY, settings_cls),
    }


def make_root(config_cls: type, settings_cls: type) -> Node:
    """The root of the tree: the user's config, and nematocyte's run settings."""
    return Node(config_cls, (), root_fields(config_cls, settings_cls))


def switched_off_message(node: Node, info: FieldInfo, rest: Path = ()) -> str:
    """The error for a key under an optional group that is off.

    `rest` is the path below the group that was to be set, if it is known.
    """
    path = format_path((*node.path, info.name))
    what = (
        f"{format_path((*node.path, info.name, *rest))!r} cannot be set"
        if rest
        else "its fields cannot be set"
    )
    first = next(iter(info.options))
    return (
        f"{path!r} is an optional group of {node.describe()}, and it is "
        f"switched off (null), so {what}. Selecting an option switches "
        f"it on: {path}={first} on the command line, or "
        f"{defaults_entry((*node.path, info.name), first)} under "
        f"'_defaults_' in a config file. "
        f"Options: {', '.join(info.options)}."
    )


def unknown_key_message(node: Node, name: str) -> str:
    """The error for a key that is not a field of the node's class."""
    names = [name for name in node.fields if name != RESERVED_KEY]
    message = f"{name!r} is not a field of {node.describe()}."
    if names:
        message += f"\nAvailable fields: {', '.join(names)}{did_you_mean(name, names)}"
    else:
        message += f"\n{node.class_name} has no fields."
    return message
