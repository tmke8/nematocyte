"""Finding config files and combining them, with the overrides, into one tree."""

from collections.abc import Collection, Iterator, Mapping, Sequence
import dataclasses
from dataclasses import MISSING, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, cast
import warnings

from pydantic import ValidationError

from ._errors import PACKAGE_DIR, TUPLE_GROUP_SPELLING, ConfigError, DroppedValueWarning
from ._files import (
    SUFFIXES,
    ConfigFile,
    check_unique,
    defaults_block,
    defaults_entry,
    display_path,
    find_file,
    list_files,
    load_file,
)
from ._json_form import to_json_form
from ._overrides import AddedConfig, Override, format_value, last_wins
from ._schema import (
    DEFAULTS_KEY,
    DOC_KEY,
    REPLACE_KEY,
    RESERVED_KEY,
    SOME,
    FieldInfo,
    Kind,
    class_fields,
    field_validator,
    first_paragraph,
    validate_schema,
)
from ._tree import (
    Node,
    Selection,
    did_you_mean,
    format_path,
    make_root,
    nest,
    next_step,
    switched_off_message,
    unknown_key_message,
)
from ._tree import Path as KeyPath
from ._types import is_typeddict_class

__all__ = ["Composer"]

# The name of the key in Hydra, which a config file may still use by mistake.
_HYDRA_DEFAULTS_KEY = "defaults"


def _error(source: str, message: str) -> ConfigError:
    return ConfigError(f"Error in {source}:\n{message}")


def _hydra_defaults_hint(file: ConfigFile, fields: Collection[str]) -> str:
    """A hint if the file has Hydra's key `defaults`, and it is not a field."""
    if _HYDRA_DEFAULTS_KEY not in file.values or _HYDRA_DEFAULTS_KEY in fields:
        return ""
    return (
        f"\nThe file has a key {_HYDRA_DEFAULTS_KEY!r}, as in Hydra. In "
        f"nematocyte, the configs that a file builds on are listed under "
        f"{DEFAULTS_KEY!r}."
    )


def _option_fields(info: FieldInfo) -> set[str]:
    """The names of the fields of all options of a group."""
    return {name for option in info.options for name in info.fields_of(option)}


def _is_file_name(name: str) -> bool:
    """Whether `name` is a plain file name on every platform.

    Not `.` or `..`, and without a directory or a drive, so that the file is
    looked for in the directory it is named in, on Linux, macOS and Windows.
    Any other character is allowed: a quoted override or a name in a file can
    be any string.
    """
    return (
        name not in ("", ".", "..")
        and PurePosixPath(name).name == name
        and PureWindowsPath(name).name == name
    )


class Composer:
    """Builds the config tree for one root config class and one config directory."""

    def __init__(
        self, config_cls: type, config_dir: Path | None, settings_cls: type
    ) -> None:
        validate_schema(config_cls)
        validate_schema(settings_cls, root=False)
        if config_dir is not None and not config_dir.is_dir():
            raise ConfigError(f"The config directory {config_dir} does not exist.")
        self.config_cls = config_cls
        self.config_dir = config_dir
        self.settings_cls = settings_cls
        self._drops: list[_Drop] | None = None
        """While a tree is composed with warnings: what the selections dropped."""
        self._files: dict[Path, ConfigFile] = {}
        """The config files read so far, by path. Each is read once, so that
        every tree composed here sees the file as it was then; nothing
        changes what is in them."""
        self._check_top_level_files()

    def _check_top_level_files(self) -> None:
        """A file at the top named after a subconfig or a group is an error.

        Its name says "the config of that field", but at the top it would be
        a primary config; the named configs of the field are in its directory.
        """
        if self.config_dir is None:
            return
        nested = {
            name
            for name, info in class_fields(self.config_cls).items()
            if info.kind is not Kind.VALUE
        }
        nested.add(RESERVED_KEY)
        for path in sorted(self.config_dir.iterdir()):
            if path.is_file() and path.suffix in SUFFIXES and path.stem in nested:
                directory = f"{self.config_dir.name}/{path.stem}/"
                raise _error(
                    display_path(path),
                    f"The file is named after the field {path.stem!r}, but "
                    f"a file at the top of the config directory is a primary "
                    f"config, for the whole tree. A config for {path.stem!r} "
                    f"goes in {directory}, and is selected with "
                    f"{path.stem}=NAME. A primary config needs another name.",
                )

    # -- the public steps -------------------------------------------------

    def compose(
        self,
        config_name: str | None = None,
        overrides: Sequence[Override] = (),
        added: Sequence[AddedConfig] = (),
        *,
        warn: bool = True,
    ) -> Node:
        """The tree for a primary config (or none), added configs and overrides.

        Each added config (`+NAME`) is a primary config that is applied on top
        of the tree so far, in the order given, as if it extended the primary
        config with `_self_`. The overrides come last.

        With `warn`, a selection that drops a value which a lower layer set,
        and which nothing sets again, gives a `DroppedValueWarning`.
        """
        self._drops = [] if warn else None
        try:
            root = make_root(self.config_cls, self.settings_cls)
            if config_name is not None and config_name != "":
                self._apply_primary(root, config_name, "--config-name", ())
            for config in added:
                self._apply_primary(root, config.name, repr(config.text), ())
            self.apply_overrides(root, overrides)
            drops = self._drops
        finally:
            self._drops = None
        for drop in drops or ():
            lost = [item for item in drop.dropped if _is_lost(root, drop.path, item)]
            if lost:
                warnings.warn(
                    drop.message(lost),
                    DroppedValueWarning,
                    skip_file_prefixes=(PACKAGE_DIR,),
                )
        return root

    def apply_overrides(self, root: Node, overrides: Sequence[Override]) -> None:
        """Apply command-line overrides: selections and dicts first, then values.

        Apart from a key that is given more than once, where the last one
        wins, the order of the overrides has no meaning. Selections, `null`
        for an optional subconfig or group, `_some_` for an optional
        subconfig, and the dicts for a TypedDict are applied shortest path
        first, so that `model=cnn` is in place before
        `model.norm=batchnorm` is looked at. The values come after.

        A dict replaces what was set before at its key, for a TypedDict as for
        a value; it is not merged as a mapping for a TypedDict in a file is.
        `+key=value` sets one key in the dict that a field holds, and is
        applied with the values, after a dict for the field itself.
        """
        overrides = last_wins(overrides)
        # A value's node stays in the tree: what comes after it in this order
        # replaces only nodes at least as deep as the value itself.
        values: list[tuple[Override, Node, FieldInfo, KeyPath]] = []
        for override in sorted(overrides, key=lambda o: len(o.key)):
            source = repr(override.text)
            _check_no_replace(override)
            if override.undeclared:
                parent, info, rest = self._locate_undeclared(root, override)
                values.append((override, parent, info, rest))
                continue
            parent, info = self._locate(
                root, override.key, source, _plain_value(override)
            )
            if info.kind is Kind.VALUE:
                values.append((override, parent, info, ()))
                continue
            if override.unset:
                what = "a group" if info.kind is Kind.GROUP else "a subconfig"
                hint = (
                    f" To switch it off: {override.key_text}=null"
                    if info.optional
                    else ""
                )
                raise _error(
                    source,
                    f"{override.key_text!r} is {what} of {parent.describe()}, "
                    "so it cannot be left out. '~' leaves out a NotRequired "
                    f"key of a TypedDict.{hint}",
                )
            if override.value is None:
                if not info.optional:
                    raise _error(source, self._null_message(parent, info))
                parent.switch_off(info)
                continue
            if override.value == SOME:
                self._switch_on(parent, info, source)
                continue
            if isinstance(override.value, dict):
                self._apply_mapping(parent, info, override)
                continue
            name = self._selection_name(override, info)
            self._select(parent, info, name, source, f"the override {source}")
        for override, parent, info, rest in values:
            source = repr(override.text)
            if override.unset:
                _check_unset(override, parent, info)
                parent.unset_value(info.name, f"the override {source}")
                continue
            if override.is_sweep:
                raise _error(
                    source,
                    "The value is a sweep over several values. Add --multirun "
                    "to run one job per value, or quote the value to pass it "
                    "as a string.",
                )
            label = f"the override {source}"
            if override.undeclared:
                _set_in_dict(parent, info, rest, override.value, source)
                continue
            parent.set_value(info.name, override.value, label)

    def _apply_mapping(self, parent: Node, info: FieldInfo, override: Override) -> None:
        """Replace a TypedDict with a dict from the command line.

        The TypedDict is a subconfig, which is switched on if it is optional,
        or the selected option of a group, which stays selected. What was set
        or selected under it goes, its default included, and the dict is
        applied as a mapping in a file would be. A dataclass is not given as
        a dict.
        """
        source = repr(override.text)
        label = f"the override {source}"
        if not _holds_typeddicts(info):
            raise _error(
                source, self._dataclass_dict_message(parent, info, override.value)
            )
        child = self._mapping_child(parent, info, source)
        step = next_step()
        child.replace(step)
        # What the dict replaces is not warned about: it says so.
        self._forget_drops(child.path)
        self._apply_values(child, override.value, label, since=step, command_line=True)

    def _dataclass_dict_message(
        self, parent: Node, info: FieldInfo, value: dict[Any, Any]
    ) -> str:
        """The error for a dict on the command line for a dataclass."""
        path = (*parent.path, info.name)
        key = format_path(path)
        if info.kind is Kind.GROUP:
            what = f"a group of {parent.describe()}, whose options are dataclasses"
        else:
            assert info.config_cls is not None
            what = (
                f"a subconfig of {parent.describe()}, and "
                f"{info.config_cls.__name__} is a dataclass"
            )
        child = parent.children.get(info.name)
        if child is None and info.config_cls is not None:
            # Off: the fields are those of the class, which `_some_` switches on.
            child = Node(info.config_cls, path, info.fields_of())
        dotted = " ".join(
            f"{format_path(keys)}={format_value(inner)}"
            for keys, inner in _dotted(child, value, path)
        )
        lines = [
            f"{key!r} is {what}. On the command line, a dict replaces what was "
            f"set before, which is for a TypedDict or a dict value; a "
            f"dataclass is not given as a dict."
        ]
        if parent.is_off(info) and info.kind is Kind.GROUP:
            lines.append(
                f"{key!r} is switched off (null). Selecting an option switches "
                f"it on: {key}=NAME; its fields can then be set one by one."
            )
        elif parent.is_off(info):
            example = f"{key}={SOME} {dotted}".rstrip()
            lines.append(
                f"{key!r} is switched off (null). {key}={SOME} switches it on "
                f"with the defaults of its class, and a named config for it, "
                f"{key}=NAME, switches it on too; its fields can then be set "
                f"one by one: {example}"
            )
        else:
            if dotted:
                lines.append(f"Set its fields one by one: {dotted}")
            lines.append(f"A named config for it is selected with {key}=NAME.")
        return "\n".join(lines) + self._available(path, info)

    def _defaults_null_message(self, node: Node, info: FieldInfo) -> str:
        """The error for null under `_defaults_`, for a field that is not optional."""
        return (
            f"{self._null_message(node, info)}\nAn entry with null, as in "
            f"Hydra's '- {info.name}: null', is not needed in nematocyte; "
            f"remove it."
        )

    def _null_message(self, node: Node, info: FieldInfo) -> str:
        """The error for null on a subconfig or a group that is not optional."""
        path = (*node.path, info.name)
        key = format_path(path)
        if info.kind is Kind.GROUP:
            spelling = (
                f"has None as a member of the union, as in {TUPLE_GROUP_SPELLING}"
                if info.as_tuple
                else "has None outside the union of the group, as in "
                "Annotated[..., Discriminator(...)]"
            )
            return (
                f"{key!r} is a group of {node.describe()}, and cannot be null: "
                f"its type does not allow None. An optional group {spelling} "
                f"| None.{self._available(path, info)}"
            )
        assert info.config_cls is not None
        name = info.config_cls.__name__
        return (
            f"{key!r} is a subconfig of {node.describe()}, and cannot be null: "
            f"its type is {name}, not {name} | None."
        )

    def _replace(
        self, node: Node, values: dict[Any, Any], label: str, since: int
    ) -> dict[Any, Any]:
        """Apply `_replace_: true` in the mapping `values` for `node`, if it has it.

        `_replace_: false` merges, as the mapping for a TypedDict does anyway.
        The rest of the mapping is returned, without the key.
        """
        if REPLACE_KEY not in values:
            return values
        flag = values[REPLACE_KEY]
        _check_replace(node, flag, label)
        if flag is True:
            node.replace(since)
            self._forget_drops(node.path)
        return {key: value for key, value in values.items() if key != REPLACE_KEY}

    def _forget_drops(self, path: KeyPath) -> None:
        """Forget the values under `path` that a selection dropped.

        `_replace_` drops them anyway, so they are not warned about.
        """
        if self._drops is None:
            return
        kept: list[_Drop] = []
        for drop in self._drops:
            items = tuple(
                item for item in drop.dropped if item.path[: len(path)] != path
            )
            if items:
                kept.append(dataclasses.replace(drop, dropped=items))
        self._drops = kept

    # -- where the files are ----------------------------------------------

    def _load(self, path: Path) -> ConfigFile:
        file = self._files.get(path)
        if file is None:
            file = self._files[path] = load_file(path)
        return file

    def _file_doc(self, path: Path) -> str:
        """The first paragraph of the `_doc_` of the config file at `path`."""
        return first_paragraph(self._load(path).doc)

    def directory(self, path: KeyPath) -> Path | None:
        """The directory that holds the named configs for the field at `path`."""
        if self.config_dir is None:
            return None
        return self.config_dir.joinpath(*path)

    def named_configs(self, path: KeyPath, info: FieldInfo) -> list[str]:
        """The names of the config files for the field `info` at `path`.

        For a group, the files in the directory of an option are included,
        as `option/name`.
        """
        return list(self._named_files(path, info))

    def named_config_docs(self, path: KeyPath, info: FieldInfo) -> dict[str, str]:
        """The named configs for the field `info` at `path`, with their docs.

        A doc is the first paragraph of the file's `_doc_`; empty if it has none.
        """
        return {
            name: self._file_doc(file)
            for name, file in self._named_files(path, info).items()
        }

    def _named_files(self, path: KeyPath, info: FieldInfo) -> dict[str, Path]:
        """The config files for the field `info` at `path`, by name, sorted."""
        directory = self.directory(path)
        if directory is None:
            return {}
        places = [
            (directory, ""),
            *((directory / option, f"{option}/") for option in info.options),
        ]
        # A file that no name can select is left out; the validator reports it.
        # `_some_` is no config's name, but `option/_some_` is.
        return dict(
            sorted(
                (prefix + name, file)
                for place, prefix in places
                for name, file in list_files(place).items()
                if _is_file_name(name) and (prefix or name != SOME)
            )
        )

    def root_field_names(self) -> set[str]:
        return {*class_fields(self.config_cls), RESERVED_KEY}

    def primary_file(self, name: str, source: str) -> Path:
        """The file of the primary config called `name`."""
        if self.config_dir is None:
            raise _error(
                source,
                f"There is no config directory in which to look for the "
                f"primary config {name!r}.",
            )
        clean = name
        for suffix in SUFFIXES:
            clean = clean.removesuffix(suffix)
        path = PurePosixPath(clean)
        # An absolute path starts with the part `/`, which is no file name.
        if not path.parts or not all(_is_file_name(part) for part in path.parts):
            raise _error(
                source,
                f"{name!r} is not the name of a primary config. It is the "
                f"path of the file in {self.config_dir.name}/, with slashes "
                f"between the directories, without '..', a backslash or a "
                f"drive.",
            )
        first = path.parts[0]
        if len(path.parts) > 1 and first in self.root_field_names():
            info = class_fields(self.config_cls).get(first)
            if info is not None and info.kind is Kind.VALUE:
                raise _error(
                    source,
                    f"{name!r} is not a primary config: the directory "
                    f"{self.config_dir.name}/{first}/ is named after the field "
                    f"{first!r}, which is a value and not a subconfig or a "
                    f"group, so it has no named configs, and a directory "
                    f"named after a field holds no primary configs either. "
                    f"Move the file to the top of {self.config_dir.name}/ "
                    f"or to a directory that matches no field.",
                )
            middle = path.parts[1:-1]
            if info is not None and len(middle) == 1 and middle[0] in info.options:
                # The directory of an option holds configs of the group.
                selection = f"{first}={middle[0]}/{path.name}"
            else:
                # A nested directory holds the configs of a nested field.
                selection = f"{format_path((first, *middle))}={path.name}"
            raise _error(
                source,
                f"{name!r} is not a primary config: the directory "
                f"{self.config_dir.name}/{first}/ is named after the field "
                f"{first!r}, so its files are named configs for that field. "
                f"Select one with {selection}.",
            )
        found = find_file(self.config_dir / path.parent, path.name)
        if found is None:
            available = self.primary_configs()
            listing = (
                f"\nPrimary configs: {', '.join(available)}"
                if available
                else f"\nThere are no primary configs in {self.config_dir}."
            )
            dotted = ""
            if "." in clean:
                slashed = clean.replace(".", "/")
                dotted = (
                    f"\nA primary config in a subdirectory is named with "
                    f"slashes, as in {slashed!r}."
                )
            raise _error(
                source,
                f"There is no primary config called {name!r} in "
                f"{self.config_dir}.{listing}{dotted}"
                f"{did_you_mean(clean, available)}",
            )
        return found

    def primary_configs(self) -> list[str]:
        """The names of all primary configs, as `--config-name` takes them."""
        return list(self._primary_files())

    def primary_config_docs(self) -> dict[str, str]:
        """The primary configs, as `--config-name` takes them, with their docs."""
        return {
            name: self._file_doc(path) for name, path in self._primary_files().items()
        }

    def _primary_files(self) -> dict[str, Path]:
        """The files of all primary configs, by the names that select them."""
        if self.config_dir is None:
            return {}
        reserved = self.root_field_names()
        paths: list[Path] = []
        for path in sorted(self.config_dir.rglob("*")):
            if not path.is_file() or path.suffix not in SUFFIXES:
                continue
            relative = path.relative_to(self.config_dir)
            if len(relative.parts) > 1 and relative.parts[0] in reserved:
                continue
            # A file that no name can select is left out; the validator
            # reports it.
            if not all(_is_file_name(part) for part in relative.with_suffix("").parts):
                continue
            paths.append(path)
        check_unique(paths)
        return {
            path.relative_to(self.config_dir).with_suffix("").as_posix(): path
            for path in paths
        }

    # -- applying files ----------------------------------------------------

    def _apply_primary(
        self, root: Node, name: str, source: str, chain: tuple[Path, ...]
    ) -> None:
        path = self.primary_file(name, source)
        if path in chain:
            raise _error(
                source,
                f"The primary config {name!r} extends itself through '_self_': "
                + " -> ".join(p.name for p in (*chain, path)),
            )
        file = self._load(path)
        if file.base is not None:
            self._apply_primary(root, file.base, file.label, (*chain, path))
        root.touched = True
        self._apply_body(root, file)

    def _apply_body(self, node: Node, file: ConfigFile) -> None:
        """Apply the `_defaults_` of a file other than `_self_`, then its values."""
        if hint := _hydra_defaults_hint(file, node.fields):
            raise _error(
                file.label,
                f"{_HYDRA_DEFAULTS_KEY!r} is not a field of {node.describe()}.{hint}",
            )
        _check_no_top_level_replace(node, file)
        # A `_replace_` in the file drops what was set before this point.
        since = next_step()
        # What the file switches off here, it cannot set among its values.
        switched_off: dict[KeyPath, str] = {}
        # Shortest path first: `model.norm` is inside `model` and is applied later.
        for path, name in sorted(file.defaults.items(), key=lambda kv: len(kv[0])):
            key = format_path(path)
            source = f"{file.label}, in the entry {key!r} of '_defaults_'"
            parent, info = self._locate(node, path, source)
            if info.kind is Kind.VALUE:
                raise _error(
                    source,
                    f"{key!r} is a value of {parent.describe()}, not a subconfig "
                    "or a group, so there is nothing to select for it. Set it "
                    "as a value, outside '_defaults_'.",
                )
            if name is None:
                if not info.optional:
                    raise _error(source, self._defaults_null_message(parent, info))
                parent.switch_off(info)
                switched_off[path] = key
                continue
            if name == SOME:
                self._switch_on(parent, info, source)
                continue
            self._select(parent, info, name, source, file.label)
        self._apply_values(
            node, file.values, file.label, since=since, switched_off=switched_off
        )

    def _apply_values(
        self,
        node: Node,
        values: dict[Any, Any],
        label: str,
        *,
        since: int,
        command_line: bool = False,
        switched_off: dict[KeyPath, str] | None = None,
        prefix: KeyPath = (),
    ) -> None:
        """Apply the values of a file, or of a dict on the command line.

        A mapping goes into a subconfig or a group. In a file, an optional
        subconfig or group that is off takes no mapping and no null: they are
        switched on and off under `_defaults_`. `switched_off` maps what the
        file switched off there, by its path below the node of the file, to
        the entry; the file cannot give it a value as well. On the command
        line, a dict switches an optional subconfig on, null switches an
        optional subconfig or group off, and null is an error for any other.
        A dict on the command line holds no mapping for a dataclass. `prefix`
        is the path of `node` below the node of the file.

        A mapping for a subconfig or a group is merged into what was set
        before: its keys are declared. A value replaces what was set before,
        mappings in it included, since their keys are not declared. `since` is
        when the layer started: a `_replace_` for a TypedDict drops what was
        set before it.
        """
        values = self._replace(node, values, label, since)
        for key, value in values.items():
            info = node.fields.get(key) if isinstance(key, str) else None
            if info is None and key == DOC_KEY and not command_line:
                raise _error(
                    label,
                    f"'{DOC_KEY}' is under {node.describe()}, but it describes "
                    f"the whole file, so it goes at the top level of the file.",
                )
            if info is None:
                raise _error(label, unknown_key_message(node, str(key)))
            if info.kind is Kind.VALUE:
                if not command_line:
                    _check_null_for_a_dict(node, info, value, label)
                _check_value_replaces(node, info, value, label)
                merged = _merged_value(
                    node.value(info),
                    to_json_form(value),
                    _MergePlace(node, (*node.path, info.name), label),
                )
                node.set_value(info.name, merged, label)
                continue
            path = format_path((*node.path, info.name))
            if switched_off is not None:
                _check_not_switched_off(
                    switched_off, (*prefix, info.name), path, value, label
                )
            if value is None:
                # On the command line, null switches an optional subconfig or
                # group off. In a file, it is an error: they are switched off
                # under `_defaults_`, and a key with nothing under it, which
                # YAML reads as null, may have been meant to leave them alone.
                if not command_line:
                    message = self._file_null_message(node, info, prefix)
                    raise _error(label, message)
                if not info.optional:
                    raise _error(label, self._null_message(node, info))
                node.switch_off(info)
                continue
            if not isinstance(value, dict):
                raise _error(
                    label,
                    _not_a_mapping_message(
                        path, info, value, command_line=command_line
                    ),
                )
            if command_line and not _holds_typeddicts(info):
                raise _error(label, self._dataclass_dict_message(node, info, value))
            if node.is_off(info) and info.kind is Kind.CONFIG and not command_line:
                raise _error(
                    label, self._file_mapping_off_message(node, info, value, prefix)
                )
            self._apply_values(
                self._mapping_child(node, info, label),
                value,
                label,
                since=since,
                command_line=command_line,
                switched_off=switched_off,
                prefix=(*prefix, info.name),
            )

    def _file_null_message(self, node: Node, info: FieldInfo, prefix: KeyPath) -> str:
        """The error for null among the values of a file, for a subconfig or group."""
        path = (*node.path, info.name)
        key = format_path(path)
        what = "group" if info.kind is Kind.GROUP else "subconfig"
        if info.optional:
            lines = [
                f"{key!r} is an optional {what} of {node.describe()}, and cannot "
                f"be null among the values of a config file, nor a key with "
                f"nothing under it, which YAML reads as null. (In Hydra, this "
                f"switches it off.)",
                f"To switch it off, write the entry under '_defaults_':\n"
                f"{defaults_block((*prefix, info.name), None)}",
            ]
        else:
            lines = [
                f"{self._null_message(node, info)} A key with nothing under it "
                f"is null too, to YAML."
            ]
        lines.append("To leave it as it is, leave out the key.")
        if _holds_typeddicts(info):
            lines.append(
                f"To drop what was set in it before: {info.name}: "
                f"{{{REPLACE_KEY}: true}}"
            )
        return "\n".join(lines)

    def _file_mapping_off_message(
        self, node: Node, info: FieldInfo, value: dict[Any, Any], prefix: KeyPath
    ) -> str:
        """The error for a mapping in a file, for an optional subconfig that is off."""
        assert info.config_cls is not None
        name = info.config_cls.__name__
        key = format_path((*node.path, info.name))
        return (
            f"{key!r} is an optional subconfig of {node.describe()} "
            f"({name} | None), and it is switched off (null), so a mapping "
            f"cannot set its fields ({format_value(value)}). (In Hydra, the "
            f"mapping switches it on.)\n"
            f"To switch it on, with the defaults of {name}, write the entry "
            f"under '_defaults_' of the same file, and the mapping applies "
            f"on top:\n{defaults_block((*prefix, info.name), SOME)}"
        )

    def _switch_on(self, parent: Node, info: FieldInfo, source: str) -> None:
        """Switch on the optional subconfig `info`, for `_some_`.

        If it is off, it starts from the defaults of its class; if it is on,
        it stays as it is.
        """
        key = format_path((*parent.path, info.name))
        if info.kind is Kind.GROUP:
            first = next(iter(info.options))
            raise _error(
                source,
                f"{key!r} is a group of {parent.describe()}, and {SOME} "
                f"switches on an optional subconfig, whose class has no name. An "
                f"option of a group is selected by its name, which also "
                f"switches on an optional group: {key}={first} on the command "
                f"line, or {defaults_entry((*parent.path, info.name), first)} "
                f"under '_defaults_' in a config "
                f"file.{self._available((*parent.path, info.name), info)}",
            )
        if not info.optional:
            assert info.config_cls is not None
            name = info.config_cls.__name__
            raise _error(
                source,
                f"{key!r} is a subconfig of {parent.describe()}, and its type "
                f"is {name}, not {name} | None, so it is always on. {SOME} "
                f"switches on an optional subconfig; remove it.",
            )
        parent.switch_on(info)

    # -- selections --------------------------------------------------------

    def _locate(
        self, start: Node, path: KeyPath, source: str, value: Any = MISSING
    ) -> tuple[Node, FieldInfo]:
        """Follow `path` from `start`; return the last node and the field in it.

        `value` is what is to be set at `path`, if anything, for the error
        when the path goes through an optional subconfig or group that is off.
        """
        node, info, _ = self._walk(start, path, source, value, undeclared=False)
        return node, info

    def _locate_undeclared(
        self, root: Node, override: Override
    ) -> tuple[Node, FieldInfo, KeyPath]:
        """Follow the path of `+key=value` to the field that holds a dict.

        Return the node, the field, and the path of the key inside the
        field's dict. A path that ends at a declared key, or that names a
        key that a config class does not declare, is an error.
        """
        path = override.key
        source = repr(override.text)
        value = _plain_value(override)
        hint = _added_config_hint(override)
        node, info, rest = self._walk(
            root, path, source, value, undeclared=True, hint=hint
        )
        if not rest:
            key = format_path(path)
            what = (
                "a key of the TypedDict"
                if is_typeddict_class(node.cls)
                else "a field of the dataclass"
            )
            shown = "VALUE" if value is MISSING else format_value(value)
            raise _error(
                source,
                f"{key!r} is {what} {node.describe()}, so it is declared, "
                f"and '+' is not needed: {key}={shown}. '+' sets a key inside "
                f"a dict, which no config class declares.",
            )
        return node, info, rest

    def _walk(
        self,
        start: Node,
        path: KeyPath,
        source: str,
        value: Any,
        *,
        undeclared: bool,
        hint: str = "",
    ) -> tuple[Node, FieldInfo, KeyPath]:
        """Follow `path` from `start` through the subconfigs and groups.

        Return the last node, the field in it, and what is left of the path.
        Only with `undeclared` does the walk stop at a field that holds a
        value before the end of the path; otherwise that is an error.
        `hint` goes at the end of the error for a key that is not declared.
        """
        node = start
        for index, segment in enumerate(path):
            info = node.fields.get(segment)
            if info is None and segment == REPLACE_KEY:
                parent = format_path(node.path)
                example = f": {parent}={{...}}" if parent else ""
                raise _error(
                    source,
                    f"{REPLACE_KEY!r} is not a field of {node.describe()}. In a "
                    f"config file, {REPLACE_KEY}: true goes into the mapping for a "
                    f"TypedDict, which then replaces what was set before instead "
                    f"of merging. On "
                    f"the command line, a dict replaces anyway{example}",
                )
            if info is None:
                message = unknown_key_message(node, segment)
                if undeclared:
                    message += "\n" + _closed_message(node) + hint
                raise _error(source, message)
            if index == len(path) - 1:
                return node, info, ()
            if info.kind is Kind.VALUE:
                rest = path[index + 1 :]
                if undeclared:
                    return node, info, rest
                raise _error(source, _value_has_no_key_message(node, info, rest, value))
            if node.is_off(info):
                rest = path[index + 1 :]
                raise _error(source, switched_off_message(node, info, rest, value))
            node = self._child(node, info, source)
        raise AssertionError("an empty path")

    def _child(self, parent: Node, info: FieldInfo, source: str) -> Node:
        """The node of a subconfig or group field.

        An error if no option is selected, or if an optional subconfig or
        group is off.
        """
        child = parent.children.get(info.name)
        if child is not None:
            return child
        if parent.is_off(info):
            raise _error(source, switched_off_message(parent, info))
        path = format_path((*parent.path, info.name))
        hint = f" To switch it off: {path}=null." if info.optional else ""
        raise _error(
            source,
            f"No option is selected for the group {path!r}. "
            f"Options: {', '.join(info.options)}.{hint}",
        )

    def _mapping_child(self, parent: Node, info: FieldInfo, source: str) -> Node:
        """The node that a mapping, or a preset, for the field `info` goes into.

        It switches an optional subconfig on; an optional group is switched
        on only by selecting an option.
        """
        if info.optional and info.kind is Kind.CONFIG:
            return parent.switch_on(info)
        child = self._child(parent, info, source)
        child.touched = True
        return child

    def _selection_name(self, override: Override, info: FieldInfo) -> str:
        source = repr(override.text)
        key = override.key_text
        what = "a config group" if info.kind is Kind.GROUP else "a subconfig"
        if override.is_sweep:
            raise _error(
                source,
                "The value is a sweep over several values. Add --multirun to "
                "run one job per value.",
            )
        if not isinstance(override.value, str):
            raise _error(
                source,
                f"{key!r} is {what}, so the value has to be the name of a "
                f"config for it, not {override.value!r}."
                f"{_tuple_hint(key, info, override.value, command_line=True)}"
                f"{self._available(override.key, info)}",
            )
        return override.value

    def _available(self, path: KeyPath, info: FieldInfo) -> str:
        lines = ""
        if info.options:
            lines += f"\nOptions: {', '.join(info.options)}"
        files = self.named_configs(path, info)
        if files:
            label = "From files" if info.kind is Kind.GROUP else "Presets"
            lines += f"\n{label}: {', '.join(files)}"
        elif info.kind is Kind.CONFIG:
            directory = self.directory(path)
            where = f" (looked in {directory})" if directory is not None else ""
            lines += f"\nThere are no config files for {format_path(path)!r}{where}."
        return lines

    def _select(
        self, parent: Node, info: FieldInfo, name: str, source: str, origin: str
    ) -> None:
        """Select the config called `name` for the field `info` of `parent`.

        `source` says where the selection is, for error messages, and `origin`
        is the file that makes it, or the override. What the selection drops
        is recorded, for the warning at the end.
        """
        # The node is replaced, for an option of a group and for a preset alike.
        old = parent.children.get(info.name)
        start = next_step()
        self._select_config(parent, info, name, source, ())
        node = parent.children[info.name]
        node.selection = Selection(name, origin, start, next_step())
        if old is not None and self._drops is not None:
            covering = (old.selection,) if old.selection is not None else ()
            dropped = tuple(_explicit(old, covering))
            if dropped:
                self._drops.append(_Drop(node.path, name, origin, dropped))

    def _select_config(
        self,
        parent: Node,
        info: FieldInfo,
        name: str,
        source: str,
        chain: tuple[Path, ...],
    ) -> None:
        """Apply the config called `name` for the field `info` of `parent`."""
        path = (*parent.path, info.name)
        if name == SOME:
            # A direct entry or override is handled before; this is `_self_`.
            raise _error(
                source,
                f"{SOME} is not the name of a config, so '_self_' cannot name "
                f"it. It switches an optional subconfig on, as an entry under "
                f"'_defaults_' of the file that holds the subconfig, as in "
                f"{info.name}: {SOME}, or on the command line, as in "
                f"{format_path(path)}={SOME}. A config for "
                f"{format_path(path)!r} switches it on anyway.",
            )
        if info.kind is Kind.GROUP and name in info.options:
            # Naming an option starts the node again from the class defaults.
            node = parent.new_child(info, name)
            node.touched = True
            parent.off.pop(info.name, None)
            return

        option, stem = self._split_name(path, info, name, source)
        directory = self.directory(path if option is None else (*path, option))
        file_path = find_file(directory, stem) if directory is not None else None
        if file_path is None:
            candidates = [*info.options, *self.named_configs(path, info)]
            kind = "option or config" if info.kind is Kind.GROUP else "config"
            raise _error(
                source,
                f"{format_path(path)!r} has no {kind} called {name!r}."
                f"{self._available(path, info)}{did_you_mean(name, candidates)}",
            )
        if file_path in chain:
            raise _error(
                source,
                f"The config {name!r} for {format_path(path)!r} extends itself "
                "through '_self_': " + " -> ".join(p.name for p in (*chain, file_path)),
            )
        file = self._load(file_path)
        # A file in the directory of an option extends the option, unless its
        # `_self_` names another config.
        base = file.base if file.base is not None else option
        if base is not None:
            self._select_config(
                parent,
                info,
                base,
                f"{file.label}, in the entry '_self_' of '_defaults_'",
                (*chain, file_path),
            )
        elif info.kind is Kind.CONFIG:
            # A chain of presets ends at the class defaults, as a chain of
            # named configs for a group ends at an option.
            parent.new_child(info)
            parent.off.pop(info.name, None)
        else:
            raise _error(
                file.label,
                f"A config for the group {format_path(path)!r} has to say which "
                f"option it extends:\n    _defaults_:\n      _self_: <option>\n"
                f"A file in the directory of an option, such as "
                f"{'/'.join(path)}/<option>/, extends that option without it."
                f"{self._available(path, info)}"
                f"{_hydra_defaults_hint(file, _option_fields(info))}",
            )
        node = self._mapping_child(parent, info, source)
        if option is not None and node.option != option:
            raise _error(
                file.label,
                f"The file is in the directory of the option {option!r} of "
                f"{format_path(path)!r}, so it has to extend {option!r}, but its "
                f"chain of '_self_' ends at the option {node.option!r}. Move "
                f"the file, or let its '_self_' name {option!r} or a config "
                f"that extends it.",
            )
        self._apply_body(node, file)

    def _split_name(
        self, path: KeyPath, info: FieldInfo, name: str, source: str
    ) -> tuple[str | None, str]:
        """The option whose directory a config `option/name` is in, and the name.

        A name without a slash is in the field's own directory: `None`.
        """
        where = format_path(path)
        if "/" not in name:
            if not _is_file_name(name):
                raise _error(
                    source,
                    f"{where!r} has no config called {name!r}. The name of a "
                    f"config is the name of its file, without '..', a "
                    f"backslash or a drive.{self._available(path, info)}",
                )
            return None, name
        option, _, stem = name.partition("/")
        if info.kind is not Kind.GROUP:
            raise _error(
                source,
                f"{where!r} is a subconfig, and has no config called {name!r}: "
                f"only a group has directories in its directory, one for each "
                f"option, and a name with a slash is a config in one of them."
                f"{self._available(path, info)}",
            )
        if option not in info.options or not _is_file_name(stem):
            raise _error(
                source,
                f"{where!r} has no config called {name!r}. A name with a slash "
                f"is a config in the directory of an option of the group, as "
                f"in OPTION/NAME, one level deep, where NAME is the name of "
                f"the file, without '..', a backslash or a drive."
                f"{self._available(path, info)}",
            )
        return option, stem


# -- what a selection drops ----------------------------------------------


@dataclass(frozen=True)
class _Dropped:
    """A value, or a selection, that a lower layer set under a replaced node."""

    path: KeyPath
    value: Any
    """The value as it was set, or the name of what was selected."""
    origin: str
    is_selection: bool

    def describe(self) -> str:
        verb = "selected" if self.is_selection else "set"
        text = f"{format_path(self.path)}={format_value(self.value)}"
        return f"{text!r}, {verb} in {_quote_origin(self.origin)}"


@dataclass(frozen=True)
class _Drop:
    """A selection that replaced a node, and what it dropped there."""

    path: KeyPath
    name: str
    origin: str
    dropped: tuple[_Dropped, ...]

    def message(self, lost: Sequence[_Dropped]) -> str:
        where = format_path(self.path)
        who = _quote_origin(self.origin)
        who = who[0].upper() + who[1:]
        lines = "".join(f"\n    {item.describe()}" for item in lost)
        if len(lost) == 1:
            drops, keep = "a value that was", "the value, set it"
        else:
            drops, keep = "values that were", "the values, set them"
        return (
            f"{who} resets the config values in {where!r} to the values given "
            f"by {self.name!r}. This drops {drops} set for {where!r} before:"
            f"{lines}\nTo keep {keep} again after the selection; in the file "
            f"that makes the selection, or on the command line."
        )


def _quote_origin(origin: str) -> str:
    """An override as "the override '...'", and a file's path in backticks."""
    return origin if origin.startswith("the override ") else f"`{origin}`"


def _covered(step: int, selections: Sequence[Selection]) -> bool:
    return any(selection.covers(step) for selection in selections)


def _explicit(node: Node, selections: tuple[Selection, ...]) -> Iterator[_Dropped]:
    """What was set under `node` other than by the selections that made it.

    `selections` are those of the replaced node and of the nodes on the way
    down to `node`: what they brought goes along with the config.
    """
    for name, step in node.steps.items():
        if not _covered(step, selections):
            yield _Dropped(
                (*node.path, name),
                node.values[name],
                node.sources[name],
                is_selection=False,
            )
    for child in node.children.values():
        inner = selections
        if child.selection is not None:
            if not _covered(child.selection.start, selections):
                selection = child.selection
                yield _Dropped(
                    child.path, selection.name, selection.origin, is_selection=True
                )
            inner = (*selections, child.selection)
        yield from _explicit(child, inner)


def _value_has_no_key_message(
    node: Node, info: FieldInfo, rest: KeyPath, value: Any
) -> str:
    """The error for a dotted path that goes on past a field that holds a value."""
    here = format_path((*node.path, info.name))
    example = "{...}" if value is MISSING else format_value(nest(rest, value))
    message = (
        f"{here!r} is a value, not a subconfig, so it has no key "
        f"{format_path(rest)!r}. On the command line, a dict value is given as "
        f"a whole, and replaces the dict that it holds: {here}={example}"
    )
    if _takes_a_mapping(info):
        shown = "VALUE" if value is MISSING else format_value(value)
        message += (
            f"\nTo set one key of the dict and keep the others: "
            f"+{here}.{format_path(rest)}={shown}"
        )
    return message


def _added_config_hint(override: Override) -> str:
    """For `+key=value` with a key of the root, the hint about `+NAME`.

    `+presets=debug` is how Hydra adds a config on top; in nematocyte, the
    name of the file is written without `=`. The hint goes with the error
    for a key that the root does not declare.
    """
    value_text = override.text.partition("=")[2].strip(" \t")
    if len(override.key) != 1 or not value_text:
        return ""
    name = f"{override.key[0]}/{value_text}"
    return (
        f"\nTo apply the primary config {name!r} on top of the one from "
        f"--config-name, '+' takes its name without '=': +{name}"
    )


def _closed_message(node: Node) -> str:
    """Why `+key=value` cannot add a key to the node's class."""
    if is_typeddict_class(node.cls):
        return (
            f"'+' sets a key inside a dict. {node.class_name} is a TypedDict, "
            "and a TypedDict is closed: it has only the keys that it declares."
        )
    return (
        f"'+' sets a key inside a dict. {node.class_name} is a dataclass, "
        "which has only the fields that it declares."
    )


def _set_in_dict(
    node: Node, info: FieldInfo, rest: KeyPath, value: Any, source: str
) -> None:
    """Set the key at `rest` inside the dict that the field `info` holds.

    The other keys stay. Every mapping on the way has to be there already;
    only the last key can be new. The default of the field is not changed:
    the mappings on the way are copied.
    """
    field = (*node.path, info.name)
    current = node.value(info)
    if current is MISSING or current is None or not isinstance(current, Mapping):
        if current is MISSING:
            holds = "is not set"
        elif current is None:
            holds = "is null"
        else:
            holds = f"holds {format_value(current)}, not a dict"
        raise _error(
            source,
            f"{format_path(field)!r} of {node.describe()} {holds}, so there is "
            f"no dict to set the key {format_path(rest)!r} in. '+' only sets a "
            f"key in a dict that is there. To set the whole dict: "
            f"{format_path(field)}={format_value(nest(rest, value))}",
        )
    root: dict[Any, Any] = dict(cast("Mapping[Any, Any]", current))
    mapping = root
    for index, segment in enumerate(rest[:-1]):
        inner = mapping.get(segment, MISSING)
        if not isinstance(inner, Mapping):
            here = (*field, *rest[: index + 1])
            holds = (
                "is not set"
                if inner is MISSING
                else f"holds {format_value(inner)}, not a dict"
            )
            remaining = rest[index + 1 :]
            raise _error(
                source,
                f"{format_path(here)!r}, in the dict {format_path(field)!r} of "
                f"{node.describe()}, {holds}, so there is no dict to set the "
                f"key {format_path(remaining)!r} in. '+' only sets a key in a "
                f"dict that is there. To set it as a whole: "
                f"+{format_path(here)}={format_value(nest(remaining, value))}",
            )
        copied: dict[Any, Any] = dict(cast("Mapping[Any, Any]", inner))
        mapping[segment] = copied
        mapping = copied
    mapping[rest[-1]] = value
    node.set_value(info.name, root, f"the override {source}")


def _not_a_mapping_message(
    path: str, info: FieldInfo, value: Any, *, command_line: bool
) -> str:
    """The error for a value of a subconfig or a group that is not a mapping."""
    hint = ""
    if isinstance(value, str) and command_line:
        hint = (
            f"\nTo select the config called {value!r} for {path!r}: "
            f"{path}={format_value(value)}"
        )
    elif isinstance(value, str):
        hint = (
            f"\nTo select the config called {value!r} for {path!r}, "
            f"write it under '_defaults_'."
        )
    else:
        hint = _tuple_hint(path, info, value, command_line=command_line)
    what = "a group" if info.kind is Kind.GROUP else "a subconfig"
    return (
        f"{path!r} is {what}, so its value has to be a mapping of its fields, "
        f"not {value!r}.{hint}"
    )


def _tuple_hint(path: str, info: FieldInfo, value: Any, *, command_line: bool) -> str:
    """How to select an option that was given as it is built: `[name, {...}]`."""
    if not info.as_tuple or not isinstance(value, list) or len(value) != 2:
        return ""
    name, fields = cast("list[Any]", value)
    if not isinstance(name, str) or name not in info.options:
        return ""
    if not isinstance(fields, dict):
        return ""
    fields = cast("dict[Any, Any]", fields)
    if command_line:
        dotted = "".join(
            f" {path}.{key}={format_value(item)}" for key, item in fields.items()
        )
        return (
            f"\nThe option is selected by its name, and its fields are set one by "
            f"one: {path}={name}{dotted}"
        )
    return (
        f"\nThe option is selected by its name under '_defaults_', as in "
        f"{defaults_entry(tuple(path.split('.')), name)}, and the value has only "
        f"its fields: {info.name}: {format_value(fields)}"
    )


def _check_null_for_a_dict(node: Node, info: FieldInfo, value: Any, label: str) -> None:
    """In a file, null for a value that is a dict, and cannot be `None`, is an error.

    A key with nothing under it is null to YAML, and may have been meant as
    an empty dict, which is written `{}`.
    """
    if value is not None or _takes_none(info) or not _takes_a_mapping(info):
        return
    key = format_path((*node.path, info.name))
    raise _error(
        label,
        f"{key!r} of {node.describe()} holds a dict, and its type does not "
        f"allow None, so it cannot be null, nor a key with nothing under it, "
        f"which YAML reads as null. An empty dict is written "
        f"{info.name}: {{}}, which replaces what was set in it before; to "
        f"leave it as it is, leave out the key.",
    )


def _check_not_switched_off(
    switched_off: dict[KeyPath, str],
    here: KeyPath,
    path: str,
    value: Any,
    label: str,
) -> None:
    """A file cannot give a value to what it switches off under `_defaults_`."""
    entry = switched_off.get(here)
    if entry is not None:
        shown = "nothing under it" if value is None else format_value(value)
        raise _error(
            label,
            f"{path!r} is switched off in the entry {entry!r} of '_defaults_', "
            f"and the same file gives it a value among the values ({shown}). "
            f"Remove one of the two.",
        )


def _holds_typeddicts(info: FieldInfo) -> bool:
    """Whether the subconfig or group `info` is a TypedDict, or a group of them."""
    if info.kind is Kind.CONFIG:
        assert info.config_cls is not None
        return is_typeddict_class(info.config_cls)
    return all(is_typeddict_class(cls) for cls in info.options.values())


def _dotted(
    node: Node | None, value: dict[Any, Any], path: KeyPath
) -> Iterator[tuple[KeyPath, Any]]:
    """The dotted keys that a dict for `node` at `path` stands for.

    They go down to the first field that holds a value, or that is not known.
    """
    for key, inner in value.items():
        here = (*path, str(key))
        info = (
            node.fields.get(key) if node is not None and isinstance(key, str) else None
        )
        if info is None or info.kind is Kind.VALUE or not isinstance(inner, dict):
            yield here, inner
            continue
        child = node.children.get(info.name) if node is not None else None
        yield from _dotted(child, cast("dict[Any, Any]", inner), here)


def _check_no_replace(override: Override) -> None:
    """A dict on the command line always replaces, so it has no `_replace_`."""
    for path, _ in _replace_paths(override.value):
        where = format_path((*override.key, *path))
        raise _error(
            repr(override.text),
            f"{REPLACE_KEY!r} is in the dict for {where!r}. On the command "
            f"line, a dict replaces what was set before, always, so leave out "
            f"the key. To set one key and keep the others, give it on its "
            f"own: {where}.KEY=VALUE for a TypedDict, or +{where}.KEY=VALUE for "
            f"a dict. In a config file, {REPLACE_KEY}: true makes "
            f"the mapping for a TypedDict replace instead of merging, and "
            f"{REPLACE_KEY}: false makes the mapping for a dict merge one level "
            f"instead of replacing.",
        )


def _plain_value(override: Override) -> Any:
    """The value of `override`, or ``MISSING`` for `~key` or a sweep."""
    if override.unset or override.is_sweep:
        return MISSING
    return override.value


def _check_unset(override: Override, parent: Node, info: FieldInfo) -> None:
    """`~key` leaves out only a `NotRequired` key of a `TypedDict`."""
    source = repr(override.text)
    key = override.key_text
    if not is_typeddict_class(parent.cls):
        hint = ""
        if _takes_none(info):
            hint = f" To set it to None: {key}=null"
        raise _error(
            source,
            f"{key!r} is a field of the dataclass {parent.describe()}, so it "
            "cannot be left out. '~' leaves out a NotRequired key of a "
            f"TypedDict.{hint}",
        )
    if info.required:
        raise _error(
            source,
            f"{key!r} is a required key of {parent.describe()}, so it cannot "
            "be left out. '~' leaves out a NotRequired key of a TypedDict.",
        )


def _check_no_top_level_replace(node: Node, file: ConfigFile) -> None:
    """`_replace_` is not at the top level of a file.

    For a primary config, it would replace the whole config. A named config
    is applied by a selection, which starts its node again anyway; what the
    file's chain of `_self_` set is dropped by not extending it.
    """
    if REPLACE_KEY not in file.values:
        return
    if not node.path:
        raise _error(
            file.label,
            f"{REPLACE_KEY!r} is at the top level of the file, which is the "
            f"whole of {node.describe()}. The whole config is always merged, "
            f"and cannot be replaced, so leave out the key. {REPLACE_KEY!r} "
            "goes into the mapping for a TypedDict subconfig or group, or for "
            "a dict.",
        )
    key = format_path(node.path)
    hint = ""
    if file.base is not None:
        hint = (
            f" To leave out what the config {file.base!r} sets, remove the "
            f"entry '_self_' from '_defaults_'."
        )
    raise _error(
        file.label,
        f"{REPLACE_KEY!r} is at the top level of the file, which is a config "
        f"for {node.describe()}. Selecting a config for {key!r} starts "
        f"it again from its class, so there is nothing to replace or merge "
        f"into: leave out the key.{hint} {REPLACE_KEY!r} goes into the "
        "mapping for a TypedDict or a dict inside the file.",
    )


def _check_replace(node: Node, value: Any, label: str) -> None:
    """`_replace_` is true or false, and only for a `TypedDict`.

    `_replace_: true` replaces the TypedDict; `_replace_: false` merges into
    it, as a mapping without the key does. The node is below the top level
    of the file, which `_check_no_top_level_replace` has checked.
    """
    assert node.path
    where = f"{REPLACE_KEY!r} in the mapping for {format_path(node.path)!r}"
    if not is_typeddict_class(node.cls):
        raise _error(
            label,
            f"{where}: {node.describe()} is a dataclass, which is always "
            f"merged, and cannot be replaced, so leave out the key. "
            f"{REPLACE_KEY!r} replaces a TypedDict; a field of a dataclass is "
            "set back to its default by setting it again.",
        )
    if not isinstance(value, bool):
        raise _error(
            label,
            f"{where} is {format_value(value)}. It takes true, which replaces "
            f"what was set before under {node.describe()}, or false, which "
            "merges the mapping into it; false is what a mapping for a "
            "TypedDict does anyway, so the key can be left out.",
        )


def _replace_paths(value: Any, path: KeyPath = ()) -> Iterator[tuple[KeyPath, Any]]:
    """The places of the mappings in `value` that have `_replace_`, with its value."""
    if not isinstance(value, Mapping):
        return
    mapping = cast("Mapping[Any, Any]", value)
    if REPLACE_KEY in mapping:
        yield path, mapping[REPLACE_KEY]
    for key, inner in mapping.items():
        if key != REPLACE_KEY:
            yield from _replace_paths(inner, (*path, str(key)))


@dataclass(frozen=True)
class _MergePlace:
    """Where a mapping inside a value is merged, for error messages."""

    node: Node
    """The node that holds the value."""
    path: KeyPath
    """The path of the mapping, from the root."""
    label: str
    """The file that gives the mapping."""

    def inner(self, key: Any) -> _MergePlace:
        return dataclasses.replace(self, path=(*self.path, str(key)))


def _merged_value(current: Any, value: Any, place: _MergePlace) -> Any:
    """`value`, with each mapping in it that has `_replace_: false` merged.

    Such a mapping is merged one level into what is at its place: `current`
    for `value` itself, and for a mapping inside it what is under the same
    key once the level above has been merged. The keys that it does not give
    keep their values there; a key that it gives is replaced, unless its
    mapping has `_replace_: false` too. Over something that is not a mapping
    it replaces, as a mapping without the key does. The key `_replace_` is
    taken out of every mapping. The items of a list are not looked into.
    """
    if not isinstance(value, Mapping):
        return value
    mapping = cast("Mapping[Any, Any]", value)
    base: dict[Any, Any] = {}
    if mapping.get(REPLACE_KEY) is False:
        if isinstance(current, str) and "${" in current:
            where = format_path(place.path)
            raise _error(
                place.label,
                f"{REPLACE_KEY}: false in the mapping for {where!r}, in "
                f"{place.node.describe()}, would merge it into the "
                f"interpolation {current!r}, which is resolved only after the "
                "config files are composed, so there is no dict to merge into "
                "yet. To replace the interpolation with the mapping, leave out "
                "the key.",
            )
        if isinstance(current, Mapping):
            base = dict(cast("Mapping[Any, Any]", current))
    result = dict(base)
    for key, inner in mapping.items():
        if key != REPLACE_KEY:
            result[key] = _merged_value(base.get(key, MISSING), inner, place.inner(key))
    return result


def _check_value_replaces(node: Node, info: FieldInfo, value: Any, label: str) -> None:
    """`_replace_` in a mapping inside a value takes true or false.

    A value replaces what was set before, since the keys of a mapping in it
    are not declared, so true changes nothing; false merges the mapping one
    level into what was there.
    """
    for path, flag in _replace_paths(value):
        if not isinstance(flag, bool):
            where = format_path((*node.path, info.name, *path))
            raise _error(
                label,
                f"{REPLACE_KEY!r} in the mapping for {where!r}, in "
                f"{node.describe()}, is {format_value(flag)}. It takes true or "
                "false: false merges the mapping one level into the dict that "
                "was there, and true replaces it, which a dict does anyway, so "
                "true can be left out.",
            )


def _takes_a_mapping(info: FieldInfo) -> bool:
    """Whether the field accepts an empty dict, and so holds a mapping."""
    try:
        field_validator(info).validate_python({})
    except ValidationError:
        return False
    return True


def _takes_none(info: FieldInfo) -> bool:
    """Whether the field accepts `None`, as `key=null` would give it."""
    try:
        field_validator(info).validate_json("null", strict=True)
    except ValidationError:
        return False
    return True


def _is_lost(root: Node, replaced: KeyPath, item: _Dropped) -> bool:
    """Whether the composed tree lacks what was dropped, and could have it.

    Not lost: a field that the new config does not have, one that a layer
    above the selection set again, and one that ends up with the same value.
    """
    found = _parent_in_tree(root, replaced, item.path)
    if found is None:
        return False
    node, selections = found
    name = item.path[-1]
    info = node.fields.get(name)
    if info is None:
        return False
    if item.is_selection:
        child = node.children.get(name)
        if child is None or child.selection is None:
            return True
        set_again = not _covered(child.selection.start, selections)
        return not set_again and child.selection.name != item.value
    if info.kind is not Kind.VALUE:
        return True
    step = node.steps.get(name)
    set_again = step is not None and not _covered(step, selections)
    return not set_again and bool(node.value(info) != item.value)


def _parent_in_tree(
    root: Node, replaced: KeyPath, path: KeyPath
) -> tuple[Node, list[Selection]] | None:
    """The node that holds `path` now, and the selections that brought it.

    The selections are those of the replaced node and of the nodes below it
    on the way to `path`. `None` if the path is not in the tree any more.
    """
    node = root
    selections: list[Selection] = []
    for index, segment in enumerate(path[:-1]):
        child = node.children.get(segment)
        if child is None:
            return None
        node = child
        if index >= len(replaced) - 1 and node.selection is not None:
            selections.append(node.selection)
    return node, selections
