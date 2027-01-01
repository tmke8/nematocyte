"""Turning the composed tree into config instances, with one call to pydantic."""

from collections.abc import Iterator, Mapping
from dataclasses import MISSING
import json
from typing import Any, cast

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from ._core import class_adapter
from ._errors import TAG_KEY, ConfigError
from ._json_form import (
    Location,
    as_step,
    find_key,
    first_difference,
    is_json_form,
    to_json_form,
    with_options_as_pairs,
    without_json_form,
)
from ._overrides import format_value
from ._schema import (
    RESERVED_KEY,
    FieldInfo,
    Kind,
    field_validator,
    is_dict_or_frozendict,
)
from ._settings import Settings
from ._tree import Node, format_path, unknown_key_message

__all__ = ["build", "build_settings", "build_with_json", "validate"]


def _value_fields(node: Node, skip: str | None) -> Iterator[tuple[Node, FieldInfo]]:
    """Every field that holds a value in the tree under `node`, with its node.

    `skip` names a field of `node` to leave out.
    """
    for info in node.fields.values():
        if info.name == skip:
            continue
        if info.kind is Kind.VALUE:
            yield node, info
        else:
            child = node.children.get(info.name)
            if child is not None:
                yield from _value_fields(child, None)


def _json_problems(root: Node, skip: str | None) -> list[str]:
    """The errors for every value in the tree that JSON has no form for."""
    errors: list[str] = []
    for node, info in _value_fields(root, skip):
        value = node.value(info)
        if value is MISSING:
            continue
        found = without_json_form(value)
        if found is None:
            continue
        inner, part = found
        if info.name in node.sources:
            hint = "Write it as a string, a number, a bool, a list or a mapping."
        else:
            hint = (
                "A value that a config file cannot hold belongs in a field "
                "with init=False, set in __post_init__, or in a property."
            )
        errors.append(
            f"{_path_inside(node, info, inner)}: JSON has no form for {part!r} "
            f"({type(part).__name__}), so it cannot be checked. "
            f"{hint}\n    Value: {value!r} ({_origin(node, info)})"
            f"{_field_line(node, info)}"
        )
    return errors


def _reserved_key_problems(root: Node, skip: str | None) -> list[str]:
    """The errors for values with a key that means something else to nematocyte.

    `with_options_as_pairs` would take the mapping for the option of a group.
    A value can name the option of a dataclass if its type has an `Option`,
    such as ``list[Model]``, where `Model` is the type of a group.
    """
    errors: list[str] = []
    for node, info in _value_fields(root, skip):
        value = node.value(info)
        inside = find_key(value, TAG_KEY)
        if inside is None or info.type.has_named_options():
            continue
        errors.append(
            f"{_path_inside(node, info, inside)}: the key {TAG_KEY!r} is reserved "
            f"for the option of a group, and cannot be used inside a value."
            f"\n    Value: {value!r} ({_origin(node, info)})"
            f"{_field_line(node, info)}"
        )
    return errors


def _locate(node: Node, loc: Location) -> tuple[Node, FieldInfo | None, Location]:
    """The node and the field that an error of pydantic is about.

    The rest of the location is inside the value of the field; with no
    field, it is inside the node. What pydantic puts into the location for
    the option of a group is skipped.
    """
    current = node
    index = 0
    while index < len(loc):
        key = loc[index]
        info = current.fields.get(key) if isinstance(key, str) else None
        if info is None:
            return current, None, loc[index:]
        child = current.children.get(info.name)
        if info.kind is Kind.VALUE or child is None:
            return current, info, loc[index + 1 :]
        index = _after_group(info, loc, index)
        current = child
    return current, None, ()


def _after_group(info: FieldInfo, loc: Location, index: int) -> int:
    """The index in `loc` of what is inside the subconfig or group `info`.

    `index` is that of the name of the field. After it, pydantic puts the
    option if the union has a `Discriminator`. For a group of dataclasses or
    of tuples, it puts a description of the tuple that it tried, one for each
    union around it, and then the index in the tuple: 0 for the name, and 1
    for the fields.
    """
    if not info.is_pair:
        return index + (2 if info.tagged else 1)
    index += 1
    while index < len(loc) and isinstance(loc[index], str):
        index += 1
    return index + 1


def _tuples_on_the_way(node: Node, loc: Location) -> Iterator[Location]:
    """The locations inside the pairs of groups that an error is in.

    Each goes up to the index in the tuple.
    """
    index = 0
    while index < len(loc):
        key = loc[index]
        info = node.fields.get(key) if isinstance(key, str) else None
        child = node.children.get(info.name) if info is not None else None
        if info is None or child is None:
            return
        index = _after_group(info, loc, index)
        if info.is_pair and index <= len(loc):
            yield loc[:index]
        node = child


def _of_the_selected_options(
    node: Node, errors: list[ErrorDetails]
) -> list[ErrorDetails]:
    """The errors without those for the options that are not selected.

    If the selected option of a group of dataclasses or of tuples has an error,
    pydantic reports the errors of every other option too. Those do not fit the
    name of the option, which is an error at the index 0 of the tuple.
    """
    others = {
        location[:-1]
        for error in errors
        for location in _tuples_on_the_way(node, error["loc"])
        if location == error["loc"] and location[-1] == 0
    }
    return [
        error
        for error in errors
        if not any(
            location[:-1] in others
            for location in _tuples_on_the_way(node, error["loc"])
        )
    ]


def _path_inside(node: Node, info: FieldInfo, inside: Location) -> str:
    """The path of a part of a value, such as `opt.layers[0].width`."""
    text = format_path((*node.path, info.name))
    for part in inside:
        if isinstance(part, str) and part.isidentifier():
            text += f".{part}"
        else:
            text += f"[{part!r}]"
    return text


def _split_location(
    value: Any, error: ErrorDetails
) -> tuple[Location, list[str], bool]:
    """Tell the path into a value from the names of types, in an error of pydantic.

    In a union, pydantic puts the member that it tried into the location, as in
    `("list[int]", 1)`. A part that is not in the value is such a name, apart
    from a key or an item that is missing.

    The last result is whether the error is that the mapping at the path has
    the name of another option than the one that pydantic tried.
    """
    path: list[int | str] = []
    names: list[str] = []
    location = error["loc"]
    in_option = False
    for index, part in enumerate(location):
        missing = error["type"] == "missing" and index == len(location) - 1
        if isinstance(value, Mapping):
            mapping = cast("Mapping[Any, Any]", value)
            if TAG_KEY in mapping and not in_option:
                # pydantic got a list of the option and the fields.
                if part == 0:
                    return tuple(path), [], True
                in_option = part == 1
                continue
            in_option = False
            key = next((key for key in mapping if str(key) == str(part)), MISSING)
            if key is not MISSING:
                path.append(as_step(key))
                value = mapping[key]
                continue
        elif isinstance(value, list) and isinstance(part, int):
            path.append(part)
            value = value[part] if part < len(value) else MISSING
            continue
        if missing:
            path.append(part)
        else:
            names.append("a key" if part == "[key]" else str(part))
    return tuple(path), names, False


def _origin(node: Node, info: FieldInfo) -> str:
    if info.name in node.sources:
        return f"set in {node.sources[info.name]}"
    return f"the default of {node.class_name}.{info.attribute}"


def _field_line(node: Node, info: FieldInfo) -> str:
    described = f"{node.class_name}.{info.attribute} ({info.type.text()})"
    return f"\n    Field: {described}{'. ' + info.doc if info.doc else ''}"


def _quote_hint(node: Node, info: FieldInfo, value: Any) -> str:
    source = node.sources.get(info.name, "")
    if not source.startswith("the override"):
        return ""
    text = format_value(value)
    key = format_path((*node.path, info.name))
    return (
        f"\n    To pass a string that looks like something else, quote it, and "
        f"protect the quotes from the shell: \"{key}='{text}'\""
    )


def _value_error(node: Node, info: FieldInfo, details: list[ErrorDetails]) -> str:
    """The error for a value that pydantic rejected."""
    path = format_path((*node.path, info.name))
    value = node.value(info)
    if value is MISSING:
        return (
            f"{path}: a value is required. The field {info.name!r} of "
            f"{node.describe()} has no default."
        )
    lines: list[str] = []
    union = False
    hint = ""
    located = [(error, *_split_location(value, error)) for error in details]
    for error, inside, names, other_option in located:
        if other_option:
            if any(
                not other and where[: len(inside)] == inside
                for _, where, _, other in located
            ):
                # Another option has the name, and the error is in its fields.
                continue
            inside = (*inside, TAG_KEY)
        union = union or bool(names) or other_option
        if error["type"] == "tuple_type" and info.type.has_named_options():
            hint = (
                f"\n    Where a value can be one of several dataclasses, its mapping "
                f"names the option under the key {TAG_KEY!r}."
            )
        tried = f" (as {', '.join(names)})" if names else ""
        lines.append(f"{_path_inside(node, info, inside)}: {error['msg']}{tried}")
        scalar = isinstance(value, (bool, int, float))
        if error["type"] == "string_type" and not error["loc"] and scalar:
            hint = _quote_hint(node, info, value)
    if len(lines) == 1:
        message = f"{lines[0]}."
    else:
        what = "the value fits none of the allowed types" if union else "several errors"
        message = f"{path}: {what}:" + "".join(f"\n    - {line}" for line in lines)
    message += f"\n    Value: {value!r} ({_origin(node, info)})"
    return message + _field_line(node, info) + hint


def _node_error(node: Node, rest: Location, error: ErrorDetails) -> str:
    """The error for a node: an unknown key, or one raised by its constructor."""
    if rest and error["type"] in ("unexpected_keyword_argument", "extra_forbidden"):
        where = format_path((*node.path, str(rest[0])))
        message = unknown_key_message(node, str(rest[0])).replace("\n", "\n    ")
        return f"{where}: {message}"
    cause = error.get("ctx", {}).get("error")
    text = str(cause) if isinstance(cause, Exception) else error["msg"]
    where = f"{format_path(node.path)} ({node.class_name}): " if node.path else ""
    return f"{where}{text}"


type _FieldKey = tuple[int, str]


def _translate(node: Node, exc: ValidationError) -> tuple[list[str], set[_FieldKey]]:
    """pydantic's errors, as nematocyte reports them, and the values they are about."""
    by_field: dict[_FieldKey, tuple[Node, FieldInfo, list[ErrorDetails]]] = {}
    messages: list[str | _FieldKey] = []
    for error in _of_the_selected_options(node, exc.errors()):
        found, info, rest = _locate(node, error["loc"])
        if info is None:
            messages.append(_node_error(found, rest, error))
        elif info.kind is not Kind.VALUE:
            path = format_path((*found.path, info.name))
            off = f", or switch it off with {path}=null" if info.optional else ""
            messages.append(
                f"{path}: no option is selected for this group. Select one "
                f"with {path}=NAME, or in the '_defaults_' of a config "
                f"file{off}. Options: {', '.join(info.options)}"
            )
        else:
            key = (id(found), info.name)
            if key not in by_field:
                by_field[key] = (found, info, [])
                messages.append(key)
            by_field[key][2].append({**error, "loc": rest})
    texts: list[str] = []
    for message in messages:
        if isinstance(message, str):
            texts.append(message)
            continue
        found, info, details = by_field[message]
        # If a default has the name of a key with an alias, pydantic only says
        # that it does not know the key.
        texts.append(_default_error(found, info) or _value_error(found, info, details))
    return texts, set(by_field)


def _default_problems(
    root: Node, skip: str | None, failed: set[_FieldKey]
) -> list[str]:
    """The check that pydantic does not make, for every default it accepted."""
    return [
        error
        for node, info in _value_fields(root, skip)
        if (id(node), info.name) not in failed
        and (error := _default_error(node, info)) is not None
    ]


def _default_error(node: Node, info: FieldInfo) -> str | None:
    """The error if the value of a field is a default that loses its type."""
    if info.name in node.values:
        return None
    found = _default_problem(node, info)
    if found is None:
        return None
    inside, problem = found
    return f"{_path_inside(node, info, inside)}: {problem}{_field_line(node, info)}"


type _Problem = tuple[Location, str]
"""Where in a value the problem is, and what it is."""


def _alias_problem(lost: tuple[Location, Any, Any], names: set[str]) -> _Problem:
    """The error for a default that has the name of a TypedDict key with an alias.

    `lost` is where the default differs from what a config file would give, and
    `names` has the keys with an alias. The key is on the way to the difference
    if its own default took the place of the value, or else missing after it.
    """
    location, before, after = lost
    for index, part in enumerate(location):
        if part in names:
            location, key = location[: index + 1], part
            break
    else:
        kept = after if is_dict_or_frozendict(after) else {}
        keys = before if is_dict_or_frozendict(before) else {}
        key = next((key for key in keys if key in names and key not in kept), None)
        if key is not None:
            location = (*location, as_step(key))
    what = "a field name" if key is None else f"the field name {key!r}"
    return location, (
        f"{what} cannot be used to specify a default, since inside a value, a "
        f"field of a TypedDict is only known by its alias. Use a dataclass, or "
        f"leave out the alias."
    )


def _default_problem(node: Node, info: FieldInfo) -> _Problem | None:
    """The error if a default that nothing set loses its type in JSON form.

    What pydantic makes of the JSON form of the default is compared with
    what it makes of the default itself, for this field on its own, before
    a constructor can change it. A conversion that pydantic does anyway,
    such as `1` to `1.0` for a float, does not count. A default that
    `to_json_form` changes only in the kinds of its containers is not checked,
    because the two forms give the same result. The exception is a type with a
    `TypedDict` that has an alias: the default has the name of the key, which
    is ignored in the JSON form, as in a config file.
    """
    default = node.default_value(info)
    names = info.type.aliased_typeddict_keys()
    if default is MISSING or (is_json_form(default) and not names):
        return None
    validator = field_validator(info)
    try:
        # The JSON form is made from the same object that it is compared
        # with: a `default_factory` makes a new one each time.
        text = json.dumps(to_json_form(default))
        result = validator.validate_json(text, strict=True)
    except TypeError, ValueError:
        # No JSON form, which the build reports, or a value that pydantic
        # rejects (a `ValidationError` is a `ValueError`).
        return None
    try:
        direct = validator.validate_python(default, by_name=True)
    except ValidationError:
        # Only the JSON form is valid, as with `name: str = Path("x")`.
        return None
    lost = first_difference(direct, result)
    if lost is None:
        return None
    origin = f"\n    Value: {default!r} ({_origin(node, info)})"
    if names:
        # If nothing is lost where the names are accepted, the alias is the cause.
        try:
            named = validator.validate_json(text, strict=True, by_name=True)
        except ValidationError:
            named = direct
        other = first_difference(direct, named)
        if other is None:
            location, message = _alias_problem(lost, names)
            return location, message + origin
        lost = other
    inner, before, after = lost
    return inner, (
        f"the default loses its type: as a config file would hold "
        f"it, {before!r} becomes {after!r}. Give the field a type that builds "
        f"{type(before).__name__} from that, or a default that a config file "
        f"can hold.{origin}"
    )


def validate(cls: type, tree: Any) -> object:
    """Let pydantic build the instance of `cls` from a config in JSON form.

    `tree` is what `Node.to_json_tree` gives and `config.json` holds. Every
    unknown key is an error, also inside a value. The errors are those of
    pydantic, and those of a constructor.
    """
    text = json.dumps(with_options_as_pairs(tree))
    return class_adapter(cls).validate_json(text, strict=True, extra="forbid")


def build(node: Node, *, skip: str | None = None) -> object:
    """Build the instance for `node`, and for everything under it.

    The whole tree goes to pydantic in one call, as JSON and in strict mode,
    which checks every value and runs the constructors, and with them every
    `__post_init__`. A value that JSON has no form for is an error. A
    `TypedDict` node becomes a plain dict. All the errors in the tree are
    collected and reported together. `skip` names a field of `node` to
    leave out.
    """
    return build_with_json(node, skip=skip)[0]


def build_settings(root: Node) -> Settings:
    """Build nematocyte's run settings, from the root of a composed tree."""
    settings = build(root.children[RESERVED_KEY])
    assert isinstance(settings, Settings)
    return settings


def build_with_json(node: Node, *, skip: str | None = None) -> tuple[object, str]:
    """Build the instance for `node` as `build` does; return it and the JSON text.

    The text is what `config.json` holds. `validate` gives the same instance
    for it, without the tree.
    """
    # A value or a subconfig that is missing is left out, and pydantic reports it.
    data = node.to_json_tree()
    if skip is not None:
        data.pop(skip, None)
    try:
        text = json.dumps(data)
    except (TypeError, ValueError) as exc:
        problems = _json_problems(node, skip) or [f"The config has no JSON form: {exc}"]
        raise ConfigError(
            "Error in the configuration:\n" + "\n".join(problems)
        ) from None
    if problems := _reserved_key_problems(node, skip):
        raise ConfigError("Error in the configuration:\n" + "\n".join(problems))
    errors: list[str] = []
    failed: set[_FieldKey] = set()
    instance: object = None
    try:
        instance = validate(node.cls, data)
    except ValidationError as exc:
        errors, failed = _translate(node, exc)
    except Exception as exc:
        # A constructor raised something other than a `ValueError` or an
        # `AssertionError`; pydantic passes it on, without its location.
        errors = [f"{type(exc).__name__}: {exc}"]
    errors += _default_problems(node, skip, failed)
    if errors:
        raise ConfigError("Error in the configuration:\n" + "\n".join(errors))
    return instance, text
