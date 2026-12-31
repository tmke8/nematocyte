"""Switching a subconfig on and off, and null for one that is always on.

A subconfig that can be off is an optional group with one option
(`design/unions.md`).
"""

from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
import re
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict, cast
import warnings

from pydantic import Discriminator, Tag
import pytest

import nematocyte
from nematocyte import ConfigError, SchemaError
from nematocyte._schema import Kind, class_fields

from .helpers import empty_config_dir, write_files
from .test_help import cfg_text, help_text


@dataclass
class Inner:
    size: int = 1


@dataclass
class EmaCfg:
    """Exponential moving average of the weights."""

    decay: float = 0.99
    every: int = 1
    inner: Inner = field(default_factory=Inner)


@dataclass
class Plain:
    lr: float = 0.1
    momentum: float = 0.0
    kwargs: dict[str, int] = field(default_factory=dict)


@dataclass
class A:
    x: int = 0


@dataclass
class B:
    y: int = 0


type Group = Annotated[
    Annotated[A, Tag("a")] | Annotated[B, Tag("b")], Discriminator(nematocyte.pick)
]


type Ema = Annotated[EmaCfg, Tag("some")]


@dataclass
class Config:
    ema: Ema | None = field(default=None, doc="Off unless switched on.")
    on: Ema | None = field(default_factory=lambda: EmaCfg(decay=0.8))
    plain: Plain = field(default_factory=Plain)
    group: Group = field(default_factory=A)
    seed: int = 0


def compose(
    config_dir: Path | None = None,
    overrides: tuple[str, ...] = (),
    config_name: str | None = None,
) -> Config:
    return nematocyte.compose(
        Config, config_dir, config_name=config_name, overrides=overrides
    )


def configs(tmp_path: Path, files: dict[str, str]) -> Path:
    return write_files(tmp_path / "configs", files)


# -- the type ---------------------------------------------------------------


class NamedTd(TypedDict):
    _option_: Literal["some"]
    size: NotRequired[int]


type AliasOfEma = EmaCfg


@pytest.mark.parametrize(
    "tp",
    [EmaCfg | None, Optional[EmaCfg], AliasOfEma | None],  # noqa: UP045
)
@pytest.mark.parametrize("default", [None, EmaCfg])
def test_a_dataclass_or_none_without_a_name_is_an_error(tp: Any, default: Any) -> None:
    value = field(default_factory=default) if default else field(default=None)
    cls = make_dataclass("C", [("ema", tp, value)])
    with pytest.raises(SchemaError) as excinfo:
        nematocyte.compose(cls)
    message = str(excinfo.value)
    assert "C.ema" in message
    assert "EmaCfg | None" in message
    # The spelling that the error shows is that of `Config.ema`.
    assert 'Annotated[EmaCfg, Tag("some")] | None' in message


def test_a_typeddict_or_none_without_a_name_is_an_error() -> None:
    @dataclass
    class C:
        td: InnerTd | None = None

    with pytest.raises(SchemaError) as excinfo:
        nematocyte.compose(C)
    message = str(excinfo.value)
    assert "C.td" in message
    assert 'tuple[Literal["some"], InnerTd] | None' in message
    assert '_option_: Literal["some"]' in message


def test_a_class_or_none_with_a_name_is_an_optional_group() -> None:
    @dataclass
    class C:
        tag: Annotated[EmaCfg, Tag("some")] | None = None
        pair: tuple[Literal["some"], InnerTd] | None = None
        key: NamedTd | None = None

    for info in class_fields(C).values():
        assert info.kind is Kind.GROUP
        assert info.optional
        assert list(info.options) == ["some"]
    assert compose_with(C) == C()
    assert compose_with(C, ("tag=some", "pair=some", "key=some")) == C(
        tag=EmaCfg(), pair=("some", {}), key={"_option_": "some"}
    )


def test_a_class_or_none_inside_a_value_needs_no_name() -> None:
    @dataclass
    class C:
        items: list[Inner | None] = field(default_factory=list)

    assert compose_with(C, ("items=[null,{size:3}]",)) == C([None, Inner(3)])


def test_plain_subconfig_is_not_optional() -> None:
    assert not class_fields(Config)["plain"].optional


def compose_with[T](cls: type[T], overrides: tuple[str, ...] = ()) -> T:
    return nematocyte.compose(cls, overrides=overrides)


class InnerTd(TypedDict):
    size: NotRequired[int]


class EmaTd(TypedDict):
    decay: NotRequired[float]
    every: NotRequired[int]
    inner: InnerTd


type NamedEmaTd = tuple[Literal["some"], EmaTd]


@dataclass
class TdConfig:
    ema: NamedEmaTd | None = None
    on: NamedEmaTd | None = field(
        default_factory=lambda: ("some", EmaTd(decay=0.8, inner={}))
    )


def compose_td(
    overrides: tuple[str, ...] = (), config_dir: Path | None = None
) -> TdConfig:
    return nematocyte.compose(TdConfig, config_dir, overrides=overrides)


def test_not_required_subconfig_points_to_an_optional_group() -> None:
    class Td(TypedDict):
        ema: NotRequired[EmaCfg]

    with pytest.raises(SchemaError) as excinfo:
        class_fields(Td)
    message = str(excinfo.value)
    assert "Td.ema" in message
    assert 'Annotated[EmaCfg, Tag("some")] | None' in message


def test_default_of_another_class_is_an_error() -> None:
    @dataclass
    class C:
        ema: Ema | None = field(default_factory=cast("Any", Inner))

    with pytest.raises(SchemaError, match=r"C\.ema.*Inner.*Options: some"):
        compose_with(C)


# -- the default -------------------------------------------------------------


def test_default_none_is_off_and_default_instance_is_on() -> None:
    config = compose()
    assert config.ema is None
    assert config.on == EmaCfg(decay=0.8)


# -- null switches it off ------------------------------------------------------


def test_null_on_the_command_line_switches_it_off() -> None:
    assert compose(overrides=("on=null",)).on is None


def test_null_under_defaults_switches_it_off(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {"off.yaml": "_defaults_:\n  on: null\n", "set.yaml": "on:\n  every: 5\n"},
    )
    assert compose(config_dir, config_name="off").on is None
    # What a lower layer set under it goes.
    assert compose(config_dir, ("+off",), config_name="set").on is None


@pytest.mark.parametrize("text", ["on: null\n", "on:\n  # decay: 0.3\n"])
def test_null_among_the_values_points_to_defaults(tmp_path: Path, text: str) -> None:
    # YAML reads a key with only comments under it as null. Hydra switches
    # the subconfig off, so a silent "nothing" would surprise.
    config_dir = configs(tmp_path, {"c.yaml": text})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'on' is an optional group of Config" in message
    assert "_defaults_:\n      on: null" in message
    assert "leave out the key" in message
    assert "_replace_" not in message


@pytest.mark.parametrize("text", ["plain: null\n", "plain:\n  # lr: 0.3\n"])
def test_null_for_a_plain_subconfig_in_a_file_is_an_error(
    tmp_path: Path, text: str
) -> None:
    # As in Hydra: "field 'plain' is not Optional".
    config_dir = configs(tmp_path, {"c.yaml": text})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'plain' is a subconfig of Config" in message
    assert 'Annotated[Plain, Tag("some")] | None' in message
    assert "nothing under it is null too" in message
    assert "leave out the key" in message


def test_null_for_a_typeddict_in_a_file_points_to_replace(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "ema:\n  # decay: 0.3\n"})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(TdConfig, config_dir, config_name="c")
    message = str(excinfo.value)
    assert "'ema' is an optional group of TdConfig" in message
    assert "_defaults_:\n      ema: null" in message
    assert "ema: {_replace_: true}" in message


@pytest.mark.parametrize("text", ["group: null\n", "group:\n  # x: 3\n"])
def test_null_for_a_group_in_a_file_is_an_error(tmp_path: Path, text: str) -> None:
    # As in Hydra, for a group field typed as a base class.
    config_dir = configs(tmp_path, {"c.yaml": text})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'group' is a group of Config" in message
    assert "Options: a, b" in message


@dataclass
class WithDicts:
    counts: dict[str, int] = field(default_factory=lambda: {"a": 1})
    maybe: dict[str, int] | None = field(default_factory=lambda: {"a": 1})
    anything: Any = field(default_factory=lambda: {"a": 1})


@pytest.mark.parametrize("text", ["counts: null\n", "counts:\n  # a: 2\n"])
def test_null_for_a_dict_in_a_file_is_an_error(tmp_path: Path, text: str) -> None:
    config_dir = configs(tmp_path, {"c.yaml": text})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(WithDicts, config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'counts' of WithDicts holds a dict" in message
    assert "counts: {}" in message
    assert "_replace_" not in message
    assert "leave out the key" in message


def test_null_for_a_dict_that_takes_none_is_a_value(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "maybe: null\nanything:\n"})
    config = nematocyte.compose(WithDicts, config_dir, config_name="c")
    assert config.maybe is None
    assert config.anything is None


def test_an_empty_mapping_makes_a_dict_empty(tmp_path: Path) -> None:
    text = "counts: {}\nmaybe: {_replace_: true}\nanything: {}\n"
    config_dir = configs(tmp_path, {"c.yaml": text})
    config = nematocyte.compose(WithDicts, config_dir, config_name="c")
    # A dict is replaced, so `_replace_` is not needed, but it is allowed.
    assert config.counts == {}
    assert config.maybe == {}
    assert config.anything == {}


def test_null_for_a_nested_subconfig_in_a_dict_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose_td(("on={inner:null}",))
    message = str(excinfo.value)
    assert "on={inner:null}" in message
    assert "'on.inner' is a subconfig of EmaTd" in message
    assert 'tuple[Literal["some"], InnerTd] | None' in message


def test_switching_off_drops_what_was_set_without_a_warning(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"set.yaml": "on:\n  every: 5\n"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = compose(config_dir, ("on=null",), config_name="set")
    assert config.on is None


def test_null_for_a_plain_subconfig_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("plain=null",))
    message = str(excinfo.value)
    assert "'plain=null'" in message
    assert 'Annotated[Plain, Tag("some")] | None' in message


def test_null_for_a_group_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("group=null",))
    message = str(excinfo.value)
    assert "'group=null'" in message
    assert "Discriminator(...)] | None" in message
    assert "Options: a, b" in message


@pytest.mark.parametrize("key", ["plain", "group"])
def test_null_under_defaults_for_a_field_that_is_not_optional_is_an_error(
    tmp_path: Path, key: str
) -> None:
    config_dir = configs(tmp_path, {"c.yaml": f"_defaults_:\n  {key}: null\n"})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert f"'{key}' is a" in message
    assert "cannot be null" in message


@pytest.mark.parametrize(
    "body", ["ema:\n  decay: 0.5\n", "ema: {}\n", "ema: null\n", "ema:\n"]
)
def test_values_after_null_under_defaults_are_an_error(
    tmp_path: Path, body: str
) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "_defaults_:\n  ema: null\n" + body})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'ema' is switched off in the entry 'ema' of '_defaults_'" in message
    assert "Remove one of the two" in message


def test_a_higher_file_switches_on_what_a_lower_one_switched_off(
    tmp_path: Path,
) -> None:
    config_dir = configs(
        tmp_path,
        {
            "off.yaml": "_defaults_:\n  ema: null\n",
            "on_again.yaml": (
                "_defaults_:\n  _self_: off\n  ema: some\nema:\n  every: 3\n"
            ),
        },
    )
    assert compose(config_dir, config_name="on_again").ema == EmaCfg(every=3)


# -- the name of the option switches it on -----------------------------------------


def test_the_name_under_defaults_switches_it_on(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "switch_on.yaml": "_defaults_:\n  ema: some\n",
            "with_values.yaml": "_defaults_:\n  ema: some\nema:\n  decay: 0.5\n",
        },
    )
    assert compose(config_dir, config_name="switch_on").ema == EmaCfg()
    config = compose(config_dir, config_name="with_values")
    assert config.ema == EmaCfg(decay=0.5)


def test_the_name_on_the_command_line_switches_it_on() -> None:
    assert compose(overrides=("ema=some",)).ema == EmaCfg()
    assert compose_td(("ema=some",)).ema == ("some", {"inner": {}})


@pytest.mark.parametrize(
    "overrides",
    [("ema=some", "ema.decay=0.5"), ("ema.decay=0.5", "ema=some")],
)
def test_the_name_applies_before_the_dotted_keys(overrides: tuple[str, ...]) -> None:
    assert compose(overrides=overrides).ema == EmaCfg(decay=0.5)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [(("ema=null", "ema=some"), EmaCfg()), (("ema=some", "ema=null"), None)],
)
def test_null_and_the_name_are_the_same_key(
    overrides: tuple[str, ...], expected: EmaCfg | None
) -> None:
    assert compose(overrides=overrides).ema == expected


def test_the_name_starts_again_when_it_is_on(tmp_path: Path) -> None:
    # It is a selection as for any group: it starts from the defaults of the
    # class, and warns about the values that it drops.
    config_dir = configs(
        tmp_path,
        {
            "low.yaml": "_defaults_:\n  ema: some\nema:\n  every: 4\n",
            "high.yaml": "_defaults_:\n  ema: some\n",
        },
    )
    with pytest.warns(nematocyte.DroppedValueWarning, match="ema.every=4"):
        config = compose(config_dir, ("+high",), config_name="low")
    assert config.ema == EmaCfg()
    assert compose(overrides=("on=some",)).on == EmaCfg()


def test_nested_entry_switches_on_a_nested_subconfig(tmp_path: Path) -> None:
    @dataclass
    class Outer:
        ema: Ema | None = None

    @dataclass
    class Nested:
        outer: Outer = field(default_factory=Outer)

    config_dir = configs(tmp_path, {"c.yaml": "_defaults_:\n  outer:\n    ema: some\n"})
    config = nematocyte.compose(Nested, config_dir, config_name="c")
    assert config.outer.ema == EmaCfg()


def test_self_in_a_nested_entry_switches_on_and_off(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "ema/inner/big.yaml": "size: 9\n",
            "switch_on.yaml": "_defaults_:\n  ema:\n    _self_: some\n    inner: big\n",
            "off.yaml": "_defaults_:\n  on:\n    _self_: null\n",
        },
    )
    assert compose(config_dir, config_name="switch_on").ema == EmaCfg(
        inner=Inner(size=9)
    )
    assert compose(config_dir, config_name="off").on is None


def test_nested_entry_under_null_in_the_same_mapping_is_an_error(
    tmp_path: Path,
) -> None:
    config_dir = configs(
        tmp_path,
        {
            "on/inner/big.yaml": "size: 9\n",
            "c.yaml": "_defaults_:\n  on:\n    _self_: null\n    inner: big\n",
        },
    )
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'on' is an optional group" in message


def test_error_for_an_entry_shows_the_nested_form(tmp_path: Path) -> None:
    @dataclass
    class Outer:
        ema: Ema | None = None

    @dataclass
    class Nested:
        outer: Outer = field(default_factory=Outer)

    config_dir = configs(tmp_path, {"c.yaml": "outer:\n  ema:\n    decay: 0.5\n"})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Nested, config_dir, config_name="c")
    assert "_defaults_:\n      outer:\n        ema: some" in str(excinfo.value)
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Nested, overrides=["outer.ema.decay=0.5"])
    assert "outer: {ema: some} under '_defaults_'" in str(excinfo.value)


def test_some_with_underscores_has_no_special_meaning() -> None:
    # It switched on a subconfig typed `X | None`, before that became an error.
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("ema=_some_",))
    message = str(excinfo.value)
    assert "'ema' has no option or config called '_some_'" in message
    assert "Options: some" in message


class ReservedTd(TypedDict):
    _option_: Literal["_self_"]


@pytest.mark.parametrize(
    ("tp", "name"),
    [
        (Annotated[A, Tag("_some_")] | None, "_some_"),
        (Annotated[A, Tag("__x__")], "__x__"),
        (Annotated[A, Tag("_")], "_"),
        (
            Annotated[
                Annotated[A, Tag("a")] | Annotated[B, Tag("_self_")],
                Discriminator(nematocyte.pick),
            ],
            "_self_",
        ),
        (tuple[Literal["_self_"], InnerTd] | None, "_self_"),
        (ReservedTd | None, "_self_"),
    ],
)
def test_an_option_name_with_underscores_around_it_is_reserved(
    tp: Any, name: str
) -> None:
    with pytest.raises(SchemaError) as excinfo:
        class_fields(make_dataclass("C", [("group", tp)]))
    message = str(excinfo.value)
    assert repr(name) in message
    assert "reserved" in message
    assert "C.group" in message or "ReservedTd._option_" in message


@pytest.mark.parametrize("name", ["_some", "some_", "so_me"])
def test_other_underscores_in_an_option_name_are_fine(name: str) -> None:
    cls = make_dataclass("C", [("group", Annotated[A, Tag(name)] | None)])
    assert nematocyte.compose(cls, overrides=[f"group={name}"]) == cls(A())


# -- a config switches it on, and a dict or a mapping does not ----------------------


def test_dict_for_an_optional_dataclass_is_an_error(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/fast.yaml": "decay: 0.5\n"})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, ("ema={decay:0.5}",))
    message = str(excinfo.value)
    assert "'ema={decay:0.5}'" in message
    assert "'ema' is a group of Config, whose options are dataclasses" in message
    assert "switched off" in message
    assert "ema=NAME" in message
    assert "Options: some" in message
    assert "From files: some/fast" in message


@pytest.mark.parametrize("override", ["ema={decay:0.5}", "ema={}"])
def test_dict_does_not_switch_on_a_typeddict(override: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose_td((override,))
    message = str(excinfo.value)
    assert repr(override) in message
    assert "'ema' is an optional group of TdConfig" in message
    assert "ema=some" in message


def test_nested_dict_goes_into_the_nested_subconfig() -> None:
    config = compose_td(("on={inner:{size:4}}",))
    assert config.on == ("some", {"inner": {"size": 4}})


@pytest.mark.parametrize(
    "text", ["ema:\n  decay: 0.5\n", "ema: {}\n", "ema:\n  _replace_: true\n"]
)
def test_mapping_in_a_file_does_not_switch_it_on(tmp_path: Path, text: str) -> None:
    # Hydra switches it on; nematocyte switches it on under `_defaults_`.
    config_dir = configs(tmp_path, {"c.yaml": text, "ema/some/fast.yaml": ""})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'ema' is an optional group of Config" in message
    assert "switched off" in message
    assert "_defaults_:\n      ema: some" in message
    assert "Options: some" in message
    assert "From files: some/fast" in message


def test_mapping_in_a_preset_shows_the_path_from_the_preset(tmp_path: Path) -> None:
    @dataclass
    class Outer:
        ema: Ema | None = None

    @dataclass
    class Nested:
        outer: Outer = field(default_factory=Outer)

    config_dir = configs(tmp_path, {"outer/fast.yaml": "ema:\n  decay: 0.5\n"})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Nested, config_dir, overrides=("outer=fast",))
    message = str(excinfo.value)
    assert "fast.yaml" in message
    assert "'outer.ema' is an optional group of Outer" in message
    assert "_defaults_:\n      ema: some" in message


def test_mapping_in_a_file_merges_when_it_is_on(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "on:\n  every: 3\n"})
    assert compose(config_dir, config_name="c").on == EmaCfg(decay=0.8, every=3)


def test_switching_on_starts_from_the_class_defaults(tmp_path: Path) -> None:
    # Not from the default instance of the field, `EmaCfg(decay=0.8)`.
    config_dir = configs(
        tmp_path,
        {
            "off.yaml": "_defaults_:\n  on: null\n",
            "on_again.yaml": (
                "_defaults_:\n  _self_: off\n  on: some\non:\n  every: 3\n"
            ),
            "on/some/three.yaml": "every: 3\n",
        },
    )
    assert compose(config_dir, config_name="on_again").on == EmaCfg(every=3)
    assert compose(config_dir, ("on=some/three",), config_name="off").on == EmaCfg(
        every=3
    )


def test_dict_for_a_typeddict_that_is_on_replaces_it() -> None:
    # Not merged into the default, `{decay: 0.8}`.
    assert compose_td(("on={every:3}",)).on == ("some", {"every": 3, "inner": {}})


@pytest.mark.parametrize(
    ("file", "text", "name"),
    [
        ("ema/fast.yaml", "_defaults_:\n  _self_: some\ndecay: 0.5\n", "fast"),
        # The only option does not have to be named.
        ("ema/fast.yaml", "decay: 0.5\n", "fast"),
        ("ema/some/fast.yaml", "decay: 0.5\n", "some/fast"),
    ],
)
def test_config_in_the_directory_switches_it_on(
    tmp_path: Path, file: str, text: str, name: str
) -> None:
    config_dir = configs(
        tmp_path, {file: text, "with_fast.yaml": f"_defaults_:\n  ema: {name}\n"}
    )
    assert compose(config_dir, (f"ema={name}",)).ema == EmaCfg(decay=0.5)
    assert compose(config_dir, config_name="with_fast").ema == EmaCfg(decay=0.5)


@dataclass
class OneOption:
    group: Annotated[A, Tag("a")] = field(default_factory=lambda: A(x=5))


@dataclass
class TwoOptions:
    group: Group = field(default_factory=lambda: A(x=5))


def test_config_for_a_group_with_one_option_extends_that_option(
    tmp_path: Path,
) -> None:
    # Whether the group is optional makes no difference. The chain ends at the
    # defaults of the class, not at the default instance.
    config_dir = configs(
        tmp_path,
        {
            "group/empty.yaml": "",
            "group/base.yaml": "x: 3\n",
            "group/on_top.yaml": "_defaults_:\n  _self_: base\n",
        },
    )
    for name, x in [("empty", 0), ("base", 3), ("on_top", 3)]:
        config = nematocyte.compose(OneOption, config_dir, overrides=[f"group={name}"])
        assert config == OneOption(A(x=x))
    results = nematocyte.validate_configs(OneOption, config_dir)
    assert [r.error for r in results] == [None, None, None]


def test_a_second_option_makes_a_config_without_self_an_error(tmp_path: Path) -> None:
    # It does not go to the first option silently, also if its fields fit.
    config_dir = configs(
        tmp_path,
        {
            "group/three.yaml": "x: 3\n",
            "group/named.yaml": "_defaults_:\n  _self_: a\nx: 3\n",
            "group/a/in_directory.yaml": "x: 3\n",
        },
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(TwoOptions, config_dir, overrides=["group=three"])
    message = str(excinfo.value)
    assert "group/three.yaml" in message
    assert "which option it extends" in message
    assert "Options: a, b" in message
    # The validator finds it, and the files that say which option are fine.
    failed = {
        r.path.as_posix()
        for r in nematocyte.validate_configs(TwoOptions, config_dir)
        if r.error is not None
    }
    assert failed == {"group/three.yaml"}


def test_a_config_without_self_still_has_to_be_selected(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path, {"ema/fast.yaml": "decay: 0.5\n", "c.yaml": "ema:\n  every: 2\n"}
    )
    for overrides, name in [((), "c"), (("ema.every=2",), None)]:
        with pytest.raises(ConfigError, match="'ema' is an optional group"):
            compose(config_dir, overrides, config_name=name)


def test_config_that_extends_a_config_switches_it_on(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "ema/some/fast.yaml": "decay: 0.5\n",
            "ema/some/faster.yaml": "_defaults_:\n  _self_: some/fast\nevery: 2\n",
        },
    )
    config = compose(config_dir, ("ema=some/faster",))
    assert config.ema == EmaCfg(decay=0.5, every=2)


def test_config_starts_again_when_it_is_on(tmp_path: Path) -> None:
    # `on` is on, with the default instance `EmaCfg(decay=0.8)`, and `my_run`
    # sets `decay` again.
    config_dir = configs(
        tmp_path,
        {"on/some/fast.yaml": "every: 5\n", "my_run.yaml": "on:\n  decay: 0.5\n"},
    )
    with pytest.warns(nematocyte.DroppedValueWarning, match="on.decay=0.5"):
        config = compose(config_dir, ("on=some/fast",), config_name="my_run")
    assert config.on == EmaCfg(every=5)


# -- a dotted key does not switch it on -------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [("ema.decay=0.5",), ("ema=null", "ema.decay=0.5"), ("ema.decay=0.5", "ema=null")],
)
def test_dotted_key_while_it_is_off_is_an_error(
    overrides: tuple[str, ...],
) -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=overrides)
    message = str(excinfo.value)
    assert "'ema.decay=0.5'" in message
    assert "'ema.decay' cannot be set" in message
    assert "'ema' is an optional group of Config" in message
    assert "ema=some on the command line" in message
    assert "ema: some under '_defaults_'" in message
    assert "Options: some" in message
    assert "ema={" not in message


def test_dotted_selection_while_it_is_off_is_an_error(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/inner/big.yaml": "size: 9\n"})
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, ("ema.inner=big",))
    assert "ema=some" in str(excinfo.value)
    # Switched on, the preset of the nested subconfig applies.
    config = compose(config_dir, ("ema=some", "ema.inner=big"))
    assert config.ema == EmaCfg(inner=Inner(size=9))


def test_nested_defaults_entry_while_it_is_off_is_an_error(
    tmp_path: Path,
) -> None:
    config_dir = configs(
        tmp_path,
        {
            "ema/inner/big.yaml": "size: 9\n",
            "c.yaml": "_defaults_:\n  ema:\n    inner: big\n",
        },
    )
    with pytest.raises(ConfigError) as excinfo:
        compose(config_dir, config_name="c")
    message = str(excinfo.value)
    assert "c.yaml" in message
    assert "'ema' is an optional group" in message


@pytest.mark.parametrize(
    "overrides",
    [("on={decay:0.5}", "on.every=4"), ("on.every=4", "on={decay:0.5}")],
)
def test_dict_applies_before_the_dotted_keys(overrides: tuple[str, ...]) -> None:
    # A dict is applied with the selections, before every value.
    expected = ("some", {"decay": 0.5, "every": 4, "inner": {}})
    assert compose_td(overrides).on == expected


@pytest.mark.parametrize("first", ["on={decay:0.2}", "on={every:2}"])
def test_two_dicts_for_the_same_key_the_last_one_wins(first: str) -> None:
    config = compose_td((first, "on={decay:0.5}"))
    assert config.on == ("some", {"decay": 0.5, "inner": {}})


def test_config_and_dict_are_the_same_key(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"on/some/fast.yaml": "decay: 0.5\nevery: 7\n"})
    config = compose_td(("on=some/fast", "on={every:3}"), config_dir)
    assert config.on == ("some", {"every": 3, "inner": {}})
    config = compose_td(("on={every:3}", "on=some/fast"), config_dir)
    assert config.on == ("some", {"decay": 0.5, "every": 7, "inner": {}})


@pytest.mark.parametrize(
    "overrides", [("~td.name", "td={name:y}"), ("td={name:y}", "~td.name")]
)
def test_unset_applies_after_a_dict_for_the_typeddict(
    overrides: tuple[str, ...],
) -> None:
    class Td(TypedDict, total=False):
        name: str

    @dataclass
    class C:
        td: Td = field(default_factory=lambda: Td(name="x"))

    assert compose_with(C, overrides).td == {}


def test_null_and_a_dict_are_the_same_key() -> None:
    assert compose_td(("on={every:2}", "on=null")).on is None
    # The last one wins, so nothing switches it off.
    config = compose_td(("on=null", "on={every:2}"))
    assert config.on == ("some", {"every": 2, "inner": {}})


@pytest.mark.parametrize("selection", ["null", "some"])
@pytest.mark.parametrize("step", [1, -1])
def test_a_selection_under_a_dict_applies_after_it(selection: str, step: int) -> None:
    class Outer(TypedDict):
        ema: NamedEmaTd | None
        size: NotRequired[int]

    @dataclass
    class C:
        outer: Outer = field(default_factory=lambda: Outer(ema=None))

    overrides = ("outer={size:1}", f"outer.ema={selection}")
    config = compose_with(C, overrides[::step])
    ema = None if selection == "null" else ("some", {"inner": {}})
    assert config.outer == {"ema": ema, "size": 1}


def test_null_inside_a_dict_switches_it_off() -> None:
    class Outer(TypedDict):
        ema: NamedEmaTd | None

    @dataclass
    class C:
        outer: Outer = field(
            default_factory=lambda: Outer(ema=("some", EmaTd(inner={})))
        )

    assert compose_with(C, ("outer={ema:null}",)).outer == {"ema": None}


def test_null_and_a_config_are_the_same_key(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/fast.yaml": "decay: 0.5\n"})
    assert compose(config_dir, ("ema=some/fast", "ema=null")).ema is None
    config = compose(config_dir, ("ema=null", "ema=some/fast"))
    assert config.ema == EmaCfg(decay=0.5)


def test_tilde_points_to_null() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("~on",))
    message = str(excinfo.value)
    assert "'~on'" in message
    assert "on=null" in message


# -- a dict for a subconfig means what it means in a file ---------------------------


def test_dict_for_a_plain_subconfig_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("plain={lr:0.5,kwargs:{a:1}}",))
    message = str(excinfo.value)
    assert "'plain={lr:0.5,kwargs:{a:1}}'" in message
    assert "'plain' is a subconfig of Config, and Plain is a dataclass" in message
    # The dotted keys stop at the dict value.
    assert "plain.lr=0.5 plain.kwargs={a:1}" in message
    assert "plain=NAME" in message


def test_dict_for_a_dataclass_inside_a_typeddict_is_an_error() -> None:
    class Td(TypedDict):
        name: NotRequired[str]
        plain: Plain

    @dataclass
    class C:
        td: Td = field(default_factory=lambda: Td(plain=Plain()))

    with pytest.raises(ConfigError) as excinfo:
        compose_with(C, ("td={name:a,plain:{lr:0.5}}",))
    message = str(excinfo.value)
    assert "'td={name:a,plain:{lr:0.5}}'" in message
    assert "'td.plain' is a subconfig of Td (at 'td'), and Plain is a dataclass" in (
        message
    )
    assert "td.plain.lr=0.5" in message
    # Its fields are set with dotted keys, after the dict.
    config = compose_with(C, ("td.plain.lr=0.5", "td={name:a}"))
    assert config.td == {"name": "a", "plain": Plain(lr=0.5)}


def test_unknown_key_in_the_dict_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose_td(("on={decayy:0.5}",))
    message = str(excinfo.value)
    assert "on={decayy:0.5}" in message
    assert "'decayy' is not a field of EmaTd" in message
    assert "Did you mean 'decay'?" in message


def test_string_for_a_nested_subconfig_in_the_dict_points_to_a_selection() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose_td(("on={inner:big}",))
    message = str(excinfo.value)
    assert "on={inner:big}" in message
    assert "on.inner=big" in message
    assert "_defaults_" not in message


def test_dict_for_a_group_of_dataclasses_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("group={x:1}",))
    message = str(excinfo.value)
    assert "'group={x:1}'" in message
    assert "'group' is a group of Config, whose options are dataclasses" in message
    assert "group.x=1" in message
    assert "Options: a, b" in message


# -- the rest of the node ---------------------------------------------------------


def test_interpolation_while_it_is_off_is_an_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        compose(overrides=("seed=${ema.every}",))
    message = str(excinfo.value)
    assert "${ema.every}" in message
    assert "switched off" in message


def test_interpolation_while_it_is_on() -> None:
    assert compose(overrides=("seed=${on.every}", "on.every=3")).seed == 3


def test_run_config_holds_null() -> None:
    _, data = nematocyte.compose_with_dict(Config)
    assert data["ema"] is None
    inner = {"size": 1}
    assert data["on"] == {"_option_": "some", "decay": 0.8, "every": 1, "inner": inner}


def test_from_run_config_reads_null(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/two.yaml": "every: 2\n"})
    config, data = nematocyte.compose_with_dict(
        Config, config_dir, config_name=None, overrides=("on=null", "ema=some/two")
    )
    assert nematocyte.from_run_config(Config, data) == config


# -- --help and --cfg -------------------------------------------------------------


def test_help_shows_null_when_off_and_the_name_when_on() -> None:
    text = help_text(Config)
    assert re.search(r"^ema=null +Off unless switched on\.$", text, re.M)
    assert re.search(r"^ +some +Exponential moving average", text, re.M)
    assert "ema.decay" not in text
    assert re.search(r"^on=some ", text, re.M)
    assert re.search(r"^on\.decay=0\.8 ", text, re.M)


def test_help_lists_the_configs_when_off(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/fast.yaml": "_doc_: Decays fast.\n"})
    text = help_text(Config, config_dir)
    assert re.search(r"^ +From files:\n +some/fast +Decays fast\.$", text, re.M)


def test_cfg_shows_null_when_off() -> None:
    text = cfg_text(Config, overrides=("on=null", "ema=some"))
    assert "# Options: some. Selected: null.\non: null\n" in text
    assert (
        "# Off unless switched on. Options: some. Selected: some.\n"
        "ema:\n  # (float)\n  decay: 0.99\n" in text
    )


# -- multirun ---------------------------------------------------------------------


def run_main(config_dir: Path, args: list[str]) -> tuple[int, list[Config]]:
    seen: list[Config] = []

    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:
        seen.append(config)

    try:
        main(args)
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code, seen
    return 0, seen


def test_sweep_over_null_and_configs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_dir = configs(
        tmp_path,
        {"ema/some/fast.yaml": "every: 7\n", "ema/some/slow.yaml": "decay: 0.5\n"},
    )
    code, seen = run_main(config_dir, ["-m", "ema=null,some/slow,some/fast"])
    capsys.readouterr()
    assert code == 0
    assert [c.ema for c in seen] == [None, EmaCfg(decay=0.5), EmaCfg(every=7)]


def test_sweep_over_null_and_the_name(capsys: pytest.CaptureFixture[str]) -> None:
    code, seen = run_main(empty_config_dir(), ["-m", "ema=null,some"])
    capsys.readouterr()
    assert code == 0
    assert [c.ema for c in seen] == [None, EmaCfg()]


def test_sweep_while_it_is_off_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, seen = run_main(empty_config_dir(), ["-m", "ema.decay=0.5,0.9"])
    assert code == 1
    assert not seen
    err = capsys.readouterr().err
    assert "ema.decay=0.5" in err
    assert "ema=some" in err


def test_optuna_key_while_it_is_off_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["-m", "run.sweeper=optuna", "ema.decay=interval(0.5, 0.9)"]
    code, seen = run_main(empty_config_dir(), args)
    assert code == 1
    assert not seen
    err = capsys.readouterr().err
    assert "'ema.decay'" in err
    assert "switched off" in err


# -- validation -------------------------------------------------------------------


def test_validator_checks_the_configs_when_it_is_off(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "ema/some/fast.yaml": "decay: 0.5\n",
            "ema/inner/big.yaml": "size: 9\n",
            "ema/inner/bad.yaml": "sise: 9\n",
        },
    )
    results = {
        r.path.as_posix(): r.error
        for r in nematocyte.validate_configs(Config, config_dir)
    }
    assert results["ema/some/fast.yaml"] is None
    assert results["ema/inner/big.yaml"] is None
    error = str(results["ema/inner/bad.yaml"])
    assert "ema/inner/bad.yaml" in error
    assert "'sise' is not a field of Inner" in error
