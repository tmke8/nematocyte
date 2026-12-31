"""Optional groups, typed `Model | None` (`design/unions.md`).

A subconfig that can be switched off is an optional group with one option. The
tests here also cover null, and a dict on the command line, for the subconfigs
and groups that are always on.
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

# -- classes -------------------------------------------------------------------


@dataclass
class Norm:
    eps: float = 1e-5


@dataclass
class Fcn:
    """A fully connected network."""

    width: int = 1
    norm: Norm = field(default_factory=Norm)


@dataclass
class Cnn:
    """A convolutional network."""

    kernel: int = 3
    norm: Norm = field(default_factory=Norm)


type Model = Annotated[
    Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")],
    Discriminator(nematocyte.pick),
]


class BatchNorm(TypedDict):
    _option_: Literal["BN"]
    momentum: NotRequired[float]


class LayerNorm(TypedDict):
    _option_: Literal["LN"]
    eps: NotRequired[float]


type NormGroup = Annotated[BatchNorm | LayerNorm, Discriminator("_option_")]


@dataclass
class Inner:
    size: int = 1


@dataclass
class EmaCfg:
    """Exponential moving average of the weights."""

    decay: float = 0.99
    every: int = 1
    inner: Inner = field(default_factory=Inner)


type Ema = Annotated[EmaCfg, Tag("some")]


class InnerTd(TypedDict):
    size: NotRequired[int]


class EmaTd(TypedDict):
    decay: NotRequired[float]
    every: NotRequired[int]
    inner: InnerTd


type NamedEmaTd = tuple[Literal["some"], EmaTd]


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


@dataclass
class Config:
    # Two options, of dataclasses and of TypedDicts.
    model: Model | None = field(default=None, doc="Off unless selected.")
    model_on: Model | None = field(default_factory=lambda: Cnn(kernel=5))
    norm: NormGroup | None = None
    # One option, a dataclass and a tuple with a TypedDict.
    ema: Ema | None = field(default=None, doc="Off unless switched on.")
    ema_on: Ema | None = field(default_factory=lambda: EmaCfg(decay=0.8))
    td: NamedEmaTd | None = None
    td_on: NamedEmaTd | None = field(
        default_factory=lambda: ("some", EmaTd(decay=0.8, inner={}))
    )
    # Always on.
    plain: Plain = field(default_factory=Plain)
    group: Group = field(default_factory=A)
    seed: int = 0


@dataclass
class Outer:
    model: Model | None = field(default_factory=Fcn)
    ema: Ema | None = None


@dataclass
class WithOuter:
    outer: Outer = field(default_factory=Outer)


def compose(
    config_dir: Path | None = None,
    overrides: tuple[str, ...] = (),
    config_name: str | None = None,
) -> Config:
    return nematocyte.compose(
        Config, config_dir, config_name=config_name, overrides=overrides
    )


def compose_with[T](cls: type[T], *overrides: str) -> T:
    return nematocyte.compose(cls, overrides=overrides)


def configs(tmp_path: Path, files: dict[str, str]) -> Path:
    return write_files(tmp_path / "configs", files)


def error_of(
    *overrides: str,
    config_dir: Path | None = None,
    config_name: str | None = None,
    cls: type = Config,
) -> str:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(
            cls, config_dir, config_name=config_name, overrides=overrides
        )
    return str(excinfo.value)


def schema_error_of(tp: Any) -> str:
    """The error for a class `C` with a field `field` of the type `tp`."""
    with pytest.raises(SchemaError) as excinfo:
        class_fields(make_dataclass("C", [("field", tp)]))
    return str(excinfo.value)


# -- the type ---------------------------------------------------------------


def test_group_or_none_is_an_optional_group() -> None:
    @dataclass
    class C:
        alias: Model | None = None
        inline: (
            Annotated[
                Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")],
                Discriminator(nematocyte.pick),
            ]
            | None
        ) = None
        optional: Optional[Model] = None  # noqa: UP045
        typeddicts: NormGroup | None = None

    fields = class_fields(C)
    for name in ("alias", "inline", "optional"):
        info = fields[name]
        assert info.kind is Kind.GROUP
        assert info.optional
        assert info.tagged
        assert info.options == {"fcn": Fcn, "cnn": Cnn}
    assert fields["typeddicts"].kind is Kind.GROUP
    assert fields["typeddicts"].optional
    assert fields["typeddicts"].options == {"BN": BatchNorm, "LN": LayerNorm}


@pytest.mark.parametrize("name", ["plain", "group"])
def test_without_none_it_is_not_optional(name: str) -> None:
    assert not class_fields(Config)[name].optional


def test_none_inside_the_union_of_a_group_is_an_error() -> None:
    @dataclass
    class C:
        model: Annotated[
            Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")] | None,
            Discriminator(nematocyte.pick),
        ] = None

    with pytest.raises(SchemaError, match=r"C\.model.*inside the union.*\] \| None"):
        class_fields(C)


def test_none_inside_a_union_of_typeddicts_is_an_optional_group() -> None:
    # pydantic takes the `None` out of the union, so it is not told apart.
    @dataclass
    class C:
        norm: Annotated[BatchNorm | LayerNorm | None, Discriminator("_option_")] = None

    info = class_fields(C)["norm"]
    assert info.kind is Kind.GROUP
    assert info.optional
    assert list(info.options) == ["BN", "LN"]
    assert nematocyte.compose(C).norm is None


def test_optional_group_without_a_discriminator_is_an_error() -> None:
    @dataclass
    class C:
        model: Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")] | None = None

    with pytest.raises(
        SchemaError, match=r"C\.model.*Discriminator\(nematocyte\.pick\)\] \| None"
    ):
        class_fields(C)


class Kwargs(TypedDict):
    momentum: NotRequired[float]


@pytest.mark.parametrize(
    ("tp", "expected", "as_dict"),
    [
        (
            Annotated[Fcn, Tag("only")] | None,
            Fcn(width=3),
            {"_option_": "only", "width": 3, "norm": {"eps": 1e-5}},
        ),
        (
            Annotated[Annotated[Fcn, Tag("only")], Discriminator(nematocyte.pick)]
            | None,
            Fcn(width=3),
            {"_option_": "only", "width": 3, "norm": {"eps": 1e-5}},
        ),
        (
            BatchNorm | None,
            {"_option_": "BN", "momentum": 3.0},
            {"_option_": "BN", "momentum": 3},
        ),
        (
            tuple[Literal["only"], Kwargs] | None,
            ("only", {"momentum": 3.0}),
            ["only", {"momentum": 3}],
        ),
    ],
)
def test_optional_group_with_one_option(
    tmp_path: Path, tp: Any, expected: Any, as_dict: Any
) -> None:
    cls = make_dataclass("C", [("group", tp)])
    info = class_fields(cls)["group"]
    assert info.kind is Kind.GROUP
    assert info.optional
    (name,) = info.options
    key = "width" if name == "only" and isinstance(expected, Fcn) else "momentum"

    # Its name switches it on, on the command line and in a file.
    overrides = [f"group={name}", f"group.{key}=3"]
    config, data = nematocyte.compose_with_dict(cls, overrides=overrides)
    assert config == cls(expected)
    assert data == {"group": as_dict}
    assert nematocyte.from_run_config(cls, data) == config
    files = {
        "on.yaml": f"_defaults_:\n  group: {name}\ngroup:\n  {key}: 3\n",
        "off.yaml": "_defaults_:\n  _self_: on\n  group: null\n",
    }
    directory = configs(tmp_path, files)
    assert nematocyte.compose(cls, directory, config_name="on") == config

    # Null switches it off.
    assert nematocyte.compose(cls, directory, config_name="off") == cls(None)
    off, data = nematocyte.compose_with_dict(cls, overrides=["group=null"])
    assert off == cls(None)
    assert nematocyte.from_run_config(cls, data) == off

    # Without a default, one of the two has to be selected.
    with pytest.raises(ConfigError, match=f"(?s)group=null.*Options: {name}"):
        nematocyte.compose(cls)
    # An error in a value names the key.
    with pytest.raises(ConfigError, match=rf"group\.{key}: Input should"):
        nematocyte.compose(cls, overrides=[f"group={name}", f"group.{key}=x"])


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
    message = schema_error_of(InnerTd | None)
    assert "C.field" in message
    assert 'tuple[Literal["some"], InnerTd] | None' in message
    assert '_option_: Literal["some"]' in message


def test_a_class_or_none_inside_a_value_needs_no_name() -> None:
    @dataclass
    class C:
        items: list[Inner | None] = field(default_factory=list)

    assert compose_with(C, "items=[null,{size:3}]") == C([None, Inner(3)])


def test_not_required_points_to_an_optional_group() -> None:
    class Td(TypedDict):
        ema: NotRequired[EmaCfg]

    class TdWithGroup(TypedDict):
        model: NotRequired[Model]

    with pytest.raises(SchemaError) as excinfo:
        class_fields(Td)
    message = str(excinfo.value)
    assert "Td.ema" in message
    assert 'Annotated[EmaCfg, Tag("some")] | None' in message
    with pytest.raises(SchemaError, match=r"TdWithGroup\.model.*group.*X \| None"):
        class_fields(TdWithGroup)


def test_optional_group_in_a_typeddict() -> None:
    class Td(TypedDict):
        model: Model | None

    assert nematocyte.compose(Td, overrides=("model=null",)) == {"model": None}
    assert nematocyte.compose(Td, overrides=("model=fcn",)) == {"model": Fcn()}


# -- the name of an option ------------------------------------------------------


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
    message = schema_error_of(tp)
    assert repr(name) in message
    assert "reserved" in message
    assert "C.field" in message or "ReservedTd._option_" in message


@pytest.mark.parametrize("name", ["_some", "some_", "so_me"])
def test_other_underscores_in_an_option_name_are_fine(name: str) -> None:
    cls = make_dataclass("C", [("group", Annotated[A, Tag(name)] | None)])
    assert nematocyte.compose(cls, overrides=[f"group={name}"]) == cls(A())


def test_some_with_underscores_has_no_special_meaning() -> None:
    # It switched on a subconfig typed `X | None`, before that became an error.
    message = error_of("ema=_some_")
    assert "'ema' has no option or config called '_some_'" in message
    assert "Options: some" in message


# -- the default -------------------------------------------------------------


def test_default_none_is_off_and_default_instance_is_on() -> None:
    config = compose()
    assert config.model is None
    assert config.model_on == Cnn(kernel=5)
    assert config.norm is None
    assert config.ema is None
    assert config.ema_on == EmaCfg(decay=0.8)
    assert config.td is None
    assert config.td_on == ("some", {"decay": 0.8, "inner": {}})


def test_default_of_another_class_is_an_error() -> None:
    @dataclass
    class C:
        ema: Ema | None = field(default_factory=cast("Any", Inner))

    with pytest.raises(SchemaError, match=r"C\.ema.*Inner.*Options: some"):
        compose_with(C)


def test_no_default_and_no_selection_is_an_error_that_points_to_null() -> None:
    @dataclass
    class C:
        model: Model | None

    message = error_of(cls=C)
    assert "model: no option is selected" in message
    assert "model=null" in message
    assert "fcn, cnn" in message
    assert compose_with(C, "model=null") == C(model=None)
    assert compose_with(C, "model=cnn") == C(model=Cnn())


def test_values_apply_on_top_of_the_default_instance(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "ema_on:\n  every: 3\n"})
    config = compose(config_dir, ("model_on.norm.eps=0.1",), config_name="c")
    assert config.model_on == Cnn(kernel=5, norm=Norm(eps=0.1))
    assert config.ema_on == EmaCfg(decay=0.8, every=3)


# -- null switches it off ------------------------------------------------------


@pytest.mark.parametrize("key", ["model_on", "ema_on", "td_on"])
def test_null_switches_it_off(tmp_path: Path, key: str) -> None:
    config_dir = configs(tmp_path, {"off.yaml": f"_defaults_:\n  {key}: null\n"})
    assert getattr(compose(), key) is not None
    assert getattr(compose(overrides=(f"{key}=null",)), key) is None
    assert getattr(compose(config_dir, config_name="off"), key) is None


def test_null_under_defaults_of_a_named_config(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"outer/off.yaml": "_defaults_:\n  model: null\n"})
    assert nematocyte.compose(WithOuter, config_dir).outer.model == Fcn()
    config = nematocyte.compose(WithOuter, config_dir, overrides=("outer=off",))
    assert config.outer.model is None


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("model_on", "model_on: null\n"),
        ("model_on", "model_on:\n  # kernel: 7\n"),
        ("ema_on", "ema_on: null\n"),
        ("ema_on", "ema_on:\n  # decay: 0.3\n"),
        ("td", "td:\n  # decay: 0.3\n"),
    ],
)
def test_null_among_the_values_points_to_defaults(
    tmp_path: Path, key: str, text: str
) -> None:
    # A key with nothing under it is null to YAML, so commenting out every
    # line under it does not switch the group off. Hydra does, so a silent
    # "nothing" would surprise.
    config_dir = configs(tmp_path, {"c.yaml": text})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert f"'{key}' is an optional group of Config" in message
    assert f"_defaults_:\n      {key}: null" in message
    assert "leave out the key" in message
    # Only a TypedDict can be replaced.
    assert ("td: {_replace_: true}" in message) == (key == "td")
    assert ("_replace_" in message) == (key == "td")


def test_null_among_the_values_shows_the_path_from_the_file(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "outer:\n  model: null\n"})
    message = error_of(config_dir=config_dir, config_name="c", cls=WithOuter)
    assert "'outer.model' is an optional group of Outer" in message
    assert "_defaults_:\n      outer:\n        model: null" in message


def test_null_for_a_nested_group_under_defaults(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "c.yaml": "_defaults_:\n  outer:\n    model: null\n",
            "d.yaml": (
                "_defaults_:\n  outer: {model: null}\nouter:\n  model:\n    width: 2\n"
            ),
        },
    )
    config = nematocyte.compose(WithOuter, config_dir, config_name="c")
    assert config.outer.model is None
    message = error_of(config_dir=config_dir, config_name="d", cls=WithOuter)
    assert "d.yaml" in message
    assert "'outer.model' is switched off in the entry 'outer.model'" in message


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("model_on", " {kernel: 2}"),
        ("ema", " {decay: 0.5}"),
        ("ema", " {}"),
        ("ema", " null"),
        ("ema", ""),
    ],
)
def test_values_after_null_under_defaults_are_an_error(
    tmp_path: Path, key: str, values: str
) -> None:
    text = f"_defaults_:\n  {key}: null\n{key}:{values}\n"
    config_dir = configs(tmp_path, {"c.yaml": text})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert f"'{key}' is switched off in the entry '{key}' of '_defaults_'" in message
    assert "Remove one of the two" in message


def test_null_for_self_is_an_error(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "_defaults_:\n  _self_: null\n"})
    with pytest.raises(ConfigError, match=r"c\.yaml.*'_self_'.*null"):
        compose(config_dir, config_name="c")


@pytest.mark.parametrize(
    "text",
    [
        "model_on:\n  kernel: 7\n",
        "_defaults_:\n  model_on: fcn\nmodel_on:\n  width: 5\n",
    ],
)
def test_switching_off_drops_what_was_set_without_a_warning(
    tmp_path: Path, text: str
) -> None:
    config_dir = configs(
        tmp_path,
        {
            "set.yaml": text,
            "off.yaml": "_defaults_:\n  _self_: set\n  model_on: null\n",
            "added.yaml": "_defaults_:\n  model_on: null\n",
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for overrides, name in [
            (("model_on=null",), "set"),
            (("+added",), "set"),
            ((), "off"),
        ]:
            assert compose(config_dir, overrides, config_name=name).model_on is None


# -- null for what is always on --------------------------------------------------


@pytest.mark.parametrize("text", ["plain: null\n", "plain:\n  # lr: 0.3\n"])
def test_null_for_a_plain_subconfig_in_a_file_is_an_error(
    tmp_path: Path, text: str
) -> None:
    # As in Hydra: "field 'plain' is not Optional".
    config_dir = configs(tmp_path, {"c.yaml": text})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert "'plain' is a subconfig of Config" in message
    assert 'Annotated[Plain, Tag("some")] | None' in message
    assert "nothing under it is null too" in message
    assert "leave out the key" in message


@pytest.mark.parametrize("text", ["group: null\n", "group:\n  # x: 3\n"])
def test_null_for_a_group_in_a_file_is_an_error(tmp_path: Path, text: str) -> None:
    # As in Hydra, for a group field typed as a base class.
    config_dir = configs(tmp_path, {"c.yaml": text})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert "'group' is a group of Config" in message
    assert "Options: a, b" in message


@pytest.mark.parametrize(
    ("key", "what"),
    [("plain", "a subconfig of Config"), ("group", "a group of Config")],
)
def test_null_under_defaults_for_a_field_that_is_not_optional_is_an_error(
    tmp_path: Path, key: str, what: str
) -> None:
    config_dir = configs(tmp_path, {"c.yaml": f"_defaults_:\n  {key}: null\n"})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert f"'{key}' is {what}" in message
    assert "cannot be null" in message
    assert "not needed in nematocyte; remove it" in message


def test_null_for_a_plain_subconfig_is_an_error() -> None:
    message = error_of("plain=null")
    assert "'plain=null'" in message
    assert 'Annotated[Plain, Tag("some")] | None' in message


def test_null_for_a_group_is_an_error() -> None:
    message = error_of("group=null")
    assert "'group=null'" in message
    assert "Discriminator(...)] | None" in message
    assert "Options: a, b" in message


def test_null_for_a_nested_subconfig_in_a_dict_is_an_error() -> None:
    message = error_of("td_on={inner:null}")
    assert "td_on={inner:null}" in message
    assert "'td_on.inner' is a subconfig of EmaTd" in message
    assert 'tuple[Literal["some"], InnerTd] | None' in message


@dataclass
class WithDicts:
    counts: dict[str, int] = field(default_factory=lambda: {"a": 1})
    maybe: dict[str, int] | None = field(default_factory=lambda: {"a": 1})
    anything: Any = field(default_factory=lambda: {"a": 1})


@pytest.mark.parametrize("text", ["counts: null\n", "counts:\n  # a: 2\n"])
def test_null_for_a_dict_in_a_file_is_an_error(tmp_path: Path, text: str) -> None:
    config_dir = configs(tmp_path, {"c.yaml": text})
    message = error_of(config_dir=config_dir, config_name="c", cls=WithDicts)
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


# -- selecting an option switches it on ---------------------------------------------


@pytest.mark.parametrize(
    ("text", "key", "expected"),
    [
        ("_defaults_:\n  model: fcn\nmodel:\n  width: 4\n", "model", Fcn(width=4)),
        ("_defaults_:\n  ema: some\n", "ema", EmaCfg()),
        ("_defaults_:\n  ema: some\nema:\n  decay: 0.5\n", "ema", EmaCfg(decay=0.5)),
    ],
)
def test_selection_in_a_file_switches_it_on(
    tmp_path: Path, text: str, key: str, expected: Any
) -> None:
    config_dir = configs(tmp_path, {"c.yaml": text})
    assert getattr(compose(config_dir, config_name="c"), key) == expected


def test_selection_on_the_command_line_switches_it_on() -> None:
    assert compose(overrides=("model=cnn",)).model == Cnn()
    assert compose(overrides=("ema=some",)).ema == EmaCfg()
    assert compose(overrides=("td=some",)).td == ("some", {"inner": {}})
    config = compose(overrides=("norm=LN", "norm.eps=0.1"))
    assert config.norm == {"_option_": "LN", "eps": 0.1}


@pytest.mark.parametrize(
    "overrides",
    [("ema=some", "ema.decay=0.5"), ("ema.decay=0.5", "ema=some")],
)
def test_selection_applies_before_the_dotted_keys(overrides: tuple[str, ...]) -> None:
    assert compose(overrides=overrides).ema == EmaCfg(decay=0.5)


@pytest.mark.parametrize(
    ("overrides", "key", "expected"),
    [
        (("model=null", "model=cnn"), "model", Cnn()),
        (("model=cnn", "model=null"), "model", None),
        (("ema=null", "ema=some"), "ema", EmaCfg()),
        (("ema=some", "ema=null"), "ema", None),
        (("ema=some/fast", "ema=null"), "ema", None),
        (("ema=null", "ema=some/fast"), "ema", EmaCfg(decay=0.5)),
    ],
)
def test_null_and_a_selection_are_the_same_key(
    tmp_path: Path, overrides: tuple[str, ...], key: str, expected: Any
) -> None:
    config_dir = configs(tmp_path, {"ema/some/fast.yaml": "decay: 0.5\n"})
    assert getattr(compose(config_dir, overrides), key) == expected


def test_switching_on_starts_from_the_class_defaults(tmp_path: Path) -> None:
    # Not from the default instance of the field, `EmaCfg(decay=0.8)`.
    config_dir = configs(
        tmp_path,
        {
            "off.yaml": "_defaults_:\n  ema_on: null\n  model_on: null\n",
            "on_again.yaml": (
                "_defaults_:\n  _self_: off\n  ema_on: some\nema_on:\n  every: 3\n"
            ),
            "ema_on/some/three.yaml": "every: 3\n",
        },
    )
    assert compose(config_dir, config_name="on_again").ema_on == EmaCfg(every=3)
    config = compose(config_dir, ("ema_on=some/three",), config_name="off")
    assert config.ema_on == EmaCfg(every=3)
    config = compose(config_dir, ("model_on=fcn", "model_on.width=3"), "off")
    assert config.model_on == Fcn(width=3)
    assert compose(overrides=("model_on=null", "model_on=cnn")).model_on == Cnn()


def test_the_only_option_starts_again_when_it_is_on(tmp_path: Path) -> None:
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
    assert compose(overrides=("ema_on=some",)).ema_on == EmaCfg()


def test_nested_entry_switches_on_a_nested_group(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"c.yaml": "_defaults_:\n  outer:\n    ema: some\n"})
    config = nematocyte.compose(WithOuter, config_dir, config_name="c")
    assert config.outer.ema == EmaCfg()


def test_self_in_a_nested_entry_switches_on_and_off(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "ema/inner/big.yaml": "size: 9\n",
            "switch_on.yaml": "_defaults_:\n  ema:\n    _self_: some\n    inner: big\n",
            "off.yaml": "_defaults_:\n  ema_on:\n    _self_: null\n",
        },
    )
    assert compose(config_dir, config_name="switch_on").ema == EmaCfg(
        inner=Inner(size=9)
    )
    assert compose(config_dir, config_name="off").ema_on is None


# -- a config in the directory of the group switches it on ----------------------------


@pytest.mark.parametrize(
    ("file", "text", "selection", "expected"),
    [
        (
            "model/wide.yaml",
            "_defaults_:\n  _self_: fcn\nwidth: 9\n",
            ("model", "wide"),
            Fcn(width=9),
        ),
        (
            "ema/fast.yaml",
            "_defaults_:\n  _self_: some\ndecay: 0.5\n",
            ("ema", "fast"),
            EmaCfg(decay=0.5),
        ),
        # The only option does not have to be named.
        ("ema/fast.yaml", "decay: 0.5\n", ("ema", "fast"), EmaCfg(decay=0.5)),
        ("ema/some/fast.yaml", "decay: 0.5\n", ("ema", "some/fast"), EmaCfg(decay=0.5)),
    ],
)
def test_config_in_the_directory_switches_it_on(
    tmp_path: Path, file: str, text: str, selection: tuple[str, str], expected: Any
) -> None:
    key, name = selection
    config_dir = configs(
        tmp_path, {file: text, "c.yaml": f"_defaults_:\n  {key}: {name}\n"}
    )
    assert getattr(compose(config_dir, (f"{key}={name}",)), key) == expected
    assert getattr(compose(config_dir, config_name="c"), key) == expected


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
    # `ema_on` is on, with the default instance `EmaCfg(decay=0.8)`, and
    # `my_run` sets `decay` again.
    config_dir = configs(
        tmp_path,
        {
            "ema_on/some/fast.yaml": "every: 5\n",
            "my_run.yaml": "ema_on:\n  decay: 0.5\n",
        },
    )
    with pytest.warns(nematocyte.DroppedValueWarning, match="ema_on.decay=0.5"):
        config = compose(config_dir, ("ema_on=some/fast",), config_name="my_run")
    assert config.ema_on == EmaCfg(every=5)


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
    message = error_of("group=three", config_dir=config_dir, cls=TwoOptions)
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
        message = error_of(*overrides, config_dir=config_dir, config_name=name)
        assert "'ema' is an optional group" in message


# -- setting a field does not switch it on -------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "key", "name", "option", "options"),
    [
        (("model.kernel=2",), "model", "kernel", "fcn", "fcn, cnn"),
        (
            ("model_on=null", "model_on.kernel=2"),
            "model_on",
            "kernel",
            "fcn",
            "fcn, cnn",
        ),
        (
            ("model_on.kernel=2", "model_on=null"),
            "model_on",
            "kernel",
            "fcn",
            "fcn, cnn",
        ),
        (("ema.decay=2",), "ema", "decay", "some", "some"),
    ],
)
def test_dotted_key_while_it_is_off_is_an_error(
    overrides: tuple[str, ...], key: str, name: str, option: str, options: str
) -> None:
    message = error_of(*overrides)
    assert f"'{key}.{name}=2'" in message
    assert f"'{key}.{name}' cannot be set" in message
    assert f"'{key}' is an optional group of Config" in message
    assert f"{key}={option} on the command line" in message
    assert f"{key}: {option} under '_defaults_'" in message
    assert f"Options: {options}" in message
    assert f"{key}={{" not in message


def test_dotted_selection_while_it_is_off_is_an_error(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/inner/big.yaml": "size: 9\n"})
    assert "ema=some" in error_of("ema.inner=big", config_dir=config_dir)
    # Switched on, the preset of the nested subconfig applies.
    config = compose(config_dir, ("ema=some", "ema.inner=big"))
    assert config.ema == EmaCfg(inner=Inner(size=9))


@pytest.mark.parametrize(
    ("key", "entry"),
    [
        ("model", "norm: small"),
        ("ema", "inner: small"),
        # Switched off in the same mapping.
        ("ema_on", "{_self_: null, inner: small}"),
    ],
)
def test_nested_defaults_entry_while_it_is_off_is_an_error(
    tmp_path: Path, key: str, entry: str
) -> None:
    config_dir = configs(
        tmp_path,
        {
            "model/norm/small.yaml": "",
            "ema/inner/small.yaml": "",
            "ema_on/inner/small.yaml": "",
            "c.yaml": f"_defaults_:\n  {key}:\n    {entry}\n",
        },
    )
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert f"'{key}' is an optional group of Config" in message
    field_name = "norm" if key == "model" else "inner"
    assert f"'{key}.{field_name}' cannot be set" in message


@pytest.mark.parametrize(
    ("text", "key", "option", "options"),
    [
        ("model:\n  kernel: 2\n", "model", "fcn", "fcn, cnn"),
        ("ema:\n  decay: 0.5\n", "ema", "some", "some"),
        ("ema: {}\n", "ema", "some", "some"),
        ("ema:\n  _replace_: true\n", "ema", "some", "some"),
    ],
)
def test_mapping_in_a_file_does_not_switch_it_on(
    tmp_path: Path, text: str, key: str, option: str, options: str
) -> None:
    # Hydra switches it on; nematocyte switches it on under `_defaults_`.
    config_dir = configs(tmp_path, {"c.yaml": text, f"{key}/{option}/fast.yaml": ""})
    message = error_of(config_dir=config_dir, config_name="c")
    assert "c.yaml" in message
    assert f"'{key}' is an optional group of Config" in message
    assert "switched off" in message
    assert f"_defaults_:\n      {key}: {option}" in message
    assert f"Options: {options}" in message
    assert f"From files: {option}/fast" in message


def test_the_entry_in_the_error_has_the_path_from_the_file(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "c.yaml": "outer:\n  ema:\n    decay: 0.5\n",
            "outer/fast.yaml": "ema:\n  decay: 0.5\n",
        },
    )
    message = error_of(config_dir=config_dir, config_name="c", cls=WithOuter)
    assert "_defaults_:\n      outer:\n        ema: some" in message
    message = error_of("outer=fast", config_dir=config_dir, cls=WithOuter)
    assert "fast.yaml" in message
    assert "'outer.ema' is an optional group of Outer" in message
    assert "_defaults_:\n      ema: some" in message
    message = error_of("outer.ema.decay=0.5", cls=WithOuter)
    assert "outer: {ema: some} under '_defaults_'" in message


@pytest.mark.parametrize(
    ("override", "key", "option"),
    [
        ("norm={eps:2}", "norm", "BN"),
        ("td={decay:0.5}", "td", "some"),
        ("td={}", "td", "some"),
    ],
)
def test_dict_does_not_switch_it_on(override: str, key: str, option: str) -> None:
    message = error_of(override)
    assert repr(override) in message
    assert f"'{key}' is an optional group of Config" in message
    assert f"{key}={option}" in message


@pytest.mark.parametrize(
    ("override", "key", "options", "file"),
    [
        ("model={kernel:2}", "model", "fcn, cnn", "cnn/big"),
        ("ema={decay:0.5}", "ema", "some", "some/fast"),
    ],
)
def test_dict_for_dataclasses_that_are_off_is_an_error(
    tmp_path: Path, override: str, key: str, options: str, file: str
) -> None:
    config_dir = configs(tmp_path, {f"{key}/{file}.yaml": ""})
    message = error_of(override, config_dir=config_dir)
    assert repr(override) in message
    assert f"'{key}' is a group of Config, whose options are dataclasses" in message
    assert "switched off" in message
    assert f"{key}=NAME" in message
    assert f"Options: {options}" in message
    assert f"From files: {file}" in message


@pytest.mark.parametrize("key", ["model", "ema_on"])
def test_tilde_points_to_null(key: str) -> None:
    message = error_of(f"~{key}")
    assert f"'~{key}'" in message
    assert f"{key}=null" in message


# -- a dict on the command line ------------------------------------------------------


def test_dict_for_a_typeddict_that_is_on_replaces_it(tmp_path: Path) -> None:
    # Not merged into the default, `{decay: 0.8}`.
    config = compose(overrides=("td_on={every:3}",))
    assert config.td_on == ("some", {"every": 3, "inner": {}})
    config = compose(overrides=("td_on={inner:{size:4}}",))
    assert config.td_on == ("some", {"inner": {"size": 4}})
    # Nor into what a file sets.
    config_dir = configs(
        tmp_path, {"c.yaml": "_defaults_:\n  norm: LN\nnorm:\n  eps: 0.1\n"}
    )
    config = compose(config_dir, ("norm={}",), config_name="c")
    assert config.norm == {"_option_": "LN"}


@pytest.mark.parametrize(
    "overrides",
    [("td_on={decay:0.5}", "td_on.every=4"), ("td_on.every=4", "td_on={decay:0.5}")],
)
def test_dict_applies_before_the_dotted_keys(overrides: tuple[str, ...]) -> None:
    # A dict is applied with the selections, before every value.
    expected = ("some", {"decay": 0.5, "every": 4, "inner": {}})
    assert compose(overrides=overrides).td_on == expected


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

    assert compose_with(C, *overrides).td == {}


@pytest.mark.parametrize("first", ["td_on={decay:0.2}", "td_on={every:2}"])
def test_two_dicts_for_the_same_key_the_last_one_wins(first: str) -> None:
    config = compose(overrides=(first, "td_on={decay:0.5}"))
    assert config.td_on == ("some", {"decay": 0.5, "inner": {}})


def test_selection_and_dict_are_the_same_key(tmp_path: Path) -> None:
    # The last one wins; a dict alone does not switch the group on.
    config = compose(overrides=("norm={eps:1}", "norm=LN"))
    assert config.norm == {"_option_": "LN"}
    message = error_of("norm=LN", "norm={eps:1}")
    assert "'norm' is an optional group of Config" in message
    # The same for a config from a file, for a group that is on.
    text = "decay: 0.5\nevery: 7\n"
    config_dir = configs(tmp_path, {"td_on/some/fast.yaml": text})
    config = compose(config_dir, ("td_on=some/fast", "td_on={every:3}"))
    assert config.td_on == ("some", {"every": 3, "inner": {}})
    config = compose(config_dir, ("td_on={every:3}", "td_on=some/fast"))
    assert config.td_on == ("some", {"decay": 0.5, "every": 7, "inner": {}})


def test_null_and_a_dict_are_the_same_key() -> None:
    assert compose(overrides=("norm={eps:2}", "norm=null")).norm is None
    assert compose(overrides=("td_on={every:2}", "td_on=null")).td_on is None
    # The last one wins, so nothing switches it off.
    config = compose(overrides=("td_on=null", "td_on={every:2}"))
    assert config.td_on == ("some", {"every": 2, "inner": {}})


@pytest.mark.parametrize("selection", ["null", "some"])
@pytest.mark.parametrize("step", [1, -1])
def test_a_selection_under_a_dict_applies_after_it(selection: str, step: int) -> None:
    class OuterTd(TypedDict):
        ema: NamedEmaTd | None
        size: NotRequired[int]

    @dataclass
    class C:
        outer: OuterTd = field(default_factory=lambda: OuterTd(ema=None))

    overrides = ("outer={size:1}", f"outer.ema={selection}")
    config = compose_with(C, *overrides[::step])
    ema = None if selection == "null" else ("some", {"inner": {}})
    assert config.outer == {"ema": ema, "size": 1}


def test_null_inside_a_dict_switches_it_off() -> None:
    class OuterTd(TypedDict):
        ema: NamedEmaTd | None

    @dataclass
    class C:
        outer: OuterTd = field(
            default_factory=lambda: OuterTd(ema=("some", EmaTd(inner={})))
        )

    assert compose_with(C, "outer={ema:null}").outer == {"ema": None}


def test_dict_for_a_plain_subconfig_is_an_error() -> None:
    message = error_of("plain={lr:0.5,kwargs:{a:1}}")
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

    message = error_of("td={name:a,plain:{lr:0.5}}", cls=C)
    assert "'td={name:a,plain:{lr:0.5}}'" in message
    assert "'td.plain' is a subconfig of Td (at 'td'), and Plain is a dataclass" in (
        message
    )
    assert "td.plain.lr=0.5" in message
    # Its fields are set with dotted keys, after the dict.
    config = compose_with(C, "td.plain.lr=0.5", "td={name:a}")
    assert config.td == {"name": "a", "plain": Plain(lr=0.5)}


def test_dict_for_a_group_of_dataclasses_is_an_error() -> None:
    message = error_of("group={x:1}")
    assert "'group={x:1}'" in message
    assert "'group' is a group of Config, whose options are dataclasses" in message
    assert "group.x=1" in message
    assert "Options: a, b" in message


def test_unknown_key_in_the_dict_is_an_error() -> None:
    message = error_of("td_on={decayy:0.5}")
    assert "td_on={decayy:0.5}" in message
    assert "'decayy' is not a field of EmaTd" in message
    assert "Did you mean 'decay'?" in message


def test_string_for_a_nested_subconfig_in_the_dict_points_to_a_selection() -> None:
    message = error_of("td_on={inner:big}")
    assert "td_on={inner:big}" in message
    assert "td_on.inner=big" in message
    assert "_defaults_" not in message


# -- the rest of the node ---------------------------------------------------------


def test_error_from_pydantic_names_the_key() -> None:
    message = error_of("model=cnn", "model.kernel=big")
    assert "model.kernel" in message
    assert "Cnn" in message


@pytest.mark.parametrize("path", ["model.kernel", "ema.every"])
def test_interpolation_while_it_is_off_is_an_error(path: str) -> None:
    message = error_of(f"seed=${{{path}}}")
    assert f"${{{path}}}" in message
    assert "switched off" in message


def test_interpolation_while_it_is_on() -> None:
    assert compose(overrides=("seed=${model_on.kernel}",)).seed == 5
    assert compose(overrides=("seed=${ema_on.every}", "ema_on.every=3")).seed == 3


def test_run_config_holds_null() -> None:
    _, data = nematocyte.compose_with_dict(Config)
    for key in ("model", "norm", "ema", "td"):
        assert data[key] is None
    assert data["model_on"] == {"_option_": "cnn", "kernel": 5, "norm": {"eps": 1e-5}}
    assert data["ema_on"] == {
        "_option_": "some",
        "decay": 0.8,
        "every": 1,
        "inner": {"size": 1},
    }
    assert data["td_on"] == ["some", {"decay": 0.8, "inner": {}}]


def test_from_run_config_reads_null(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/two.yaml": "every: 2\n"})
    overrides = ("model_on=null", "model=fcn", "ema_on=null", "ema=some/two")
    config, data = nematocyte.compose_with_dict(Config, config_dir, overrides=overrides)
    assert config.model_on is None
    assert config.ema_on is None
    assert nematocyte.from_run_config(Config, data) == config


# -- --help and --cfg -------------------------------------------------------------


def test_help_shows_null_when_off_and_the_option_when_on() -> None:
    text = help_text(Config)
    assert re.search(r"^model=null +Off unless selected\.$", text, re.M)
    assert re.search(r"^ +fcn +A fully connected network\.$", text, re.M)
    assert "model.width" not in text
    assert re.search(r"^model_on=cnn", text, re.M)
    assert re.search(r"^model_on\.kernel=5 ", text, re.M)
    assert re.search(r"^ema=null +Off unless switched on\.$", text, re.M)
    assert re.search(r"^ +some +Exponential moving average", text, re.M)
    assert "ema.decay" not in text
    assert re.search(r"^ema_on=some ", text, re.M)
    assert re.search(r"^ema_on\.decay=0\.8 ", text, re.M)


def test_help_lists_the_configs_when_off(tmp_path: Path) -> None:
    config_dir = configs(tmp_path, {"ema/some/fast.yaml": "_doc_: Decays fast.\n"})
    text = help_text(Config, config_dir)
    assert re.search(r"^ +From files:\n +some/fast +Decays fast\.$", text, re.M)


def test_cfg_shows_null_when_off() -> None:
    text = cfg_text(Config, overrides=("model_on=null", "ema_on=null", "ema=some"))
    assert "# Options: fcn, cnn. Selected: null.\nmodel_on: null\n" in text
    assert "Off unless selected. Options: fcn, cnn. Selected: null." in text
    assert "# Options: some. Selected: null.\nema_on: null\n" in text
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


@pytest.mark.parametrize(
    ("sweep", "key", "expected"),
    [
        ("model=null,fcn,cnn", "model", [None, Fcn(), Cnn()]),
        (
            "ema=null,some,some/slow,some/fast",
            "ema",
            [None, EmaCfg(), EmaCfg(decay=0.5), EmaCfg(every=7)],
        ),
    ],
)
def test_sweep_over_null_and_selections(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sweep: str,
    key: str,
    expected: list[Any],
) -> None:
    config_dir = configs(
        tmp_path,
        {"ema/some/fast.yaml": "every: 7\n", "ema/some/slow.yaml": "decay: 0.5\n"},
    )
    code, seen = run_main(config_dir, ["-m", sweep])
    capsys.readouterr()
    assert code == 0
    assert [getattr(config, key) for config in seen] == expected


@pytest.mark.parametrize(
    ("args", "shown"),
    [
        (["model.kernel=1,2"], ["'model.kernel'", "model.kernel=1", "model=fcn"]),
        (["ema.decay=0.5,0.9"], ["'ema.decay'", "ema.decay=0.5", "ema=some"]),
        (
            ["run.sweeper=optuna", "ema.decay=interval(0.5, 0.9)"],
            ["'ema.decay'", "ema=some"],
        ),
    ],
)
def test_sweep_while_it_is_off_is_an_error(
    capsys: pytest.CaptureFixture[str], args: list[str], shown: list[str]
) -> None:
    code, seen = run_main(empty_config_dir(), ["-m", *args])
    assert code == 1
    assert not seen
    err = capsys.readouterr().err
    assert "switched off" in err
    for text in shown:
        assert text in err


# -- validation -------------------------------------------------------------------


def test_validator_checks_the_configs_when_it_is_off(tmp_path: Path) -> None:
    config_dir = configs(
        tmp_path,
        {
            "model/wide.yaml": "_defaults_:\n  _self_: fcn\nwidth: 9\n",
            "model/bad.yaml": "_defaults_:\n  _self_: cnn\nwidht: 9\n",
            "model/norm/small.yaml": "eps: 0.1\n",
            "ema/some/fast.yaml": "decay: 0.5\n",
            "ema/inner/big.yaml": "size: 9\n",
            "ema/inner/bad.yaml": "sise: 9\n",
        },
    )
    results = {
        r.path.as_posix(): r.error
        for r in nematocyte.validate_configs(Config, config_dir)
    }
    for name in ("model/wide", "model/norm/small", "ema/some/fast", "ema/inner/big"):
        assert results[f"{name}.yaml"] is None
    errors = {name: str(error) for name, error in results.items() if error is not None}
    assert set(errors) == {"model/bad.yaml", "ema/inner/bad.yaml"}
    assert "model/bad.yaml" in errors["model/bad.yaml"]
    assert "widht" in errors["model/bad.yaml"]
    assert "ema/inner/bad.yaml" in errors["ema/inner/bad.yaml"]
    assert "'sise' is not a field of Inner" in errors["ema/inner/bad.yaml"]
