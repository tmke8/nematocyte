"""Groups of tuples (`design/unions.md`, "Tuples as options")."""

from collections.abc import Mapping
from dataclasses import dataclass, field, make_dataclass
import json
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import (
    AfterValidator,
    ConfigDict,
    FailFast,
    Field,
    TypeAdapter,
    with_config,
)
import pytest

import nematocyte
from nematocyte import ConfigError, SchemaError
from nematocyte._schema import Kind, class_fields, validate_schema

from .helpers import write_files
from .test_help import cfg_text, help_text


class BatchNorm(TypedDict):
    """Batch normalization."""

    eps: NotRequired[float]
    momentum: NotRequired[Annotated[float, Field(description="The momentum.")]]


class LayerNorm(TypedDict):
    """Layer normalization."""

    eps: NotRequired[float]
    elementwise_affine: NotRequired[bool]


type Norm = tuple[Literal["BN"], BatchNorm] | tuple[Literal["LN"], LayerNorm]
type OptionalNorm = (
    tuple[Literal["BN"], BatchNorm] | tuple[Literal["LN"], LayerNorm] | None
)


@dataclass(kw_only=True)
class Fcn:
    norm: OptionalNorm = field(
        default_factory=lambda: ("LN", LayerNorm(eps=0.1)), doc="The norm to use."
    )
    width: int = 1


@dataclass(kw_only=True)
class Config:
    model: Fcn = field(default_factory=Fcn)
    seed: int = 0


@dataclass
class Required:
    norm: Norm


def compose[T](cls: type[T], files: dict[str, str] | None = None, **kwargs: Any) -> T:
    config_dir = Path.cwd() / "configs"
    config_dir.mkdir(exist_ok=True)
    write_files(config_dir, files or {})
    return nematocyte.compose(cls, config_dir, **kwargs)


def norm_of(*overrides: str, **kwargs: Any) -> OptionalNorm:
    return compose(Config, overrides=overrides, **kwargs).model.norm


def config_error(cls: type, *overrides: str, **kwargs: Any) -> str:
    with pytest.raises(ConfigError) as info:
        compose(cls, overrides=overrides, **kwargs)
    return str(info.value)


def with_field(tp: Any, **kwargs: Any) -> type:
    return make_dataclass("Bad", [("norm", tp, field(**kwargs))])


# -- the schema ----------------------------------------------------------------


def test_union_of_tuples_is_a_group() -> None:
    info = class_fields(Required)["norm"]
    assert info.kind is Kind.GROUP
    assert info.options == {"BN": BatchNorm, "LN": LayerNorm}
    assert not info.optional
    assert class_fields(Fcn)["norm"].optional


type Inner = tuple[Literal["a"], BatchNorm] | tuple[Literal["b"], LayerNorm]


@pytest.mark.parametrize(
    ("tp", "options"),
    [
        (Inner | tuple[Literal["c"], LayerNorm], ["a", "b", "c"]),
        # One tuple is a group with one option, as for the other spellings.
        (tuple[Literal["a"], BatchNorm], ["a"]),
        # The name is not in the class, so two options can share one.
        (
            tuple[Literal["a"], BatchNorm] | tuple[Literal["b"], BatchNorm],
            ["a", "b"],
        ),
    ],
)
def test_other_groups_of_tuples(tp: Any, options: list[str]) -> None:
    cls = with_field(tp)
    info = class_fields(cls)["norm"]
    assert info.kind is Kind.GROUP
    assert list(info.options) == options
    for option in options:
        config: Any = compose(cls, overrides=[f"norm={option}", "norm.eps=0.5"])
        assert config.norm == (option, {"eps": 0.5})
        # An error is about the selected option only, whatever pydantic puts
        # into the location for the unions and the tuples.
        message = config_error(cls, f"norm={option}", "norm.eps=x")
        assert message.count("Input should") == 1
        assert "norm.eps: Input should" in message


@dataclass
class Sub:
    x: int = 0


@pytest.mark.parametrize(
    "tp",
    [
        # Not every member is a tuple of a name and a TypedDict.
        tuple[Literal["a"], BatchNorm] | int,
        tuple[Literal["a"], BatchNorm] | tuple[Literal["b"], Sub],
        tuple[Literal["a"], BatchNorm] | tuple[Literal["b"], dict[str, Any]],
        tuple[Literal["a"], BatchNorm] | tuple[Literal["b"]],
        tuple[Literal["a"], BatchNorm] | tuple[Literal["b", "c"], LayerNorm],
        tuple[Literal["a"], BatchNorm] | tuple[Literal[1], LayerNorm],
        tuple[Literal["a"], BatchNorm] | tuple[str, LayerNorm],
        tuple[Literal["a"], ...],
        # Only a field can be a group, not an item of a list.
        list[Inner],
    ],
)
def test_other_unions_with_tuples_are_values(tp: Any) -> None:
    assert class_fields(with_field(tp))["norm"].kind is Kind.VALUE


class WithOptionKey(TypedDict):
    _option_: Literal["b"]


class WithFieldNamedB(TypedDict):
    b: int


@pytest.mark.parametrize(
    ("tp", "expected"),
    [
        (
            tuple[Literal["a"], BatchNorm] | tuple[Literal["a"], LayerNorm],
            ["'a'", "BatchNorm", "LayerNorm"],
        ),
        (
            tuple[Literal["a"], BatchNorm] | tuple[Literal["b"], WithOptionKey],
            ["WithOptionKey", "'_option_'", "'b'"],
        ),
        (
            tuple[Literal["a"], BatchNorm] | tuple[Literal["b c"], LayerNorm],
            ["'b c'", "not a valid name"],
        ),
        (
            tuple[Literal["a"], BatchNorm] | tuple[Literal["_some_"], LayerNorm],
            ["'_some_'", "not a valid name"],
        ),
        (
            tuple[Literal["a"], WithFieldNamedB] | tuple[Literal["b"], LayerNorm],
            ["'b'", "WithFieldNamedB.b"],
        ),
    ],
)
def test_errors_in_the_declaration(tp: Any, expected: list[str]) -> None:
    with pytest.raises(SchemaError) as info:
        validate_schema(with_field(tp))
    message = str(info.value)
    assert "Bad.norm" in message
    for part in expected:
        assert part in message


@pytest.mark.parametrize(
    "default", [("XN", {}), ("BN",), ("BN", None), {"_option_": "BN"}, "BN", None]
)
def test_default_has_to_be_a_name_and_a_dict(default: Any) -> None:
    with pytest.raises(SchemaError) as info:
        compose(with_field(Norm, default_factory=lambda: default))
    message = str(info.value)
    assert "Bad.norm" in message
    assert repr(default) in message
    assert "BN, LN" in message


# -- composing -----------------------------------------------------------------


def test_the_default() -> None:
    assert norm_of() == ("LN", {"eps": 0.1})
    # Values apply on top of the default until an option is named.
    assert norm_of("model.norm.elementwise_affine=true") == (
        "LN",
        {"eps": 0.1, "elementwise_affine": True},
    )


def test_select_an_option_on_the_command_line() -> None:
    assert norm_of("model.norm=BN") == ("BN", {})
    assert norm_of("model.norm=BN", "model.norm.momentum=0.2") == (
        "BN",
        {"momentum": 0.2},
    )
    # Naming the option of the default starts from the class.
    assert norm_of("model.norm=LN") == ("LN", {})
    assert isinstance(norm_of("model.norm=BN"), tuple)


def test_null_switches_it_off() -> None:
    assert norm_of("model.norm=null") is None
    files = {"off.yaml": "_defaults_:\n  model:\n    norm: null\n"}
    assert norm_of(files=files, config_name="off") is None


def test_dict_on_the_command_line_replaces_the_fields() -> None:
    assert norm_of("model.norm={elementwise_affine:false}") == (
        "LN",
        {"elementwise_affine": False},
    )


def test_tilde_leaves_out_a_key() -> None:
    assert norm_of("~model.norm.eps") == ("LN", {})


def test_config_files_of_the_group() -> None:
    files = {
        "model/norm/slow.yaml": "_defaults_:\n  _self_: BN\nmomentum: 0.01\n",
        "model/norm/BN/fast.yaml": "momentum: 0.9\n",
        "main.yaml": "_defaults_:\n  model:\n    norm: slow\n"
        "model:\n  norm:\n    eps: 0.5\n",
    }
    assert norm_of("model.norm=slow", files=files) == ("BN", {"momentum": 0.01})
    assert norm_of("model.norm=BN/fast") == ("BN", {"momentum": 0.9})
    assert norm_of(config_name="main") == ("BN", {"momentum": 0.01, "eps": 0.5})
    results = nematocyte.validate_configs(Config, "configs")
    assert [result.error for result in results] == [None, None, None]


def test_interpolation_to_a_field() -> None:
    norm = norm_of(
        "model.norm=BN", "model.norm.eps=0.5", "model.norm.momentum=${model.norm.eps}"
    )
    assert norm == ("BN", {"eps": 0.5, "momentum": 0.5})


class Nested(TypedDict):
    sub: Sub
    norm: OptionalNorm


@dataclass
class WithNested:
    outer: tuple[Literal["x"], Nested] | tuple[Literal["y"], BatchNorm]


def test_subconfigs_and_groups_inside_an_option() -> None:
    config = compose(
        WithNested,
        overrides=["outer=x", "outer.norm=BN", "outer.norm.eps=1.0", "outer.sub.x=3"],
    )
    assert config.outer == ("x", {"sub": Sub(3), "norm": ("BN", {"eps": 1.0})})
    message = config_error(
        WithNested, "outer=x", "outer.norm=LN", "outer.norm.eps=a", "outer.sub.x=b"
    )
    assert message.count("Input should") == 2
    assert "outer.norm.eps: " in message
    assert "outer.sub.x: " in message


def test_validator_on_a_tuple_and_on_the_union() -> None:
    def refuse(value: Any) -> Any:
        raise ValueError(f"refused {value[0]}")

    member = Annotated[tuple[Literal["a"], BatchNorm], AfterValidator(refuse)]
    cls = with_field(member | tuple[Literal["b"], LayerNorm])
    assert "norm (BatchNorm): refused a" in config_error(cls, "norm=a")
    config: Any = compose(cls, overrides=["norm=b"])
    assert config.norm == ("b", {})
    cls = with_field(Annotated[Norm, AfterValidator(refuse)])
    assert "norm (LayerNorm): refused LN" in config_error(cls, "norm=LN")


@dataclass
class Exploding:
    def __post_init__(self) -> None:
        raise ValueError("This is not the selected option.")


class WithExploding(TypedDict):
    sub: Exploding


class WithDict(TypedDict):
    sub: dict[str, int]


def test_a_class_in_another_option_does_not_matter() -> None:
    # pydantic tries every tuple, and with it the classes in the TypedDicts.
    cls = with_field(tuple[Literal["a"], WithExploding] | tuple[Literal["b"], WithDict])
    config: Any = compose(cls, overrides=["norm=b", "norm.sub={}"])
    assert config.norm == ("b", {"sub": {}})
    message = config_error(cls, "norm=b", "norm.sub={x:y}")
    assert "norm.sub.x: " in message
    assert "not the selected option" not in message


@dataclass
class Unsupported:
    def __post_init__(self) -> None:
        raise RuntimeError("Not supported on this machine.")


class WithUnsupported(TypedDict):
    sub: Unsupported


def test_fail_fast_does_not_build_the_classes_in_another_option() -> None:
    first = tuple[Literal["a"], WithUnsupported]
    second = tuple[Literal["b"], WithDict]
    overrides = ["norm=b", "norm.sub={}"]
    # Only a `ValueError` or an `AssertionError` counts as "does not fit".
    message = config_error(with_field(first | second), *overrides)
    assert "RuntimeError: Not supported" in message

    cls = with_field(Annotated[first, FailFast()] | Annotated[second, FailFast()])
    info = class_fields(cls)["norm"]
    assert info.kind is Kind.GROUP
    assert list(info.options) == ["a", "b"]
    config: Any = compose(cls, overrides=overrides)
    assert config.norm == ("b", {"sub": {}})
    # The class is still built for its own option.
    assert "RuntimeError: Not supported" in config_error(cls, "norm=a")


def test_options_can_forbid_unknown_keys() -> None:
    @with_config(ConfigDict(extra="forbid"))
    class Strict(TypedDict):
        eps: NotRequired[float]

    cls = with_field(tuple[Literal["a"], Strict] | tuple[Literal["b"], LayerNorm])
    config: Any = compose(cls, overrides=["norm=a", "norm.eps=0.5"])
    assert config.norm == ("a", {"eps": 0.5})


# -- errors --------------------------------------------------------------------


def test_misspelled_key_is_an_error_without_extra_forbid() -> None:
    message = config_error(Config, "model.norm=BN", "model.norm.momentun=0.2")
    assert (
        "'momentun' is not a field of BatchNorm (the option 'BN' of 'model.norm')"
        in (message)
    )
    assert "Did you mean 'momentum'?" in message


def test_wrong_value_names_only_the_selected_option() -> None:
    files = {"model/norm/bad.yaml": "_defaults_:\n  _self_: LN\neps: x\n"}
    message = config_error(Config, "model.norm=bad", files=files)
    assert message.count("Input should") == 1
    assert "model.norm.eps: Input should be a valid number." in message
    assert "LayerNorm.eps (float)" in message
    assert "bad.yaml" in message
    assert "BatchNorm" not in message


def test_no_option_selected() -> None:
    message = config_error(Required)
    assert "norm: no option is selected" in message
    assert "BN, LN" in message


def test_null_for_a_group_that_is_not_optional() -> None:
    message = config_error(Required, "norm=null")
    assert "'norm' is a group of Required, and cannot be null" in message
    assert 'tuple[Literal["a"], A] | tuple[Literal["b"], B] | None' in message


def test_the_tuple_itself_is_not_a_value() -> None:
    message = config_error(Config, "model.norm=[BN,{momentum:0.2}]")
    assert "model.norm=BN model.norm.momentum=0.2" in message
    files = {"main.yaml": "model:\n  norm:\n    - BN\n    - momentum: 0.2\n"}
    message = config_error(Config, files=files, config_name="main")
    assert "main.yaml" in message
    assert "'model.norm' is a group" in message
    assert "model: {norm: BN}" in message
    assert "norm: {momentum:0.2}" in message
    # A list that is no such tuple gets no hint.
    assert "by its name" not in config_error(Config, "model.norm=[[BN],{}]")


# -- the plain dicts -----------------------------------------------------------


def test_the_dict_holds_the_name_and_the_fields_as_a_list() -> None:
    config, data = nematocyte.compose_with_dict(
        Config, overrides=["model.norm=BN", "model.norm.momentum=0.2"]
    )
    assert data["model"] == {"norm": ["BN", {"momentum": 0.2}], "width": 1}
    assert nematocyte.from_run_config(Config, data) == config
    # pydantic reads it without nematocyte.
    text = json.dumps(data)
    assert TypeAdapter(Config).validate_json(text, strict=True) == config


def test_the_dict_of_a_group_that_is_off_or_left_out() -> None:
    config, data = nematocyte.compose_with_dict(Config, overrides=["model.norm=null"])
    assert data["model"] == {"norm": None, "width": 1}
    assert nematocyte.from_run_config(Config, data) == config
    assert nematocyte.from_run_config(Config, {}) == Config()


def test_saved_config_of_each_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[OptionalNorm, Any]] = []

    @nematocyte.main(Config, config_path=tmp_path)
    def main(config: Config) -> None:
        path = nematocyte.job()["dir"] / ".nematocyte" / "config.json"
        saved = json.loads(path.read_text())
        assert saved == nematocyte.run_config()
        assert nematocyte.from_run_config(Config, saved) == config
        seen.append((config.model.norm, saved["model"]["norm"]))

    main(["-m", "model.norm=BN,LN,null"])
    capsys.readouterr()
    assert seen == [(("BN", {}), ["BN", {}]), (("LN", {}), ["LN", {}]), (None, None)]


@pytest.mark.parametrize(
    ("norm", "expected"),
    [
        ({"_option_": "BN"}, '["BN", {}]'),
        (["BN"], '["BN", {}]'),
        (["BN", 3], '["BN", {}]'),
        ("BN", '["BN", {}]'),
        (["XN", {}], "'XN' is not an option"),
        ([["BN"], {}], "['BN'] is not an option"),
        (["BN", {"momentun": 1}], "norm.momentun: 'momentun' is not a field"),
        (["BN", {"_option_": "BN"}], "norm._option_: '_option_' is not a field"),
        (["BN", {"eps": "x"}], "norm.eps: Input should be a valid number."),
    ],
)
def test_errors_in_the_dict(norm: Any, expected: str) -> None:
    data: Mapping[str, Any] = {"norm": norm}
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Required, data)
    assert expected in str(info.value)
    assert "norm" in str(info.value)


def test_filter_config_leaves_out_the_whole_group() -> None:
    _, data = nematocyte.compose_with_dict(Config)
    filtered = nematocyte.filter_config(data, exclude=["model.norm"])
    assert filtered == {"model": {"width": 1}, "seed": 0}
    with pytest.raises(ValueError, match="'model.norm' is a list"):
        nematocyte.filter_config(data, exclude=["model.norm.eps"])


# -- help ----------------------------------------------------------------------


def test_help_and_cfg_show_a_group() -> None:
    text = help_text(Config, overrides=("model.norm=BN",))
    assert "model.norm=BN" in text
    assert "* BN       Batch normalization." in text
    assert "  LN       Layer normalization." in text
    assert "model.norm.momentum=" in text
    assert "[float] (not set) The momentum." in text
    text = cfg_text(Config)
    assert "# The norm to use. Options: BN, LN. Selected: LN." in text
    assert "  norm:\n    # (float)\n    eps: 0.1\n" in text
