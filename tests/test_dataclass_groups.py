"""Groups of dataclasses, and the JSON that pydantic reads (`design/unions.md`)."""

from dataclasses import dataclass, field, make_dataclass
import json
from types import MappingProxyType
from typing import Annotated, Any, Literal, NotRequired, TypedDict, cast

from pydantic import Discriminator, Field, TypeAdapter, ValidationError
import pytest

import nematocyte
from nematocyte import ConfigError, Option, SchemaError
from nematocyte._schema import Kind, class_fields, validate_schema

from .helpers import empty_config_dir

built: list[str] = []


@dataclass
class Fcn:
    width: int = 1

    def __post_init__(self) -> None:
        built.append("Fcn")


@dataclass
class Cnn:
    width: int = 1
    kernel: tuple[int, int] = (3, 3)

    def __post_init__(self) -> None:
        built.append("Cnn")


@dataclass
class Exploding:
    """Cannot be built, whatever its fields are."""

    width: int = 1

    def __post_init__(self) -> None:
        raise RuntimeError("Not supported on this machine.")


class Sgd(TypedDict):
    _option_: Literal["sgd"]
    momentum: NotRequired[float]


class Adam(TypedDict):
    _option_: Literal["adam"]
    beta1: NotRequired[float]


class NormKwargs(TypedDict):
    eps: NotRequired[float]


type Model = Annotated[Fcn, Option("fcn")] | Annotated[Cnn, Option("cnn")]
type Norm = tuple[Literal["BN"], NormKwargs] | tuple[Literal["LN"], NormKwargs] | None


@dataclass
class Outer:
    """An option with every kind of group in it."""

    model: Model = field(default_factory=Fcn)
    optimizer: Annotated[Sgd | Adam, Discriminator("_option_")] = field(
        default_factory=lambda: Sgd(_option_="sgd")
    )
    norm: Norm = field(default_factory=lambda: ("BN", NormKwargs()))


@dataclass
class Config:
    outer: Annotated[Outer, Option("outer")] | None = None
    model: Model = field(default_factory=Cnn)
    models: list[Model] = field(default_factory=list)
    norm: Norm = None
    norms: list[Norm] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    anything: Any = None


@dataclass
class Tree:
    size: int = 0
    child: Annotated[Tree, Option("tree")] | None = None


EVERYTHING = [
    "outer=outer",
    "outer.model=cnn",
    "outer.optimizer=adam",
    "outer.optimizer.beta1=0.5",
    "outer.norm=LN",
    "outer.norm.eps=0.1",
    "model=fcn",
    "models=[{_tag_: cnn, width: 2}, {_tag_: fcn}]",
    "norms=[[BN, {eps: 0.2}], null]",
    "extra={_option_: x, a: [1]}",
]


def config_error(cls: type, *overrides: str) -> str:
    with pytest.raises(ConfigError) as info:
        nematocyte.compose(cls, overrides=overrides)
    return str(info.value)


# -- the annotation ------------------------------------------------------------


def test_the_field_holds_a_plain_instance() -> None:
    built.clear()
    config = nematocyte.compose(Config, overrides=["model=fcn", "model.width=3"])
    assert type(config.model) is Fcn
    assert vars(config.model) == {"width": 3}


def test_no_constructor_of_another_option_runs() -> None:
    @dataclass
    class C:
        model: (
            Annotated[Exploding, Option("first")]
            | Annotated[Cnn, Option("cnn")]
            | Annotated[Fcn, Option("fcn")]
            | Annotated[Exploding2, Option("last")]
        )

    built.clear()
    assert nematocyte.compose(C, overrides=["model=cnn"]) == C(Cnn())
    # The second one is from the line above.
    assert built == ["Cnn", "Cnn"]
    # An invalid value does not make pydantic look at the others either.
    message = config_error(C, "model=cnn", "model.width=x")
    assert "Not supported" not in message
    assert "Not supported" in config_error(C, "model=last")


@dataclass
class Exploding2(Exploding):
    pass


def test_recursive_class() -> None:
    config = nematocyte.compose(
        Tree, overrides=["child=tree", "child.size=1", "child.child=tree"]
    )
    assert config == Tree(child=Tree(1, child=Tree()))


def test_an_alias_can_be_a_member_of_the_union() -> None:
    @dataclass
    class C:
        model: Model | Annotated[Tree, Option("tree")] | None = None

    info = class_fields(C)["model"]
    assert info.kind is Kind.GROUP
    assert info.optional
    assert list(info.options) == ["fcn", "cnn", "tree"]
    assert nematocyte.compose(C, overrides=["model=cnn"]) == C(Cnn())
    message = config_error(C, "model=cnn", "model.width=x")
    assert "\nmodel.width: Input should be a valid integer" in message
    assert message.count("Input should") == 1


@pytest.mark.parametrize(
    ("tp", "parts"),
    [
        (
            Annotated[Fcn, Option("a")] | Annotated[Cnn, Option("a")],
            ["'a' is used for both Fcn and Cnn"],
        ),
        (
            Annotated[Fcn, Option("a")] | Annotated[Fcn, Option("b")],
            ["Fcn is listed twice"],
        ),
        (Annotated[Fcn, Option("a"), Option("b")], ["one Option", "'a'", "'b'"]),
        (Annotated[Fcn, Option("a")] | int, ["int is not"]),
        (Annotated[int, Option("a")], ["int is not"]),
        (Annotated[Fcn | Cnn, Option("a")], ["Fcn", "no name"]),
    ],
)
def test_malformed_groups(tp: Any, parts: list[str]) -> None:
    cls = make_dataclass("C", [("model", tp)])
    with pytest.raises(SchemaError) as info:
        validate_schema(cls)
    message = str(info.value)
    assert "C.model" in message
    for part in parts:
        assert part in message


# -- the dict of a config --------------------------------------------------------


def test_each_kind_of_group_names_its_option_in_its_own_way() -> None:
    config, data = nematocyte.compose_with_dict(Config, overrides=EVERYTHING)
    assert data == {
        "outer": {
            "_tag_": "outer",
            "model": {"_tag_": "cnn", "width": 1, "kernel": [3, 3]},
            # Here, the key is in the config object too.
            "optimizer": {"_option_": "adam", "beta1": 0.5},
            "norm": {"_tag_": "LN", "eps": 0.1},
        },
        "model": {"_tag_": "fcn", "width": 1},
        "models": [{"_tag_": "cnn", "width": 2}, {"_tag_": "fcn"}],
        "norm": None,
        # A tuple inside a value is no group.
        "norms": [["BN", {"eps": 0.2}], None],
        "extra": {"_option_": "x", "a": [1]},
        "anything": None,
    }
    # The option is the first key.
    outer = cast("dict[str, Any]", data["outer"])
    assert next(iter(outer["norm"])) == "_tag_"
    assert nematocyte.from_run_config(Config, data) == config


def test_for_pydantic_reads_a_saved_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[Config, Any]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        path = nematocyte.job()["dir"] / ".nematocyte" / "config.json"
        seen.append((config, json.loads(path.read_text())))

    main(EVERYTHING)
    capsys.readouterr()
    [(config, data)] = seen

    def read(data: Any) -> Config:
        text = json.dumps(nematocyte.for_pydantic(data))
        return TypeAdapter(Config).validate_json(text, strict=True, extra="forbid")

    assert read(data) == config
    data["outer"]["model"]["typo"] = 1
    with pytest.raises(ValidationError, match="typo"):
        read(data)


def test_for_pydantic_reads_a_part_of_a_config() -> None:
    config, data = nematocyte.compose_with_dict(Config, overrides=EVERYTHING)
    assert config.outer is not None
    outer = cast("dict[str, Any]", data["outer"])
    adapter: TypeAdapter[Fcn | Cnn] = TypeAdapter(Model)
    text = json.dumps(nematocyte.for_pydantic(outer["model"]))
    assert adapter.validate_json(text, strict=True) == config.outer.model

    # A field that the class no longer has can be ignored.
    part = {**outer["model"], "removed": 1}
    text = json.dumps(nematocyte.for_pydantic(part))
    with pytest.raises(ValidationError, match="removed"):
        adapter.validate_json(text, strict=True, extra="forbid")
    read = adapter.validate_json(text, strict=True, extra="ignore")
    assert read == config.outer.model


def test_for_pydantic_returns_a_copy_and_takes_any_json_value() -> None:
    data: dict[str, Any] = {
        "model": {"_tag_": "fcn", "width": 2},
        "tags": ["a", {"b": 1}],
    }
    before = json.dumps(data)
    result: Any = nematocyte.for_pydantic(data)
    result["tags"][1]["b"] = 2
    assert json.dumps(data) == before
    # A mapping need not be a dict.
    proxy = MappingProxyType({"model": MappingProxyType(data["model"])})
    text = json.dumps(nematocyte.for_pydantic(proxy))
    assert TypeAdapter(Config).validate_json(text).model == Fcn(width=2)
    for value in (None, True, 1, 0.5, "text", [], {}):
        assert nematocyte.for_pydantic(value) == value


def test_a_config_saved_with_the_old_key_can_be_read() -> None:
    # Before `_tag_`, a group of dataclasses had `_option_` too.
    data = {
        "outer": {"_option_": "outer", "model": {"_option_": "cnn", "width": 2}},
        "model": {"_option_": "fcn"},
    }
    config = nematocyte.from_run_config(Config, data)
    assert config == Config(outer=Outer(model=Cnn(width=2)), model=Fcn())


def test_a_saved_list_of_a_tuple_can_be_read_next_to_the_old_key() -> None:
    # Before 0.7, a union of tuples was a value, which was saved as a list. The
    # old key makes pydantic fail, so that the tree is rebuilt.
    data: dict[str, Any] = {
        "outer": {"_option_": "outer", "norm": ["LN", {"eps": 0.5}]},
        "model": {"_option_": "fcn"},
        "norm": ["BN", {}],
    }
    config = nematocyte.from_run_config(Config, data)
    outer = Outer(norm=("LN", NormKwargs(eps=0.5)))
    assert config == Config(outer=outer, model=Fcn(), norm=("BN", NormKwargs()))

    wrong: list[tuple[Any, str]] = [
        (["XN", {}], "'XN' is not an option"),
        (["BN", {"typo": 1}], "norm.typo: 'typo' is not a field"),
        (["BN"], "has to be a mapping of its fields"),
    ]
    for norm, expected in wrong:
        with pytest.raises(ConfigError) as info:
            nematocyte.from_run_config(Config, {**data, "norm": norm})
        assert expected in str(info.value)


def test_a_left_out_optional_group_is_off_when_the_tree_is_rebuilt() -> None:
    # The old key makes pydantic fail, so that the tree is rebuilt.
    data = {"model": {"_option_": "fcn"}}
    assert nematocyte.from_run_config(Config, data) == Config(model=Fcn())
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"model": 3})
    assert "outer" not in str(info.value)


def test_from_run_config_reads_an_int_for_a_text_field() -> None:
    @dataclass
    class C:
        name: str = ""

    assert nematocyte.from_run_config(C, {"name": 12}) == C("12")


# -- unions of dataclasses inside a value ----------------------------------------


def test_a_dataclass_in_a_list_names_its_option() -> None:
    config = nematocyte.compose(Config, overrides=EVERYTHING)
    assert config.models == [Cnn(width=2), Fcn()]


@pytest.mark.parametrize(
    ("value", "parts"),
    [
        (
            "[{_tag_: fcn}, {_tag_: cnn, width: x}]",
            ["\nmodels[1].width: Input should be a valid integer"],
        ),
        (
            "[{_tag_: cnn, kernel: [1, x]}]",
            ["\nmodels[0].kernel[1]: Input should be a valid integer"],
        ),
        (
            "[{_tag_: cnn, typo: 1}]",
            ["\nmodels[0].typo: Unexpected keyword argument"],
        ),
        (
            "[{_tag_: rnn}]",
            ["models[0]._tag_: Input should be 'fcn'", "should be 'cnn'"],
        ),
        ("[{width: 2}]", ["models[0]: ", "under the key '_tag_'"]),
    ],
)
def test_errors_for_a_dataclass_in_a_list(value: str, parts: list[str]) -> None:
    message = config_error(Config, f"models={value}")
    assert "Config.models" in message
    for part in parts:
        assert part in message
    # Nothing about how nematocyte passes the option to pydantic.
    if "under the key" not in message:
        assert "function-after" not in message
        assert "tuple" not in message


@pytest.mark.parametrize(
    ("override", "where"),
    [
        ("extra={_tag_: x}", "extra"),
        ("extra={a: [1, {_tag_: x}]}", "extra.a[1]"),
        ("anything={_tag_: x}", "anything"),
        ("norms=[{_tag_: BN}]", "norms[0]"),
    ],
)
def test_the_key_is_reserved_inside_a_value(override: str, where: str) -> None:
    # Reading the saved config would take the mapping for an option.
    message = config_error(Config, override)
    assert f"\n{where}: the key '_tag_'" in message
    assert "reserved" in message
    assert override in message
    assert "Field: Config." in message


def test_the_key_is_reserved_in_a_default() -> None:
    @dataclass
    class C:
        extra: dict[str, Any] = field(default_factory=lambda: {"_tag_": 1})

    assert "the default of C.extra" in config_error(C)


def test_error_for_a_default_with_the_name_of_an_aliased_key() -> None:
    # pydantic would only say that it does not know the key.
    class Aliased(TypedDict):
        rate: NotRequired[Annotated[float, Field(alias="lr")]]

    @dataclass
    class C:
        items: list[Aliased] = field(default_factory=lambda: [Aliased(rate=0.1)])

    message = config_error(C)
    assert "items[0].rate: the field name 'rate' cannot be used" in message
    # For a value that was set, it is an unknown key.
    message = config_error(C, "items=[{rate: 0.1}]")
    assert "items[0].rate: " in message
    assert "the override" in message
