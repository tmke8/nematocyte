"""Building dataclass instances from the tree (`design/deserializer.md`)."""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import (
    KW_ONLY,
    FrozenInstanceError,
    InitVar,
    dataclass,
    field,
    make_dataclass,
)
import datetime
from decimal import Decimal
import enum
import math
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, NotRequired, TypedDict
import typing_extensions as te

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ImportString,
    with_config,
)
import pydantic.dataclasses
import pytest

import nematocyte
from nematocyte import ConfigError, Option, SchemaError
from nematocyte._json_form import is_json_form

from .helpers import Celeba, Cmnist, Config, Fcn


def test_result_is_an_ordinary_instance() -> None:
    config = nematocyte.compose(Config)
    assert type(config) is Config
    assert type(config.dm) is Cmnist
    assert type(config.model) is Fcn
    assert config.dm.root == Path("/data")
    assert config.dm.in_dim == 28


class Color(enum.Enum):
    RED = "red"
    GREEN = "green"


@dataclass
class Types:
    i: int = 0
    f: float = 0.0
    b: bool = False
    s: str = ""
    opt_s: str | None = None
    tagged_s: Annotated[str, Field(min_length=1)] = "x"
    p: Path = Path()
    lit: Literal["a", "b"] = "a"
    opt_i: int | None = None
    ints: list[int] | None = None
    strs: list[str] | None = None
    int_map: dict[int, int] | None = None
    any_map: dict[str, Any] | None = None
    either: int | str = 0
    auto: float | Literal["auto"] = "auto"
    color: Color = Color.RED
    pair: tuple[int, str] = (0, "")
    prob: Annotated[float, Field(ge=0, le=1)] = 0.5


@pytest.mark.parametrize(
    ("override", "name", "expected"),
    [
        # The table in design/cli.md, against pydantic's strict mode on JSON.
        ("i=123", "i", 123),
        ("f=1e-3", "f", 0.001),
        ("f=1", "f", 1.0),
        ("b=true", "b", True),
        ("s=run1", "s", "run1"),
        ("opt_i=null", "opt_i", None),
        ("s='123'", "s", "123"),
        # An int for a text field becomes text (design/cli.md).
        ("s=123", "s", "123"),
        ("s=-7", "s", "-7"),
        ("opt_s=123", "opt_s", "123"),
        ("opt_s=null", "opt_s", None),
        ("strs=[a,'1']", "strs", ["a", "1"]),
        ("p=/srv/data", "p", Path("/srv/data")),
        ("int_map={1:2}", "int_map", {1: 2}),
        (
            "any_map={eps:1e-8,amsgrad:true}",
            "any_map",
            {"eps": 1e-08, "amsgrad": True},
        ),
        # Further types from FEATURES.md and the comparison table.
        ("lit=b", "lit", "b"),
        ("ints=[1,2]", "ints", [1, 2]),
        ("either=abc", "either", "abc"),
        ("either=3", "either", 3),
        ("auto=0.5", "auto", 0.5),
        ("auto=auto", "auto", "auto"),
        ("color=green", "color", Color.GREEN),
        ("pair=[1,a]", "pair", (1, "a")),
        ("prob=1", "prob", 1.0),
    ],
)
def test_accepted_values(override: str, name: str, expected: Any) -> None:
    config = nematocyte.compose(Types, overrides=[override])
    value = getattr(config, name)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ("i=1.5", "integer"),
        ("s=1.50", "string"),
        ("s=true", "string"),
        ("opt_s=1.5", "string"),
        # Only a field typed `str` or `str | None` converts an int.
        ("strs=[a,1]", "string"),
        ("tagged_s=123", "string"),
        ("i=abc", "integer"),
        ("lit=c", "'a' or 'b'"),
        ("color=RED", "red"),
        ("prob=1.5", "less than or equal to 1"),
        ("ints=abc", "list"),
        ("opt_i=x", "integer"),
        # Strict validation through JSON (design/deserializer.md).
        ("i=true", "integer"),
        ("f=false", "number"),
        ("opt_i=true", "integer"),
        ("ints=[1,true]", "integer"),
        ("pair=[true,a]", "integer"),
        ("int_map={1:true}", "integer"),
        ("i='123'", "integer"),
        ("i=1.0", "integer"),
        ("b='false'", "boolean"),
        ("b=0", "boolean"),
        ("f='1e-3'", "number"),
    ],
)
def test_rejected_values(override: str, fragment: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Types, overrides=[override])
    message = str(excinfo.value)
    assert fragment in message
    assert override.split("=", maxsplit=1)[0] in message


def test_error_for_number_as_string_explains_the_quoting() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, overrides=["wandb.name=1.50"])
    message = str(excinfo.value)
    assert "wandb.name" in message
    assert "\"wandb.name='1.5'\"" in message


def test_int_for_a_text_field_in_a_config_file(tmp_path: Path) -> None:
    directory = tmp_path / "c"
    directory.mkdir()
    (directory / "primary.yaml").write_text("wandb:\n  name: 123\n", encoding="utf-8")
    config = nematocyte.compose(Config, directory, config_name="primary")
    assert config.wandb.name == "123"


def test_float_for_a_text_field_in_a_config_file(tmp_path: Path) -> None:
    directory = tmp_path / "c"
    directory.mkdir()
    (directory / "primary.yaml").write_text("wandb:\n  name: 3.10\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, directory, config_name="primary")
    message = str(excinfo.value)
    assert "wandb.name" in message
    assert "primary.yaml" in message
    assert "Wandb.name" in message


def test_error_for_invalid_value_includes_the_doc() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, overrides=["opt.lr=abc"])
    message = str(excinfo.value)
    assert "opt.lr" in message
    assert "'abc'" in message
    # The doc of the field, its class and its type.
    assert "Opt.lr (float). Learning rate." in message
    assert "opt.lr=abc" in message


def test_union_reports_every_member() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Types, overrides=["either=[1]"])
    message = str(excinfo.value)
    assert "integer" in message
    assert "string" in message


def test_all_errors_are_collected() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, overrides=["seed=abc", "opt.lr=x", "dm.val_prop=y"])
    message = str(excinfo.value)
    assert "seed" in message
    assert "opt.lr" in message
    assert "dm.val_prop" in message


def test_post_init_error_keeps_its_message() -> None:
    with pytest.raises(ConfigError, match="Invalid GPU index -2"):
        nematocyte.compose(Config, overrides=["gpu=-2"])


def test_post_init_error_in_a_subconfig_names_the_path() -> None:
    @dataclass
    class Sub:
        x: int = 1

        def __post_init__(self) -> None:
            if self.x < 0:
                raise ValueError("x must not be negative")

    @dataclass
    class Root:
        sub: Sub = field(default_factory=Sub)

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["sub.x=-1"])
    message = str(excinfo.value)
    assert "x must not be negative" in message
    assert "sub" in message
    assert "Sub" in message


def test_post_init_error_of_another_kind_keeps_its_message() -> None:
    # pydantic collects only a `ValueError` or an `AssertionError`; anything
    # else stops the validation, and its location is lost.
    @dataclass
    class Sub:
        x: int = 1

        def __post_init__(self) -> None:
            if self.x < 0:
                raise TypeError("x must not be negative")

    @dataclass
    class Root:
        sub: Sub = field(default_factory=Sub)

    with pytest.raises(ConfigError, match="TypeError: x must not be negative"):
        nematocyte.compose(Root, overrides=["sub.x=-1"])


def test_field_without_default_is_required() -> None:
    @dataclass
    class Root:
        name: str
        size: int = 1

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root)
    message = str(excinfo.value)
    assert "name" in message
    assert "Root" in message
    assert nematocyte.compose(Root, overrides=["name=x"]) == Root(name="x")


def test_triple_question_mark_is_an_ordinary_string(tmp_path: Path) -> None:
    @dataclass
    class Root:
        name: str = "x"

    (tmp_path / "primary.yaml").write_text("name: ???\n")
    config = nematocyte.compose(Root, tmp_path, config_name="primary")
    assert config.name == "???"


def test_group_without_default_needs_a_selection() -> None:
    @dataclass
    class Root:
        dm: Annotated[Celeba, Option("celeba")] | Annotated[Cmnist, Option("cmnist")]

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root)
    message = str(excinfo.value)
    assert "dm" in message
    assert "celeba" in message
    assert type(nematocyte.compose(Root, overrides=["dm=celeba"]).dm) is Celeba


def test_hand_written_init_is_not_called() -> None:
    # pydantic sets the fields and calls `__post_init__`, but not `__init__`.
    @dataclass
    class Root:
        lr: float = 0.1

        def __init__(self, lr: float = 0.1) -> None:
            self.lr = lr
            self.scaled = lr * 10

    config = nematocyte.compose(Root, overrides=["lr=0.5"])
    assert config.lr == 0.5
    assert not hasattr(config, "scaled")


def test_initvar_and_init_false_fields() -> None:
    @dataclass
    class Root:
        base: int = 1
        scale: InitVar[int] = 2
        scaled: int = field(default=0, init=False)

        def __post_init__(self, scale: int) -> None:
            self.scaled = self.base * scale

    assert nematocyte.compose(Root).scaled == 2
    assert nematocyte.compose(Root, overrides=["base=3", "scale=5"]).scaled == 15
    with pytest.raises(ConfigError, match="scaled"):
        nematocyte.compose(Root, overrides=["scaled=1"])


@dataclass(frozen=True, slots=True)
class FrozenSub:
    a: int = 1


@dataclass(kw_only=True, frozen=True)
class FrozenSgd:
    lr: float = 0.1


@dataclass(kw_only=True, frozen=True)
class FrozenAdam:
    lr: float = 0.001
    betas: tuple[float, float] = (0.9, 0.999)


@dataclass(kw_only=True, frozen=True)
class FrozenRoot:
    seed: int = 0
    sub: FrozenSub = field(default_factory=FrozenSub)
    opt: Annotated[FrozenSgd, Option("sgd")] | Annotated[FrozenAdam, Option("adam")] = (
        field(default_factory=FrozenSgd)
    )
    doubled: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "doubled", 2 * self.seed)


def test_frozen_dataclasses(tmp_path: Path) -> None:
    (tmp_path / "primary.yaml").write_text("seed: 3\nsub:\n  a: 4\n")
    config = nematocyte.compose(
        FrozenRoot,
        tmp_path,
        config_name="primary",
        overrides=["sub.a=5", "opt=adam", "opt.betas=[0.5,0.6]"],
    )
    assert config == FrozenRoot(
        seed=3, sub=FrozenSub(5), opt=FrozenAdam(betas=(0.5, 0.6))
    )
    assert config.doubled == 6
    # The classes are used as they are, so the instances stay frozen.
    with pytest.raises(FrozenInstanceError):
        config.seed = 1  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        config.sub.a = 1  # ty: ignore[invalid-assignment]


@dataclass
class KwOnlySub:
    a: int
    _: KW_ONLY
    b: int = 2


@dataclass
class KwOnlyRoot:
    name: str
    _: KW_ONLY
    size: int = 1
    sub: KwOnlySub = field(default_factory=lambda: KwOnlySub(1))
    dm: Annotated[Celeba, Option("celeba")] | Annotated[Cmnist, Option("cmnist")] = (
        field(default_factory=Cmnist)
    )


def test_kw_only_marker(tmp_path: Path) -> None:
    # The `_: KW_ONLY` pseudo-field is not a key; the fields on either side
    # of it are (issue #18).
    (tmp_path / "primary.yaml").write_text("name: x\nsub:\n  a: 3\n")
    config = nematocyte.compose(
        KwOnlyRoot,
        tmp_path,
        config_name="primary",
        overrides=["size=4", "sub.b=5", "dm=celeba"],
    )
    assert config == KwOnlyRoot("x", size=4, sub=KwOnlySub(3, b=5), dm=Celeba())
    for override, cls in [("_=1", "KwOnlyRoot"), ("sub._=1", "KwOnlySub")]:
        with pytest.raises(ConfigError) as excinfo:
            nematocyte.compose(KwOnlyRoot, overrides=["name=x", override])
        message = str(excinfo.value)
        assert "'_'" in message
        assert cls in message


def test_bool_is_kept_where_the_type_allows_it() -> None:
    @dataclass
    class Root:
        flag: int | bool = 0
        anything: Any = None
        mixed: list[int | bool] = field(default_factory=list)

    config = nematocyte.compose(
        Root, overrides=["flag=true", "anything=true", "mixed=[1,true]"]
    )
    assert config.flag is True
    assert config.anything is True
    assert config.mixed == [1, True]
    assert config.mixed[1] is True


def test_value_changed_by_post_init_is_not_an_error() -> None:
    # The default check compares with the value before the constructor ran.
    @dataclass
    class Root:
        root: Path = Path("data")

        def __post_init__(self) -> None:
            self.root = self.root.resolve()

    config = nematocyte.compose(Root)
    assert config.root == Path("data").resolve()


def test_bool_default_for_a_number_is_rejected() -> None:
    @dataclass
    class Root:
        seed: int = True

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root)
    message = str(excinfo.value)
    assert "seed: Input should be a valid integer" in message
    assert "the default of Root.seed" in message


@dataclass
class Item:
    x: int = 0


class ItemDict(TypedDict):
    x: NotRequired[int]


class NotClosedItem(te.TypedDict, closed=False):
    x: NotRequired[int]


@pydantic.dataclasses.dataclass
class PydanticItem:
    x: int = 0


class ModelItem(BaseModel):
    x: int = 0


# A config that says nothing about unknown keys.
@with_config(ConfigDict(frozen=True))
@dataclass
class ConfiguredItem:
    x: int = 0


@pytest.mark.parametrize(
    "item", [Item, ItemDict, NotClosedItem, PydanticItem, ModelItem, ConfiguredItem]
)
def test_unknown_key_in_a_value_is_an_error(item: Any) -> None:
    root = make_dataclass("Root", [("items", list[item], field(default_factory=list))])
    nematocyte.compose(root, overrides=["items=[{x:1}]"])
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root, overrides=["items=[{x:1},{y:1}]"])
    message = str(excinfo.value)
    assert "\nitems[1].y: " in message
    assert "Root.items" in message
    assert "the override 'items=[{x:1},{y:1}]'" in message


class ExtraInts(te.TypedDict, extra_items=int):
    x: int


@with_config(ConfigDict(extra="allow"))
class AllowDict(TypedDict):
    x: int


@with_config(ConfigDict(extra="ignore"))
class IgnoreDict(TypedDict):
    x: int


class AllowModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    x: int = 0
    item: Item | None = None
    model: ModelItem | None = None


@with_config(ConfigDict(extra="ignore"))
@dataclass
class IgnoreItem:
    x: int = 0


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (ExtraInts, {"x": 1, "y": 2}),
        (AllowDict, {"x": 1, "y": 2}),
        (IgnoreDict, {"x": 1}),
        (AllowModel, AllowModel.model_validate({"x": 1, "y": 2})),
        (IgnoreItem, IgnoreItem(x=1)),
    ],
)
def test_a_class_in_a_value_says_what_happens_to_unknown_keys(
    item: Any, expected: object
) -> None:
    # The silent class next to it still forbids them.
    root = make_dataclass("Root", [("items", list[item]), ("others", list[Item])])
    config, data = nematocyte.compose_with_dict(
        root, overrides=["items=[{x:1,y:2}]", "others=[]"]
    )
    assert config.items == [expected]
    assert nematocyte.from_run_config(root, data) == config
    with pytest.raises(ConfigError, match=r"others\[0\]\.y: "):
        nematocyte.compose(root, overrides=["items=[{x:1,y:2}]", "others=[{y:2}]"])


class ClosedItem(te.TypedDict, closed=True):
    x: int


@pytest.mark.parametrize(("item", "value"), [(ExtraInts, "a"), (ClosedItem, 2)])
def test_extra_items_are_checked(item: Any, value: object) -> None:
    root = make_dataclass("Root", [("items", list[item])])
    with pytest.raises(ConfigError, match=r"items\[0\]\.y: "):
        nematocyte.compose(root, overrides=[f"items=[{{x:1,y:{value}}}]"])


def test_a_class_without_a_config_takes_over_that_of_the_class_around_it() -> None:
    # This is a rule of pydantic, for dataclasses and TypedDicts only.
    root = make_dataclass("Root", [("items", list[AllowModel])])
    config = nematocyte.compose(root, overrides=["items=[{item:{x:1,y:2}}]"])
    assert config.items == [AllowModel(item=Item(x=1))]
    with pytest.raises(ConfigError, match=r"items\[0\]\.model\.y: "):
        nematocyte.compose(root, overrides=["items=[{model:{x:1,y:2}}]"])


class Recursive(TypedDict):
    child: NotRequired[Recursive]


# Names that the keys of a core schema have too.
class Names(TypedDict):
    type: NotRequired[Item]
    config: NotRequired[Item]
    default: NotRequired[Item]
    metadata: NotRequired[Item]
    either: NotRequired[Item | int | dict[str, ItemDict]]
    pair: NotRequired[tuple[int, Item]]
    recursive: NotRequired[Recursive]


@pytest.mark.parametrize(
    ("value", "where"),
    [
        ("{type:{y:1}}", "names[0].type.y"),
        ("{config:{y:1}}", "names[0].config.y"),
        ("{default:{y:1}}", "names[0].default.y"),
        ("{metadata:{y:1}}", "names[0].metadata.y"),
        ("{either:{a:{y:1}}}", "names[0].either.a.y"),
        ("{pair:[1,{y:1}]}", "names[0].pair[1].y"),
        ("{recursive:{child:{child:{y:1}}}}", "names[0].recursive.child.child.y"),
    ],
)
def test_unknown_key_is_found_wherever_the_class_is(value: str, where: str) -> None:
    root = make_dataclass("Root", [("names", list[Names])])
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root, overrides=[f"names=[{value}]"])
    assert f"{where}: " in str(excinfo.value)


@pytest.mark.parametrize("cls", [IgnoreItem, IgnoreDict, AllowDict, ExtraInts])
def test_what_a_subconfig_says_about_unknown_keys_has_no_effect(cls: type) -> None:
    root = make_dataclass(
        "Root",
        [("sub", cls), ("group", tuple[Literal["a"], ItemDict] | None, None)],
    )
    for data, where in (
        ({"sub": {"x": 1, "y": 2}}, "sub.y"),
        ({"sub": {"x": 1}, "group": {"_tag_": "a", "y": 2}}, "group.y"),
        ({"sub": {"x": 1}, "y": 2}, "y"),
    ):
        with pytest.raises(ConfigError, match=f"{where}: 'y' is not a field"):
            nematocyte.from_run_config(root, data)
    with pytest.raises(ConfigError, match="'y' is not a field"):
        nematocyte.compose(root, overrides=["sub.x=1", "sub.y=2"])


@with_config(ConfigDict(extra="forbid"))
@dataclass
class StrictItem:
    x: int = 0


@with_config(ConfigDict(extra="forbid"))
class StrictPoint(TypedDict):
    x: int


@dataclass
class WithStrictItems:
    items: list[StrictItem] = field(default_factory=list)
    points: list[StrictPoint] = field(default_factory=list)


@pytest.mark.parametrize(
    ("override", "where"),
    [("items=[{x:1},{y:1}]", "items[1].y: "), ("points=[{x:1,y:2}]", "points[0].y: ")],
)
def test_unknown_key_in_a_value_with_forbid(override: str, where: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(WithStrictItems, overrides=[override])
    message = str(excinfo.value)
    assert where in message
    assert "WithStrictItems." in message
    assert "the override" in message


@dataclass
class Inside:
    numbers: list[int] = field(default_factory=list)
    nested: dict[str, list[int]] = field(default_factory=dict)
    by_number: dict[int, int] = field(default_factory=dict)
    pair: tuple[int, int] = (1, 2)
    either: int | list[int] = 1
    mapping: dict[str, int] | list[StrictPoint] = field(default_factory=dict)


@pytest.mark.parametrize(
    ("override", "lines"),
    [
        ("inside.numbers=[1,a]", ["inside.numbers[1]: Input should"]),
        (
            "inside.numbers=[a,b]",
            [
                "inside.numbers: several errors:",
                "    - inside.numbers[0]: Input should",
                "    - inside.numbers[1]: Input should",
            ],
        ),
        ("inside.nested={a:[1,b]}", ["inside.nested.a[1]: Input should"]),
        ("inside.by_number={1:a}", ["inside.by_number[1]: Input should"]),
        ("inside.pair=[1]", ["inside.pair[1]: Field required"]),
    ],
)
def test_error_inside_a_value_has_the_full_path(
    override: str, lines: list[str]
) -> None:
    root = make_dataclass("Root", [("inside", Inside, field(default_factory=Inside))])
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root, overrides=[override])
    message = str(excinfo.value)
    for line in lines:
        assert f"\n{line}" in message


def test_type_names_of_a_union_are_not_in_the_path() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Inside, overrides=["either=[1,a]"])
    message = str(excinfo.value)
    assert "either: the value fits none of the allowed types:" in message
    assert "- either: Input should be a valid integer (as int)" in message
    assert "- either[1]: Input should be a valid integer (as list[int])" in message
    # A key that is also the name of a type is still a key.
    with pytest.raises(ConfigError, match=r"- mapping\.int: .* \(as dict\[str,int\]\)"):
        nematocyte.compose(Inside, overrides=["mapping={int:a}"])


def test_default_values_are_validated_too() -> None:
    # A default of the wrong type, as with `size: int = None`.
    root = make_dataclass("Root", [("size", int, field(default=None))])

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root)
    message = str(excinfo.value)
    assert "size" in message
    assert "default" in message


# -- defaults that lose their type in JSON form -------------------------------


class Level(enum.IntEnum):
    LOW = 1


@dataclass
class Adam:
    lr: float = 0.1


@dataclass(eq=False)
class NoEq:
    lr: float = 0.1


TOKEN = object()


@pytest.mark.parametrize(
    ("annotation", "default", "where", "before", "after"),
    [
        (Any, Color.RED, "", "<Color.RED: 'red'>", "'red'"),
        (Color | str, Color.RED, "", "<Color.RED: 'red'>", "'red'"),
        (Any, Path("/tmp"), "", "PosixPath('/tmp')", "'/tmp'"),
        (Any, Adam(), "", "Adam(lr=0.1)", "{'lr': 0.1}"),
        (object, Path("/tmp"), "", "PosixPath('/tmp')", "'/tmp'"),
        (list[Any], [Path("/tmp")], "[0]", "PosixPath('/tmp')", "'/tmp'"),
        (dict[str, Any], {"a": Adam()}, ".a", "Adam(lr=0.1)", "{'lr': 0.1}"),
        (Any, ((1, Color.RED),), "[0][1]", "<Color.RED: 'red'>", "'red'"),
        (
            Any,
            datetime.date(2026, 1, 1),
            "",
            "datetime.date(2026, 1, 1)",
            "'2026-01-01'",
        ),
        (Level | int, Level.LOW, "", "<Level.LOW: 1>", "1"),
    ],
)
def test_default_that_loses_its_type_is_rejected(
    annotation: Any, default: object, where: str, before: str, after: str
) -> None:
    root = make_dataclass(
        "Root", [("value", annotation, field(default_factory=lambda: default))]
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root)
    message = str(excinfo.value)
    assert f"value{where}: the default loses its type:" in message
    assert f"{before} becomes {after}." in message
    assert "the default of Root.value" in message


@pytest.mark.parametrize(
    ("annotation", "default", "expected"),
    [
        # A config file cannot tell a tuple, list or set apart.
        (Any, (1, 2), [1, 2]),
        (Any, {3, 1}, [1, 3]),
        (Any, frozenset({(1, 2)}), [[1, 2]]),
        (Sequence[int], (1, 2), [1, 2]),
        (Sequence[Color], (Color.RED,), [Color.RED]),
        # The type says what to build, so nothing is lost.
        (Color, Color.RED, Color.RED),
        (Path, Path("/tmp"), Path("/tmp")),
        (tuple[int, ...], (1, 2), (1, 2)),
        (list[Adam], [Adam()], [Adam()]),
        (dict[Color, int], {Color.RED: 1}, {Color.RED: 1}),
        # Conversions that pydantic makes of the default itself.
        (float, 1, 1.0),
        (Path, "/tmp", Path("/tmp")),
        # Values in JSON form.
        (Any, {"a": [1, None]}, {"a": [1, None]}),
        # In strict mode on JSON, the first member that takes the string wins.
        (Path | str, Path("/tmp"), Path("/tmp")),
        (Path | Any, Path("/tmp"), Path("/tmp")),
        (datetime.date, datetime.date(2026, 1, 1), datetime.date(2026, 1, 1)),
    ],
)
def test_default_that_keeps_its_type_is_accepted(
    annotation: Any, default: object, expected: object
) -> None:
    root = make_dataclass(
        "Root", [("value", annotation, field(default_factory=lambda: default))]
    )
    value = nematocyte.compose(root).value
    assert value == expected
    assert type(value) is type(expected)


def test_default_in_json_form_is_validated_once() -> None:
    # A default of plain values loses nothing, so it is not checked again.
    calls: list[object] = []

    def count(value: object) -> object:
        calls.append(value)
        return value

    counted = Annotated[Any, AfterValidator(count)]
    root = make_dataclass(
        "Root",
        [
            (
                "value",
                counted,
                field(default_factory=lambda: {"a": (1, {3, 2.5}), "b": None}),
            )
        ],
    )
    assert nematocyte.compose(root).value == {"a": [1, [2.5, 3]], "b": None}
    assert len(calls) == 1


class Pair(NamedTuple):
    first: int
    second: int


@pytest.mark.parametrize(
    "value",
    [
        {"a": (1, {2.5, None}), "b": "x"},
        # No JSON form; the build reports it.
        [Decimal("0.5"), TOKEN],
    ],
)
def test_value_that_json_form_keeps_is_json_form(value: object) -> None:
    # `to_json_form` changes only the kinds of its containers.
    assert is_json_form(value)


@pytest.mark.parametrize(
    "value",
    [
        Color.RED,
        [Path("x")],
        {"opt": Adam()},
        OrderedDict(a=1),
        Pair(1, 2),
        [frozenset({Color.RED})],
        datetime.date(2026, 1, 1),
        {"at": datetime.time(12, 30)},
    ],
)
def test_value_that_json_form_converts_is_not_json_form(value: object) -> None:
    # Mirrors the branches of `to_json_form` that convert a value.
    assert not is_json_form(value)


def test_default_in_json_form_is_not_checked_even_where_the_union_differs() -> None:
    # The price of not checking defaults in JSON form (design/deserializer.md):
    # the default itself would stay a set of strings.
    root = make_dataclass(
        "Root",
        [("value", list[Path] | set[str], field(default_factory=lambda: {"x"}))],
    )
    assert nematocyte.compose(root).value == [Path("x")]


def test_set_default_in_json_form_for_a_list_is_accepted() -> None:
    # The JSON form of a set is sorted; the order of a set means nothing.
    root = make_dataclass(
        "Root", [("value", list[str], field(default_factory=lambda: {"b", "a"}))]
    )
    assert nematocyte.compose(root).value == ["a", "b"]


def test_named_tuple_default_is_checked() -> None:
    # A subclass of a plain container is not plain.
    class Pair(NamedTuple):
        color: Color
        size: int

    root = make_dataclass("Root", [("value", Any, field(default=Pair(Color.RED, 1)))])
    with pytest.raises(ConfigError, match=r"value\[0\]: the default loses its type"):
        nematocyte.compose(root)


def test_dataclass_default_without_eq_keeps_its_type() -> None:
    # Compared field by field: a rebuilt instance is not `==` to it.
    root = make_dataclass(
        "Root", [("items", list[NoEq], field(default_factory=lambda: [NoEq()]))]
    )
    [item] = nematocyte.compose(root).items
    assert type(item) is NoEq


def test_nan_default_keeps_its_type() -> None:
    root = make_dataclass("Root", [("value", Any, field(default=float("nan")))])
    assert math.isnan(nematocyte.compose(root).value)


def test_default_that_loses_its_type_can_be_set(tmp_path: Path) -> None:
    # Only a default that nothing sets is checked.
    @dataclass
    class Root:
        value: Any = Color.RED

    (tmp_path / "primary.yaml").write_text("value: red\n")
    assert nematocyte.compose(Root, overrides=["value=blue"]).value == "blue"
    assert nematocyte.compose(Root, tmp_path, config_name="primary").value == "red"


def test_default_instance_that_loses_its_type_is_rejected() -> None:
    # The value comes from the default instance of a subconfig.
    @dataclass
    class Sub:
        color: Color | str = "red"

    @dataclass
    class Root:
        sub: Sub = field(default_factory=lambda: Sub(color=Color.GREEN))

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root)
    message = str(excinfo.value)
    assert "sub.color: the default loses its type" in message
    assert "Sub.color" in message


# -- types that pydantic cannot read -----------------------------------------


class Device:
    """A class that pydantic does not know, like `torch.device`."""


BN = te.sentinel("BN")
LN = te.sentinel("LN")


@dataclass
class WithDevice:
    device: Device = field(default_factory=Device, doc="Where to run.")
    seed: int = 0


@dataclass
class WithSentinel:
    norm: BN | LN | None = LN


@dataclass
class WithHiddenDevice:
    seed: int = 0
    _device: Device | None = field(default=None, init=False)


@pytest.mark.parametrize(
    ("cls", "where"),
    [
        (WithDevice, "WithDevice.device"),
        (WithSentinel, "WithSentinel.norm"),
        (WithHiddenDevice, "WithHiddenDevice._device"),
    ],
)
def test_type_pydantic_cannot_read_is_a_schema_error(cls: type, where: str) -> None:
    with pytest.raises(SchemaError) as excinfo:
        nematocyte.compose(cls)
    message = str(excinfo.value)
    assert where in message
    assert "property" in message


def test_init_false_field_of_a_type_pydantic_cannot_read_without_a_default() -> None:
    # pydantic leaves out a field with init=False and no default.
    @dataclass
    class Root:
        seed: int = 0
        _device: Device = field(init=False)

        def __post_init__(self) -> None:
            self._device = Device()

    assert isinstance(nematocyte.compose(Root)._device, Device)


@dataclass
class ArbitraryTypes:
    __pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)

    device: Device = field(default_factory=Device, doc="Where to run.")
    seed: int = 0


def test_default_without_json_form_is_an_error() -> None:
    # Even where the pydantic config of the class lets the type through.
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(ArbitraryTypes, overrides=["seed=1"])
    message = str(excinfo.value)
    assert "device: JSON has no form for" in message
    assert "(Device)" in message
    assert "the default of ArbitraryTypes.device" in message
    assert "ArbitraryTypes.device (Device). Where to run." in message
    assert "init=False" in message


@pytest.mark.parametrize(
    ("annotation", "default", "where", "fragment"),
    [
        (Any, TOKEN, "value", "(object)"),
        (Any, Decimal("0.5"), "value", "(Decimal)"),
        (list[Any], [1, TOKEN], "value[1]", "(object)"),
        (dict[Any, int], {(1, 2): 3}, "value", "(tuple)"),
    ],
)
def test_value_without_json_form_is_an_error(
    annotation: Any, default: object, where: str, fragment: str
) -> None:
    root = make_dataclass(
        "Root", [("value", annotation, field(default_factory=lambda: default))]
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root)
    message = str(excinfo.value)
    assert f"\n{where}: JSON has no form for" in message
    assert fragment in message
    assert "Root.value" in message


def test_value_from_a_file_without_json_form_is_an_error(tmp_path: Path) -> None:
    @dataclass
    class Root:
        blob: Any = None
        table: dict[Any, str] = field(default_factory=dict)

    (tmp_path / "c.yaml").write_text("blob: !!binary aGVsbG8=\ntable: {? [1, 2] : x}\n")
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, tmp_path, config_name="c")
    message = str(excinfo.value)
    assert "blob: JSON has no form for b'hello' (bytes)" in message
    assert "table: JSON has no form for (1, 2) (tuple)" in message
    assert "c.yaml" in message
    assert "Root.blob" in message
    assert "Root.table" in message


@pytest.mark.parametrize(
    ("annotation", "text", "expected"),
    [
        # The table in DIFFERENCES.md, "A value under `Any` keeps only what
        # JSON holds".
        (Any, "{3: 1.0}", {"3": 1.0}),
        (dict[Any, float], "{3: 1.0}", {"3": 1.0}),
        (dict[int, Any], "{0: {1: 0.3}}", {0: {"1": 0.3}}),
        (dict[int, dict[int, float]], "{0: {1: 0.3}}", {0: {1: 0.3}}),
        (Any, "2026-11-16", "2026-11-16"),
        (Any, "2026-11-16 12:30:00", "2026-11-16T12:30:00"),
        # The union that the text below the table recommends.
        (
            dict[int, dict[int, float] | float],
            "{0: {1: 0.3}, 2: 0.5}",
            {0: {1: 0.3}, 2: 0.5},
        ),
    ],
)
def test_value_under_any_keeps_only_what_json_holds(
    tmp_path: Path, annotation: Any, text: str, expected: object
) -> None:
    root = make_dataclass("Root", [("value", annotation, field(default=None))])
    (tmp_path / "c.yaml").write_text(f"value: {text}\n")
    assert nematocyte.compose(root, tmp_path, config_name="c").value == expected


# -- a field that names a class (`design/unions.md`) ---------------------------


@dataclass
class NamesClass:
    date_cls: ImportString[type[datetime.date]] = field(  # ty: ignore[invalid-assignment]
        default="datetime.datetime",
        doc="Import path of the date class.",
    )
    maybe_cls: ImportString[type[datetime.date]] | None = None


@dataclass
class NamesClassRoot:
    sub: NamesClass = field(default_factory=NamesClass)


def test_import_string_holds_the_class_and_the_dict_the_path() -> None:
    config, data = nematocyte.compose_with_dict(
        NamesClassRoot, overrides=["sub.maybe_cls=datetime.date"]
    )
    assert config.sub.date_cls is datetime.datetime
    assert config.sub.maybe_cls is datetime.date
    assert data == {
        "sub": {
            "date_cls": "datetime.datetime",
            "maybe_cls": "datetime.date",
        }
    }
    assert nematocyte.from_run_config(NamesClassRoot, data) == config


def test_import_string_default_is_imported_only_by_nematocyte() -> None:
    assert NamesClass().date_cls == "datetime.datetime"


@pytest.mark.parametrize(
    ("path", "problem"),
    [
        ("datetime.Typo", "datetime.Typo"),
        ("no_such_module.Thing", "No module named 'no_such_module'"),
        ("datetime.time", "subclass of date"),
    ],
)
def test_import_string_error_names_the_key_and_the_file(
    tmp_path: Path, path: str, problem: str
) -> None:
    (tmp_path / "c.yaml").write_text(f"sub:\n  date_cls: {path}\n")
    result = nematocyte.Validator(NamesClassRoot, tmp_path).validate("c.yaml")
    assert isinstance(result.error, ConfigError)
    message = str(result.error)
    assert "sub.date_cls: " in message
    assert problem in message
    assert "c.yaml" in message
    assert "NamesClass.date_cls" in message


def test_class_as_the_default_of_an_import_string_is_an_error() -> None:
    @dataclass
    class Root:
        date_cls: ImportString[type[datetime.date]] = datetime.datetime

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root)
    message = str(excinfo.value)
    assert "date_cls: JSON has no form for" in message
    assert "the default of Root.date_cls" in message
