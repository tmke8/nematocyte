"""Reading the schema off the dataclasses (`design/unions.md`, `helptext.md`)."""

from dataclasses import InitVar, dataclass, field, make_dataclass
from typing import Annotated, ClassVar, Literal, NotRequired, TypedDict

from pydantic import ConfigDict, Discriminator, Tag, with_config
import pytest

import nematocyte
from nematocyte import ConfigError, Option, SchemaError
from nematocyte._schema import Kind, class_doc, class_fields, validate_schema

from .helpers import BatchNorm, Celeba, Cmnist, Cnn, Config, DataModule, Fcn, LayerNorm


@dataclass
class A:
    x: int = 1


@dataclass
class B:
    y: int = 2


def test_kinds_of_fields() -> None:
    fields = class_fields(Config)
    assert list(fields) == ["dm", "model", "opt", "wandb", "seed", "gpu", "flag"]
    assert fields["dm"].kind is Kind.GROUP
    assert fields["model"].kind is Kind.GROUP
    assert fields["opt"].kind is Kind.CONFIG
    assert fields["seed"].kind is Kind.VALUE


def test_group_declared_inline() -> None:
    assert class_fields(Config)["dm"].options == {"celeba": Celeba, "cmnist": Cmnist}


def test_group_declared_through_an_alias() -> None:
    # `type Model = ...` has to be unwrapped through `__value__`.
    assert class_fields(Config)["model"].options == {"fcn": Fcn, "cnn": Cnn}
    assert class_fields(Cnn)["norm"].options == {
        "batchnorm": BatchNorm,
        "layernorm": LayerNorm,
    }


def test_members_need_no_common_base() -> None:
    assert not issubclass(Fcn, DataModule)
    assert not issubclass(Cnn, Fcn)


def test_ordinary_union_stays_a_value() -> None:
    @dataclass
    class C:
        name: str | None = None
        size: int | list[int] = 1

    assert all(info.kind is Kind.VALUE for info in class_fields(C).values())


def test_group_with_one_option() -> None:
    @dataclass
    class C:
        a: Annotated[A, Option("only")]

    assert class_fields(C)["a"].kind is Kind.GROUP
    assert class_fields(C)["a"].options == {"only": A}


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[A, Option("only")],
        Annotated[A, Option("only")] | None,
        Annotated[A, Option("only")] | Annotated[B, Option("b")],
    ],
)
def test_error_in_a_group(annotation: object) -> None:
    # pydantic puts the tuple that it tried into the location only for a union.
    root = make_dataclass("Root", [("a", annotation, field(default_factory=A))])

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root, overrides=["a.x=abc"])
    message = str(excinfo.value)
    assert "\na.x: Input should be a valid integer" in message
    assert "A.x (int)" in message
    assert "a.x=abc" in message
    # The errors of the other option are left out.
    assert message.count("Input should") == 1


@pytest.mark.parametrize(
    "metadata",
    [(Discriminator(len),), (Discriminator("x"),), (Discriminator("_option_"),)],
)
def test_group_of_dataclasses_has_no_discriminator(
    metadata: tuple[object, ...],
) -> None:
    union = Annotated[A, Option("a")] | Annotated[B, Option("b")]

    @dataclass
    class C:
        data: Annotated[union, *metadata]

    with pytest.raises(SchemaError) as excinfo:
        class_fields(C)
    message = str(excinfo.value)
    assert "C.data" in message
    assert "no Discriminator" in message
    assert 'Annotated[A, Option("a")]' in message


@pytest.mark.parametrize(
    "tp",
    [
        Annotated[Annotated[A, Tag("a")] | Annotated[B, Tag("b")], Discriminator(len)],
        Annotated[A, Tag("a")] | Annotated[B, Tag("b")],
        Annotated[A, Tag("a")],
        Annotated[A, Tag("a")] | None,
    ],
)
def test_the_tag_of_pydantic_does_not_name_an_option(tp: object) -> None:
    # This is how options were named before there was `Option`.
    cls = make_dataclass("C", [("data", tp)])
    with pytest.raises(SchemaError) as excinfo:
        class_fields(cls)
    message = str(excinfo.value)
    assert "C.data" in message
    assert "Tag is not used" in message
    assert 'Annotated[A, Option("a")]' in message


def test_unnamed_member_is_an_error() -> None:
    @dataclass
    class C:
        data: A | B

    with pytest.raises(SchemaError) as excinfo:
        class_fields(C)
    message = str(excinfo.value)
    assert "C.data" in message
    assert "name" in message


def test_partly_named_union_is_an_error() -> None:
    @dataclass
    class C:
        data: Annotated[A, Option("a")] | B

    with pytest.raises(SchemaError, match="B"):
        class_fields(C)


@pytest.mark.parametrize("extra", ["forbid", "allow", "ignore"])
def test_option_can_set_extra(extra: Literal["forbid", "allow", "ignore"]) -> None:
    # An option is built from its fields alone, so nothing is left to ignore.
    @with_config(ConfigDict(extra=extra))
    @dataclass
    class Strict:
        x: int = 0

    @dataclass
    class C:
        data: Annotated[Strict, Option("strict")] | Annotated[A, Option("a")] = field(
            default_factory=Strict
        )

    assert nematocyte.compose(C, overrides=["data.x=2"]).data == Strict(x=2)
    with pytest.raises(ConfigError, match=r"'y' is not a field of Strict"):
        nematocyte.compose(C, overrides=["data.y=2"])


def test_option_class_cannot_have_a_field_called_option() -> None:
    @dataclass
    class Bad:
        _option_: str = "x"

    @dataclass
    class C:
        data: Annotated[Bad, Option("bad")] | Annotated[A, Option("a")]

    with pytest.raises(SchemaError, match=r"Bad\._option_"):
        validate_schema(C)


@pytest.mark.parametrize(
    "name",
    [
        "_self_",
        "_defaults_",
        "_doc_",
        "_replace_",
        "_option_",
        "_tag_",
    ],
)
def test_reserved_field_names(name: str) -> None:
    # Reserved on every class, not only on options of a group.
    cls = dataclass(type("C", (), {"__annotations__": {name: int}, name: 1}))
    with pytest.raises(SchemaError, match=rf"C\.{name}: .* is reserved"):
        class_fields(cls)


def test_reserved_field_name_in_a_nested_class() -> None:
    @dataclass
    class Inner:
        _option_: int = 1

    @dataclass
    class Outer:
        inner: Inner = field(default_factory=Inner)

    with pytest.raises(SchemaError, match=r"Inner\._option_"):
        validate_schema(Outer)


def test_hydras_name_defaults_is_a_field_like_any_other() -> None:
    @dataclass
    class C:
        defaults: int = 1

    validate_schema(C)
    assert class_fields(C)["defaults"].kind is Kind.VALUE


def test_root_cannot_have_a_field_called_run() -> None:
    @dataclass
    class C:
        run: int = 1

    with pytest.raises(SchemaError, match="run"):
        validate_schema(C)


def test_schema_errors_are_config_errors() -> None:
    assert issubclass(SchemaError, ConfigError)


def test_invalid_option_name() -> None:
    @dataclass
    class C:
        data: Annotated[A, Option("not a name")] | Annotated[B, Option("b")]

    with pytest.raises(SchemaError, match="C.data"):
        class_fields(C)


def test_initvar_classvar_and_init_false() -> None:
    @dataclass
    class C:
        x: int = 1
        scale: InitVar[int] = 2
        registry: ClassVar[int] = 3
        derived: int = field(default=0, init=False)

    fields = class_fields(C)
    assert list(fields) == ["x", "scale"]
    assert fields["scale"].initvar
    assert fields["scale"].type.text() == "int"


def test_field_doc() -> None:
    assert class_fields(Config)["seed"].doc == "Random seed."
    assert class_fields(Config)["flag"].doc == ""


def test_field_doc_survives_redeclaration_in_a_subclass() -> None:
    # `default_res: int = 28` in the subclass has `doc=None`.
    assert Cmnist.__dataclass_fields__["default_res"].doc is None
    assert class_fields(Cmnist)["default_res"].doc == "Resolution of the images."
    assert class_fields(Cmnist)["root"].doc == "Where the datasets are stored."


def test_class_doc_is_the_first_paragraph() -> None:
    assert class_doc(Fcn) == "Fully-connected network."


def test_generated_class_docstring_is_ignored() -> None:
    assert class_doc(Cnn) == ""

    @dataclass
    class Sub(Fcn):
        pass

    # A subclass does not inherit the docstring of its base.
    assert class_doc(Sub) == ""


# -- an option and a field of an option with the same name ------------------


@dataclass
class _WithSubconfig:
    b: A = field(default_factory=A)


@dataclass
class _WithGroup:
    b: Annotated[A, Option("x")] | Annotated[B, Option("y")] = field(default_factory=A)


@dataclass
class _WithOptionalGroup:
    b: Annotated[A, Option("some")] | None = None


@dataclass
class _WithValue:
    b: int = 1


@dataclass
class _SubconfigInner:
    model: Annotated[_WithSubconfig, Option("a")] | Annotated[B, Option("b")]


@dataclass
class _GroupInner:
    model: Annotated[_WithGroup, Option("a")] | Annotated[B, Option("b")]


@dataclass
class _OptionalGroupInner:
    model: Annotated[_WithOptionalGroup, Option("a")] | Annotated[B, Option("b")]


@dataclass
class _ValueInner:
    model: Annotated[_WithValue, Option("a")] | Annotated[B, Option("b")]


@pytest.mark.parametrize(
    ("inner", "option_cls"),
    [
        (_SubconfigInner, _WithSubconfig),
        (_GroupInner, _WithGroup),
        (_OptionalGroupInner, _WithOptionalGroup),
        (_ValueInner, _WithValue),
    ],
)
def test_option_cannot_have_a_field_named_after_an_option(
    inner: type, option_cls: type
) -> None:
    # The directory `model/b/` would be both the option's and the field's. The
    # group is below the root, so that the check is made for every class.
    root = make_dataclass("Root", [("inner", inner)])
    with pytest.raises(SchemaError) as excinfo:
        validate_schema(root)
    message = str(excinfo.value)
    assert f"{inner.__name__}.model" in message
    assert "'b'" in message
    assert "'a'" in message
    assert f"{option_cls.__name__}.b" in message
    assert "b/" in message


def test_typeddict_option_cannot_have_a_field_named_after_an_option() -> None:
    class Sub(TypedDict):
        depth: NotRequired[int]

    class First(TypedDict):
        _option_: Literal["first"]
        second: Sub

    class Second(TypedDict):
        _option_: Literal["second"]

    @dataclass
    class C:
        model: Annotated[First | Second, Discriminator("_option_")]

    with pytest.raises(SchemaError, match=r"(?s)C\.model.*'second'.*First\.second"):
        validate_schema(C)
