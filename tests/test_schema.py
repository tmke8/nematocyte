"""Reading the schema off the dataclasses (`design/unions.md`, `helptext.md`)."""

from dataclasses import InitVar, dataclass, field, make_dataclass
from typing import Annotated, ClassVar, Literal, NotRequired, TypedDict

from pydantic import ConfigDict, Discriminator, Tag, with_config
import pytest

import nematocyte
from nematocyte import ConfigError, SchemaError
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
        a: Annotated[A, Tag("only")]

    assert class_fields(C)["a"].kind is Kind.GROUP
    assert class_fields(C)["a"].options == {"only": A}


def test_group_with_one_option_and_a_discriminator() -> None:
    @dataclass
    class C:
        a: Annotated[Annotated[A, Tag("only")], Discriminator(nematocyte.pick)]

    assert class_fields(C)["a"].options == {"only": A}
    assert nematocyte.compose(C, overrides=["a=only"]) == C(a=A())


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[A, Tag("only")],
        Annotated[Annotated[A, Tag("only")], Discriminator(nematocyte.pick)],
    ],
)
def test_error_in_a_group_with_one_option(annotation: object) -> None:
    # pydantic puts the option into the location only for a Discriminator.
    root = make_dataclass("Root", [("a", annotation, field(default_factory=A))])

    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(root, overrides=["a.x=abc"])
    message = str(excinfo.value)
    assert "a.x: Input should be a valid integer" in message
    assert "A.x (int)" in message
    assert "a.x=abc" in message


_UNNAMED = pytest.mark.xfail(
    strict=True, reason="the error is pydantic's, and names no field"
)


def _other_discriminator(_value: object) -> str:
    return "a"


@pytest.mark.parametrize(
    "metadata",
    [
        (),
        (Discriminator(_other_discriminator),),
        pytest.param((Discriminator("x"),), marks=_UNNAMED),
        pytest.param(
            (Discriminator(nematocyte.pick), Discriminator(nematocyte.pick)),
            marks=_UNNAMED,
        ),
    ],
)
def test_group_needs_nematocyte_pick_as_its_discriminator(
    metadata: tuple[object, ...],
) -> None:
    union = Annotated[A, Tag("a")] | Annotated[B, Tag("b")]

    @dataclass
    class C:
        data: Annotated[union, *metadata] if metadata else union  # ty: ignore[invalid-type-form]

    with pytest.raises(SchemaError) as excinfo:
        class_fields(C)
    message = str(excinfo.value)
    assert "C.data" in message
    assert "Discriminator(nematocyte.pick)" in message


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
        data: Annotated[A, Tag("a")] | B

    with pytest.raises(SchemaError, match="B"):
        class_fields(C)


@pytest.mark.xfail(
    strict=True,
    reason="pydantic keeps the last of two members with one Tag, without an error",
)
def test_duplicate_option_name_is_an_error() -> None:
    @dataclass
    class C:
        data: Annotated[
            Annotated[A, Tag("a")] | Annotated[B, Tag("a")],
            Discriminator(nematocyte.pick),
        ]

    with pytest.raises(SchemaError, match="'a'"):
        class_fields(C)


@pytest.mark.parametrize("extra", ["forbid", "allow"])
def test_option_cannot_set_extra(extra: Literal["forbid", "allow"]) -> None:
    # The option reaches pydantic under `_option_`, which the class ignores.
    @with_config(ConfigDict(extra=extra))
    @dataclass
    class Strict:
        x: int = 0

    @dataclass
    class C:
        data: Annotated[
            Annotated[Strict, Tag("strict")] | Annotated[A, Tag("a")],
            Discriminator(nematocyte.pick),
        ]

    with pytest.raises(SchemaError) as excinfo:
        class_fields(C)
    message = str(excinfo.value)
    assert "C.data" in message
    assert "Strict" in message
    assert f"extra={extra!r}" in message
    assert "'_option_'" in message


def test_option_can_ignore_extra_keys() -> None:
    @with_config(ConfigDict(extra="ignore"))
    @dataclass
    class Lenient:
        x: int = 0

    @dataclass
    class C:
        data: Annotated[
            Annotated[Lenient, Tag("lenient")] | Annotated[A, Tag("a")],
            Discriminator(nematocyte.pick),
        ] = field(default_factory=Lenient)

    assert nematocyte.compose(C, overrides=["data.x=2"]).data == Lenient(x=2)


def test_option_class_cannot_have_a_field_called_option() -> None:
    @dataclass
    class Bad:
        _option_: str = "x"

    @dataclass
    class C:
        data: Annotated[
            Annotated[Bad, Tag("bad")] | Annotated[A, Tag("a")],
            Discriminator(nematocyte.pick),
        ]

    with pytest.raises(SchemaError, match=r"Bad\._option_"):
        validate_schema(C)


@pytest.mark.parametrize("name", ["_self_", "_defaults_", "_option_", "_doc_"])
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
        data: Annotated[
            Annotated[A, Tag("not a name")] | Annotated[B, Tag("b")],
            Discriminator(nematocyte.pick),
        ]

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
    b: Annotated[
        Annotated[A, Tag("x")] | Annotated[B, Tag("y")], Discriminator(nematocyte.pick)
    ] = field(default_factory=A)


@dataclass
class _WithOptionalSubconfig:
    b: A | None = None


@dataclass
class _WithValue:
    b: int = 1


@dataclass
class _SubconfigInner:
    model: Annotated[
        Annotated[_WithSubconfig, Tag("a")] | Annotated[B, Tag("b")],
        Discriminator(nematocyte.pick),
    ]


@dataclass
class _GroupInner:
    model: Annotated[
        Annotated[_WithGroup, Tag("a")] | Annotated[B, Tag("b")],
        Discriminator(nematocyte.pick),
    ]


@dataclass
class _OptionalSubconfigInner:
    model: Annotated[
        Annotated[_WithOptionalSubconfig, Tag("a")] | Annotated[B, Tag("b")],
        Discriminator(nematocyte.pick),
    ]


@dataclass
class _ValueInner:
    model: Annotated[
        Annotated[_WithValue, Tag("a")] | Annotated[B, Tag("b")],
        Discriminator(nematocyte.pick),
    ]


@pytest.mark.parametrize(
    ("inner", "option_cls"),
    [
        (_SubconfigInner, _WithSubconfig),
        (_GroupInner, _WithGroup),
        (_OptionalSubconfigInner, _WithOptionalSubconfig),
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
