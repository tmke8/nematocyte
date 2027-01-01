"""Reading the config classes from pydantic's core schema."""

from collections.abc import Callable, Iterator
from dataclasses import InitVar, dataclass, field, make_dataclass
from pathlib import Path
import subprocess
import sys
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import (
    AliasChoices,
    AliasPath,
    ConfigDict,
    Discriminator,
    Field,
    with_config,
)
from pydantic.alias_generators import to_camel
from pydantic_core import SchemaValidator
import pytest

import nematocyte
from nematocyte import ConfigError, Option, SchemaError, _core, _schema
from nematocyte._core import CoreType
from nematocyte._schema import class_fields, validate_schema

from .helpers import empty_config_dir, write_files
from .test_help import cfg_text, help_text


@dataclass
class Aliased:
    learning_rate: Annotated[float, Field(alias="lr")]


class AliasedDict(TypedDict):
    learning_rate: Annotated[float, Field(alias="lr", description="The step size.")]


@dataclass
class Sgd:
    learning_rate: Annotated[float, Field(alias="lr")] = field(
        default=0.1, doc="The step size."
    )


@dataclass
class Adam:
    beta: float = 0.9


@dataclass
class Root:
    sub_config: Annotated[Sgd, Field(alias="sub")] = field(default_factory=Sgd)
    the_optimizer: Annotated[
        Annotated[Sgd, Option("sgd")] | Annotated[Adam, Option("adam")],
        Field(alias="opt"),
    ] = field(default_factory=Adam)
    typed: AliasedDict = field(default_factory=lambda: AliasedDict(learning_rate=0.3))
    copy_of: float = 0.0


# -- aliases ----------------------------------------------------------------


def test_alias_on_the_command_line() -> None:
    config = nematocyte.compose(Aliased, overrides=["lr=0.5"])
    assert config == Aliased(learning_rate=0.5)


def test_alias_of_a_typeddict_key() -> None:
    config = nematocyte.compose(AliasedDict, overrides=["lr=0.5"])
    # As pydantic does it: the alias is for the input only.
    assert config == {"learning_rate": 0.5}


@pytest.mark.parametrize("cls", [Aliased, AliasedDict])
def test_name_of_an_aliased_field_is_not_a_key(cls: type) -> None:
    with pytest.raises(ConfigError, match=r"(?s)'learning_rate'.*Available fields: lr"):
        nematocyte.compose(cls, overrides=["learning_rate=0.5"])


@pytest.mark.parametrize("cls", [Aliased, AliasedDict])
def test_missing_or_wrong_value_names_the_alias(cls: type) -> None:
    with pytest.raises(ConfigError, match="lr: a value is required"):
        nematocyte.compose(cls)
    with pytest.raises(ConfigError, match=r"(?s)lr: .*learning_rate \(float\)"):
        nematocyte.compose(cls, overrides=["lr=abc"])


def test_aliases_in_files_groups_and_interpolations(tmp_path: Path) -> None:
    directory = write_files(
        tmp_path / "c",
        {
            "main.yaml": "_defaults_: {opt: sgd}\n"
            "sub: {lr: 0.5}\nopt: {lr: 0.6}\ncopy_of: ${opt.lr}\n",
            "sub/fast.yaml": "lr: 0.9\n",
        },
    )
    config = nematocyte.compose(Root, directory, config_name="main")
    assert config == Root(Sgd(0.5), Sgd(0.6), {"learning_rate": 0.3}, 0.6)
    config = nematocyte.compose(Root, directory, overrides=["sub=fast"])
    assert config.sub_config == Sgd(0.9)


def test_default_instances_with_aliased_fields() -> None:
    assert nematocyte.compose(Root) == Root()


def test_dict_form_has_the_aliases() -> None:
    config, data = nematocyte.compose_with_dict(Root)
    assert data["sub"] == {"lr": 0.1}
    assert data["typed"] == {"lr": 0.3}
    assert nematocyte.from_run_config(Root, data) == config


def test_alias_in_help_and_cfg() -> None:
    assert "sub.lr=0.1" in help_text(Root)
    assert "[float] The step size." in help_text(Root)
    assert "learning_rate" not in help_text(Root)
    assert "sub:\n  # The step size. (float)\n  lr: 0.1\n" in cfg_text(Root)


def test_alias_in_a_default_inside_a_value() -> None:
    @dataclass
    class C:
        items: list[Sgd] = field(default_factory=lambda: [Sgd(0.7)])

    assert nematocyte.compose(C) == C([Sgd(0.7)])


class WithDefault(TypedDict):
    learning_rate: Annotated[float, Field(alias="lr", default=0.1)]


@dataclass
class Wrapper:
    inner: WithDefault


class NotRequiredDict(TypedDict):
    learning_rate: NotRequired[Annotated[float, Field(alias="lr")]]


@pytest.mark.parametrize(
    ("tp", "default", "message"),
    [
        (
            list[WithDefault],
            [WithDefault(learning_rate=0.5)],
            r"items\[0\]\.learning_rate: the field name 'learning_rate' cannot be used",
        ),
        (
            dict[str, WithDefault],
            {"a": WithDefault(learning_rate=0.5)},
            r"items\.a\.learning_rate: the field name 'learning_rate' cannot be used",
        ),
        (
            list[Wrapper],
            [Wrapper(WithDefault(learning_rate=0.5))],
            r"items\[0\]\.inner\.learning_rate: the field name .* cannot be used",
        ),
        (
            list[NotRequiredDict],
            [NotRequiredDict(learning_rate=0.5)],
            r"items\[0\]\.learning_rate: the field name 'learning_rate' cannot be used",
        ),
        # The key is required, so the build reports it as missing.
        (list[AliasedDict], [AliasedDict(learning_rate=0.5)], r"items\[0\]\.lr: "),
    ],
)
def test_aliased_typeddict_in_a_default_inside_a_value(
    tp: Any, default: Any, message: str
) -> None:
    # pydantic would drop the key `learning_rate`, and take 0.1 without an error.
    cls = make_dataclass("C", [("items", tp, field(default_factory=lambda: default))])
    with pytest.raises(ConfigError, match=message):
        nematocyte.compose(cls)


@pytest.mark.parametrize(
    "default",
    [
        [{"learning_rate": Path("x")}],
        # Both problems: the type is reported first.
        [{"learning_rate": 0.5}, {"learning_rate": Path("x")}],
    ],
)
def test_default_that_loses_its_type_next_to_an_aliased_typeddict(
    default: Any,
) -> None:
    # The path is in a `dict[str, Any]`, so the alias is not what loses it.
    tp = list[WithDefault | dict[str, Any]]
    cls = make_dataclass("C", [("items", tp, field(default_factory=lambda: default))])
    with pytest.raises(ConfigError, match=r"learning_rate: the default loses its type"):
        nematocyte.compose(cls)


def test_name_of_an_aliased_key_in_a_default_that_is_no_typeddict() -> None:
    # pydantic takes the default as the `dict[str, float]`, which has no aliases.
    @dataclass
    class C:
        x: dict[str, float] | list[AliasedDict] = field(
            default_factory=lambda: {"learning_rate": 0.5}
        )

    assert nematocyte.compose(C) == C({"learning_rate": 0.5})


def test_aliased_typeddict_inside_a_value_that_is_set() -> None:
    @dataclass
    class C:
        items: list[WithDefault]

    config = nematocyte.compose(C, overrides=["items=[{lr:0.5}]"])
    assert config.items == [{"learning_rate": 0.5}]


def test_serialization_alias_is_not_a_key() -> None:
    @dataclass
    class C:
        x: Annotated[int, Field(serialization_alias="s")] = 1

    assert nematocyte.compose_with_dict(C)[1] == {"x": 1}


def test_leaving_out_a_typeddict_key_with_a_default() -> None:
    @dataclass
    class C:
        sub: WithDefault = field(default_factory=lambda: WithDefault(learning_rate=0.5))

    for override in ("~sub.lr", "sub={}"):
        config = nematocyte.compose(C, overrides=[override])
        assert config.sub == {"learning_rate": 0.1}


def test_int_for_a_text_field_with_metadata() -> None:
    @dataclass
    class C:
        plain: Annotated[str, Field(alias="p")] = ""
        limited: Annotated[str, Field(min_length=1)] = "x"

    assert nematocyte.compose(C, overrides=["p=1"]) == C(plain="1")
    with pytest.raises(ConfigError, match="limited: .*valid string"):
        nematocyte.compose(C, overrides=["limited=1"])


def test_alias_generator_reaches_nested_classes() -> None:
    @dataclass
    class Inner:
        some_value: int = 1

    @with_config(ConfigDict(alias_generator=to_camel))
    @dataclass
    class Outer:
        inner_config: Inner = field(default_factory=Inner)

    config = nematocyte.compose(Outer, overrides=["innerConfig.someValue=3"])
    assert config == Outer(Inner(3))
    # On its own, the class has no alias.
    assert nematocyte.compose(Inner, overrides=["some_value=3"]) == Inner(3)


def test_reserved_name_with_an_alias() -> None:
    @dataclass
    class C:
        run: Annotated[int, Field(alias="run_number")] = 1

    assert nematocyte.compose(C, overrides=["run_number=2"]) == C(2)


def test_field_that_pydantic_reads_by_both_names_has_one_key() -> None:
    @with_config(ConfigDict(validate_by_name=True))
    @dataclass
    class C:
        x: Annotated[int, Field(alias="ex")] = 1

    assert nematocyte.compose(C, overrides=["ex=2"]) == C(2)
    with pytest.raises(ConfigError, match="'x' is not a field"):
        nematocyte.compose(C, overrides=["x=2"])


def test_validation_by_name_ignores_the_alias() -> None:
    @with_config(ConfigDict(validate_by_name=True, validate_by_alias=False))
    @dataclass
    class C:
        x: Annotated[int, Field(alias="ex")] = 1

    assert nematocyte.compose(C, overrides=["x=2"]) == C(2)


@pytest.mark.parametrize("alias", [AliasChoices("a", "b"), AliasPath("a", 0)])
def test_alias_with_several_keys_is_an_error(alias: AliasChoices | AliasPath) -> None:
    @dataclass
    class C:
        x: Annotated[int, Field(validation_alias=alias)] = 1

    with pytest.raises(SchemaError, match=r"C\.x: the alias"):
        validate_schema(C)


@pytest.mark.parametrize("alias", ["_option_", "run", "y"])
def test_alias_that_is_taken_is_an_error(alias: str) -> None:
    @dataclass
    class C:
        y: int = 1
        x: Annotated[int, Field(alias=alias)] = 1

    with pytest.raises(SchemaError, match=alias):
        validate_schema(C)


# -- other features of pydantic ---------------------------------------------


@dataclass
class Box[T]:
    value: T


def test_generic_subconfigs() -> None:
    @dataclass
    class C:
        a: Box[int]
        b: Box[str]

    config = nematocyte.compose(C, overrides=["a.value=1", "b.value=1"])
    # An int becomes text for a `str` field, so the two are told apart.
    assert config == C(Box(1), Box("1"))


def test_default_in_a_typeddict() -> None:
    class C(TypedDict):
        x: Annotated[int, Field(default=3)]
        y: NotRequired[int]

    assert nematocyte.compose(C) == {"x": 3}
    assert "x: 3" in cfg_text(C)


def test_default_factory_that_takes_data_is_an_error() -> None:
    @dataclass
    class C:
        x: int = 1
        y: int = Field(default_factory=lambda data: data["x"])

    with pytest.raises(SchemaError, match=r"C\.y.*default_factory"):
        validate_schema(C)


def test_type_that_refers_to_itself_has_a_text() -> None:
    type Tree = int | list[Tree]

    @dataclass
    class C:
        tree: Tree = 1

    assert class_fields(C)["tree"].type.text() == "int | list[...]"


def test_fields_are_in_the_order_of_the_class() -> None:
    @dataclass
    class C:
        a: int = field(default=1, kw_only=True)
        b: int = 1
        c: InitVar[int] = 1
        d: int = field(default=1, kw_only=True)

    assert list(class_fields(C)) == ["a", "b", "c", "d"]


# -- a core schema that is not as expected ----------------------------------


@pytest.mark.parametrize(
    ("schema", "problem"),
    [
        ({"type": "brand-new"}, "'brand-new'"),
        ({"type": "nullable", "schema": {"type": "int"}, "new": 1}, "'new'"),
        ({"type": "default", "default": 1}, "no key 'schema'"),
        ({"type": "definition-ref", "schema_ref": "x"}, "no definition for 'x'"),
        ({}, "no key 'type'"),
        (None, "NoneType"),
    ],
)
def test_unknown_core_schema_is_an_error(schema: Any, problem: str) -> None:
    with pytest.raises(SchemaError, match=f"core schema of pydantic.*{problem}"):
        CoreType.read(schema, {})


@pytest.mark.parametrize("name", ["_TAG_KEY", "_UPDATES_KEY", "_UNIONS"])
def test_renamed_metadata_is_an_error(
    name: Literal["_TAG_KEY", "_UPDATES_KEY", "_UNIONS"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without the check, a doc or a tag would only seem not to be there, and a
    # group of tuples would seem to be a value.
    monkeypatch.setattr(_core, name, "renamed")
    _core._check_format.cache_clear()
    with pytest.raises(SchemaError, match="where it is expected"):
        class_fields(Aliased)


@pytest.fixture
def unchecked_keys() -> Iterator[None]:
    """Forget that pydantic's setting for unknown keys has been checked."""
    _core._check_unknown_keys.cache_clear()
    yield
    _core._check_unknown_keys.cache_clear()


@pytest.mark.usefixtures("unchecked_keys")
def test_changed_setting_for_unknown_keys_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_core, "_forbid_unknown_keys", lambda schema: schema)
    with pytest.raises(SchemaError, match="unknown keys of a dataclass"):
        class_fields(Aliased)


class _OldValidator:
    """As if pydantic had no argument `_use_prebuilt`."""

    def __new__(cls, schema: Any, config: Any = None) -> Any:
        return SchemaValidator(schema, config)


@pytest.mark.usefixtures("unchecked_keys")
def test_missing_argument_for_unknown_keys_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_core, "SchemaValidator", _OldValidator)
    with pytest.raises(SchemaError, match="no argument _use_prebuilt"):
        class_fields(Aliased)


# -- set_global(check_pydantic_format=False) ---------------------------------


def _new_key(monkeypatch: pytest.MonkeyPatch) -> None:
    known = _core._KNOWN_KEYS["dataclass-field"] - {"kw_only"}
    monkeypatch.setitem(_core._KNOWN_KEYS, "dataclass-field", known)


def _new_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_core, "_VALUE_TYPES", _core._VALUE_TYPES - {"float"})


def _renamed_doc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_core, "_UPDATES_KEY", "renamed")


@pytest.fixture
def restored_globals() -> Iterator[None]:
    """Undo what the test sets for the whole process."""
    _core._check_format.cache_clear()
    yield
    nematocyte.set_global(check_pydantic_format=True)


def _no_prebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    _core._check_unknown_keys.cache_clear()
    monkeypatch.setattr(_core, "SchemaValidator", _OldValidator)


def _local_class() -> type:
    # A new class each time, since what is read from a class is cached.
    return make_dataclass(
        "Local",
        [
            ("x", float, field(default=0.1, doc="The doc.")),
            ("sub", Sgd, field(default_factory=Sgd)),
        ],
    )


@pytest.mark.usefixtures("restored_globals")
@pytest.mark.parametrize("change", [_new_key, _new_type, _renamed_doc, _no_prebuilt])
def test_unknown_format_runs_without_the_check(
    change: Callable[[pytest.MonkeyPatch], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    change(monkeypatch)
    seen: list[Any] = []
    cls = _local_class()
    main = nematocyte.main(cls, config_path=empty_config_dir())(seen.append)
    with pytest.raises(SchemaError, match=r"set_global\(check_pydantic_format=False\)"):
        nematocyte.compose(cls)

    # The function is decorated already.
    nematocyte.set_global(check_pydantic_format=False)
    main(["x=0.5", "sub.lr=0.2"])
    assert seen == [cls(x=0.5, sub=Sgd(learning_rate=0.2))]
    assert nematocyte.compose(cls, overrides=["x=0.5"]).x == 0.5
    data: dict[str, nematocyte.JSONValue] = {"x": 0.5}
    assert nematocyte.from_run_config(cls, data).x == 0.5
    # The values are checked as always.
    with pytest.raises(ConfigError, match="valid number"):
        nematocyte.compose(cls, overrides=["x=a"])

    # The check can be turned on again.
    nematocyte.set_global(check_pydantic_format=True)
    with pytest.raises(SchemaError):
        nematocyte.compose(_local_class())


@pytest.mark.usefixtures("restored_globals")
def test_a_missing_part_is_an_error_even_without_the_check() -> None:
    nematocyte.set_global(check_pydantic_format=False)
    with pytest.raises(SchemaError, match="no key 'schema'") as excinfo:
        CoreType.read({"type": "nullable"}, {}).without_none()
    # The setting is of no help here.
    assert "check_pydantic_format" not in str(excinfo.value)


def test_global_setting_of_the_wrong_type_is_an_error() -> None:
    wrong: Any = "false"
    with pytest.raises(TypeError, match="check_pydantic_format.*bool.*'false'"):
        nematocyte.set_global(check_pydantic_format=wrong)


FORMAT_SCRIPT = """
from dataclasses import dataclass
import sys

import nematocyte
from nematocyte import _core


@dataclass
class Config:
    x: int = 1


@dataclass
class Other:
    y: int = 2


@nematocyte.main(Config, config_path="configs")
def main(config: Config):
    # As if pydantic had a new key.
    _core._KNOWN_KEYS["dataclass-field"] -= {"kw_only"}
    print("composed", nematocyte.compose(Other), flush=True)


if __name__ == "__main__":
    if "unchecked" in sys.argv:
        sys.argv.remove("unchecked")
        # Not at the top level, so the process of a job does not run it.
        nematocyte.set_global(check_pydantic_format=False)
    main()
"""


@pytest.mark.parametrize("unchecked", [True, False])
def test_subprocess_job_gets_the_global_settings(
    tmp_path: Path, *, unchecked: bool
) -> None:
    write_files(tmp_path, {"app.py": FORMAT_SCRIPT, "configs/a.yaml": "x: 1\n"})
    args = ["-m", "x=1", "run.launcher=subprocess", *["unchecked"] * unchecked]
    done = subprocess.run(  # noqa: S603
        [sys.executable, "app.py", *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert (done.returncode == 0) is unchecked, done.stderr
    assert ("composed Other(y=2)" in done.stdout) is unchecked
    assert ("nematocyte.set_global" in done.stderr) is not unchecked


# -- naming the field when pydantic cannot read a class ---------------------


class Device:
    pass


@dataclass
class Holder:
    device: Device


class DictHolder(TypedDict):
    device: NotRequired[Device]


@dataclass
class HoldsInitVar:
    device: InitVar[Device]


@pytest.mark.parametrize(
    ("tp", "where"),
    [
        (Device, "Outer.field"),
        (Holder, "Holder.device"),
        (list[Holder] | None, "Holder.device"),
        (DictHolder, "DictHolder.device"),
        (HoldsInitVar, "HoldsInitVar.device"),
        (
            (Annotated[Adam, Option("adam")] | Annotated[Holder, Option("holder")]),
            "Holder.device",
        ),
    ],
)
def test_error_names_the_innermost_field(tp: Any, where: str) -> None:
    outer = make_dataclass("Outer", [("fine", int), ("field", tp)])
    with pytest.raises(SchemaError, match=rf"^{where}: .*Device") as excinfo:
        nematocyte.compose(outer)
    assert "property" in str(excinfo.value)


class Unnamed(TypedDict):
    x: int


class Named(TypedDict):
    _option_: Literal["named"]


_PICK = Discriminator(len)
_KEY = Discriminator("_option_")


@pytest.mark.parametrize(
    ("tp", "cause"),
    [
        (
            Annotated[Annotated[Sgd, Option("sgd")] | Adam, _PICK],
            "no Discriminator. .* Option",
        ),
        (Annotated[Sgd | Adam, _PICK], "no Discriminator. .* Option"),
        (Annotated[Sgd | Adam, _PICK] | None, "no Discriminator. .* Option"),
        (Annotated[Sgd | Adam | None, _PICK], "no Discriminator. .* Option"),
        (InitVar[Annotated[Sgd | Adam, _PICK]], "no Discriminator. .* Option"),
        (Annotated[Named | Unnamed, _PICK], "exactly one Discriminator"),
        (Annotated[Named | Unnamed, _KEY], "for Unnamed. .* key _option_"),
        (Annotated[Annotated[Sgd, Option("sgd")] | int, _PICK], "int is not"),
        (Annotated[Annotated[Sgd, Option("sgd")] | Named, _PICK], "has both"),
        (Annotated[Sgd | Adam, _KEY], "no Discriminator. .* Option"),
    ],
)
def test_error_for_a_malformed_group(tp: Any, cause: str) -> None:
    cls = make_dataclass("C", [("model", tp)])
    with pytest.raises(SchemaError, match=rf"^C\.model: .*{cause}") as excinfo:
        validate_schema(cls)
    # The error of pydantic can have a whole core schema in it.
    assert "'type'" not in str(excinfo.value)


def test_error_for_a_group_with_an_unknown_problem() -> None:
    class Other(TypedDict):
        _option_: Literal["named"]

    cls = make_dataclass("C", [("model", Annotated[Named | Other, _KEY])])
    with pytest.raises(SchemaError, match=r"(?s)^C\.model: pydantic .*'named'"):
        validate_schema(cls)


def test_error_for_an_annotation_that_cannot_be_resolved() -> None:
    cls = make_dataclass("C", [("x", "Missing")])
    with pytest.raises(SchemaError, match=r"annotations of C .*'Missing'"):
        validate_schema(cls)


def test_annotations_are_read_only_after_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object) -> str:
        raise AssertionError

    monkeypatch.setattr(_core, "explain", fail)
    assert nematocyte.compose(Root) == Root()


def test_validators_are_reused_by_later_composes() -> None:
    @dataclass
    class Files:
        paths: tuple[Path, ...] = (Path("a"),)

    @dataclass
    class C:
        files: Files = field(default_factory=Files)

    before = len(_schema._VALIDATORS)
    nematocyte.compose(C)
    after = len(_schema._VALIDATORS)
    # The default is checked on its own, which takes a validator.
    assert after > before
    nematocyte.compose(C)
    assert len(_schema._VALIDATORS) == after


def test_class_of_many_items_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    @dataclass
    class Item:
        x: int = 1

    @dataclass
    class C:
        items: list[Item] = field(default_factory=lambda: [Item(), Item(), Item()])

    read: list[type] = []
    core_class = _schema.core_class

    def count(cls: type) -> _core.CoreClass:
        read.append(cls)
        return core_class(cls)

    monkeypatch.setattr(_schema, "core_class", count)
    assert nematocyte.compose(C) == C()
    assert read.count(Item) == 1
