"""The config of a run as plain dicts, and back (`design/api.md`).

`run_config` returns what `config.json` holds; `from_run_config` builds the
config object from it.
"""

from dataclasses import InitVar, dataclass, field
from datetime import date, datetime
import enum
import json
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, NotRequired, TypedDict, cast

from pydantic import Discriminator, Tag
import pytest

import nematocyte
from nematocyte import ConfigError, SchemaError

from .helpers import Celeba, Cnn, Config, Fcn, LayerNorm, Opt, empty_config_dir


def saved_configs(cls: Any, args: list[str]) -> list[tuple[Any, dict[str, Any]]]:
    """Run a program; return what each job received, with its `config.json`.

    It also checks that `run_config` returns what the file holds.
    """
    received: list[Any] = []
    returned: list[dict[str, Any]] = []

    @nematocyte.main(cls, config_path=empty_config_dir())
    def main(config: Any) -> None:
        received.append(config)
        returned.append(nematocyte.run_config())
        nematocyte.job()

    main(args)
    paths = sorted(Path("outputs").glob("*/*/*/.nematocyte/config.json"))
    assert len(paths) == len(received)
    saved = [json.loads(path.read_text()) for path in paths]
    assert returned == saved
    return list(zip(received, saved, strict=True))


# -- the saved config of a run --------------------------------------------------


def test_saved_config_gives_the_object_of_the_run(config_dir: Path) -> None:
    received: list[Config] = []

    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:
        received.append(config)
        nematocyte.job()

    main(["--config-name", "experiments/cmnist_cnn", "model.norm=layernorm"])
    [path] = Path("outputs").glob("*/*/0/.nematocyte/config.json")
    config = nematocyte.from_run_config(Config, json.loads(path.read_text()))
    assert config == received[0]
    assert isinstance(config.model, Cnn)
    assert isinstance(config.model.norm, LayerNorm)
    assert config.model.kernel_size == 3


def test_saved_configs_of_a_multirun(capsys: pytest.CaptureFixture[str]) -> None:
    pairs = saved_configs(Config, ["--multirun", "model=fcn,cnn", "seed=1,2"])
    capsys.readouterr()
    assert len(pairs) == 4
    for received, saved in pairs:
        assert nematocyte.from_run_config(Config, saved) == received


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclass(kw_only=True)
class Values:
    path: Path = Path("/data")
    shape: tuple[int, int] = (2, 3)
    names: set[str] = field(default_factory=lambda: {"b", "a"})
    color: Color = Color.BLUE
    label_map: dict[int, int] = field(default_factory=lambda: {1: 2})
    day: date = date(2026, 11, 16)
    moment: datetime = datetime(2026, 11, 16, 16, 49, 10)
    lr: float = 1e-5
    maybe: int | None = None
    scale: InitVar[int] = 1
    scaled: int = field(init=False)

    def __post_init__(self, scale: int) -> None:
        self.scaled = 10 * scale


def test_values_survive_the_json_file() -> None:
    [(received, saved)] = saved_configs(Values, ["scale=3", "color=red"])
    config = nematocyte.from_run_config(Values, saved)
    assert config == received
    # The value of an `InitVar` is in the saved config.
    assert saved["scale"] == 3
    assert config.scaled == 30
    assert config.color is Color.RED
    assert config.moment == datetime(2026, 11, 16, 16, 49, 10)


class Sgd(TypedDict):
    _option_: Literal["sgd"]
    momentum: float


class Adam(TypedDict):
    _option_: Literal["adam"]
    beta1: float
    eps: NotRequired[float]


class Plain(TypedDict):
    lr: float


class TypedConfig(TypedDict):
    seed: int
    optimizer: Annotated[Sgd | Adam, Discriminator("_option_")]
    model: Annotated[
        Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")],
        Discriminator(nematocyte.pick),
    ]
    plain: Plain


def test_typeddicts() -> None:
    args = ["seed=1", "optimizer=adam", "optimizer.beta1=0.9", "model=cnn"]
    [(received, saved)] = saved_configs(TypedConfig, [*args, "plain.lr=0.1"])
    config = nematocyte.from_run_config(TypedConfig, saved)
    assert config == received
    assert config["optimizer"] == {"_option_": "adam", "beta1": 0.9}
    # The option comes first, and the `NotRequired` key that was not set is
    # not there.
    assert saved["optimizer"] == {"_option_": "adam", "beta1": 0.9}
    assert next(iter(saved["optimizer"])) == "_option_"
    assert next(iter(saved["model"])) == "_option_"
    assert "_option_" not in saved["plain"]


# -- run_config ----------------------------------------------------------------------


def test_run_config_holds_json_values() -> None:
    [(_, saved)] = saved_configs(Values, ["scale=3"])
    assert saved["path"] == "/data"
    assert saved["shape"] == [2, 3]
    assert saved["names"] == ["a", "b"]
    assert saved["color"] == "blue"
    # JSON has no dates, which are ISO strings, and only string keys, which
    # are written as text.
    assert saved["day"] == "2026-11-16"
    assert saved["moment"] == "2026-11-16T16:49:10"
    assert saved["label_map"] == {"1": 2}
    # It has the value of an `InitVar`, and not the `init=False` field.
    assert saved["scale"] == 3
    assert "scaled" not in saved


@dataclass
class Item:
    path: Path = Path("x")


@dataclass
class WithItems:
    items: list[Item] = field(default_factory=lambda: [Item(), Item(Path("y"))])
    by_name: dict[str, Item] = field(default_factory=lambda: {"a": Item()})


def test_run_config_holds_a_dataclass_in_a_container_as_a_dict() -> None:
    [(received, saved)] = saved_configs(WithItems, [])
    assert saved == {
        "items": [{"path": "x"}, {"path": "y"}],
        "by_name": {"a": {"path": "x"}},
    }
    assert nematocyte.from_run_config(WithItems, saved) == received


def test_run_config_is_a_copy() -> None:
    seen: list[dict[str, Any]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        # The nested values are typed as `JSONValue`, so this needs a cast.
        first = cast("dict[str, Any]", nematocyte.run_config())
        first["seed"] = 7
        first["model"]["num_hidden"] = 9
        seen.append(nematocyte.run_config())
        # The file is only written now, and is not changed either.
        internal = nematocyte.job()["dir"] / ".nematocyte"
        seen.append(json.loads((internal / "config.json").read_text()))

    main(["seed=1"])
    _, default = nematocyte.compose_with_dict(Config)
    for config in seen:
        assert config["seed"] == 1
        assert config["model"] == default["model"]


def test_run_config_outside_a_run_is_an_error() -> None:
    nematocyte.compose(Config)
    with pytest.raises(
        ConfigError, match=r"nematocyte.run_config\(\) was called outside"
    ):
        nematocyte.run_config()


# -- compose_with_dict -------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "args"),
    [
        (Values, ["scale=3", "color=red"]),
        (
            TypedConfig,
            [
                "seed=1",
                "optimizer=adam",
                "optimizer.beta1=0.9",
                "model=cnn",
                "plain.lr=0.1",
            ],
        ),
    ],
)
def test_compose_with_dict_gives_what_the_run_saves(
    cls: Any, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    [(received, saved)] = saved_configs(cls, args)
    capsys.readouterr()
    config, data = nematocyte.compose_with_dict(cls, overrides=args)
    assert data == saved
    assert config == received
    assert nematocyte.from_run_config(cls, data) == config


def test_compose_with_dict_records_the_option_of_a_group() -> None:
    _, result = nematocyte.compose_with_dict(Config)
    assert result["model"] == {
        "_option_": "fcn",
        "num_hidden": 1,
        "hidden_dim": None,
        "activation": "gelu",
        "dropout_prob": 0.0,
    }
    # A plain subconfig gets no `_option_` key.
    assert result["opt"] == {"lr": 5e-05, "weight_decay": 0.0, "optimizer_kwargs": None}
    assert result["seed"] == 42
    assert list(result) == ["dm", "model", "opt", "wandb", "seed", "gpu", "flag"]


def test_compose_with_dict_records_nested_groups(config_dir: Path) -> None:
    _, as_dict = nematocyte.compose_with_dict(
        Config, config_dir, overrides=["model=my_cnn"]
    )
    assert as_dict["model"] == {
        "_option_": "cnn",
        "kernel_size": 5,
        "stride": 1,
        "activation": "relu",
        "norm": {"_option_": "layernorm", "eps": 1e-05},
    }


def test_compose_with_dict_composes_as_compose_does(config_dir: Path) -> None:
    args = ["seed=3"]
    config, data = nematocyte.compose_with_dict(
        Config, config_dir, config_name="good_run", overrides=args
    )
    assert config == nematocyte.compose(
        Config, config_dir, config_name="good_run", overrides=args
    )
    assert cast("dict[str, Any]", data)["model"]["activation"] == "selu"
    assert data["seed"] == 3


def test_compose_with_dict_resolves_once() -> None:
    # The object and the dict come from one composition, so they agree on
    # the time.
    config, data = nematocyte.compose_with_dict(
        Config, overrides=["wandb.group=${now:%H:%M:%S.%f}"]
    )
    assert config.wandb.group is not None
    assert "${" not in config.wandb.group
    assert cast("dict[str, Any]", data)["wandb"]["group"] == config.wandb.group


def test_compose_with_dict_reports_errors_as_compose_does(config_dir: Path) -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.compose_with_dict(Config, config_dir, overrides=["opt.lr=fast"])
    message = str(info.value)
    assert "opt.lr" in message
    assert "Opt.lr (float)" in message


def test_compose_with_dict_leaves_out_the_settings() -> None:
    _, data = nematocyte.compose_with_dict(Config, overrides=["run.log=debug"])
    assert "run" not in data


# -- plain dicts -------------------------------------------------------------------


def test_left_out_keys_take_the_defaults_of_the_class() -> None:
    config = nematocyte.from_run_config(Config, {"model": {"_option_": "cnn"}})
    assert config == Config(model=Cnn())
    assert nematocyte.from_run_config(Config, {}) == Config()


def test_any_mapping_is_accepted() -> None:
    data = MappingProxyType(
        {"seed": 3, "dm": MappingProxyType({"_option_": "celeba", "download": True})}
    )
    config = nematocyte.from_run_config(Config, data)
    assert config == Config(seed=3, dm=Celeba(download=True))


def test_interpolations_are_not_resolved() -> None:
    config = nematocyte.from_run_config(Config, {"wandb": {"group": "${seed}"}})
    assert config.wandb.group == "${seed}"


# -- errors ------------------------------------------------------------------------


def test_unknown_key() -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"opt": {"lrr": 0.1}})
    message = str(info.value)
    assert "opt.lrr" in message
    assert "Opt" in message
    assert "Did you mean 'lr'?" in message


def test_settings_are_not_part_of_the_dict() -> None:
    with pytest.raises(ConfigError, match="'run' is not a field of Config"):
        nematocyte.from_run_config(Config, {"run": {"log": "debug"}})


def test_group_without_option_key() -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"model": {"num_hidden": 2}})
    message = str(info.value)
    assert "model" in message
    assert "'_option_'" in message
    assert "Config" in message
    assert "fcn, cnn" in message


def test_unknown_option() -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"model": {"_option_": "rnn"}})
    message = str(info.value)
    assert "model" in message
    assert "'rnn'" in message
    assert "Config" in message
    assert "fcn, cnn" in message


def test_option_key_in_a_plain_subconfig() -> None:
    with pytest.raises(ConfigError, match="opt._option_: '_option_' is not a field"):
        nematocyte.from_run_config(Config, {"opt": {"_option_": "opt"}})


@pytest.mark.parametrize(("key", "what"), [("opt", "subconfig"), ("model", "group")])
def test_subconfig_that_is_not_a_mapping(key: str, what: str) -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {key: "fcn"})
    message = str(info.value)
    assert f"{key}: this is a {what} of Config" in message
    assert "'fcn'" in message


def test_invalid_value() -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"opt": {"lr": "fast"}})
    message = str(info.value)
    assert "opt.lr" in message
    assert "Opt.lr (float)" in message
    assert "the dict given to from_run_config()" in message


def test_post_init_runs() -> None:
    with pytest.raises(ConfigError, match="Invalid GPU index -2"):
        nematocyte.from_run_config(Config, {"gpu": -2})


def test_errors_are_collected() -> None:
    # The errors in the structure come first, and then those in the values.
    data = {"seed": "x", "model": {"_option_": "rnn"}, "opt": {"lt": 1}, "wandb": 1}
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, data)
    message = str(info.value)
    for key in ("model", "opt.lt", "wandb"):
        assert f"\n{key}: " in message
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(Config, {"seed": "x", "gpu": "y"})
    message = str(info.value)
    for key in ("seed", "gpu"):
        assert f"\n{key}: " in message


@dataclass
class NoDefault:
    model: Annotated[
        Annotated[Fcn, Tag("fcn")] | Annotated[Cnn, Tag("cnn")],
        Discriminator(nematocyte.pick),
    ]


def test_left_out_group_without_a_default() -> None:
    with pytest.raises(ConfigError) as info:
        nematocyte.from_run_config(NoDefault, {})
    message = str(info.value)
    assert "model" in message
    assert "NoDefault" in message
    assert "no default" in message
    assert nematocyte.from_run_config(
        NoDefault, {"model": {"_option_": "cnn"}}
    ) == NoDefault(model=Cnn())


class Device:
    """A type that pydantic cannot read."""


@dataclass
class WithDevice:
    device: Device = field(default_factory=Device)
    seed: int = 0


@pytest.mark.xfail(
    strict=True, reason="pydantic does not name the field that it cannot read"
)
def test_value_of_a_type_that_pydantic_cannot_read() -> None:
    with pytest.raises(SchemaError, match=r"WithDevice\.device"):
        nematocyte.from_run_config(WithDevice, {"seed": 1})


def test_not_a_config_class() -> None:
    with pytest.raises(SchemaError):
        nematocyte.from_run_config(cast("Any", Opt()), {})
