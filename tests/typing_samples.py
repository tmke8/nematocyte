"""Samples of the public API, with the types that a type checker should infer.

This file is not run. It is checked with ty, pyright and mypy, to make sure
that the API is understood by all of them without a plugin.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Annotated, Any, Literal, NotRequired, TypedDict, assert_type, cast
import typing_extensions
import warnings

from pydantic import Discriminator

import nematocyte
from nematocyte import Option


@dataclass(kw_only=True)
class Fcn:
    num_hidden: int = 1


@dataclass(kw_only=True)
class Cnn:
    kernel_size: int = 5


@dataclass
class Opt:
    lr: float = field(default=5e-5, doc="Learning rate.")


# A group through a reusable alias ...
type Model = Annotated[Fcn, Option("fcn")] | Annotated[Cnn, Option("cnn")]


@dataclass(kw_only=True)
class Config:
    model: Model = field(default_factory=Fcn, doc="The model architecture.")
    # ... and a group that is declared inline.
    encoder: Annotated[Fcn, Option("fcn")] | Annotated[Cnn, Option("cnn")] = field(
        default_factory=Cnn
    )
    opt: Opt = field(default_factory=Opt)
    seed: int = 42


# -- annotated unions ----------------------------------------------------------

# The name of an option is a string.
assert_type(Option("fcn"), Option)
assert_type(Option("fcn").name, str)


def use_groups(config: Config) -> None:
    # The annotations do not change what a checker sees: a plain union.
    assert_type(config.model, Fcn | Cnn)
    assert_type(config.encoder, Fcn | Cnn)
    if isinstance(config.model, Fcn):
        assert_type(config.model.num_hidden, int)
    else:
        assert_type(config.model.kernel_size, int)
    assert_type(config.opt.lr, float)


# -- optional groups -------------------------------------------------------------


@dataclass(kw_only=True)
class WithOptionalGroups:
    # Through the alias, off by default, ...
    model: Model | None = None
    # ... and inline, on by default.
    encoder: (
        Annotated[Fcn, Option("fcn")] | Annotated[Cnn, Option("cnn")]
    ) | None = field(default_factory=Cnn)

    # A group with one option can be optional too, off or on by default.
    single: Annotated[Fcn, Option("fcn")] | None = None
    warmup: Annotated[Opt, Option("some")] | None = field(default_factory=Opt)


def use_optional_groups(config: WithOptionalGroups) -> None:
    assert_type(config.single, Fcn | None)
    assert_type(config.warmup, Opt | None)
    if config.warmup is not None:
        assert_type(config.warmup.lr, float)
    assert_type(config.model, Fcn | Cnn | None)
    assert_type(config.encoder, Fcn | Cnn | None)
    if isinstance(config.model, Fcn):
        assert_type(config.model.num_hidden, int)
    elif config.model is not None:
        assert_type(config.model.kernel_size, int)


assert_type(
    nematocyte.compose(WithOptionalGroups, overrides=["model=cnn"]).model,
    Fcn | Cnn | None,
)


# -- the entry point -----------------------------------------------------------


@nematocyte.main(Config, config_path="configs")
def main(config: Config) -> float:
    assert_type(config, Config)
    return config.opt.lr


assert_type(main, nematocyte.EntryPoint)
assert_type(main(), None)
assert_type(main(["seed=1"]), None)


@nematocyte.main(Config, config_path=Path("configs"), config_name="primary")
def main_without_result(config: Config) -> None:
    del config


# The decorator returns something that takes a function of `Config`.
assert_type(
    nematocyte.main(Config, config_path="configs"),
    Callable[[Callable[[Config], object]], nematocyte.EntryPoint],
)


def takes_another_class(config: Opt) -> None:
    del config


# A function that does not take `Config` is an error.
nematocyte.main(Config, config_path="configs")(takes_another_class)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]

# Options of the entry point: a TypedDict in which no key is required.
base_options = nematocyte.Options()
merged_options = base_options | nematocyte.Options(
    existing_output_dir="error", flat_single_run=True, logging={"stdout", "file"}
)
assert_type(merged_options, nematocyte.Options)
# `logging` takes any collection. An empty one leaves `logging` alone.
nematocyte.Options(logging={"stdout"})
nematocyte.Options(logging=["file"])
nematocyte.Options(logging=("stdout", "file"))
nematocyte.Options(logging=frozenset({"file"}))
assert_type(merged_options | nematocyte.Options(logging=set()), nematocyte.Options)


@nematocyte.main(Config, config_path="configs", options=merged_options)
def main_with_options(config: Config) -> None:
    del config


@nematocyte.main(
    Config, config_path="configs", options={"existing_output_dir": "number"}
)
def main_with_dict_options(config: Config) -> None:
    del config


# The check of the whole config gets the config and a `nematocyte.Job`.
def check_config(config: Config, job: nematocyte.Job) -> None:
    assert_type(job["dir"], Path)
    assert_type(job["num"], int)
    assert_type(job["log_level"], int)
    if job["dir"].name != f"seed{config.seed}":
        raise ValueError("wrong directory")


@nematocyte.main(Config, config_path="configs", check=check_config)
def main_with_check(config: Config) -> None:
    del config


def check_another_class(config: Opt, job: nematocyte.Job) -> None:
    del config, job


def check_without_job(config: Config) -> None:
    del config


# A check of another class is an error, as is one that does not take the job.
nematocyte.main(Config, config_path="configs", check=check_another_class)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
nematocyte.main(Config, config_path="configs", check=check_without_job)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
nematocyte.Job(dir=Path("x"))  # pyright: ignore[reportCallIssue]  # mypy: ignore[typeddict-item]  # ty: ignore[missing-typed-dict-key]

# An unknown option, or a value of the wrong type, is an error.
nematocyte.Options(reserve_output_dir=True)  # pyright: ignore[reportCallIssue]  # mypy: ignore[typeddict-unknown-key]  # ty: ignore[unknown-typed-dict-constructor-key]
nematocyte.Options(existing_output_dir="fail")  # pyright: ignore[reportArgumentType]  # mypy: ignore[typeddict-item]  # ty: ignore[invalid-argument-type]
nematocyte.Options(flat_single_run="yes")  # pyright: ignore[reportArgumentType]  # mypy: ignore[typeddict-item]  # ty: ignore[invalid-argument-type]
nematocyte.Options(logging={"stderr"})  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
# A string is not a collection of destinations.
nematocyte.Options(logging="stdout")  # pyright: ignore[reportArgumentType]  # mypy: ignore[typeddict-item]  # ty: ignore[invalid-argument-type]

# -- compose ----------------------------------------------------------------------

assert_type(nematocyte.compose(Config), Config)
assert_type(
    nematocyte.compose(Config, "configs", overrides=["model=cnn", "seed=1"]), Config
)
assert_type(nematocyte.compose(Opt, Path("configs"), config_name="primary"), Opt)
assert_type(
    nematocyte.compose_with_dict(Config, "configs", overrides=["model=cnn"]),
    tuple[Config, dict[str, nematocyte.JSONValue]],
)
composed, composed_dict = nematocyte.compose_with_dict(Opt, config_name="primary")
assert_type(composed, Opt)
assert_type(composed_dict, dict[str, nematocyte.JSONValue])

# -- the config of a run -----------------------------------------------------------

saved = json.loads(Path("config.json").read_text())
assert_type(nematocyte.from_run_config(Config, saved), Config)
assert_type(
    nematocyte.from_run_config(
        Config, {"model": {"_tag_": "cnn", "kernel_size": 3}, "seed": 1}
    ),
    Config,
)
assert_type(nematocyte.from_run_config(Opt, MappingProxyType({"lr": 0.1})), Opt)
tags: list[nematocyte.JSONValue] = ["a", 1, None, [True, 1.5], {"b": "c"}]
assert_type(nematocyte.from_run_config(Config, {"wandb": {"tags": tags}}), Config)
assert_type(nematocyte.run_config(), dict[str, nematocyte.JSONValue])
# A nested value has to be narrowed first, or the result cast.
model = nematocyte.run_config()["model"]
assert_type(model, nematocyte.JSONValue)
if isinstance(model, Mapping):
    option_name = model["_tag_"]
    if isinstance(option_name, str):
        assert_type(option_name, str)
loose = cast("dict[str, Any]", nematocyte.run_config())
assert_type(loose["model"]["_tag_"], Any)
assert_type(nematocyte.from_run_config(Config, nematocyte.run_config()), Config)
# `filter_config` takes any mapping of JSON values, and the keys as an iterable.
assert_type(
    nematocyte.filter_config(
        nematocyte.run_config(), exclude=("device_settings", "dm.num_workers")
    ),
    dict[str, nematocyte.JSONValue],
)
assert_type(
    nematocyte.filter_config(loose, exclude=["model"]), dict[str, nematocyte.JSONValue]
)
assert_type(
    nematocyte.filter_config(composed_dict, exclude=iter(["lr"])),
    dict[str, nematocyte.JSONValue],
)
assert_type(
    nematocyte.filter_config(MappingProxyType({"lr": 0.1}), exclude={"lr"}),
    dict[str, nematocyte.JSONValue],
)
# `for_pydantic` takes a whole config or any part of it.
assert_type(nematocyte.for_pydantic(nematocyte.run_config()), nematocyte.JSONValue)
assert_type(
    nematocyte.for_pydantic(nematocyte.run_config()["model"]), nematocyte.JSONValue
)
assert_type(nematocyte.for_pydantic(loose["model"]), nematocyte.JSONValue)
# It takes the plain dicts, not the config object.
nematocyte.for_pydantic(composed)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
nematocyte.filter_config(composed, exclude=["lr"])  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
# The values have to be JSON values.
nematocyte.from_run_config(Config, {"opt": Opt()})  # pyright: ignore[reportArgumentType]  # mypy: ignore[dict-item]  # ty: ignore[invalid-argument-type]

# -- the other functions -------------------------------------------------------------

assert_type(nematocyte.job(), nematocyte.Job)
assert_type(nematocyte.job()["dir"], Path)
assert_type(nematocyte.job()["num"], int)
assert_type(nematocyte.job()["log_level"], int)
nematocyte.job()["number"]  # pyright: ignore[reportGeneralTypeIssues]  # mypy: ignore[typeddict-item]  # ty: ignore[invalid-typed-dict-key]
assert_type(nematocyte.overrides(), list[str])
nematocyte.compose(Config, "configs", overrides=nematocyte.overrides())
assert_type(nematocyte.set_global(check_pydantic_format=False), None)
nematocyte.set_global(check_format=False)  # pyright: ignore[reportCallIssue]  # mypy: ignore[call-arg]  # ty: ignore[missing-argument, unknown-argument]
# Replaced by the option `logging`; the function is deprecated (PEP 702). ty
# reports it, pyright with `reportDeprecated` and mypy with
# `--enable-error-code deprecated`.
assert_type(nematocyte.configure_logging(), None)  # ty: ignore[deprecated]
assert_type(nematocyte.configure_logging(file=False), None)  # ty: ignore[deprecated]
assert_type(
    nematocyte.validate_configs(Config, "configs"), list[nematocyte.ValidationResult]
)
validator = nematocyte.Validator(Config, Path("configs"))
assert_type(validator, nematocyte.Validator)
result = validator.validate(Path("primary.yaml"))
assert_type(result, nematocyte.ValidationResult)
assert_type(
    nematocyte.Validator(Config, "configs", config_name="x").validate("dm/a.yaml"),
    nematocyte.ValidationResult,
)
assert_type(result.path, Path)
assert_type(result.error, nematocyte.ConfigError | None)
assert_type(result.ok, bool)
assert_type(
    nematocyte.validate_configs(Config, "configs", config_name="x"),
    list[nematocyte.ValidationResult],
)
assert_type(
    nematocyte.validate_configs(Config, "configs", overrides=["seed=1"]),
    list[nematocyte.ValidationResult],
)
assert_type(
    nematocyte.Validator(Config, "configs", overrides=("seed=1",)).validate("a.yaml"),
    nematocyte.ValidationResult,
)
assert_type(
    nematocyte.Validator(
        Config, "configs", config_name="x", added_configs=["presets/*"]
    ).validate("presets/debug.yaml"),
    nematocyte.ValidationResult,
)
assert_type(
    nematocyte.validate_configs(Config, "configs", added_configs={"presets/*"}),
    list[nematocyte.ValidationResult],
)
assert_type(
    nematocyte.validate_configs(
        Config,
        "configs",
        options=nematocyte.Options(flat_single_run=True),
        check=check_config,
    ),
    list[nematocyte.ValidationResult],
)
assert_type(
    nematocyte.Validator(
        Config, "configs", options={"flat_single_run": True}, check=check_config
    ).validate("a.yaml"),
    nematocyte.ValidationResult,
)

# -- TypedDicts --------------------------------------------------------------------


# A TypedDict that is an option of a group names its option in `_option_`.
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
    """A root config that is a TypedDict."""

    seed: int
    optimizer: Sgd | Adam
    model: Model
    plain: Plain
    # An optional group of TypedDicts.
    fallback: Annotated[Sgd | Adam, Discriminator("_option_")] | None


assert_type(nematocyte.compose(TypedConfig), TypedConfig)
assert_type(nematocyte.from_run_config(TypedConfig, saved), TypedConfig)
assert_type(nematocyte.compose(Sgd, "configs", overrides=["momentum=0.9"]), Sgd)


@nematocyte.main(TypedConfig, config_path="configs")
def typed_main(config: TypedConfig) -> None:
    assert_type(config["seed"], int)
    assert_type(config["optimizer"], Sgd | Adam)
    assert_type(config["model"], Fcn | Cnn)
    assert_type(config["fallback"], Sgd | Adam | None)
    # The option narrows the union, in `match` and in `if`.
    match config["optimizer"]:
        case {"_option_": "sgd"}:
            pass
        case _:
            pass
    optimizer = config["optimizer"]
    if optimizer["_option_"] == "adam":
        assert_type(optimizer, Adam)
    else:
        assert_type(optimizer, Sgd)


@dataclass(kw_only=True)
class WithTypedDicts:
    plain: Plain = field(default_factory=lambda: Plain(lr=0.1))
    optimizer: Sgd | Adam = field(
        default_factory=lambda: Sgd(_option_="sgd", momentum=0.9)
    )


assert_type(nematocyte.compose(WithTypedDicts).optimizer, Sgd | Adam)

# Experimental: on Python 3.15, a `frozendict` default needs no `default_factory`.
# No checker accepts it as a TypedDict, so it is given through `cast`. ty warns
# that the cast is to a disjoint type, as a TypedDict is a `dict` at runtime. The
# `frozendict` stub of pyright 1.1.414 refuses every argument; that is fixed on
# pyright's main branch, so the ignore can go once it is released.
# CI checks this file against Python 3.14 only, which skips this block; there, ty
# reports the `disjoint-cast` ignore as unused, hence `unused-ignore-comment`.
if sys.version_info >= (3, 15):
    from builtins import frozendict

    @dataclass(kw_only=True)
    class WithFrozenDicts:
        plain: Plain = cast("Plain", frozendict(lr=0.1))  # pyright: ignore[reportCallIssue]  # ty: ignore[disjoint-cast, unused-ignore-comment]
        optimizer: Sgd | Adam = cast("Sgd", frozendict(_option_="sgd", momentum=0.9))  # pyright: ignore[reportCallIssue]  # ty: ignore[disjoint-cast, unused-ignore-comment]

    assert_type(nematocyte.compose(WithFrozenDicts).plain, Plain)
    assert_type(nematocyte.compose(WithFrozenDicts).optimizer, Sgd | Adam)


assert_type(typed_main, nematocyte.EntryPoint)


# -- groups of tuples --------------------------------------------------------------


# The name of the option is next to the TypedDict, so the TypedDict has only the
# keyword arguments of what it is for.
class BatchNormKwargs(TypedDict):
    eps: NotRequired[float]
    momentum: NotRequired[float]


class LayerNormKwargs(TypedDict):
    eps: NotRequired[float]
    elementwise_affine: NotRequired[bool]


type NormType = (
    tuple[Literal["BN"], BatchNormKwargs] | tuple[Literal["LN"], LayerNormKwargs] | None
)


@dataclass(kw_only=True)
class WithTuples:
    norm: NormType = field(default_factory=lambda: ("LN", LayerNormKwargs(eps=0.1)))
    # Without `None`, and without a default.
    required: (
        tuple[Literal["BN"], BatchNormKwargs] | tuple[Literal["LN"], LayerNormKwargs]
    )


def batch_norm(*, eps: float = 1e-5, momentum: float = 0.1) -> None:
    del eps, momentum


def layer_norm(*, eps: float = 1e-5, elementwise_affine: bool = True) -> None:
    del eps, elementwise_affine


def use_tuples(config: WithTuples) -> None:
    # The name narrows the union, and the dict can be passed on with `**`.
    match config.norm:
        case ("BN", kwargs):
            assert_type(kwargs, BatchNormKwargs)
            batch_norm(**kwargs)
        case ("LN", kwargs):
            assert_type(kwargs, LayerNormKwargs)
            layer_norm(**kwargs)
        case None:
            pass


assert_type(
    nematocyte.compose(WithTuples, overrides=["norm=BN"]).norm,
    tuple[Literal["BN"], BatchNormKwargs]
    | tuple[Literal["LN"], LayerNormKwargs]
    | None,
)
assert_type(
    nematocyte.from_run_config(WithTuples, {"norm": {"_tag_": "BN", "momentum": 0.2}}),
    WithTuples,
)


def takes_a_typed_config(config: TypedConfig) -> None:
    del config


# A function that takes another class than the TypedDict is an error, and the
# other way round.
nematocyte.main(Config, config_path="configs")(takes_a_typed_config)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]
nematocyte.main(TypedConfig, config_path="configs")(takes_another_class)  # pyright: ignore[reportArgumentType]  # mypy: ignore[arg-type]  # ty: ignore[invalid-argument-type]

assert_type(
    nematocyte.validate_configs(TypedConfig, "configs"),
    list[nematocyte.ValidationResult],
)


# A TypedDict from typing_extensions, which can be closed.
class Closed(typing_extensions.TypedDict, closed=True):
    _option_: Literal["closed"]
    lr: float


class WithClosed(typing_extensions.TypedDict):
    plain: Plain
    closed: Closed | Sgd


assert_type(nematocyte.compose(WithClosed), WithClosed)
assert_type(nematocyte.compose(WithClosed)["closed"], Closed | Sgd)
assert_type(
    nematocyte.Validator(TypedConfig, "configs").validate("primary.yaml"),
    nematocyte.ValidationResult,
)


# The warning for a value that a selection drops is an ordinary warning class.
warnings.filterwarnings("error", category=nematocyte.DroppedValueWarning)
drop_warning: UserWarning = nematocyte.DroppedValueWarning("model.activation")
