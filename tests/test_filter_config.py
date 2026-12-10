"""`filter_config`, which leaves out parts of the config as plain dicts.

See `design/api.md`, "Leaving out parts of the config".
"""

from types import MappingProxyType
from typing import Any

import pytest

import nematocyte
from nematocyte import JSONValue

from .helpers import Config, empty_config_dir


def sample() -> dict[str, JSONValue]:
    return {
        "dm": {"_option_": "cmnist", "num_workers": 4, "val_prop": 0.2},
        "device_settings": {"gpu": 0, "precision": "16"},
        "tags": [{"name": "a"}, "b"],
        "seed": 42,
    }


def test_leaves_out_a_value_and_a_whole_subconfig() -> None:
    result = nematocyte.filter_config(
        sample(), exclude=("device_settings", "dm.num_workers")
    )
    assert result == {
        "dm": {"_option_": "cmnist", "val_prop": 0.2},
        "tags": [{"name": "a"}, "b"],
        "seed": 42,
    }


def test_leaves_out_the_option_of_a_group() -> None:
    result = nematocyte.filter_config(sample(), exclude=["dm._option_"])
    assert result["dm"] == {"num_workers": 4, "val_prop": 0.2}


def test_takes_any_iterable_of_keys() -> None:
    result = nematocyte.filter_config(sample(), exclude=iter(["seed", "tags"]))
    assert set(result) == {"dm", "device_settings"}


def test_nothing_to_leave_out() -> None:
    assert nematocyte.filter_config(sample(), exclude=()) == sample()


def test_a_parent_and_its_child_together() -> None:
    """Every key is checked against the config as it was given."""
    result = nematocyte.filter_config(sample(), exclude=["dm", "dm.num_workers"])
    assert "dm" not in result
    result = nematocyte.filter_config(sample(), exclude=["seed", "seed"])
    assert "seed" not in result


@pytest.mark.parametrize(
    ("key", "names"),
    [
        ("missing", ["'missing'"]),  # not in the config
        ("dm.missing", ["'dm'", "'missing'"]),  # not in a subconfig
        ("missing.num_workers", ["'missing'"]),  # a subconfig that is not there
        ("seed.value", ["'seed'", "not a mapping"]),
        ("tags.name", ["'tags'", "list"]),  # lists are not indexed
        ("tags.0", ["'tags'", "list"]),
        ("dm.num_workers.more", ["'dm.num_workers'", "not a mapping"]),
    ],
)
def test_a_key_that_is_not_there_is_an_error(key: str, names: list[str]) -> None:
    config = sample()
    with pytest.raises(ValueError, match="not in the config") as info:
        nematocyte.filter_config(config, exclude=["seed", key])
    message = str(info.value)
    assert repr(key) in message
    for name in names:
        assert name in message
    assert config == sample()


def test_every_missing_key_is_reported() -> None:
    with pytest.raises(ValueError, match="not in the config") as info:
        nematocyte.filter_config(sample(), exclude=["dm.typo", "seed", "devices"])
    message = str(info.value)
    assert "'dm.typo'" in message
    assert "'devices'" in message
    assert "'seed'" not in message


def test_does_not_change_the_config() -> None:
    config = sample()
    result = nematocyte.filter_config(config, exclude=["dm.num_workers"])
    assert config == sample()
    # The result shares nothing with the config, so it can be changed freely.
    result_dm = result["dm"]
    result_tags = result["tags"]
    assert isinstance(result_dm, dict)
    assert isinstance(result_tags, list)
    result_dm["val_prop"] = 0.5
    tag = result_tags[0]
    assert isinstance(tag, dict)
    tag["name"] = "z"
    assert config == sample()


def test_every_mapping_becomes_a_dict() -> None:
    config = MappingProxyType(
        {"opt": MappingProxyType({"lr": 0.1, "wd": 0.0}), "seed": 1}
    )
    result = nematocyte.filter_config(config, exclude=["opt.wd"])
    assert result == {"opt": {"lr": 0.1}, "seed": 1}
    assert type(result["opt"]) is dict


def test_a_single_string_is_an_error() -> None:
    """A string is an iterable of strings, but its letters are not keys."""
    with pytest.raises(TypeError, match=r"exclude=\('seed',\)"):
        nematocyte.filter_config(sample(), exclude="seed")


def test_the_config_object_is_an_error() -> None:
    """It takes the plain dicts, not the object built from them."""
    config = nematocyte.compose(Config, empty_config_dir())
    with pytest.raises(TypeError, match="Config") as info:
        nematocyte.filter_config(config, exclude=["seed"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
    assert "run_config()" in str(info.value)


def test_on_a_composed_config() -> None:
    _, data = nematocyte.compose_with_dict(
        Config, empty_config_dir(), overrides=["dm=celeba"]
    )
    result: dict[str, Any] = nematocyte.filter_config(
        data, exclude=("wandb", "opt.lr", "model.activation", "dm.download")
    )
    assert "wandb" not in result
    assert "lr" not in result["opt"]
    assert "activation" not in result["model"]
    assert "download" not in result["dm"]
    assert result["dm"]["_option_"] == "celeba"
    assert result["seed"] == data["seed"]
