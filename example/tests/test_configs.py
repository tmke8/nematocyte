"""Check that all YAML config files in `configs/` are compatible with the config classes.

The YAML files are not checked by the type checker, so if, for example, a field in one
of the dataclasses is renamed, a YAML file that still uses the old name would only fail
once someone tries to use it. This test catches that without running any experiments:
every config file is loaded in the same way as when the program runs, and the `Config`
object is built from the result.

Usage:
    pytest
"""

from pathlib import Path

import nematocyte
import pytest

from src.run import Config

CONFIG_DIR = Path(__file__).parent.parent / "configs"


# The schema of `Config` is checked once, when the validator is made; each test case
# then checks one file. The files in `configs/presets/` are meant to be applied on top
# of another primary config, as in `+presets/debug`, and are checked that way.
@pytest.fixture(scope="module")
def validator() -> nematocyte.Validator:
    return nematocyte.Validator(Config, CONFIG_DIR, added_configs=["presets/*"])


# One test case per config file, so that every broken file is reported separately.
# What kind of config a file is follows from where it is: `configs/dm/` holds configs
# for the `dm` field of `Config`, and a directory that matches no field, such as
# `configs/experiments/`, holds primary configs.
@pytest.mark.parametrize(
    "path",
    sorted(path.relative_to(CONFIG_DIR) for path in CONFIG_DIR.rglob("*.y*ml")),
    ids=Path.as_posix,
)
def test_config(validator: nematocyte.Validator, path: Path) -> None:
    result = validator.validate(path)
    if result.error is not None:
        raise result.error
