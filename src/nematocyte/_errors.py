"""The exceptions and warnings that nematocyte raises."""

import os
from pathlib import Path

__all__ = [
    "GROUP_SPELLING",
    "OPTION_KEY",
    "PACKAGE_DIR",
    "TUPLE_GROUP_SPELLING",
    "TYPEDDICT_GROUP_SPELLING",
    "ConfigError",
    "DroppedValueWarning",
    "SchemaError",
]

OPTION_KEY = "_option_"
"""The key that names the option of a group."""

GROUP_SPELLING = (
    'Annotated[Annotated[A, Tag("a")] | Annotated[B, Tag("b")], '
    "Discriminator(nematocyte.pick)]"
)
TYPEDDICT_GROUP_SPELLING = 'Annotated[A | B, Discriminator("_option_")]'
TUPLE_GROUP_SPELLING = 'tuple[Literal["a"], A] | tuple[Literal["b"], B]'

PACKAGE_DIR = str(Path(__file__).parent) + os.sep
"""A warning points at the first frame outside nematocyte: the caller's code."""


class ConfigError(Exception):
    """Something is wrong with a config file, an override or a config value."""


class SchemaError(ConfigError):
    """A config dataclass is declared in a way that nematocyte does not support."""


class DroppedValueWarning(UserWarning):
    """A value that was set is dropped, so it has no effect.

    A selection dropped a value that a lower layer had set under its node, or
    `run.job_subdir` is set in a single run of a program with the
    option `flat_single_run`.
    """
