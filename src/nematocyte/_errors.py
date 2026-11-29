"""The exceptions and warnings that nematocyte raises."""

import os
from pathlib import Path

__all__ = ["PACKAGE_DIR", "ConfigError", "DroppedValueWarning", "SchemaError"]

PACKAGE_DIR = str(Path(__file__).parent) + os.sep
"""A warning points at the first frame outside nematocyte: the caller's code."""


class ConfigError(Exception):
    """Something is wrong with a config file, an override or a config value."""


class SchemaError(ConfigError):
    """A config dataclass is declared in a way that nematocyte does not support."""


class DroppedValueWarning(UserWarning):
    """A value that was set is dropped, so it has no effect.

    A selection dropped a value that a lower layer had set under its node, or
    `nematocyte.job_subdir` is set in a single run of a program with the
    option `flat_single_run`.
    """
