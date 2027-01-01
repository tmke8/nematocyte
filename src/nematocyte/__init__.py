"""nematocyte: configuration for Python programs, as a tree of dataclasses."""

from ._api import EntryPoint as EntryPoint
from ._api import compose as compose
from ._api import compose_with_dict as compose_with_dict
from ._api import from_run_config as from_run_config
from ._api import main as main
from ._check import Job as Job
from ._core import Option as Option
from ._errors import ConfigError as ConfigError
from ._errors import DroppedValueWarning as DroppedValueWarning
from ._errors import SchemaError as SchemaError
from ._filter import filter_config as filter_config
from ._globals import set_global as set_global
from ._json_form import for_pydantic as for_pydantic
from ._options import Options as Options
from ._run import configure_logging as configure_logging  # ty: ignore[deprecated]
from ._run import job as job
from ._run import overrides as overrides
from ._run import run_config as run_config
from ._types import JSONValue as JSONValue
from ._validation import ValidationResult as ValidationResult
from ._validation import Validator as Validator
from ._validation import validate_configs as validate_configs
