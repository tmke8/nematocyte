"""The options of the entry point: how a program wants nematocyte to behave."""

from collections.abc import Mapping
from typing import TypedDict, cast, get_type_hints

__all__ = ["Options", "check_options"]


class Options(TypedDict, total=False):
    """Options of `@nematocyte.main(...)`, in the role of pydantic's `ConfigDict`.

    Every key can be left out, and then takes its default, so options can
    be merged as dicts: `base | nematocyte.Options(reserve_output_dir=True)`.

    Keys:
        reserve_output_dir: Whether the directory of the program start is
            reserved: created when the program starts, whether or not a
            job asks for it, and an error if it already exists, instead of
            getting a number. Default: `False`.
    """

    reserve_output_dir: bool


def check_options(options: object) -> Options:
    """Check the options given to the entry point, and return a copy.

    The checker of the caller has seen the type already; this is for code
    that it did not see, such as a dict built at run time.
    """
    if not isinstance(options, Mapping):
        raise TypeError(
            f"The options of nematocyte.main() have to be a dict, "
            f"nematocyte.Options, not {type(options).__name__}."
        )
    hints = get_type_hints(Options)
    for key, value in options.items():
        if key not in hints:
            known = ", ".join(repr(name) for name in hints)
            raise TypeError(
                f"Unknown option {key!r} in nematocyte.main(). "
                f"The options are: {known}."
            )
        if not isinstance(value, hints[key]):
            raise TypeError(
                f"The option {key!r} of nematocyte.main() has to be a "
                f"{hints[key].__name__}, not {type(value).__name__}: {value!r}."
            )
    return cast("Options", dict(options))
