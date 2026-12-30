"""The options of the entry point: how a program wants nematocyte to behave."""

from collections.abc import Mapping
from typing import Literal, TypedDict, cast, get_args, get_origin, get_type_hints

__all__ = ["Options", "check_options"]


class Options(TypedDict, total=False):
    """Options of `@nematocyte.main(...)`, in the role of pydantic's `ConfigDict`.

    Every key can be left out, and then takes its default, so options can
    be merged as dicts: `base | nematocyte.Options(existing_output_dir="error")`.

    Keys:
        existing_output_dir: What happens if the directory of the program
            start, `run.output_dir`, already exists: `"number"` adds
            a number to its name, as in `16-49-10-2`; `"error"` stops the
            program before anything runs. Default: `"number"`.
        flat_single_run: Whether a single run, without `--multirun`, keeps
            its files in the directory of the program start, as in Hydra,
            instead of in a subdirectory `0/`. `run.job_subdir` is
            ignored in such a run, with a `nematocyte.DroppedValueWarning`.
            Default: `False`.
        logging: Whether nematocyte sets up `logging` for each job, before
            it calls the function, and where the messages go: `"stdout"` is
            standard output, `"file"` is `run.log` in the directory of
            the job, and `"stdout+file"` is both. With a file, the traceback
            of a job that fails is written to it too. The level is that of
            the setting `run.log`. With `"off"`, `logging` is left alone.
            Default: `"off"`.
    """

    existing_output_dir: Literal["number", "error"]
    flat_single_run: bool
    logging: Literal["off", "stdout", "file", "stdout+file"]


def check_options(options: object, caller: str = "nematocyte.main()") -> Options:
    """Check the options given to the entry point, and return a copy.

    The checker of the caller has seen the type already; this is for code
    that it did not see, such as a dict built at run time. `caller` is what
    the options were given to, for the messages.
    """
    if not isinstance(options, Mapping):
        raise TypeError(
            f"The options of {caller} have to be a dict, "
            f"nematocyte.Options, not {type(options).__name__}."
        )
    hints = get_type_hints(Options)
    for key, value in options.items():
        if key not in hints:
            known = ", ".join(repr(name) for name in hints)
            raise TypeError(
                f"Unknown option {key!r} in {caller}. The options are: {known}."
            )
        hint = hints[key]
        if get_origin(hint) is Literal:
            allowed = get_args(hint)
            if not any(
                value == choice and type(value) is type(choice) for choice in allowed
            ):
                choices = ", ".join(repr(choice) for choice in allowed)
                raise TypeError(
                    f"The option {key!r} of {caller} has to be one "
                    f"of {choices}, not {value!r}."
                )
        elif not isinstance(value, hint):
            raise TypeError(
                f"The option {key!r} of {caller} has to be a "
                f"{hint.__name__}, not {type(value).__name__}: {value!r}."
            )
    return cast("Options", dict(options))
