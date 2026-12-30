"""The options of the entry point: how a program wants nematocyte to behave."""

from collections.abc import Collection, Mapping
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
            it calls the function, and where the messages go. The value is a
            collection, best written as a set such as `{"stdout", "file"}`:
            `"stdout"` is standard output, and `"file"` is `run.log` in the
            directory of the job. With `"file"`, the traceback of a job that
            fails is written there too. The level is that of the setting
            `run.log`. If the collection is empty, `logging` is left alone.
            Default: empty.
    """

    existing_output_dir: Literal["number", "error"]
    flat_single_run: bool
    logging: Collection[Literal["stdout", "file"]]


def check_options(options: object, caller: str = "nematocyte.main()") -> Options:
    """Check the options given to the entry point, and return a copy.

    A collection is a `frozenset` in the copy, so that it cannot change later.

    The checker of the caller has seen the type already; this is for code
    that it did not see, such as a dict built at run time. `caller` is what
    the options were given to, for the messages.
    """
    if not isinstance(options, Mapping):
        raise TypeError(
            f"The options of {caller} have to be a dict, "
            f"nematocyte.Options, not {type(options).__name__}."
        )
    checked: dict[str, object] = dict(options)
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
            if not _is_choice(value, allowed):
                raise TypeError(
                    f"The option {key!r} of {caller} has to be one "
                    f"of {_listed(allowed)}, not {value!r}."
                )
        elif get_origin(hint) is Collection:
            (item_hint,) = get_args(hint)
            checked[key] = _checked_collection(key, value, get_args(item_hint), caller)
        elif not isinstance(value, hint):
            raise TypeError(
                f"The option {key!r} of {caller} has to be a "
                f"{hint.__name__}, not {type(value).__name__}: {value!r}."
            )
    return cast("Options", checked)


def _is_choice(value: object, allowed: tuple[object, ...]) -> bool:
    """Whether `value` is one of the values of a `Literal`."""
    return any(value == choice and type(value) is type(choice) for choice in allowed)


def _listed(choices: tuple[object, ...]) -> str:
    return ", ".join(repr(choice) for choice in choices)


def _checked_collection(
    key: str, value: object, allowed: tuple[object, ...], caller: str
) -> frozenset[object]:
    """Check an option that is a collection of the values of a `Literal`."""
    expected = (
        f"The option {key!r} of {caller} has to be a collection of "
        f"{_listed(allowed)}, such as {{{allowed[0]!r}}}"
    )
    # A string is a collection of its characters, and a dict one of its keys.
    # The only dict that is accepted is `{}`, which looks like an empty set.
    if (
        not isinstance(value, Collection)
        or isinstance(value, str | bytes)
        or (isinstance(value, Mapping) and value)
    ):
        raise TypeError(f"{expected}, not {type(value).__name__}: {value!r}.")
    for item in value:
        if not _is_choice(item, allowed):
            raise TypeError(f"{expected}. It cannot contain {item!r}.")
    return frozenset(value)
