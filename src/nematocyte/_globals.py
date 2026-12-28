"""The settings that hold for the whole process, whichever program runs in it."""

from dataclasses import dataclass

__all__ = ["GlobalSettings", "apply_globals", "global_settings", "set_global"]


@dataclass(frozen=True)
class GlobalSettings:
    """What `set_global` sets."""

    check_pydantic_format: bool = True


_current = GlobalSettings()


def global_settings() -> GlobalSettings:
    return _current


def apply_globals(settings: GlobalSettings) -> None:
    """Take over the settings of another process, such as the one that launched a job."""
    global _current  # noqa: PLW0603
    _current = settings


def set_global(*, check_pydantic_format: bool) -> None:
    """Change how nematocyte works in the whole process.

    Call it before a config is composed or the entry point is called. The
    jobs that nematocyte launches in other processes get the same settings.

    Args:
        check_pydantic_format: Whether it is an error if the installed
            version of pydantic describes classes in a way that nematocyte
            does not know, which is the default. `False` is for running with
            a version of pydantic that is too new for nematocyte: what
            nematocyte does not know is ignored, so a doc may be missing in
            `--help`, for example.
    """
    # The checker of the caller has seen the type; this is for code that it
    # did not see. A string such as "false" would count as true.
    if not isinstance(check_pydantic_format, bool):
        raise TypeError(
            "check_pydantic_format of nematocyte.set_global() has to be a bool, "
            f"not {type(check_pydantic_format).__name__}: {check_pydantic_format!r}."
        )
    apply_globals(GlobalSettings(check_pydantic_format=check_pydantic_format))
