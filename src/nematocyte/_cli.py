"""The command line of the entry point: flags, overrides, and what to run."""

import argparse
from collections.abc import Callable, Sequence
from datetime import datetime
import os
from pathlib import Path
import sys
from typing import Any

from ._compose import Composer
from ._errors import ConfigError
from ._help import format_cfg, format_help
from ._interpolation import JobInfo, StartValues
from ._launcher import check_not_importing_main
from ._multirun import Multirun, run_multirun
from ._overrides import AddedConfig, Override, split_arguments
from ._run import (
    Entry,
    Job,
    StartDir,
    attached_job,
    check_job,
    check_stand_in,
    ignore_job_subdir,
    resolve_settings,
    run_attached,
    run_job,
    warn_about_rank_without_job,
)
from ._schema import RESERVED_KEY
from ._settings import LEVELS, Settings
from ._tree import Node

__all__ = ["run_cli"]


def _parser(program: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=program,
        add_help=False,
        allow_abbrev=False,
        usage="%(prog)s [--help] [--cfg {job,all}] [--config-name NAME] "
        "[--run | --multirun] [+NAME ...] [key=value ...]",
    )
    parser.add_argument("--help", "-h", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    # A single run is the default; `--run` says so explicitly, as in Hydra.
    mode.add_argument("--run", "-r", action="store_true")
    mode.add_argument("--multirun", "-m", action="store_true")
    parser.add_argument("--config-name", "-cn", default=None)
    parser.add_argument("--cfg", "-c", choices=["job", "all"], default=None)
    parser.add_argument("overrides", nargs="*")
    return parser


def _require_multirun(root: Node) -> None:
    """A launcher or a sweeper without `--multirun` is an error."""
    settings = root.children[RESERVED_KEY]
    for name in ("launcher", "sweeper"):
        node = settings.children.get(name)
        if node is not None and node.any_touched():
            raise ConfigError(
                f"'{RESERVED_KEY}.{name}' is set, but the {name} is only used "
                f"in a multirun. Add --multirun to the command; without it, "
                f"the job would run right here."
            )


def _start_dir(entry: Entry, settings: Settings) -> StartDir:
    return StartDir(
        settings.output_dir,
        existing=entry.options.get("existing_output_dir", "number"),
    )


def run_cli(
    entry: Entry, wrapper: Callable[..., Any], argv: Sequence[str] | None = None
) -> None:
    """Parse the command line and do what it asks for.

    A process that PyTorch Lightning started for a further GPU runs the job of
    rank 0 instead, and does not read the command line.
    """
    try:
        check_not_importing_main(entry.function)
        attached = attached_job(entry)
        if attached is not None:
            run_attached(entry, attached)
            return
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    program = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "program"
    args = _parser(program).parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        code = _run(entry, wrapper, args, Path(program).stem)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        code = 1
    if code:
        sys.exit(code)


def _run(
    entry: Entry, wrapper: Callable[..., Any], args: argparse.Namespace, program: str
) -> int:
    at_start = StartValues(datetime.now(), dict(os.environ))
    added, overrides = split_arguments(args.overrides)
    config_name = entry.config_name
    if args.config_name is not None:
        config_name = str(args.config_name)
    composer = Composer(entry.config_cls, entry.config_dir, Settings)

    sweeps = [override for override in overrides if override.is_sweep]
    fixed = [override for override in overrides if not override.is_sweep]
    # A single run of a program with this option has no subdirectory.
    flat = not args.multirun and entry.options.get("flat_single_run", False)

    if args.help or args.cfg is not None:
        # With --multirun, the swept values are left out: there is one config
        # per job. Without it, a sweep is the error that it always is.
        shown = fixed if args.multirun else overrides
        root = composer.compose(config_name, shown, added)
        if args.help:
            sys.stdout.write(format_help(composer, root))
            return 0
        sys.stdout.write(format_cfg(composer, root, own_settings=args.cfg == "all"))
        sys.stdout.flush()
        # The tree is printed with the interpolations as written. It is then
        # resolved, built and checked as in a normal run, to report any
        # error. The output directory is a stand-in, which is not created.
        check_stand_in(root, at_start, entry.check, flat=flat)
        return 0

    warn_about_rank_without_job()
    if args.multirun:
        return _multirun(
            entry,
            wrapper,
            composer=composer,
            config_name=config_name,
            added=added,
            fixed=fixed,
            sweeps=sweeps,
            at_start=at_start,
            program=program,
        )

    root = composer.compose(config_name, overrides, added)
    _require_multirun(root)
    if flat:
        ignore_job_subdir(root)
    settings = resolve_settings(root, at_start)
    start = _start_dir(entry, settings)
    # The directory is created before the config is resolved, since
    # `${nematocyte:job.dir}` needs its name. A config with an error
    # leaves nothing behind.
    start.create()
    try:
        config, subdir = check_job(
            root,
            at_start,
            entry.check,
            JobInfo(0, start.create, LEVELS[settings.log], flat=flat),
        )
    except ConfigError:
        start.discard()
        raise
    arguments = [a.text for a in added] + [o.text for o in overrides]
    job = Job(0, arguments, config, subdir, LEVELS[settings.log])
    run_job(entry, job, start)
    return 0


def _multirun(
    entry: Entry,
    wrapper: Callable[..., Any],
    *,
    composer: Composer,
    config_name: str | None,
    added: list[AddedConfig],
    fixed: list[Override],
    sweeps: list[Override],
    at_start: StartValues,
    program: str,
) -> int:
    for override in sweeps:
        if override.key[0] == RESERVED_KEY:
            raise ConfigError(
                f"Error in {override.text!r}:\nnematocyte's run settings cannot be swept."
            )
    # nematocyte's run settings are the same for every job. They are read
    # from the primary config, the added configs, and the overrides under the
    # reserved key.
    own = [override for override in fixed if override.key[0] == RESERVED_KEY]
    root = composer.compose(config_name, own, added)
    settings = resolve_settings(root, at_start)
    run = Multirun(
        entry=entry,
        wrapper=wrapper,
        composer=composer,
        config_name=config_name,
        added=added,
        fixed=fixed,
        sweeps={override.key: override.value for override in sweeps},
        undeclared=frozenset(o.key for o in sweeps if o.undeclared),
        settings=settings,
        at_start=at_start,
        start=_start_dir(entry, settings),
        program=program,
    )
    run.start.create()
    try:
        return run_multirun(run)
    except ConfigError:
        # The jobs that ran have written into it; one that failed to
        # compose before any ran leaves nothing behind.
        run.start.discard()
        raise
