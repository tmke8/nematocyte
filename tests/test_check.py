"""The check of the entry point (`design/api.md`)."""

from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, cast

import pytest

import nematocyte

from .helpers import Config, empty_config_dir, write_files


class FixedTime(datetime):
    @classmethod
    def now(cls, tz: object = None) -> FixedTime:  # noqa: ARG003
        return cls(2026, 11, 16, 16, 49, 10)


@pytest.fixture(autouse=True)
def fixed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nematocyte._cli.datetime", FixedTime)
    monkeypatch.setattr("nematocyte._validation.datetime", FixedTime)


START = Path("outputs/2026-11-16/16-49-10")


class Recorder:
    """A check that records what it gets, and rejects a seed of 13."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, nematocyte.Job]] = []

    def __call__(self, config: Config, job: nematocyte.Job) -> None:
        self.calls.append((config.seed, job))
        if config.seed == 13:
            raise ValueError(f"seed 13 is unlucky in {job['dir']}")


def make_main(
    check: Any,
    seen: list[tuple[Path, int, str | None]] | None = None,
    *,
    options: nematocyte.Options | None = None,
) -> nematocyte.EntryPoint:
    @nematocyte.main(
        Config, config_path=empty_config_dir(), options=options, check=check
    )
    def main(config: Config) -> None:
        if seen is not None:
            seen.append(
                (nematocyte.job()["dir"], nematocyte.job()["num"], config.wandb.name)
            )

    return main


# -- a run -------------------------------------------------------------------------


def test_check_gets_the_config_and_the_job(tmp_path: Path) -> None:
    check = Recorder()
    seen: list[tuple[Path, int, str | None]] = []
    make_main(check, seen)(["seed=3", "wandb.name=${nematocyte:job.dir}"])
    directory = tmp_path / START / "0"
    # The same directory as `job()["dir"]` in the function and in the config.
    assert seen == [(directory, 0, str(directory))]
    # Once: not again when the job builds its config object from the JSON.
    assert check.calls == [(3, {"dir": directory, "num": 0, "log_level": logging.INFO})]


def test_check_gets_the_log_level(tmp_path: Path) -> None:
    check = Recorder()
    make_main(check)(["nematocyte.log=debug"])
    assert check.calls == [
        (42, {"dir": tmp_path / START / "0", "num": 0, "log_level": logging.DEBUG})
    ]


def test_job_json_is_the_job_of_the_check() -> None:
    jobs: list[nematocyte.Job] = []

    def check(config: Config, job: nematocyte.Job) -> None:
        del config
        jobs.append(job)

    make_main(check)(["nematocyte.log=warn"])
    saved = json.loads((jobs[0]["dir"] / ".nematocyte" / "job.json").read_text())
    entry = saved.pop("entry")
    # With the directory as a string; the level is the level of `logging`.
    assert jobs[0]["log_level"] == logging.WARNING
    assert saved == {**jobs[0], "dir": str(jobs[0]["dir"])}
    assert entry.endswith(":make_main.<locals>.main")


def test_check_runs_before_the_directory_of_the_job_exists(tmp_path: Path) -> None:
    exists: list[bool] = []

    def check(config: Config, job: nematocyte.Job) -> None:  # noqa: ARG001
        exists.append(job["dir"].exists())

    make_main(check)([])
    assert exists == [False]
    assert (tmp_path / START / "0").is_dir()


def test_check_of_a_flat_single_run_gets_the_start_directory(tmp_path: Path) -> None:
    check = Recorder()
    make_main(check, options=nematocyte.Options(flat_single_run=True))([])
    assert check.calls == [
        (42, {"dir": tmp_path / START, "num": 0, "log_level": logging.INFO})
    ]


def test_rejected_config_leaves_nothing_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[Path, int, str | None]] = []
    with pytest.raises(SystemExit) as info:
        make_main(Recorder(), seen)(["seed=13"])
    assert info.value.code == 1
    assert seen == []
    error = capsys.readouterr().err
    # It names the check and gives its message.
    assert "Recorder" in error
    assert f"seed 13 is unlucky in {tmp_path / START / '0'}" in error
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(
    ("exception", "shown"),
    [
        (AssertionError("too large"), "too large"),
        (AssertionError(), "AssertionError"),
        (nematocyte.ConfigError("not here"), "not here"),
        (RuntimeError("a bug"), "RuntimeError: a bug"),
    ],
)
def test_every_exception_is_a_rejection(
    exception: Exception,
    shown: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # As for a `__post_init__`.
    def check_generation(config: Config, job: nematocyte.Job) -> None:  # noqa: ARG001
        raise exception

    with pytest.raises(SystemExit):
        make_main(check_generation)([])
    error = capsys.readouterr().err
    assert "check_generation()" in error
    assert shown in error
    assert not (tmp_path / "outputs").exists()


def test_job_is_an_error_in_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    # No job is running yet; the check reads its argument.
    def check(config: Config, job: nematocyte.Job) -> None:  # noqa: ARG001
        nematocyte.job()

    with pytest.raises(SystemExit):
        make_main(check)([])
    error = capsys.readouterr().err
    assert "nematocyte.job()" in error
    assert "outside a run" in error


def test_without_a_check() -> None:
    seen: list[tuple[Path, int, str | None]] = []
    make_main(None, seen)([])
    assert len(seen) == 1


def test_the_directory_from_the_name_of_a_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The check that motivated it: the next generation looks for the data of
    # this one in `.../g{seed}`.
    def check(config: Config, job: nematocyte.Job) -> None:
        if job["dir"].name != f"g{config.seed}":
            raise ValueError(f"the output directory must be named 'g{config.seed}'")

    main = make_main(check, options=nematocyte.Options(flat_single_run=True))
    main(["seed=2", "nematocyte.output_dir=runs/g${seed}"])
    assert (tmp_path / "runs/g2/.nematocyte").is_dir()
    with pytest.raises(SystemExit):
        main(["seed=3", "nematocyte.output_dir=runs/g2"])
    assert "must be named 'g3'" in capsys.readouterr().err
    # The directory of the run that passed is kept; nothing else is made.
    assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == ["g2"]


# -- a multirun --------------------------------------------------------------------


def test_check_runs_for_each_job_of_a_multirun(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check = Recorder()
    seen: list[tuple[Path, int, str | None]] = []
    make_main(check, seen)(["-m", "nematocyte.job_subdir=s${seed}", "seed=1,2"])
    capsys.readouterr()
    start = tmp_path / START
    assert check.calls == [
        (1, {"dir": start / "s1", "num": 0, "log_level": logging.INFO}),
        (2, {"dir": start / "s2", "num": 1, "log_level": logging.INFO}),
    ]
    assert [(directory, number) for directory, number, _ in seen] == [
        (start / "s1", 0),
        (start / "s2", 1),
    ]


def test_rejected_job_of_a_multirun(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[Path, int, str | None]] = []
    with pytest.raises(SystemExit):
        make_main(Recorder(), seen)(["-m", "seed=1,13"])
    error = capsys.readouterr().err
    assert "In job #1 (seed=13)" in error
    assert "seed 13 is unlucky" in error
    # Every job is made before any runs.
    assert seen == []
    assert not (tmp_path / "outputs").exists()


# -- --cfg and --help --------------------------------------------------------------


def test_cfg_runs_the_check_with_a_stand_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check = Recorder()
    make_main(check)(["--cfg", "job"])
    assert check.calls == [
        (42, {"dir": tmp_path / START / "0", "num": 0, "log_level": logging.INFO})
    ]
    with pytest.raises(SystemExit):
        make_main(check)(["--cfg", "job", "seed=13"])
    assert "seed 13 is unlucky" in capsys.readouterr().err
    assert not (tmp_path / "outputs").exists()


def test_cfg_of_a_flat_single_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check = Recorder()
    make_main(check, options=nematocyte.Options(flat_single_run=True))(["--cfg", "job"])
    capsys.readouterr()
    assert check.calls == [
        (42, {"dir": tmp_path / START, "num": 0, "log_level": logging.INFO})
    ]


def test_help_does_not_run_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    check = Recorder()
    make_main(check)(["--help", "seed=13"])
    capsys.readouterr()
    assert check.calls == []


# -- the validator -----------------------------------------------------------------


def config_files(tmp_path: Path) -> Path:
    return write_files(
        tmp_path / "configs",
        {"good.yaml": "seed: 1\n", "bad.yaml": "seed: 13\n"},
    )


def test_validator_runs_the_check(tmp_path: Path) -> None:
    check = Recorder()
    configs = config_files(tmp_path)
    results = nematocyte.validate_configs(Config, configs, check=check)
    errors = {result.path.as_posix(): result.error for result in results}
    assert errors["good.yaml"] is None
    assert "seed 13 is unlucky" in str(errors["bad.yaml"])
    assert "Recorder" in str(errors["bad.yaml"])
    # Job 0, with the stand-in directory of a run, which is not created.
    assert sorted(check.calls, key=lambda call: call[0]) == [
        (1, {"dir": tmp_path / START / "0", "num": 0, "log_level": logging.INFO}),
        (13, {"dir": tmp_path / START / "0", "num": 0, "log_level": logging.INFO}),
    ]
    assert not (tmp_path / "outputs").exists()


def test_validator_with_flat_single_run(tmp_path: Path) -> None:
    check = Recorder()
    configs = config_files(tmp_path)
    result = nematocyte.Validator(
        Config, configs, options=nematocyte.Options(flat_single_run=True), check=check
    ).validate("good.yaml")
    assert result.ok
    assert check.calls == [
        (1, {"dir": tmp_path / START, "num": 0, "log_level": logging.INFO})
    ]


def test_validator_with_the_output_dir_as_an_override(tmp_path: Path) -> None:
    def check(config: Config, job: nematocyte.Job) -> None:
        if job["dir"].name != f"g{config.seed}":
            raise ValueError(f"the output directory must be named 'g{config.seed}'")

    configs = config_files(tmp_path)
    results = nematocyte.validate_configs(
        Config,
        configs,
        overrides=["nematocyte.output_dir=runs/g${seed}"],
        options={"flat_single_run": True},
        check=check,
    )
    assert all(result.ok for result in results)


def test_validator_of_a_flat_single_run_warns_about_job_subdir(tmp_path: Path) -> None:
    # As a single run of the program would.
    configs = write_files(
        tmp_path / "configs", {"run.yaml": "nematocyte:\n  job_subdir: first\n"}
    )
    validator = nematocyte.Validator(
        Config, configs, options=nematocyte.Options(flat_single_run=True)
    )
    with pytest.warns(nematocyte.DroppedValueWarning, match="flat_single_run"):
        assert validator.validate("run.yaml").ok


def test_validator_checks_its_options(tmp_path: Path) -> None:
    configs = config_files(tmp_path)
    options = cast("nematocyte.Options", {"flat": True})
    with pytest.raises(TypeError, match=r"'flat'.*nematocyte\.Validator\(\)"):
        nematocyte.Validator(Config, configs, options=options)
    with pytest.raises(TypeError, match="'flat'"):
        nematocyte.validate_configs(Config, configs, options=options)
