"""Output directories (`design/outputs.md`)."""

from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Literal, cast

import pytest

import nematocyte
from nematocyte import ConfigError

from .helpers import Config, empty_config_dir, write_files


class FixedTime(datetime):
    @classmethod
    def now(cls, tz: object = None) -> FixedTime:  # noqa: ARG003
        return cls(2026, 11, 16, 16, 49, 10)


@pytest.fixture(autouse=True)
def fixed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nematocyte._cli.datetime", FixedTime)


def make_main(directories: list[Path], *, ask: bool = True) -> nematocyte.EntryPoint:
    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        if ask and config.flag:
            directories.append(nematocyte.job()["dir"])

    return main


def test_single_run_is_a_numbered_directory(tmp_path: Path) -> None:
    directories: list[Path] = []
    make_main(directories)(["flag=true"])
    expected = tmp_path / "outputs" / "2026-11-16" / "16-49-10" / "0"
    assert directories == [expected]
    assert expected.is_dir()


def test_directory_is_always_created(tmp_path: Path) -> None:
    # As in Hydra: also a run that never asks for its directory gets one,
    # with the files of nematocyte.
    make_main([])(["flag=false"])
    internal = tmp_path / "outputs/2026-11-16/16-49-10/0/.nematocyte"
    assert sorted(path.name for path in internal.iterdir()) == [
        "config.json",
        "job.json",
        "overrides.json",
    ]


def test_directory_exists_when_the_function_starts(tmp_path: Path) -> None:
    seen: list[bool] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        directory = tmp_path / "outputs/2026-11-16/16-49-10/0"
        seen.append((directory / ".nematocyte" / "config.json").is_file())

    main([])
    assert seen == [True]


def test_invalid_config_leaves_nothing_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The directory is removed again, with the parents that were made for it,
    # but not a parent that was there before.
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "earlier").mkdir()
    with pytest.raises(SystemExit):
        make_main([])(["seed=abc"])
    assert "seed" in capsys.readouterr().err
    assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["earlier"]


def test_invalid_job_of_a_multirun_leaves_nothing_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        make_main([])(["--multirun", "seed=1,abc"])
    assert "seed" in capsys.readouterr().err
    assert not (tmp_path / "outputs").exists()


def test_asking_twice_gives_the_same_directory() -> None:
    directories: list[Path] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        directories.append(nematocyte.job()["dir"])
        (nematocyte.job()["dir"] / "checkpoints").mkdir()
        directories.append(nematocyte.job()["dir"])

    main([])
    assert directories[0] == directories[1]
    assert (directories[0] / "checkpoints").is_dir()


def test_what_nematocyte_writes(tmp_path: Path) -> None:
    make_main([])(["flag=true", "model=cnn", "wandb.group=${now:%Y}-${seed}"])
    internal = tmp_path / "outputs/2026-11-16/16-49-10/0/.nematocyte"
    assert sorted(path.name for path in internal.iterdir()) == [
        "config.json",
        "job.json",
        "overrides.json",
    ]
    config = json.loads((internal / "config.json").read_text())
    # The resolved config, as `to_dict` gives it, with `_option_` for the groups.
    assert config == nematocyte.to_dict(
        nematocyte.compose(
            Config, overrides=["flag=true", "model=cnn", "wandb.group=2026-42"]
        )
    )
    assert config["model"]["_option_"] == "cnn"
    assert config["wandb"]["group"] == "2026-42"
    assert json.loads((internal / "overrides.json").read_text()) == [
        "flag=true",
        "model=cnn",
        "wandb.group=${now:%Y}-${seed}",
    ]
    # There is no log file.
    assert [path.name for path in internal.parent.iterdir()] == [".nematocyte"]


def test_saved_overrides_include_the_added_configs(
    tmp_path: Path, config_dir: Path
) -> None:
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:  # noqa: ARG001
        nematocyte.job()

    main(["flag=true", "+presets/debug"])
    internal = tmp_path / "outputs/2026-11-16/16-49-10/0/.nematocyte"
    assert json.loads((internal / "overrides.json").read_text()) == [
        "+presets/debug",
        "flag=true",
    ]
    assert json.loads((internal / "config.json").read_text())["seed"] == 0


def test_job_outside_a_run_is_an_error() -> None:
    nematocyte.compose(Config)
    with pytest.raises(ConfigError, match=r"nematocyte\.job\(\).*outside a run"):
        nematocyte.job()


def test_job_is_gone_after_the_run() -> None:
    make_main([])(["flag=true"])
    with pytest.raises(ConfigError):
        nematocyte.job()


def test_job_gives_the_directory_the_number_and_the_level(tmp_path: Path) -> None:
    jobs: list[nematocyte.Job] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        jobs.append(nematocyte.job())

    main(["nematocyte.log=debug"])
    directory = tmp_path / "outputs/2026-11-16/16-49-10/0"
    assert jobs == [{"dir": directory, "num": 0, "log_level": logging.DEBUG}]
    # The same as `job.json`, with the directory as a string.
    saved = json.loads((directory / ".nematocyte/job.json").read_text())
    assert saved == {**jobs[0], "dir": str(directory), "entry": saved["entry"]}


def test_job_is_a_new_dict_on_every_call() -> None:
    numbers: list[int] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        nematocyte.job()["num"] = 5
        numbers.append(nematocyte.job()["num"])

    main([])
    assert numbers == [0]


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("job_dir", "dir"),
        ("output_dir", "dir"),
        ("job_num", "num"),
        ("log_level", "log_level"),
    ],
)
def test_old_functions_are_deprecated(
    name: str,
    key: Literal["dir", "num", "log_level"],
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[object] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        old = getattr(nematocyte, name)
        with pytest.warns(
            DeprecationWarning,
            match=rf'nematocyte\.{name}\(\).*nematocyte\.job\(\)\["{key}"\]',
        ):
            seen.append(old())
        seen.append(nematocyte.job()[key])

    main(["-m", "seed=1,2", "nematocyte.log=debug"])
    capsys.readouterr()
    assert seen[0] == seen[1]
    assert seen[2] == seen[3]
    if key == "log_level":
        assert seen[0] == logging.DEBUG
    else:
        assert seen[0] != seen[2]


@pytest.mark.parametrize("name", ["job_dir", "output_dir", "job_num", "log_level"])
def test_old_functions_outside_a_run_are_an_error(name: str) -> None:
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ConfigError, match=rf"nematocyte\.{name}\(\).*outside a run"),
    ):
        getattr(nematocyte, name)()


def test_working_directory_is_not_changed(tmp_path: Path) -> None:
    make_main([])(["flag=true"])
    assert Path.cwd() == tmp_path


def test_setting_with_interpolations(tmp_path: Path) -> None:
    directories: list[Path] = []
    make_main(directories)(
        [
            "flag=true",
            "nematocyte.output_dir=runs/${wandb.group}/${now:%H-%M-%S}",
            "wandb.group=exp1",
        ]
    )
    assert directories == [tmp_path / "runs" / "exp1" / "16-49-10" / "0"]


def record_groups(groups: list[str | None]) -> nematocyte.EntryPoint:
    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        groups.append(config.wandb.group)
        groups.append(str(nematocyte.job()["dir"].parent.relative_to(Path.cwd())))

    return main


def test_reference_to_the_default_directory(tmp_path: Path) -> None:
    # The default of the setting is resolved, so a reference to it gets the
    # directory of the program start, at the same time as the directory.
    groups: list[str | None] = []
    record_groups(groups)(["wandb.group=${nematocyte.output_dir}"])
    assert groups == ["outputs/2026-11-16/16-49-10", "outputs/2026-11-16/16-49-10"]
    assert (tmp_path / "outputs" / "2026-11-16" / "16-49-10" / "0").is_dir()


def test_reference_to_the_default_directory_in_a_multirun(
    capsys: pytest.CaptureFixture[str],
) -> None:
    groups: list[str | None] = []
    record_groups(groups)(["-m", "wandb.group=${nematocyte.output_dir}", "seed=1,2"])
    capsys.readouterr()
    assert groups == ["outputs/2026-11-16/16-49-10"] * 4


def test_reference_to_the_default_directory_lacks_the_number(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # As documented: the setting is what was asked for, not the directory
    # that was created; `${nematocyte:job_dir}` is that.
    record_groups([])([])
    groups: list[str | None] = []
    record_groups(groups)(["wandb.group=${nematocyte.output_dir}"])
    capsys.readouterr()
    assert groups == ["outputs/2026-11-16/16-49-10", "outputs/2026-11-16/16-49-10-2"]


def test_directory_cannot_be_null(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        make_main([])(["nematocyte.output_dir=null"])
    err = capsys.readouterr().err
    assert "nematocyte.output_dir" in err
    assert "override" in err


def test_directory_is_never_shared(tmp_path: Path) -> None:
    # Two starts in the same second.
    directories: list[Path] = []
    for _ in range(3):
        make_main(directories)(["flag=true"])
    day = tmp_path / "outputs" / "2026-11-16"
    assert directories == [
        day / "16-49-10" / "0",
        day / "16-49-10-2" / "0",
        day / "16-49-10-3" / "0",
    ]


def test_help_and_cfg_create_no_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_main([])(["--help"])
    make_main([])(["--cfg", "job"])
    capsys.readouterr()
    assert not (tmp_path / "outputs").exists()


def test_multirun_has_one_directory_per_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        if config.seed != 2:
            directories.append(nematocyte.job()["dir"])

    main(["--multirun", "seed=1,2,3"])
    capsys.readouterr()
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert directories == [start / "0", start / "2"]
    # Every job gets a directory, also one that does not ask for it.
    assert sorted(path.name for path in start.iterdir()) == ["0", "1", "2"]
    overrides = json.loads((start / "2/.nematocyte/overrides.json").read_text())
    # The overrides of the job include its values of the sweep.
    assert overrides == ["seed=3"]
    config = json.loads((start / "2/.nematocyte/config.json").read_text())
    assert config["seed"] == 3


def test_multirun_directory_is_created_at_the_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[list[str]] = []
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        seen.append(sorted(path.name for path in start.iterdir()))

    main(["--multirun", "seed=1,2"])
    capsys.readouterr()
    # The directory of a job is created when the job starts.
    assert seen == [["0"], ["0", "1"]]


def test_single_run_and_multirun_share_the_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []
    make_main(directories)(["flag=true"])
    make_main(directories)(["--multirun", "flag=true", "seed=1,2"])
    capsys.readouterr()
    day = tmp_path / "outputs" / "2026-11-16"
    assert directories == [
        day / "16-49-10" / "0",
        day / "16-49-10-2" / "0",
        day / "16-49-10-2" / "1",
    ]
    # Every run is at the same depth.
    assert len(list(tmp_path.glob("outputs/*/*/*/.nematocyte"))) == 3


def test_job_num_of_a_single_run() -> None:
    numbers: list[int] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        numbers.append(nematocyte.job()["num"])

    main([])
    assert numbers == [0]


def test_job_num_is_the_name_of_the_directory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[int, int, str]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        seen.append(
            (config.seed, nematocyte.job()["num"], nematocyte.job()["dir"].name)
        )

    main(["--multirun", "seed=1,2,3"])
    capsys.readouterr()
    assert seen == [(1, 0, "0"), (2, 1, "1"), (3, 2, "2")]


# -- the option existing_output_dir ---------------------------------------------


def make_strict_main(
    directories: list[Path], *, ask: bool = True
) -> nematocyte.EntryPoint:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(existing_output_dir="error"),
    )
    def main(config: Config) -> None:
        if ask:
            directories.append(nematocyte.job()["dir"])
        directories.append(Path("called"))
        del config

    return main


def test_existing_directory_is_an_error_with_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []
    make_strict_main(directories)([])
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert directories == [start / "0", Path("called")]
    # A second start in the same second: the function is not called.
    with pytest.raises(SystemExit) as exc:
        make_strict_main(directories)([])
    assert exc.value.code == 1
    assert directories == [start / "0", Path("called")]
    err = capsys.readouterr().err
    assert str(start) in err
    assert "nematocyte.output_dir" in err
    assert "existing_output_dir" in err
    assert not (start.parent / "16-49-10-2").exists()


def test_existing_directory_that_was_set_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "runs" / "exp1").mkdir(parents=True)
    directories: list[Path] = []
    with pytest.raises(SystemExit):
        make_strict_main(directories)(
            ["nematocyte.output_dir=runs/${wandb.group}", "wandb.group=exp1"]
        )
    # The error names the resolved directory.
    assert str(tmp_path / "runs" / "exp1") in capsys.readouterr().err
    assert directories == []
    make_strict_main(directories)(["nematocyte.output_dir=runs/exp2"])
    assert directories == [tmp_path / "runs" / "exp2" / "0", Path("called")]


def test_directory_is_created_with_the_option(tmp_path: Path) -> None:
    make_strict_main([], ask=False)([])
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [path.name for path in start.iterdir()] == ["0"]


def test_invalid_config_creates_no_directory_with_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        make_strict_main([])(["seed=abc"])
    capsys.readouterr()
    assert not (tmp_path / "outputs").exists()


def test_help_and_cfg_create_no_directory_with_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_strict_main([])(["--help"])
    make_strict_main([])(["--cfg", "job"])
    capsys.readouterr()
    assert not (tmp_path / "outputs").exists()


def test_multirun_with_existing_directory_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    start.mkdir(parents=True)
    directories: list[Path] = []
    with pytest.raises(SystemExit):
        make_strict_main(directories)(["--multirun", "seed=1,2"])
    assert str(start) in capsys.readouterr().err
    assert directories == []
    assert list(start.iterdir()) == []


def test_multirun_with_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []
    make_strict_main(directories)(["--multirun", "seed=1,2"])
    capsys.readouterr()
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [d for d in directories if d != Path("called")] == [
        start / "0",
        start / "1",
    ]


def test_unknown_option_is_an_error() -> None:
    options = cast("nematocyte.Options", {"reserve_output_dir": True})
    with pytest.raises(TypeError, match="'reserve_output_dir'.*'existing_output_dir'"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


def test_option_of_the_wrong_type_is_an_error() -> None:
    options = cast("nematocyte.Options", {"existing_output_dir": True})
    with pytest.raises(TypeError, match="'existing_output_dir'.*'number', 'error'"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


def test_option_with_an_unknown_value_is_an_error() -> None:
    options = cast("nematocyte.Options", {"existing_output_dir": "reuse"})
    with pytest.raises(TypeError, match="'existing_output_dir'.*'reuse'"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


def test_number_is_the_default_of_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []
    for _ in range(2):

        @nematocyte.main(
            Config,
            config_path=empty_config_dir(),
            options=nematocyte.Options(existing_output_dir="number"),
        )
        def main(config: Config) -> None:  # noqa: ARG001
            directories.append(nematocyte.job()["dir"])

        main([])
    capsys.readouterr()
    day = tmp_path / "outputs" / "2026-11-16"
    assert directories == [day / "16-49-10" / "0", day / "16-49-10-2" / "0"]


def test_options_are_not_a_dict() -> None:
    options = cast("Any", [1])
    with pytest.raises(TypeError, match="dict"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


# -- the option flat_single_run -------------------------------------------------


def run_flat(
    args: list[str], configs: Path | None = None, config_name: str | None = None
) -> list[tuple[Path, str | None]]:
    """Run a program with `flat_single_run`; return its job dirs and `wandb.name`."""
    seen: list[tuple[Path, str | None]] = []

    @nematocyte.main(
        Config,
        config_path=configs if configs is not None else empty_config_dir(),
        config_name=config_name,
        options=nematocyte.Options(flat_single_run=True),
    )
    def main(config: Config) -> None:
        seen.append((nematocyte.job()["dir"], config.wandb.name))

    main(args)
    return seen


@pytest.mark.parametrize("flags", [[], ["--run"], ["-r"]])
def test_flat_single_run_has_no_subdirectory(flags: list[str], tmp_path: Path) -> None:
    seen = run_flat([*flags, "wandb.name=${nematocyte:job_dir}"])
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    # The function and the config see the same directory.
    assert seen == [(start, str(start))]
    assert [path.name for path in start.iterdir()] == [".nematocyte"]
    assert sorted(path.name for path in (start / ".nematocyte").iterdir()) == [
        "config.json",
        "job.json",
        "overrides.json",
    ]


def test_flat_single_run_is_job_0() -> None:
    numbers: list[int] = []

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(flat_single_run=True),
    )
    def main(config: Config) -> None:  # noqa: ARG001
        numbers.append(nematocyte.job()["num"])

    main([])
    assert numbers == [0]


def test_flat_single_run_gets_a_number(tmp_path: Path) -> None:
    seen = run_flat([]) + run_flat([])
    day = tmp_path / "outputs" / "2026-11-16"
    assert [directory for directory, _ in seen] == [
        day / "16-49-10",
        day / "16-49-10-2",
    ]


def test_flat_single_run_with_an_error_leaves_nothing_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_flat(["seed=abc"])
    assert "seed" in capsys.readouterr().err
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("sweep", ["seed=1", "seed=1,2"])
def test_flat_single_run_keeps_the_subdirectories_of_a_multirun(
    sweep: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Also a multirun with a single job.
    seen = run_flat(["-m", sweep])
    capsys.readouterr()
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [directory for directory, _ in seen] == [
        start / str(number) for number in range(len(seen))
    ]


def test_flat_single_run_allows_job_subdir_in_a_multirun(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = run_flat(["-m", "nematocyte.job_subdir=s${seed}", "seed=1,2"])
    capsys.readouterr()
    assert [directory.name for directory, _ in seen] == ["s1", "s2"]


@pytest.mark.parametrize("value", ["first", "null", "${nematocyte:job_num}", "a/b"])
def test_job_subdir_in_a_flat_single_run_is_ignored_with_a_warning(
    value: str, tmp_path: Path
) -> None:
    # Ignored without being resolved: also a name that would be an error.
    override = f"nematocyte.job_subdir={value}"
    with pytest.warns(nematocyte.DroppedValueWarning) as record:
        seen = run_flat([override])
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [directory for directory, _ in seen] == [start]
    [warning] = record
    message = str(warning.message)
    assert "nematocyte.job_subdir" in message
    assert override in message
    assert "flat_single_run" in message
    assert "--multirun" in message
    # It points at the caller, not at nematocyte.
    assert warning.filename == __file__


def test_job_subdir_from_a_file_in_a_flat_single_run_is_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = write_files(
        tmp_path / "configs", {"run.yaml": "nematocyte:\n  job_subdir: first\n"}
    )
    with pytest.warns(nematocyte.DroppedValueWarning, match="run.yaml") as record:
        seen = run_flat([], configs, "run")
    assert "nematocyte.job_subdir" in str(record[0].message)
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [directory for directory, _ in seen] == [start]
    # With --multirun, the same file names the directories, without a warning.
    seen = run_flat(["-m", "seed=1"], configs, "run")
    capsys.readouterr()
    assert [directory.name for directory, _ in seen] == ["first"]


def test_cfg_of_a_flat_single_run_warns_about_job_subdir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.warns(nematocyte.DroppedValueWarning, match="flat_single_run"):
        run_flat(["--cfg", "job", "nematocyte.job_subdir=first"])
    # With --multirun, --cfg shows the config of the jobs, which can set it.
    run_flat(["-m", "--cfg", "job", "nematocyte.job_subdir=first"])
    run_flat(["--run", "--cfg", "job"])
    capsys.readouterr()
    assert not (tmp_path / "outputs").exists()


def test_flat_single_run_is_off_by_default(tmp_path: Path) -> None:
    directories: list[Path] = []
    make_main(directories)(["flag=true"])
    assert directories == [tmp_path / "outputs/2026-11-16/16-49-10/0"]


def test_flat_single_run_has_to_be_a_bool() -> None:
    options = cast("nematocyte.Options", {"flat_single_run": "yes"})
    with pytest.raises(TypeError, match="'flat_single_run'.*bool"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


# -- nematocyte.job_subdir ------------------------------------------------------


def names_of_jobs(args: list[str]) -> list[str]:
    """Run a program; return the names of the directories of its jobs."""
    names: list[str] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:  # noqa: ARG001
        names.append(nematocyte.job()["dir"].name)

    main(args)
    return names


def test_job_subdir_of_a_single_run(tmp_path: Path) -> None:
    assert names_of_jobs(["nematocyte.job_subdir=first"]) == ["first"]
    assert (tmp_path / "outputs/2026-11-16/16-49-10/first/.nematocyte").is_dir()


def test_job_subdir_refers_to_the_values_of_each_job(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["-m", "nematocyte.job_subdir=${nematocyte:job_num}-s${seed}", "seed=1,2"]
    assert names_of_jobs(args) == ["0-s1", "1-s2"]
    capsys.readouterr()


def test_job_subdir_is_always_text(capsys: pytest.CaptureFixture[str]) -> None:
    # A single interpolation of an int still gives a name.
    assert names_of_jobs(["-m", "nematocyte.job_subdir=${seed}", "seed=1,2"]) == [
        "1",
        "2",
    ]
    assert names_of_jobs(["nematocyte.job_subdir=${nematocyte:job_num}"]) == ["0"]
    capsys.readouterr()


def test_reference_to_the_default_job_subdir(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The default of the setting is resolved for each job, so a reference
    # to it gets the name of the job's directory.
    groups: list[str | None] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        groups.append(config.wandb.group)
        groups.append(nematocyte.job()["dir"].name)

    main(["-m", "wandb.group=${nematocyte.job_subdir}", "seed=1,2"])
    capsys.readouterr()
    assert groups == ["0", "0", "1", "1"]


def test_reference_to_job_subdir_in_compose_is_an_error() -> None:
    with pytest.raises(nematocyte.ConfigError, match="nematocyte.job_subdir"):
        nematocyte.compose(Config, overrides=["wandb.group=${nematocyte.job_subdir}"])


@pytest.mark.parametrize("multirun", [False, True])
def test_job_subdir_cannot_be_null(
    multirun: bool,  # noqa: FBT001
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["nematocyte.job_subdir=null"]
    with pytest.raises(SystemExit):
        names_of_jobs(["-m", *args, "seed=1,2"] if multirun else args)
    err = capsys.readouterr().err
    assert "nematocyte.job_subdir" in err
    assert "override" in err
    assert not (tmp_path / "outputs").exists()


def test_job_subdir_from_a_config_file(tmp_path: Path) -> None:
    configs = write_files(
        tmp_path / "configs",
        {"run.yaml": "nematocyte:\n  job_subdir: seed${seed}\nseed: 3\n"},
    )
    names: list[str] = []

    @nematocyte.main(Config, config_path=configs, config_name="run")
    def main(config: Config) -> None:  # noqa: ARG001
        names.append(nematocyte.job()["dir"].name)

    main([])
    assert names == ["seed3"]


def test_error_in_job_subdir_names_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = write_files(
        tmp_path / "configs", {"run.yaml": "nematocyte:\n  job_subdir: a/${seed}\n"}
    )

    @nematocyte.main(Config, config_path=configs, config_name="run")
    def main(config: Config) -> None:  # noqa: ARG001
        pass

    with pytest.raises(SystemExit):
        main([])
    err = capsys.readouterr().err
    assert "nematocyte.job_subdir" in err
    assert "run.yaml" in err
    assert "'a/42'" in err


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("a/b", "'/'"),
        (".hidden", "starts with '.'"),
        ("..", "starts with '.'"),
        ("''", "empty"),
        ("${wandb.name}", "empty"),
    ],
)
def test_job_subdir_has_to_be_a_single_name(
    value: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        names_of_jobs([f"nematocyte.job_subdir={value}", "wandb.name=''"])
    err = capsys.readouterr().err
    assert "nematocyte.job_subdir" in err
    assert message in err
    assert not (tmp_path / "outputs").exists()


def test_job_subdir_takes_an_int_as_text() -> None:
    assert names_of_jobs(["nematocyte.job_subdir=5"]) == ["5"]


def test_job_subdir_has_to_be_a_string(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        names_of_jobs(["nematocyte.job_subdir=1.5"])
    err = capsys.readouterr().err
    assert "job_subdir" in err
    assert "string" in err


def test_job_subdir_cannot_refer_to_the_job_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        names_of_jobs(["nematocyte.job_subdir=x${nematocyte:job_dir}"])
    err = capsys.readouterr().err
    assert "nematocyte.job_subdir" in err
    assert "${nematocyte:job_dir}" in err
    assert not (tmp_path / "outputs").exists()


def test_jobs_with_the_same_directory_are_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    names: list[str] = []
    with pytest.raises(SystemExit):
        names = names_of_jobs(
            ["-m", "nematocyte.job_subdir=lr${opt.lr}", "seed=1,2", "opt.lr=0.1,0.2"]
        )
    err = capsys.readouterr().err
    # Both jobs, the name, and the setting; nothing has run.
    assert "#0 (seed=1 opt.lr=0.1)" in err
    assert "#2 (seed=2 opt.lr=0.1)" in err
    assert "'lr0.1'" in err
    assert "nematocyte.job_subdir" in err
    assert "override 'nematocyte.job_subdir=lr${opt.lr}'" in err
    assert names == []
    assert not (tmp_path / "outputs").exists()


def test_optuna_trials_with_the_same_directory_are_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    names: list[str] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> float:  # noqa: ARG001
        names.append(nematocyte.job()["dir"].name)
        return 0.0

    with pytest.raises(SystemExit):
        main(
            [
                "-m",
                "nematocyte.sweeper=optuna",
                "nematocyte.sweeper.n_trials=2",
                "nematocyte.sweeper.n_jobs=1",
                "nematocyte.job_subdir=same",
                "opt.lr=interval(1e-5, 1e-3)",
            ]
        )
    # The first trial ran; the second one stops the search before it runs.
    assert names == ["same"]
    err = capsys.readouterr().err
    assert "#0" in err
    assert "#1" in err
    assert "'same'" in err
    start = tmp_path / "outputs" / "2026-11-16" / "16-49-10"
    assert [path.name for path in start.iterdir()] == ["same"]


def test_help_shows_job_subdir(capsys: pytest.CaptureFixture[str]) -> None:
    make_main([])(["--cfg", "all"])
    assert "job_subdir" in capsys.readouterr().out
