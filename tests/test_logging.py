"""`run.log`, `job()["log_level"]` and the option `logging` (`design/logging.md`)."""

from collections.abc import Collection, Iterator
import logging
import os
from pathlib import Path
import shutil
from typing import Literal, cast

import pytest

import nematocyte
from nematocyte import ConfigError

from .helpers import Config, empty_config_dir, write_files


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    """The option `logging` changes the root logger; undo that after each test."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def run(args: list[str], config_dir: Path | None = None) -> list[int]:
    """Run the entry point; return the level that each job saw."""
    levels: list[int] = []

    @nematocyte.main(Config, config_path=config_dir or empty_config_dir())
    def main(config: Config) -> None:
        del config
        levels.append(nematocyte.job()["log_level"])

    main(args)
    return levels


@pytest.mark.parametrize(
    ("args", "level"),
    [
        ([], logging.INFO),
        (["run.log=debug"], logging.DEBUG),
        (["run.log=info"], logging.INFO),
        (["run.log=warn"], logging.WARNING),
    ],
)
def test_log_level_follows_the_setting(args: list[str], level: int) -> None:
    assert run(args) == [level]


def test_log_level_from_a_config_file(tmp_path: Path) -> None:
    directory = write_files(tmp_path / "conf", {"quiet.yaml": "run:\n  log: warn\n"})
    assert run(["--config-name", "quiet"], directory) == [logging.WARNING]


def test_log_level_in_every_job_of_a_multirun(
    capsys: pytest.CaptureFixture[str],
) -> None:
    levels = run(["-m", "run.log=debug", "seed=1,2"])
    capsys.readouterr()
    assert levels == [logging.DEBUG, logging.DEBUG]


def test_log_level_from_an_added_config_in_a_multirun(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # nematocyte's run settings of a multirun include the added configs.
    levels = run(["-m", "+presets/debug", "seed=1,2"], config_dir)
    capsys.readouterr()
    assert levels == [logging.DEBUG, logging.DEBUG]


def test_log_level_other_than_the_three_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        run(["run.log=error"])
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "run.log" in err
    assert "'debug', 'info' or 'warn'" in err


def test_help_shows_the_setting(capsys: pytest.CaptureFixture[str]) -> None:
    run(["--help"])
    out = capsys.readouterr().out
    assert "run.log=info" in out
    assert "Level of log messages" in out


def test_logging_option_writes_to_stdout_and_to_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directories: list[Path] = []

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        log = logging.getLogger("train")
        log.debug("hidden")
        log.info("epoch %d", 1)
        directories.append(nematocyte.job()["dir"])

    main([])
    captured = capsys.readouterr()
    assert "[train][INFO] - epoch 1" in captured.out
    assert "hidden" not in captured.out
    assert "epoch 1" not in captured.err
    (directory,) = directories
    assert directory.is_relative_to(tmp_path / "outputs")
    text = (directory / "run.log").read_text()
    assert "[train][INFO] - epoch 1" in text
    assert "hidden" not in text


def test_logging_option_with_the_level_of_the_setting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout"}),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").debug("details")
        logging.getLogger("train").info("progress")

    main(["run.log=debug"])
    assert "details" in capsys.readouterr().out
    main(["run.log=warn"])
    assert "progress" not in capsys.readouterr().out


def test_logging_option_without_a_file_writes_no_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout"}),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").warning("careful")

    main([])
    assert "careful" in capsys.readouterr().out
    (directory,) = tmp_path.glob("outputs/*/*/0")
    assert not (directory / "run.log").exists()


def test_logging_option_with_only_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"file"}),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").warning("careful")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    captured = capsys.readouterr()
    assert "careful" not in captured.out + captured.err
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    text = path.read_text()
    assert "[train][WARNING] - careful" in text
    assert "RuntimeError: boom" in text


@pytest.mark.parametrize(
    "options",
    [
        None,
        nematocyte.Options(logging=set()),
        nematocyte.Options(logging=()),
        nematocyte.Options(logging={}),
        nematocyte.Options(logging={"file"}) | nematocyte.Options(logging=set()),
    ],
)
def test_logging_is_left_alone_by_default(
    options: nematocyte.Options | None, tmp_path: Path
) -> None:
    root = logging.getLogger()
    before = root.level, list(root.handlers)
    during: list[tuple[int, list[logging.Handler]]] = []

    @nematocyte.main(Config, config_path=empty_config_dir(), options=options)
    def main(config: Config) -> None:
        del config
        during.append((root.level, list(root.handlers)))

    main(["run.log=debug"])
    assert during == [before]
    assert not list(tmp_path.glob("outputs/*/*/0/run.log"))


@pytest.mark.parametrize(
    "value",
    [
        # A string is a collection too, of its characters.
        "stdout",
        "",
        True,
        None,
        {"stderr"},
        {"stdout", "stderr"},
        [["stdout"]],
        # The keys alone would turn the file on.
        {"file": False},
    ],
)
def test_logging_option_with_another_value_is_an_error(value: object) -> None:
    options = cast("nematocyte.Options", {"logging": value})
    with pytest.raises(TypeError, match=r"'logging'.*'stdout', 'file'.*\{'stdout'\}"):
        nematocyte.main(Config, config_path=empty_config_dir(), options=options)


@pytest.mark.parametrize(
    "destinations", [["file"], ("file",), frozenset({"file"}), ["file", "file"]]
)
def test_logging_option_takes_any_collection(
    destinations: Collection[Literal["stdout", "file"]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging=destinations),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").info("progress")

    main([])
    assert "progress" not in capsys.readouterr().out
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    assert path.read_text().count("progress") == 1


def test_logging_option_does_not_change_after_the_decorator(tmp_path: Path) -> None:
    destinations: set[Literal["stdout", "file"]] = {"file"}

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging=destinations),
    )
    def main(config: Config) -> None:
        del config

    destinations.clear()
    main([])
    assert list(tmp_path.glob("outputs/*/*/0/run.log"))


def test_logging_option_gives_each_job_its_own_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    directories: list[Path] = []

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        logging.getLogger("train").info("seed %d", config.seed)
        directories.append(nematocyte.job()["dir"])

    main(["-m", "seed=1,2"])
    capsys.readouterr()
    first, second = (directory / "run.log" for directory in directories)
    assert "seed 1" in first.read_text()
    assert "seed 2" not in first.read_text()
    assert "seed 2" in second.read_text()


def test_further_rank_appends_to_the_same_run_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A process that PyTorch Lightning started for a further GPU runs the job
    # of rank 0, and logs into its file (`design/outputs.md`).
    for name in ("NEMATOCYTE_JOB_DIR", "RANK", "LOCAL_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)
    directories: list[Path] = []

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").info(
            "hello from rank %s", os.environ.get("LOCAL_RANK", "0")
        )
        directories.append(nematocyte.job()["dir"])

    main([])
    monkeypatch.setenv("NEMATOCYTE_JOB_DIR", str(directories[0]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    main([])
    assert directories[1] == directories[0]
    log = (directories[0] / "run.log").read_text()
    assert "hello from rank 0" in log
    assert "hello from rank 1" in log


# -- the traceback of a failed job -------------------------------------------

FAILED = "[nematocyte][ERROR] - Job failed"


@pytest.mark.parametrize("args", [[], ["run.log=warn"]])
def test_traceback_of_a_failed_job_is_in_run_log(
    args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    error = RuntimeError("boom")

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        raise error

    with pytest.raises(RuntimeError) as excinfo:
        main(args)
    assert excinfo.value is error
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    text = path.read_text()
    assert text.count(FAILED) == 1
    assert text.count("Traceback (most recent call last):") == 1
    assert "raise error" in text
    assert text.count("RuntimeError: boom") == 1
    # Python prints the traceback, so nematocyte does not.
    captured = capsys.readouterr()
    assert "Job failed" not in captured.out + captured.err


def test_traceback_is_in_the_run_log_of_the_job_that_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        if config.seed != 1:
            raise RuntimeError(f"boom {config.seed}")

    with pytest.raises(SystemExit):
        main(["-m", "seed=1,2,3"])
    assert capsys.readouterr().err.count("RuntimeError: boom 2") == 1
    (start,) = tmp_path.glob("outputs/*/*")
    assert (start / "0" / "run.log").read_text() == ""
    text = (start / "1" / "run.log").read_text()
    assert text.count(FAILED) == 1
    assert "RuntimeError: boom 2" in text
    assert "boom 3" not in text
    assert "RuntimeError: boom 3" in (start / "2" / "run.log").read_text()


@pytest.mark.parametrize("destinations", [set(), {"stdout"}])
def test_traceback_is_not_logged_without_a_file(
    destinations: set[Literal["stdout", "file"]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging=destinations),
    )
    def main(config: Config) -> None:
        del config
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    captured = capsys.readouterr()
    assert "Job failed" not in captured.out + captured.err
    assert not list(tmp_path.glob("outputs/*/*/0/run.log"))


@pytest.mark.parametrize("error", [SystemExit(3), KeyboardInterrupt()])
def test_exit_and_ctrl_c_are_not_logged(error: BaseException, tmp_path: Path) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        raise error

    with pytest.raises(type(error)):
        main([])
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    assert path.read_text() == ""


def test_traceback_is_logged_after_another_setup_of_logging(tmp_path: Path) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        logging.getLogger("train").info("before")
        # Closes the handlers of the root logger.
        logging.basicConfig(force=True)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    text = path.read_text()
    assert "[train][INFO] - before" in text
    assert FAILED in text
    assert "RuntimeError: boom" in text


def test_log_file_that_cannot_be_opened_does_not_hide_the_error() -> None:
    error = RuntimeError("boom")

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        logging.basicConfig(force=True)
        shutil.rmtree(nematocyte.job()["dir"])
        raise error

    with pytest.raises(RuntimeError) as excinfo:
        main([])
    assert excinfo.value is error


def test_traceback_of_a_further_rank_is_in_the_same_run_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("NEMATOCYTE_JOB_DIR", "RANK", "LOCAL_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)
    directories: list[Path] = []

    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        directories.append(nematocyte.job()["dir"])
        raise RuntimeError(f"boom in rank {os.environ.get('LOCAL_RANK', '0')}")

    with pytest.raises(RuntimeError, match="rank 0"):
        main([])
    monkeypatch.setenv("NEMATOCYTE_JOB_DIR", str(directories[0]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(RuntimeError, match="rank 1"):
        main([])
    assert directories[1] == directories[0]
    text = (directories[0] / "run.log").read_text()
    assert text.count(FAILED) == 2
    assert "RuntimeError: boom in rank 0" in text
    assert "RuntimeError: boom in rank 1" in text


# -- the deprecated function ---------------------------------------------------


def test_configure_logging_is_deprecated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        del config
        with pytest.warns(DeprecationWarning, match=r"Options\(logging=") as record:
            nematocyte.configure_logging()  # ty: ignore[deprecated]
        # The warning is about the line of the call.
        assert record[0].filename == __file__
        logging.getLogger("train").info("progress")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    assert "[train][INFO] - progress" in capsys.readouterr().out
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    text = path.read_text()
    assert "[train][INFO] - progress" in text
    assert "RuntimeError: boom" in text


def test_configure_logging_replaces_the_setup_of_the_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @nematocyte.main(
        Config,
        config_path=empty_config_dir(),
        options=nematocyte.Options(logging={"stdout", "file"}),
    )
    def main(config: Config) -> None:
        del config
        with pytest.warns(DeprecationWarning):
            nematocyte.configure_logging(file=False)  # ty: ignore[deprecated]
        logging.getLogger("train").info("progress")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    assert capsys.readouterr().out.count("progress") == 1
    # The file was opened for the option; after the call, nothing goes there.
    (path,) = tmp_path.glob("outputs/*/*/0/run.log")
    assert path.read_text() == ""


def test_configure_logging_outside_a_run_is_an_error() -> None:
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ConfigError, match=r"nematocyte\.configure_logging"),
    ):
        nematocyte.configure_logging()  # ty: ignore[deprecated]
