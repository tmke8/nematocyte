"""The processes for more GPUs take on the job of rank 0 (`design/outputs.md`)."""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import pytest

import nematocyte
from nematocyte._run import ENTRY_ATTRIBUTE, Job, StartDir, _create_job_dir

from .helpers import write_files

VARIABLE = "NEMATOCYTE_JOB_DIR"


@pytest.fixture(autouse=True)
def no_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test as a process outside any distributed run."""
    for name in (VARIABLE, "RANK", "LOCAL_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)


@dataclass
class Small:
    seed: int = 0
    stamp: str = ""


def configs(tmp_path: Path) -> Path:
    # Microseconds, so that a config that is composed again differs.
    return write_files(
        tmp_path / "configs", {"config.yaml": "stamp: ${now:%H-%M-%S-%f}\n"}
    )


def seen_in_job(config: Small) -> dict[str, Any]:
    return {
        "config": [config.seed, config.stamp],
        "dir": nematocyte.job()["dir"],
        "num": nematocyte.job()["num"],
        "run_config": nematocyte.run_config(),
        "overrides": nematocyte.overrides(),
        "log_level": nematocyte.job()["log_level"],
        "variable": os.environ.get(VARIABLE),
    }


def make_main(
    tmp_path: Path, seen: list[dict[str, Any]], checked: list[int] | None = None
) -> nematocyte.EntryPoint:
    def check(config: Small, job: nematocyte.Job) -> None:
        del config
        if checked is not None:
            checked.append(job["num"])

    @nematocyte.main(
        Small, config_path=configs(tmp_path), config_name="config", check=check
    )
    def main(config: Small) -> None:
        seen.append(seen_in_job(config))

    return main


def start_dirs(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "outputs").glob("*/*"))


def test_variable_is_set_while_the_function_runs(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)([])
    assert seen[0]["variable"] == str(seen[0]["dir"])
    assert Path(seen[0]["variable"]).is_absolute()
    assert VARIABLE not in os.environ


def test_variable_gets_its_earlier_value_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A job of another program, which started this one without a rank.
    monkeypatch.setenv(VARIABLE, "/somewhere/else")
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)([])
    assert seen[0]["variable"] == str(seen[0]["dir"])
    assert os.environ[VARIABLE] == "/somewhere/else"


def test_variable_is_reset_after_an_error(tmp_path: Path) -> None:
    @nematocyte.main(Small, config_path=configs(tmp_path))
    def main(config: Small) -> None:
        del config
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        main([])
    assert VARIABLE not in os.environ


def test_every_job_of_a_multirun_sets_the_variable(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)(["-m", "seed=1,2"])
    assert [s["variable"] for s in seen] == [str(s["dir"]) for s in seen]
    assert seen[0]["dir"] != seen[1]["dir"]
    assert VARIABLE not in os.environ


def test_job_json(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)(["run.log=debug"])
    info = json.loads((seen[0]["dir"] / ".nematocyte" / "job.json").read_text())
    assert info == {
        "dir": str(seen[0]["dir"]),
        "num": 0,
        "log_level": logging.DEBUG,
        "entry": f"{__name__}:make_main.<locals>.main",
    }


def test_job_json_has_the_number_of_a_named_directory(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)(["-m", "run.job_subdir=seed${seed}", "seed=1,2"])
    named = start_dirs(tmp_path)[0] / "seed2" / ".nematocyte" / "job.json"
    assert json.loads(named.read_text())["num"] == 1


def run_rank_0_then_attach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank_0_args: list[str]
) -> tuple[list[dict[str, Any]], list[int]]:
    """Run rank 0 in this process, then a process for a further GPU after it.

    The further process gets other arguments, which it has to ignore.
    """
    seen: list[dict[str, Any]] = []
    checked: list[int] = []
    main = make_main(tmp_path, seen, checked)
    main(rank_0_args)
    monkeypatch.setenv(VARIABLE, str(seen[-1]["dir"]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    main(["--multirun", "seed=7,8", "run.log=warn"])
    return seen, checked


def test_further_rank_runs_the_job_of_rank_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen, checked = run_rank_0_then_attach(
        tmp_path, monkeypatch, ["seed=3", "run.log=debug"]
    )
    rank_0, rank_1 = seen
    # The same config, with the same `${now}`, the same directory and number.
    assert rank_1["config"] == rank_0["config"] == [3, rank_0["config"][1]]
    assert rank_1["overrides"] == ["seed=3"]
    assert rank_1 == rank_0
    # Nothing was composed, checked or created again.
    assert checked == [0]
    assert len(start_dirs(tmp_path)) == 1


def test_further_rank_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    internal = seen[0]["dir"] / ".nematocyte"
    before = {path.name: path.stat().st_mtime_ns for path in internal.iterdir()}
    monkeypatch.setenv(VARIABLE, str(seen[0]["dir"]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    main([])
    after = {path.name: path.stat().st_mtime_ns for path in internal.iterdir()}
    assert after == before
    assert [path.name for path in seen[0]["dir"].iterdir()] == [".nematocyte"]
    assert seen[1]["dir"] == seen[0]["dir"]
    assert len(start_dirs(tmp_path)) == 1


def test_only_missing_files_are_written(tmp_path: Path) -> None:
    # As for a job that SLURM runs again, or the tasks of a SLURM job with
    # several tasks, which all write the files of the same job.
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main(["seed=3"])
    internal = seen[0]["dir"] / ".nematocyte"
    (internal / "job.json").unlink()
    (internal / "config.json").write_text("{}\n")
    entry = vars(main)[ENTRY_ATTRIBUTE]
    job = Job(0, ["seed=3"], json.dumps(seen[0]["run_config"]), "0")
    start = StartDir(start_dirs(tmp_path)[0], created=True)
    assert _create_job_dir(entry, job, start) == seen[0]["dir"]
    assert (internal / "config.json").read_text() == "{}\n"
    assert json.loads((internal / "job.json").read_text())["num"] == 0
    # No temporary file is left behind.
    assert sorted(path.name for path in internal.iterdir()) == [
        "config.json",
        "job.json",
        "overrides.json",
    ]


def test_further_rank_of_a_multirun_runs_its_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen, checked = run_rank_0_then_attach(tmp_path, monkeypatch, ["-m", "seed=1,2"])
    assert seen[2] == seen[1]
    assert seen[2]["num"] == 1
    assert seen[2]["overrides"] == ["seed=2"]
    assert checked == [0, 1]


def test_further_rank_with_a_flat_single_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    @nematocyte.main(
        Small,
        config_path=configs(tmp_path),
        config_name="config",
        options=nematocyte.Options(flat_single_run=True),
    )
    def main(config: Small) -> None:
        seen.append(seen_in_job(config))

    main([])
    monkeypatch.setenv(VARIABLE, str(seen[0]["dir"]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    main([])
    assert seen[1] == seen[0]
    assert seen[0]["dir"] == start_dirs(tmp_path)[0]


@pytest.mark.parametrize("rank", ["0", "", "x"])
def test_variable_without_a_further_rank_is_ignored(
    rank: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    monkeypatch.setenv(VARIABLE, str(seen[0]["dir"]))
    monkeypatch.setenv("LOCAL_RANK", rank)
    main(["seed=5"])
    assert seen[1]["config"][0] == 5
    assert seen[1]["dir"] != seen[0]["dir"]


def test_job_of_another_program_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    make_main(tmp_path, seen)([])
    monkeypatch.setenv(VARIABLE, str(seen[0]["dir"]))
    monkeypatch.setenv("LOCAL_RANK", "1")
    other: list[int] = []

    @nematocyte.main(Small, config_path=configs(tmp_path))
    def other_main(config: Small) -> None:
        other.append(config.seed)

    # Its own job, composed as without the variable; the rank is still
    # above 0 and there is no job to take on, so it warns.
    with pytest.warns(UserWarning, match="LOCAL_RANK=1"):
        other_main(["seed=9"])
    assert other == [9]
    assert len(start_dirs(tmp_path)) == 2


def attach_to(directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VARIABLE, str(directory))
    monkeypatch.setenv("LOCAL_RANK", "1")


@pytest.mark.parametrize("name", ["job.json", "config.json", "overrides.json"])
def test_missing_file_is_an_error(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    missing = seen[0]["dir"] / ".nematocyte" / name
    missing.unlink()
    attach_to(seen[0]["dir"], monkeypatch)
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 1
    error = capsys.readouterr().err
    assert str(missing) in error
    assert VARIABLE in error
    assert "Small" in error
    # It did not compose a job of its own instead.
    assert len(seen) == 1
    assert len(start_dirs(tmp_path)) == 1


def test_job_json_that_is_not_a_job_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    path = seen[0]["dir"] / ".nematocyte" / "job.json"
    path.write_text('{"num": "three"}')
    attach_to(seen[0]["dir"], monkeypatch)
    with pytest.raises(SystemExit):
        main([])
    error = capsys.readouterr().err
    assert str(path) in error
    assert VARIABLE in error


@pytest.mark.parametrize("content", ['{"seed": 3}', "[3]"])
def test_overrides_json_that_is_not_a_list_of_strings_is_an_error(
    content: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    path = seen[0]["dir"] / ".nematocyte" / "overrides.json"
    path.write_text(content)
    attach_to(seen[0]["dir"], monkeypatch)
    with pytest.raises(SystemExit):
        main([])
    error = capsys.readouterr().err
    assert str(path) in error
    assert VARIABLE in error
    assert "Small" in error
    assert len(seen) == 1


@pytest.mark.parametrize("level", ['"info"', "10.0", "true", "15", "null"])
def test_job_json_with_a_level_that_is_not_one_is_an_error(
    level: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    path = seen[0]["dir"] / ".nematocyte" / "job.json"
    info = json.loads(path.read_text())
    path.write_text(json.dumps({**info, "log_level": json.loads(level)}))
    attach_to(seen[0]["dir"], monkeypatch)
    with pytest.raises(SystemExit):
        main([])
    error = capsys.readouterr().err
    assert str(path) in error
    assert '"log_level"' in error
    assert "10, 20, 30" in error
    assert len(seen) == 1


def test_config_that_does_not_fit_the_class_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[dict[str, Any]] = []
    main = make_main(tmp_path, seen)
    main([])
    path = seen[0]["dir"] / ".nematocyte" / "config.json"
    path.write_text('{"seed": "abc", "stamp": ""}')
    attach_to(seen[0]["dir"], monkeypatch)
    with pytest.raises(SystemExit):
        main([])
    error = capsys.readouterr().err
    assert str(path) in error
    assert VARIABLE in error
    assert "Small" in error
    assert "seed" in error


@pytest.mark.parametrize("name", ["RANK", "LOCAL_RANK", "SLURM_PROCID"])
def test_further_rank_without_a_job_warns(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As under torchrun, which starts every rank itself.
    monkeypatch.setenv(name, "2")
    seen: list[dict[str, Any]] = []
    with pytest.warns(UserWarning, match=f"{name}=2") as record:
        make_main(tmp_path, seen)([])
    assert len(seen) == 1
    message = str(record[0].message)
    assert "python main.py" in message
    assert "'slurm'" in message
    # The warning points at the caller, not at nematocyte.
    assert record[0].filename == __file__


@pytest.mark.parametrize("flags", [["--cfg", "job"], ["--help"]])
def test_no_warning_for_help_and_cfg(
    flags: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
) -> None:
    monkeypatch.setenv("RANK", "1")
    make_main(tmp_path, [])(flags)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_no_warning_for_rank_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    for name in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        monkeypatch.setenv(name, "0")
    make_main(tmp_path, [])([])
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


# -- with a real process, started as PyTorch Lightning starts it ---------------

SCRIPT = """
import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass

import nematocyte


@dataclass
class Config:
    seed: int = 0
    stamp: str = ""


def check(config: Config, job: nematocyte.Job) -> None:
    with open(os.environ["CHECKED"], "a") as file:
        file.write(f"{job['num']}\\n")


@nematocyte.main(Config, config_path="configs", config_name="config", check=check)
def main(config: Config) -> None:
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    seen = {
        "config": [config.seed, config.stamp],
        "dir": str(nematocyte.job()["dir"]),
        "num": nematocyte.job()["num"],
        "run_config": nematocyte.run_config(),
        "overrides": nematocyte.overrides(),
    }
    (nematocyte.job()["dir"] / f"rank{rank}.json").write_text(json.dumps(seen))
    if rank == 0:
        # What `_SubprocessScriptLauncher._call_children_scripts` does.
        env = os.environ.copy()
        env["LOCAL_RANK"] = "1"
        command = [sys.executable, os.path.abspath(sys.argv[0]), *sys.argv[1:]]
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize(
    ("args", "jobs"),
    [
        ([], 1),
        (["seed=4"], 1),
        (["-m", "seed=1,2"], 2),
        # The main module has another name in the process of such a job.
        (["-m", "seed=1,2", "run.launcher=subprocess"], 2),
    ],
)
def test_process_started_as_lightning_does(
    args: list[str], jobs: int, tmp_path: Path
) -> None:
    configs(tmp_path)
    (tmp_path / "main.py").write_text(textwrap.dedent(SCRIPT))
    checked = tmp_path / "checked.txt"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in (VARIABLE, "RANK", "LOCAL_RANK", "SLURM_PROCID")
    }
    env["CHECKED"] = str(checked)
    subprocess.run(
        [sys.executable, "main.py", *args], cwd=tmp_path, env=env, check=True
    )
    (start,) = start_dirs(tmp_path)
    for number in range(jobs):
        directory = start / str(number)
        rank_0 = json.loads((directory / "rank0.json").read_text())
        rank_1 = json.loads((directory / "rank1.json").read_text())
        assert rank_1 == rank_0
        assert Path(rank_0["dir"]).resolve() == directory.resolve()
        assert rank_0["num"] == number
    # The check ran once for each job, in rank 0.
    assert checked.read_text().split() == [str(n) for n in range(jobs)]
