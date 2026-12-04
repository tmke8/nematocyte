"""The `subprocess` launcher (`design/multirun.md`), with real processes."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pytest

import nematocyte

from .helpers import Config, empty_config_dir, write_files

SCRIPT = """
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time

import nematocyte


class OddError(Exception):
    # Cannot be unpickled: pickle calls it with one argument.
    def __init__(self, a, b):
        super().__init__(f"{a} and {b}")


class OddValue:
    def __reduce__(self):
        return (int, ("not a number",))


@dataclass
class Result:
    value: float


@dataclass
class Config:
    what: str = "ok"
    x: float = 0.0


def double(x):
    return 2 * x


def wait_for(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.01)


@nematocyte.main(Config, config_path="configs")
def main(config: Config):
    directory = nematocyte.job()["dir"]
    seen = {
        "pid": os.getpid(),
        "parent": os.getppid(),
        "leaked": os.environ.get("LEAKED"),
        "start": time.monotonic(),
    }
    os.environ["LEAKED"] = "yes"
    (directory / "started").touch()
    if config.what == "raise":
        raise OddError("odd", "even")
    if config.what == "exit":
        sys.exit(0)
    if config.what == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    if config.what == "lambda":
        return lambda: 0
    if config.what == "odd_value":
        return OddValue()
    if config.what == "result":
        return Result(1.0)
    if config.what == "pool":
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            seen["pool"] = pool.map(double, [1, 2])
    if config.what == "meet":
        # Only returns if the other job runs at the same time.
        for number in range(2):
            wait_for(directory.parent / str(number) / "started")
    if config.what == "sleep":
        time.sleep(60)
    seen["end"] = time.monotonic()
    (directory / "seen.json").write_text(json.dumps(seen))
    return (config.x - 1) ** 2


if __name__ == "__main__":
    main()
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write_files(tmp_path, {"main.py": SCRIPT, "configs/empty.yaml": ""})
    return tmp_path


def command(*args: str) -> list[str]:
    return [sys.executable, "main.py", "-m", "run.launcher=subprocess", *args]


def launch(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*command(*args), "run.output_dir=out"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )


def seen(project: Path, number: int) -> dict[str, Any]:
    return json.loads((project / "out" / str(number) / "seen.json").read_text())


def test_each_job_has_a_process_of_its_own_one_at_a_time(project: Path) -> None:
    done = launch(project, "x=1,2,3")
    assert done.returncode == 0, done.stderr
    jobs = [seen(project, number) for number in range(3)]
    assert len({job["pid"] for job in jobs}) == 3
    # They are all started by the launching process.
    assert len({job["parent"] for job in jobs}) == 1
    # Nothing that a job puts into its environment reaches the next one.
    assert [job["leaked"] for job in jobs] == [None, None, None]
    assert jobs[0]["end"] < jobs[1]["start"]
    assert jobs[1]["end"] < jobs[2]["start"]


def test_parallelism(project: Path) -> None:
    done = launch(project, "what=meet", "x=1,2", "run.launcher.parallelism=2")
    assert done.returncode == 0, done.stderr


def test_parallelism_has_to_be_positive(project: Path) -> None:
    done = launch(project, "run.launcher.parallelism=0")
    assert done.returncode == 1
    assert "run.launcher.parallelism" in done.stderr
    assert not (project / "out").exists()


def test_a_job_can_start_processes(project: Path) -> None:
    done = launch(project, "what=pool")
    assert done.returncode == 0, done.stderr
    assert seen(project, 0)["pool"] == [2, 4]


def test_failed_job_does_not_stop_the_others(project: Path) -> None:
    done = launch(project, "what=raise,exit,kill,lambda,odd_value,result,ok")
    assert done.returncode == 1
    assert "5 of 7 jobs failed: #0, #1, #2, #3, #4" in done.stderr
    # The traceback is that of the job's process.
    assert 'raise OddError("odd", "even")' in done.stderr
    assert "odd and even" in done.stderr
    assert "exit code 0 before the function returned" in done.stderr
    assert f"exit code -{int(signal.SIGKILL)} before" in done.stderr
    assert "return value cannot be sent" in done.stderr
    assert "return value of the function cannot be read" in done.stderr
    assert seen(project, 6)["leaked"] is None


def test_optuna_gets_the_return_value(project: Path) -> None:
    done = launch(
        project,
        "x=choice(1,1)",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=2",
    )
    assert done.returncode == 0, done.stderr
    assert "Best value: 0.0" in done.stderr


def test_ctrl_c_ends_the_running_job_and_starts_no_other(project: Path) -> None:
    with subprocess.Popen(
        [*command("what=sleep", "x=1,2"), "run.output_dir=out"],
        cwd=project,
        start_new_session=True,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            deadline = time.monotonic() + 30
            while not (project / "out" / "0" / "started").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            # A terminal sends the signal to all processes of the group.
            os.killpg(process.pid, signal.SIGINT)
            assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
    assert not (project / "out" / "1").exists()
    assert not (project / "out" / "0" / "seen.json").exists()


def test_function_that_cannot_be_imported_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        del config

    with pytest.raises(SystemExit):
        main(["-m", "seed=1,2", "run.launcher=subprocess"])
    err = capsys.readouterr().err
    assert "'subprocess'" in err
    assert "test_function_that_cannot_be_imported_is_an_error" in err
