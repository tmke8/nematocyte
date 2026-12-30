"""`--multirun`, sweepers and launchers (`design/multirun.md`).

None of these tests needs a SLURM cluster: the SLURM launcher is run against
a stand-in for submitit's executor.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import pickle
from typing import Any
import warnings

import cloudpickle
import optuna
import pytest
from ruamel.yaml import YAML
import submitit
from submitit.slurm import slurm

import nematocyte
from nematocyte import _globals
from nematocyte._launcher import slurm_parameters
from nematocyte._multirun import Multirun, _make_sampler
from nematocyte._run import Job, JobResult
from nematocyte._settings import QmcSampler, SubmititSlurmLauncher, TpeSampler

from .helpers import (
    Cnn,
    Config,
    Fcn,
    compose_settings,
    empty_config_dir,
    fcn,
    optuna_sweeper,
    write_files,
)


def make_main(
    config_dir: Path,
    seen: list[Config],
    result: Callable[[Config], Any] = lambda config: config.seed,
) -> nematocyte.EntryPoint:
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> Any:
        seen.append(config)
        return result(config)

    return main


def run(main: nematocyte.EntryPoint, args: list[str]) -> int:
    """Run the entry point; returns the exit code."""
    try:
        main(args)
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code
    return 0


# -- the basic sweeper and launcher ------------------------------------------


@pytest.mark.parametrize("flag", ["--multirun", "-m"])
def test_comma_separated_values(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    assert run(make_main(empty_config_dir(), seen), [flag, "seed=42,43"]) == 0
    assert [config.seed for config in seen] == [42, 43]
    err = capsys.readouterr().err
    assert "Launching 2 jobs locally" in err
    assert "#0 : seed=42" in err
    assert "#1 : seed=43" in err


def test_several_sweeps_give_the_product(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    args = ["-m", "seed=42,43", "model.hidden_dim=10", "model.num_hidden=1,2,3"]
    assert run(make_main(empty_config_dir(), seen), args) == 0
    capsys.readouterr()
    assert [(c.seed, fcn(c).num_hidden) for c in seen] == [
        (42, 1),
        (42, 2),
        (42, 3),
        (43, 1),
        (43, 2),
        (43, 3),
    ]
    assert all(fcn(c).hidden_dim == 10 for c in seen)


def test_choice_and_range(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    args = ["-m", "seed=range(1,3)", "opt.lr=choice(0.1,0.2)"]
    assert run(make_main(empty_config_dir(), seen), args) == 0
    capsys.readouterr()
    assert [(c.seed, c.opt.lr) for c in seen] == [
        (1, 0.1),
        (1, 0.2),
        (2, 0.1),
        (2, 0.2),
    ]


@pytest.mark.parametrize(
    ("args", "seeds"),
    [
        (["seed=1,2", "seed=3"], [3]),
        (["seed=3", "seed=1,2"], [1, 2]),
        (["seed=1,2", "seed=4,5,6"], [4, 5, 6]),
    ],
)
def test_key_given_twice_in_a_multirun_the_last_one_wins(
    capsys: pytest.CaptureFixture[str], args: list[str], seeds: list[int]
) -> None:
    seen: list[Config] = []
    assert run(make_main(empty_config_dir(), seen), ["-m", *args]) == 0
    capsys.readouterr()
    assert [config.seed for config in seen] == seeds


def test_added_config_applies_to_every_job(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = ["-m", "+presets/debug", "model=fcn,cnn"]
    assert run(make_main(config_dir, seen), args) == 0
    err = capsys.readouterr().err
    assert [(type(c.model), c.seed, c.opt.lr) for c in seen] == [
        (Fcn, 0, 0.1),
        (Cnn, 0, 0.1),
    ]
    assert "#0 : +presets/debug model=fcn" in err


def test_multirun_without_a_sweep_is_one_job(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Config] = []
    assert run(make_main(empty_config_dir(), seen), ["-m", "seed=5"]) == 0
    assert "Launching 1 job locally" in capsys.readouterr().err
    assert [config.seed for config in seen] == [5]


def test_interval_names_the_optuna_sweeper(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Config] = []
    assert (
        run(make_main(empty_config_dir(), seen), ["-m", "opt.lr=interval(0.1,0.2)"])
        == 1
    )
    err = capsys.readouterr().err
    assert not seen
    assert "optuna" in err
    assert "opt.lr" in err


def test_every_job_is_checked_before_the_first_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # `model.num_hidden` does not exist for `cnn`, which is the second job.
    seen: list[Config] = []
    args = ["-m", "model=fcn,cnn", "model.num_hidden=2"]
    assert run(make_main(empty_config_dir(), seen), args) == 1
    err = capsys.readouterr().err
    assert not seen
    assert "job #1" in err
    assert "'num_hidden'" in err
    assert "Cnn" in err


def test_post_init_error_is_found_before_anything_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Config] = []
    assert run(make_main(empty_config_dir(), seen), ["-m", "gpu=0,-7"]) == 1
    assert not seen
    assert "Invalid GPU index -7" in capsys.readouterr().err


_unavailable_sizes: set[int] = set()


@dataclass
class _Part:
    size: int = 1

    def __post_init__(self) -> None:
        if self.size in _unavailable_sizes:
            raise ValueError(f"size {self.size} is not available here")
        if self.size == 3:
            # Valid when the job is made, not when it runs.
            _unavailable_sizes.add(self.size)


@dataclass
class _Outer:
    part: _Part


def test_error_that_only_the_job_finds_names_the_key(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _unavailable_sizes.clear()
    seen: list[_Outer] = []

    @nematocyte.main(_Outer, config_path=empty_config_dir())
    def main(config: _Outer) -> None:
        seen.append(config)

    assert run(main, ["-m", "part.size=3"]) == 1
    assert not seen
    err = capsys.readouterr().err
    assert "Job #0 (part.size=3) failed" in err
    assert "part (_Part): size 3 is not available here" in err
    # The error is the one of the rebuilt tree, not pydantic's own.
    assert "ValidationError" not in err


def test_failed_job_does_not_stop_the_others(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[Config] = []

    def result(config: Config) -> float:
        if config.seed in (2, 4):
            raise RuntimeError(f"seed {config.seed} is unlucky")
        return 0.0

    assert run(make_main(empty_config_dir(), seen, result), ["-m", "seed=1,2,3,4"]) == 1
    assert [config.seed for config in seen] == [1, 2, 3, 4]
    err = capsys.readouterr().err
    # Every failure is listed, not only the first.
    assert "Job #1 (seed=2) failed" in err
    assert "Job #3 (seed=4) failed" in err
    assert "seed 2 is unlucky" in err
    assert "seed 4 is unlucky" in err
    assert "2 of 4 jobs failed" in err


def test_now_is_the_same_in_every_job(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    # Hydra gives every job a different value for a pattern like this one.
    args = ["-m", "seed=1,2,3", "wandb.group=${now:%M-%S.%f}"]
    assert run(make_main(empty_config_dir(), seen), args) == 0
    capsys.readouterr()
    assert len({config.wandb.group for config in seen}) == 1


def test_job_gets_a_fresh_config_object(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    assert run(make_main(empty_config_dir(), seen), ["-m", "seed=1,2"]) == 0
    capsys.readouterr()
    assert seen[0].opt is not seen[1].opt


def test_params_of_the_basic_sweeper(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_files(
        config_dir,
        {
            "run/sweeper/seeds.yaml": """\
_defaults_:
  _self_: basic

params:
  seed: 42,43
  model.num_hidden: range(1, 3)
  gpu: 0
""",
        },
    )
    seen: list[Config] = []
    args = ["-m", "run.sweeper=seeds"]
    assert run(make_main(config_dir, seen), args) == 0
    assert [(c.seed, fcn(c).num_hidden, c.gpu) for c in seen] == [
        (42, 1, 0),
        (42, 2, 0),
        (43, 1, 0),
        (43, 2, 0),
    ]
    # A key on the command line replaces the same key in `params`.
    seen.clear()
    assert (
        run(make_main(config_dir, seen), [*args, "seed=7", "model.num_hidden=5,6"]) == 0
    )
    capsys.readouterr()
    assert [(c.seed, fcn(c).num_hidden) for c in seen] == [(7, 5), (7, 6)]


def test_params_are_checked_at_the_start(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = ["-m", "run.sweeper.params={sed:'1,2'}"]
    assert run(make_main(config_dir, seen), args) == 1
    assert not seen
    assert "'sed'" in capsys.readouterr().err


def test_own_settings_cannot_be_swept(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["-m", "run.launcher=basic,slurm"]
    assert run(make_main(empty_config_dir(), []), args) == 1
    assert "cannot be swept" in capsys.readouterr().err


def test_help_with_multirun_leaves_the_sweeps_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run(
            make_main(empty_config_dir(), []), ["-m", "seed=1,2", "model=cnn", "--help"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "seed=42" in out
    assert "model=cnn" in out


# -- the SLURM launcher -------------------------------------------------------


class FakeJob:
    """Stands in for `submitit.Job`.

    As in submitit, a job with several tasks runs the submission once per
    task, `results()` returns one value per task or raises the error of the
    first task that failed, and `result()` fails for such a job.
    """

    def __init__(self, payload: bytes, num_tasks: int) -> None:
        self.payload = payload
        self.num_tasks = num_tasks

    def results(self) -> list[Any]:
        outcomes: list[tuple[Any, Exception | None]] = []
        for task in range(self.num_tasks):
            # What every task does on the compute node: unpickle the
            # submission and call it. `srun` tells a task its number.
            previous = os.environ.get("SLURM_PROCID")
            os.environ["SLURM_PROCID"] = str(task)
            try:
                function, args = pickle.loads(self.payload)  # noqa: S301
                outcomes.append((function(*args), None))
            except Exception as exc:  # noqa: BLE001
                outcomes.append((None, exc))
            finally:
                if previous is None:
                    del os.environ["SLURM_PROCID"]
                else:
                    os.environ["SLURM_PROCID"] = previous
        for _, error in outcomes:
            if error is not None:
                raise error
        return [value for value, _ in outcomes]

    def result(self) -> Any:
        values = self.results()
        assert self.num_tasks == 1, (
            "You should use `results()` if your job has subtasks."
        )
        return values[0]


class FakeExecutor:
    """Stands in for `submitit.SlurmExecutor`, which needs `srun`."""

    instances: list[FakeExecutor] = []

    def __init__(self, folder: str, max_num_timeout: int, python: str | None) -> None:
        self.folder = folder
        self.max_num_timeout = max_num_timeout
        self.python = python
        self.parameters: dict[str, Any] = {}
        self.batches: list[int] = []
        FakeExecutor.instances.append(self)

    def update_parameters(self, **kwargs: Any) -> None:
        # The real executor checks the names against `_make_sbatch_string`.
        slurm._make_sbatch_string(command="x", folder=self.folder, **kwargs)  # noqa: SLF001
        self.parameters.update(kwargs)

    def map_array(
        self, function: Callable[..., Any], *iterables: Iterable[Any]
    ) -> list[FakeJob]:
        jobs = [
            FakeJob(cloudpickle.dumps((function, args)), self.num_tasks())
            for args in zip(*iterables, strict=True)
        ]
        self.batches.append(len(jobs))
        return jobs

    def num_tasks(self) -> int:
        # As `SlurmExecutor._num_tasks`.
        nodes = self.parameters.get("nodes", 1)
        tasks_per_node = max(1, self.parameters.get("ntasks_per_node", 1))
        assert isinstance(nodes, int)
        assert isinstance(tasks_per_node, int)
        return nodes * tasks_per_node


@pytest.fixture
def fake_slurm(monkeypatch: pytest.MonkeyPatch) -> type[FakeExecutor]:
    FakeExecutor.instances = []
    monkeypatch.setattr(submitit, "SlurmExecutor", FakeExecutor)
    return FakeExecutor


def slurm_main(config_dir: Path) -> nematocyte.EntryPoint:
    # The jobs run from a pickle, so the results come back as return values.
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> Any:
        if config.seed == 13:
            raise RuntimeError("unlucky")
        return config.seed, str(nematocyte.job()["dir"])

    return main


def test_slurm_launcher_submits_one_array(
    config_dir: Path,
    tmp_path: Path,
    fake_slurm: type[FakeExecutor],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["-m", "seed=1,2,3", "run.launcher=slurm_test"]
    assert run(slurm_main(config_dir), args) == 0
    err = capsys.readouterr().err
    assert "Submitting 3 jobs to SLURM" in err

    (executor,) = fake_slurm.instances
    assert executor.batches == [3]
    # `submitit_folder` is `.submitit/%j` in the directory of the multirun.
    (start,) = (tmp_path / "outputs").glob("*/*")
    assert executor.folder == str(start / ".submitit" / "%j")
    # The settings of the launcher file, under the names that SLURM uses.
    assert executor.parameters["partition"] == "test"
    assert executor.parameters["cpus_per_task"] == 4
    assert executor.parameters["mem"] == "8GB"
    assert executor.parameters["gres"] == "gpu:1"
    assert executor.parameters["setup"] == ["source .venv/bin/activate"]
    assert executor.parameters["time"] == 60
    # The jobs ran from their pickles, each in its own numbered directory.
    assert sorted(path.name for path in start.iterdir()) == ["0", "1", "2"]
    assert (start / "2" / ".nematocyte" / "config.json").is_file()


@pytest.mark.usefixtures("fake_slurm")
def test_slurm_job_gets_the_global_settings(
    config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:  # noqa: ARG001
        checked = _globals.global_settings().check_pydantic_format
        (nematocyte.job()["dir"] / "checked").write_text(str(checked))

    results = FakeJob.results

    def results_in_a_new_process(job: FakeJob) -> list[Any]:
        # A new process starts with the default.
        nematocyte.set_global(check_pydantic_format=True)
        return results(job)

    monkeypatch.setattr(FakeJob, "results", results_in_a_new_process)
    nematocyte.set_global(check_pydantic_format=False)
    try:
        assert run(main, ["-m", "seed=1", "run.launcher=slurm_test"]) == 0
    finally:
        nematocyte.set_global(check_pydantic_format=True)
    (written,) = (tmp_path / "outputs").glob("*/*/0/checked")
    assert written.read_text() == "False"


def test_slurm_job_name_defaults_to_the_script(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["/some/where/train_model.py"])
    args = ["-m", "seed=1", "run.launcher=slurm_test"]
    assert run(slurm_main(config_dir), args) == 0
    capsys.readouterr()
    assert fake_slurm.instances[0].parameters["job_name"] == "train_model"


def test_slurm_settings_from_the_command_line(
    config_dir: Path,
    tmp_path: Path,
    fake_slurm: type[FakeExecutor],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "-m",
        "seed=1",
        "run.launcher=slurm",
        "run.launcher.name=my-job",
        "run.launcher.submitit_folder=logs/%j",
        "run.launcher.max_num_timeout=2",
        "run.launcher.additional_parameters={mail-user:me}",
        "run.output_dir=sweeps/a",
    ]
    assert run(slurm_main(config_dir), args) == 0
    capsys.readouterr()
    (executor,) = fake_slurm.instances
    assert executor.folder == "logs/%j"
    assert executor.max_num_timeout == 2
    assert executor.parameters["job_name"] == "my-job"
    assert executor.parameters["additional_parameters"] == {"mail-user": "me"}
    assert (tmp_path / "sweeps" / "a" / "0").is_dir()


def test_slurm_tasks_per_node_cannot_be_null(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # An `int`, as in Hydra: submitit computes `max(1, ntasks_per_node)`.
    del fake_slurm
    args = [
        "-m",
        "seed=1",
        "run.launcher=slurm",
        "run.launcher.tasks_per_node=null",
    ]
    assert run(slurm_main(config_dir), args) == 1
    err = capsys.readouterr().err
    assert "run.launcher.tasks_per_node=null" in err
    assert "SubmititSlurmLauncher.tasks_per_node (int)" in err


def test_slurm_failures_are_reported(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    capsys: pytest.CaptureFixture[str],
) -> None:
    del fake_slurm
    args = ["-m", "seed=1,13,2", "run.launcher=slurm_test"]
    assert run(slurm_main(config_dir), args) == 1
    err = capsys.readouterr().err
    assert "Job #1 (seed=13) failed" in err
    assert "1 of 3 jobs failed" in err


def test_slurm_job_does_not_read_the_config_files(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # What is sent to the job is the resolved tree. An edit that is made
    # while the job waits in the queue does not affect it.
    values: list[Any] = []
    original = FakeJob.results

    def results_after_edit(self: FakeJob) -> list[Any]:
        (config_dir / "good_run.yaml").write_text("seed: not-a-number\n")
        task_values = original(self)
        values.extend(task_values)
        return task_values

    monkeypatch.setattr(FakeJob, "results", results_after_edit)
    args = ["-m", "-cn", "good_run", "run.launcher=slurm_test"]
    assert run(slurm_main(config_dir), args) == 0
    capsys.readouterr()
    assert [value[0] for value in values] == [1]
    del fake_slurm


def task_main(config_dir: Path) -> nematocyte.EntryPoint:
    # Every task runs the job; the return value says which task it was.
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> Any:
        task = int(os.environ["SLURM_PROCID"])
        if config.seed == 13 and task == 1:
            raise RuntimeError("unlucky in task 1")
        return config.seed, task

    return main


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[JobResult]:
    """The results that the launcher gives the sweeper, batch after batch."""
    results: list[JobResult] = []
    original = Multirun.launch

    def launch(self: Multirun, jobs: list[Job]) -> list[JobResult]:
        batch = original(self, jobs)
        results.extend(batch)
        return batch

    monkeypatch.setattr(Multirun, "launch", launch)
    return results


def test_slurm_job_with_several_tasks_has_the_value_of_task_0(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    launched: list[JobResult],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "-m",
        "seed=1,2",
        "run.launcher=slurm_test",
        "run.launcher.nodes=2",
        "run.launcher.tasks_per_node=2",
    ]
    assert run(task_main(config_dir), args) == 0
    err = capsys.readouterr().err
    assert "failed" not in err
    (executor,) = fake_slurm.instances
    assert executor.num_tasks() == 4
    assert [(result.value, result.error) for result in launched] == [
        ((1, 0), None),
        ((2, 0), None),
    ]


def test_slurm_job_fails_when_a_task_other_than_0_fails(
    config_dir: Path,
    fake_slurm: type[FakeExecutor],
    launched: list[JobResult],
    capsys: pytest.CaptureFixture[str],
) -> None:
    del fake_slurm
    args = [
        "-m",
        "seed=1,13",
        "run.launcher=slurm_test",
        "run.launcher.tasks_per_node=2",
    ]
    assert run(task_main(config_dir), args) == 1
    err = capsys.readouterr().err
    assert "Job #1 (seed=13) failed" in err
    assert "unlucky in task 1" in err
    assert "1 of 2 jobs failed" in err
    assert launched[0].value == (1, 0)
    assert isinstance(launched[1].error, RuntimeError)


def test_slurm_parameters_match_submitit() -> None:
    # The launcher is a hand-written copy of submitit's arguments.
    launcher = SubmititSlurmLauncher(mem_gb=1.5)
    parameters = slurm_parameters(launcher, "main")
    accepted = set(inspect.signature(slurm._make_sbatch_string).parameters)  # noqa: SLF001
    assert set(parameters) <= accepted
    assert parameters["mem"] == "1536MB"
    script = slurm._make_sbatch_string(command="run", folder="f", **parameters)  # noqa: SLF001
    assert "#SBATCH --job-name=main" in script
    assert "#SBATCH --time=60" in script


def test_slurm_launcher_has_all_of_hydras_settings() -> None:
    settings = compose_settings(overrides=["run.launcher=slurm"])
    assert isinstance(settings.launcher, SubmititSlurmLauncher)
    assert len(SubmititSlurmLauncher.__dataclass_fields__) == 28


def test_launcher_file_of_the_example() -> None:
    directory = Path(__file__).parent.parent / "example" / "configs"
    settings = compose_settings(directory, ["run.launcher=slurm/dipc"])
    assert isinstance(settings.launcher, SubmititSlurmLauncher)
    parameters = slurm_parameters(settings.launcher, "main")
    assert parameters["partition"] == "general"
    assert parameters["qos"] == "regular"
    assert parameters["mem"] == "96GB"
    assert parameters["constraint"] == "a100-pcie"
    assert len(parameters["setup"]) == 3
    slurm._make_sbatch_string(command="run", folder="f", **parameters)  # noqa: SLF001


# -- the Optuna sweeper -------------------------------------------------------


def test_optuna_sweeper(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []

    def objective(config: Config) -> float:
        assert isinstance(config.model, Fcn)
        return -abs(config.opt.lr - 1e-4) - config.model.num_hidden

    args = ["-m", "run.sweeper=search", "seed=7"]
    assert run(make_main(config_dir, seen, objective), args) == 0
    err = capsys.readouterr().err
    # `n_trials: 6` in batches of `n_jobs: 3`.
    assert len(seen) == 6
    assert err.count("Launching 3 jobs locally") == 2
    for config in seen:
        assert isinstance(config.model, Fcn)
        assert 1e-5 <= config.opt.lr <= 1e-3
        assert config.model.num_hidden in (1, 2, 3)
        assert config.model.dropout_prob in (0.0, 0.1)
        # An override that is not a sweep is a fixed value for every trial.
        assert config.seed == 7
    assert "Best parameters" in err
    assert "Best value" in err

    (start,) = (tmp_path / "outputs").glob("*/*")
    results = YAML(typ="safe", pure=True).load(start / "optimization_results.yaml")
    assert results["name"] == "optuna"
    assert set(results["best_params"]) == {
        "opt.lr",
        "model.num_hidden",
        "model.dropout_prob",
    }
    # `direction: [maximize]`
    best = max(-abs(c.opt.lr - 1e-4) - fcn(c).num_hidden for c in seen)
    assert results["best_value"] == pytest.approx(best)


def test_optuna_gets_the_objective_of_task_0_of_a_slurm_job(
    config_dir: Path,
    tmp_path: Path,
    fake_slurm: type[FakeExecutor],
    launched: list[JobResult],
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> float:
        assert isinstance(config.model, Fcn)
        if os.environ["SLURM_PROCID"] != "0":
            # Larger than any objective of task 0, so it would be the best.
            return 1000.0
        return -abs(config.opt.lr - 1e-4) - config.model.num_hidden

    args = [
        "-m",
        "run.sweeper=search",
        "run.launcher=slurm_test",
        "run.launcher.tasks_per_node=4",
        "run.launcher.gpus_per_node=4",
    ]
    assert run(main, args) == 0
    err = capsys.readouterr().err
    assert "failed" not in err
    # `n_trials: 6` in batches of `n_jobs: 3`, each job with 4 tasks.
    batches = [size for executor in fake_slurm.instances for size in executor.batches]
    assert batches == [3, 3]
    assert len(launched) == 6
    assert all(result.error is None for result in launched)
    assert all(result.value < 0 for result in launched)

    (start,) = (tmp_path / "outputs").glob("*/*")
    results = YAML(typ="safe", pure=True).load(start / "optimization_results.yaml")
    best = results["best_params"]
    expected = -abs(best["opt.lr"] - 1e-4) - best["model.num_hidden"]
    assert results["best_value"] == pytest.approx(expected)


def test_optuna_search_space_from_the_command_line(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=4",
        "run.sweeper.sampler=random",
        "run.sweeper.sampler.seed=1",
        "seed=interval(1, 12)",
        "model=choice(fcn,cnn)",
        "opt.weight_decay=range(0, 1, 0.25)",
    ]
    assert run(make_main(config_dir, seen), args) == 0
    capsys.readouterr()
    assert len(seen) == 4
    for config in seen:
        # An interval between integers is an integer distribution.
        assert isinstance(config.seed, int)
        assert 1 <= config.seed <= 12
        assert config.opt.weight_decay in (0.0, 0.25, 0.5, 0.75)


def test_optuna_keys_are_checked_at_the_start(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    # `num_hidden` exists for one option of `model`, but not the selected one.
    args = ["-m", "run.sweeper=search", "model=cnn"]
    assert run(make_main(config_dir, seen), args) == 1
    assert not seen
    err = capsys.readouterr().err
    assert "model.num_hidden" in err
    assert "Cnn" in err


def test_a_key_in_a_dict_is_swept(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Config] = []
    args = [
        "-m",
        "opt.optimizer_kwargs={amsgrad:true}",
        "+opt.optimizer_kwargs.eps=1,2",
    ]
    assert run(make_main(empty_config_dir(), seen), args) == 0
    assert [config.opt.optimizer_kwargs for config in seen] == [
        {"amsgrad": True, "eps": 1},
        {"amsgrad": True, "eps": 2},
    ]
    err = capsys.readouterr().err
    assert "#0 : opt.optimizer_kwargs={amsgrad:true} +opt.optimizer_kwargs.eps=1" in err
    assert "#1 : opt.optimizer_kwargs={amsgrad:true} +opt.optimizer_kwargs.eps=2" in err


def test_optuna_sweeps_a_key_in_a_dict(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=2",
        "opt.optimizer_kwargs={amsgrad:true}",
        "+opt.optimizer_kwargs.eps=interval(1e-8, 1e-6)",
    ]
    assert run(make_main(config_dir, seen), args) == 0
    capsys.readouterr()
    assert len(seen) == 2
    for config in seen:
        kwargs = config.opt.optimizer_kwargs
        assert kwargs is not None
        assert kwargs["amsgrad"] is True
        assert 1e-8 <= kwargs["eps"] <= 1e-6


def test_optuna_checks_a_key_in_a_dict_at_the_start(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    # `opt.optimizer_kwargs` is null, so it has no key to set.
    args = [
        "-m",
        "run.sweeper=optuna",
        "+opt.optimizer_kwargs.eps=interval(1e-8, 1e-6)",
    ]
    assert run(make_main(config_dir, seen), args) == 1
    assert not seen
    err = capsys.readouterr().err
    assert "'+opt.optimizer_kwargs.eps'" in err
    assert "'opt.optimizer_kwargs' of Opt (at 'opt') is null" in err


def test_optuna_failures_and_max_failure_rate(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []

    def objective(config: Config) -> float:
        del config
        if len(seen) % 4 == 1:
            raise RuntimeError("failed trial")
        return 1.0

    base = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=8",
        "run.sweeper.n_jobs=4",
        "opt.lr=interval(0.1, 0.9)",
    ]
    # One of the four trials of a batch fails. The default tolerates none,
    # and the search stops after the batch.
    assert run(make_main(config_dir, seen, objective), base) == 1
    assert len(seen) == 4
    err = capsys.readouterr().err
    assert "max_failure_rate" in err
    assert "failed trial" in err

    seen.clear()
    tolerant = [*base, "run.sweeper.max_failure_rate=0.25"]
    assert run(make_main(config_dir, seen, objective), tolerant) == 0
    assert len(seen) == 8
    assert "Best value: 1.0" in capsys.readouterr().err


def test_optuna_without_a_completed_trial(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def objective(config: Config) -> float:
        raise RuntimeError(f"failed with {config.opt.lr}")

    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=2",
        "run.sweeper.max_failure_rate=1.0",
        "opt.lr=interval(0.1, 0.9)",
    ]
    assert run(make_main(config_dir, [], objective), args) == 0
    assert "No trial was completed" in capsys.readouterr().err


def test_optuna_with_several_directions(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=4",
        "run.sweeper.direction=[minimize,maximize]",
        "opt.lr=interval(0.1, 0.9)",
    ]
    main = make_main(
        config_dir, seen, lambda config: (config.opt.lr, 1 - config.opt.lr)
    )
    assert run(main, args) == 0
    capsys.readouterr()
    (start,) = (tmp_path / "outputs").glob("*/*")
    results = YAML(typ="safe", pure=True).load(start / "optimization_results.yaml")
    assert results["solutions"]
    assert set(results["solutions"][0]) == {"params", "values"}


def test_optuna_objective_has_to_be_a_number(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.n_trials=1",
        "opt.lr=interval(0.1, 0.9)",
    ]
    assert run(make_main(config_dir, [], lambda config: None), args) == 1  # noqa: ARG005
    assert "objective" in capsys.readouterr().err


def test_sampler_is_a_group_of_the_optuna_sweeper(config_dir: Path) -> None:
    settings = compose_settings(config_dir, ["run.sweeper=search"])
    assert optuna_sweeper(settings).sampler == TpeSampler(seed=0)
    assert optuna_sweeper(settings).direction == ["maximize"]
    assert optuna_sweeper(settings).n_trials == 6


QMC_SWEEPER = """\
_defaults_:
  _self_: optuna
  sampler: qmc

sampler:
  seed: 0
  qmc_type: halton
  scramble: true

n_trials: 9
n_jobs: 3
params:
  opt.lr: interval(0.0, 1.0)
"""


def test_qmc_sampler_in_a_sweeper_file(config_dir: Path) -> None:
    write_files(config_dir, {"run/sweeper/qmc.yaml": QMC_SWEEPER})
    sweeper = optuna_sweeper(compose_settings(config_dir, ["run.sweeper=qmc"]))
    assert sweeper.sampler == QmcSampler(seed=0, qmc_type="halton", scramble=True)


def test_qmc_sampler_draws_from_the_sequence(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_files(config_dir, {"run/sweeper/qmc.yaml": QMC_SWEEPER})
    seen: list[Config] = []
    assert run(make_main(config_dir, seen), ["-m", "run.sweeper=qmc"]) == 0
    capsys.readouterr()
    assert len(seen) == 9
    # The first trial is sampled at random. The others are the start of a
    # scrambled Halton sequence in base 2, which has one value in each eighth.
    assert sorted(int(config.opt.lr * 8) for config in seen[1:]) == list(range(8))


def test_every_field_of_the_qmc_sampler_is_an_argument_of_optunas() -> None:
    sampler = QmcSampler(
        qmc_type="halton",
        scramble=True,
        seed=0,
        warn_asynchronous_seeding=False,
        warn_independent_sampling=False,
    )
    assert None not in vars(sampler).values()
    made = _make_sampler(sampler)
    assert isinstance(made, optuna.samplers.QMCSampler)
    arguments = set(inspect.signature(optuna.samplers.QMCSampler).parameters)
    assert set(vars(sampler)) == arguments - {"independent_sampler"}


def test_qmc_type_is_checked(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Config] = []
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.sampler=qmc",
        "run.sweeper.sampler.qmc_type=hammersley",
        "opt.lr=interval(0.1, 0.9)",
    ]
    assert run(make_main(config_dir, seen), args) == 1
    assert not seen
    err = capsys.readouterr().err
    assert "run.sweeper.sampler.qmc_type" in err
    assert "QmcSampler" in err
    assert "hammersley" in err


def test_qmc_sampler_without_scipy_is_an_error_at_the_start(
    config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nematocyte._multirun.find_spec", lambda name: None)  # noqa: ARG005
    seen: list[Config] = []
    args = [
        "-m",
        "run.sweeper=optuna",
        "run.sweeper.sampler=qmc",
        "opt.lr=interval(0.1, 0.9)",
    ]
    assert run(make_main(config_dir, seen), args) == 1
    assert not seen
    err = capsys.readouterr().err
    assert "'qmc'" in err
    assert "run.sweeper.sampler" in err
    assert "scipy" in err
    assert "nematocyte[optuna]" in err


def test_sweeper_file_of_the_example() -> None:
    directory = Path(__file__).parent.parent / "example" / "configs"
    settings = compose_settings(directory, ["run.sweeper=fcn_params"])
    sweeper = optuna_sweeper(settings)
    assert sweeper.sampler == TpeSampler(warn_independent_sampling=True)
    assert sweeper.study_name == "fcn_params"
    assert (sweeper.n_trials, sweeper.n_jobs) == (25, 3)


FS_ERM = """\
_defaults_:
  _self_: optuna

study_name: erm
params:
  alg.opt.weight_decay: tag(log, interval(1.e-8, 1))
  alg.opt.lr: tag(log, interval(1.e-5, 1.e-3))
"""


def extending_sweeper(*, replace_false: bool) -> str:
    """A sweeper file that extends `fs_erm` and gives one more parameter."""
    keep = "  _replace_: false\n" if replace_false else ""
    return (
        "_defaults_:\n  _self_: fs_erm\n\nstudy_name: gdro\n"
        f"params:\n{keep}  alg.alpha: interval(0.1, 10)\n"
    )


def test_sweeper_extending_another_replaces_its_params(config_dir: Path) -> None:
    write_files(
        config_dir,
        {
            "run/sweeper/fs_erm.yaml": FS_ERM,
            "run/sweeper/fs_gdro.yaml": extending_sweeper(replace_false=False),
        },
    )
    sweeper = optuna_sweeper(compose_settings(config_dir, ["run.sweeper=fs_gdro"]))
    assert sweeper.study_name == "gdro"
    assert list(sweeper.params or {}) == ["alg.alpha"]


def test_sweeper_extending_another_adds_to_its_params_with_replace_false(
    config_dir: Path,
) -> None:
    write_files(
        config_dir,
        {
            "run/sweeper/fs_erm.yaml": FS_ERM,
            "run/sweeper/fs_gdro.yaml": extending_sweeper(replace_false=True),
        },
    )
    sweeper = optuna_sweeper(compose_settings(config_dir, ["run.sweeper=fs_gdro"]))
    assert sweeper.study_name == "gdro"
    assert list(sweeper.params or {}) == [
        "alg.opt.weight_decay",
        "alg.opt.lr",
        "alg.alpha",
    ]


def test_jobs_that_drop_the_same_value_warn_once(config_dir: Path) -> None:
    # Python shows a warning with the same text once from the same place. Each
    # job is composed with `model=fcn`, which drops `selu` from `good_run`.
    seen: list[Config] = []
    main = make_main(config_dir, seen)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        assert run(main, ["-m", "+good_run", "model=fcn", "seed=1,2,3"]) == 0
    assert len(seen) == 3
    dropped = [w for w in caught if w.category is nematocyte.DroppedValueWarning]
    assert len(dropped) == 1
    assert "model.activation=selu" in str(dropped[0].message)
    assert dropped[0].filename == __file__
