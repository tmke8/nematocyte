"""`nematocyte.overrides()`, the overrides of the current job (`design/api.md`)."""

import json
from pathlib import Path

import pytest

import nematocyte
from nematocyte import ConfigError

from .helpers import Config


def run(config_dir: Path, args: list[str]) -> list[tuple[list[str], Config, list[str]]]:
    """Run a program; for each job, `overrides()`, the config and the saved file."""
    seen: list[tuple[list[str], Config, list[str]]] = []

    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:
        path = nematocyte.job()["dir"] / ".nematocyte" / "overrides.json"
        seen.append((nematocyte.overrides(), config, json.loads(path.read_text())))

    main(args)
    return seen


def test_overrides_of_a_single_run(config_dir: Path) -> None:
    # The added configs come first, and a repeated key keeps its last value.
    args = ["seed=1", "model=cnn", "+presets/debug", "seed=2"]
    ((overrides, _, saved),) = run(config_dir, args)
    assert overrides == ["+presets/debug", "model=cnn", "seed=2"]
    assert saved == overrides


def test_no_overrides(config_dir: Path) -> None:
    ((overrides, _, _),) = run(config_dir, [])
    assert overrides == []


def test_overrides_of_a_multirun_include_the_values_of_the_sweep(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = run(config_dir, ["-m", "seed=1,2", "model=cnn", "run.launcher=basic"])
    capsys.readouterr()
    assert [overrides for overrides, _, _ in seen] == [
        ["model=cnn", "seed=1"],
        ["model=cnn", "seed=2"],
    ]


@pytest.mark.parametrize("setting", ["run.log=debug", " run.log = debug"])
def test_run_settings_are_left_out(config_dir: Path, setting: str) -> None:
    ((overrides, _, saved),) = run(config_dir, [setting, "seed=1"])
    assert overrides == ["seed=1"]
    # The file is the complete record.
    assert saved == [setting, "seed=1"]


def test_added_config_with_a_name_like_a_run_setting_is_kept(config_dir: Path) -> None:
    (config_dir / "run.small.yaml").write_text("seed: 5\n")
    ((overrides, config, _),) = run(config_dir, ["+run.small"])
    assert overrides == ["+run.small"]
    assert config.seed == 5


def test_job_of_a_multirun_can_be_repeated(
    config_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["-m", "seed=1,2", "wandb.group='a,b','true'", "run.launcher=basic"]
    seen = run(config_dir, args)
    capsys.readouterr()
    assert len(seen) == 4
    for overrides, config, _ in seen:
        # As a single run, which does not take `run.launcher`, and in `compose`.
        ((again, repeated, _),) = run(config_dir, overrides)
        assert again == overrides
        assert repeated == config
        assert nematocyte.compose(Config, config_dir, overrides=overrides) == config


def test_overrides_are_a_copy(config_dir: Path) -> None:
    seen: list[list[str]] = []

    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:  # noqa: ARG001
        nematocyte.overrides().append("seed=2")
        seen.append(nematocyte.overrides())

    main(["seed=1"])
    assert seen == [["seed=1"]]


def test_compose_does_not_change_the_overrides_of_the_job(config_dir: Path) -> None:
    seen: list[list[str]] = []

    @nematocyte.main(Config, config_path=config_dir)
    def main(config: Config) -> None:  # noqa: ARG001
        nematocyte.compose(Config, config_dir, overrides=["seed=2"])
        seen.append(nematocyte.overrides())

    main(["seed=1"])
    assert seen == [["seed=1"]]


def test_overrides_outside_a_run_is_an_error() -> None:
    nematocyte.compose(Config, overrides=["seed=1"])
    with pytest.raises(
        ConfigError, match=r"nematocyte\.overrides\(\) was called outside a run"
    ):
        nematocyte.overrides()
