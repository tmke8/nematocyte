"""`${...}` in config values (`design/interpolation.md`)."""

from dataclasses import dataclass, field
from datetime import datetime
import logging
from pathlib import Path
from typing import Annotated

from pydantic import Discriminator, Tag
import pytest

import nematocyte
from nematocyte import ConfigError
from nematocyte._interpolation import resolve

from .helpers import Config, compose_tree, empty_config_dir, write_files


@dataclass(kw_only=True)
class Small:
    default_res: int = 28


@dataclass(kw_only=True)
class Large:
    default_res: int = 224


@dataclass
class Model:
    hidden_dim: int = 1
    name: str = "model"


@dataclass(kw_only=True)
class Root:
    dm: Annotated[
        Annotated[Small, Tag("small")] | Annotated[Large, Tag("large")],
        Discriminator(nematocyte.pick),
    ] = field(default_factory=Small)
    model: Model = field(default_factory=Model)
    seed: int = 42
    lr: float = 5e-05
    tag: str | None = None
    tags: list[str] | None = None
    extra: dict[str, int | str] | None = None


def test_reference_keeps_the_type_of_its_target() -> None:
    config = nematocyte.compose(
        Root, overrides=["model.hidden_dim=${dm.default_res}", "dm.default_res=64"]
    )
    assert config.model.hidden_dim == 64
    assert isinstance(config.model.hidden_dim, int)


def test_reference_inside_a_string_is_formatted_into_it() -> None:
    config = nematocyte.compose(Root, overrides=["tag=seed${seed}-lr${lr}", "seed=7"])
    assert config.tag == "seed7-lr5e-05"


def test_reference_to_a_value_that_is_only_a_default() -> None:
    # Neither `seed` nor `dm.default_res` is in the raw tree.
    config = nematocyte.compose(
        Root, overrides=["tag=s${seed}", "model.hidden_dim=${dm.default_res}"]
    )
    assert config.tag == "s42"
    assert config.model.hidden_dim == 28


def test_reference_follows_the_selected_option() -> None:
    config = nematocyte.compose(
        Root, overrides=["model.hidden_dim=${dm.default_res}", "dm=large"]
    )
    assert config.model.hidden_dim == 224


def test_reference_picks_up_a_command_line_override(tmp_path: Path) -> None:
    directory = write_files(
        tmp_path / "c", {"primary.yaml": "seed: 1\ntag: run-${seed}\n"}
    )
    config = nematocyte.compose(
        Root, directory, config_name="primary", overrides=["seed=5"]
    )
    assert config.tag == "run-5"


def test_date_from_yaml_is_formatted_as_its_iso_string(tmp_path: Path) -> None:
    # The same text as the value itself arrives as, with a `T` and not the
    # space that `str()` of a datetime gives.
    directory = write_files(
        tmp_path / "c",
        {"primary.yaml": "extra: {at: 2026-11-16 09:30:00}\ntag: at ${extra.at}\n"},
    )
    config = nematocyte.compose(Root, directory, config_name="primary")
    assert config.extra == {"at": "2026-11-16T09:30:00"}
    assert config.tag == "at 2026-11-16T09:30:00"


def test_chain_of_references() -> None:
    config = nematocyte.compose(
        Root, overrides=["tag=${model.name}", "model.name=x${seed}"]
    )
    assert config.tag == "x42"


def test_references_in_lists_and_dicts() -> None:
    config = nematocyte.compose(
        Root, overrides=["tags=[a,s${seed}]", "extra={res:${dm.default_res}}"]
    )
    assert config.tags == ["a", "s42"]
    assert config.extra == {"res": 28}


def test_interpolated_value_is_checked_against_the_field() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["seed=${model.name}"])
    assert "seed" in str(excinfo.value)
    assert "integer" in str(excinfo.value)


@pytest.mark.parametrize("value", ["${seed}", "'${seed}'"])
def test_single_interpolation_of_an_int_becomes_text(value: str) -> None:
    config = nematocyte.compose(Root, overrides=[f"tag={value}"])
    assert config.tag == "42"


def test_single_interpolation_of_an_int_in_a_config_file(tmp_path: Path) -> None:
    directory = write_files(tmp_path / "c", {"primary.yaml": "tag: ${seed}\n"})
    config = nematocyte.compose(
        Root, directory, config_name="primary", overrides=["seed=7"]
    )
    assert config.tag == "7"


def test_single_interpolation_of_an_int_stays_an_int_in_a_list() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["tags=[${seed}]"])
    assert "tags" in str(excinfo.value)
    assert "string" in str(excinfo.value)


@pytest.mark.parametrize("value", ["${lr}", "'${lr}'"])
def test_single_interpolation_is_not_converted_to_a_string(value: str) -> None:
    # Unlike OmegaConf, which would give '5e-05'; quoting does not help.
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=[f"tag={value}"])
    assert "tag" in str(excinfo.value)
    assert "string" in str(excinfo.value)


def test_single_interpolation_is_not_converted_between_numbers() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["seed=${lr}"])
    assert "seed" in str(excinfo.value)
    assert "integer" in str(excinfo.value)


def test_interpolation_with_text_around_it_is_a_string() -> None:
    config = nematocyte.compose(Root, overrides=["tag=${lr}-"])
    assert config.tag == "5e-05-"


def test_now_resolver() -> None:
    root = compose_tree(Root, overrides=["tag=${now:%Y-%m-%d}-cnn-dropout"])
    resolve(root, datetime(2026, 11, 16, 16, 49, 10))
    assert root.values["tag"] == "2026-11-16-cnn-dropout"


def test_now_is_computed_once() -> None:
    root = compose_tree(
        Root, overrides=["tag=${now:%H-%M-%S.%f}", "model.name=${now:%H-%M-%S.%f}"]
    )
    resolve(root, datetime.now())
    assert root.values["tag"] == root.children["model"].values["name"]


def test_now_in_a_config_file(config_dir: Path) -> None:
    write_files(config_dir, {"dated.yaml": "wandb:\n  group: ${now:%Y}-x\n"})
    config = nematocyte.compose(Config, config_dir, config_name="dated")
    assert config.wandb.group == f"{datetime.now():%Y}-x"


def test_cycle_is_detected() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["tag=${model.name}", "model.name=${tag}"])
    message = str(excinfo.value)
    assert "cycle" in message
    assert "tag" in message
    assert "model.name" in message


def test_unknown_target() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["tag=${model.nope}"])
    message = str(excinfo.value)
    assert "${model.nope}" in message
    assert "'nope'" in message
    assert "Model" in message
    assert "tag" in message


def test_target_that_is_a_subconfig() -> None:
    with pytest.raises(ConfigError, match="subconfig"):
        nematocyte.compose(Root, overrides=["tag=${model}"])


def test_relative_reference_is_not_supported() -> None:
    with pytest.raises(ConfigError, match="relative references are not supported"):
        nematocyte.compose(Root, overrides=["model.name=${.hidden_dim}"])


def test_nested_interpolation_is_not_supported(tmp_path: Path) -> None:
    directory = write_files(tmp_path / "c", {"primary.yaml": "tag: ${model.${seed}}\n"})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, directory, config_name="primary")
    assert "not supported" in str(excinfo.value)
    assert "primary.yaml" in str(excinfo.value)


def test_only_the_now_and_nematocyte_resolvers_exist() -> None:
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, overrides=["tag=${oc.env:HOME}"])
    assert "'now'" in str(excinfo.value)
    assert "'nematocyte'" in str(excinfo.value)


def test_interpolation_in_a_dataclass_default_is_not_resolved() -> None:
    @dataclass
    class WithDefault:
        seed: int = 1
        name: str = "${seed}"

    assert nematocyte.compose(WithDefault).name == "${seed}"


def test_setting_refers_to_the_default_of_another_setting() -> None:
    # The defaults of nematocyte's own settings are resolved, unlike the
    # defaults of the program's classes, so another setting can use them.
    at = datetime(2026, 11, 16, 16, 49, 10)
    root = compose_tree(
        Config,
        overrides=[
            "nematocyte.launcher=submitit_slurm",
            "nematocyte.launcher.submitit_folder=${nematocyte.output_dir}/slurm",
            "nematocyte.launcher.name=log-${nematocyte.log}",
        ],
    )
    resolve(root, at)
    settings = root.children["nematocyte"]
    assert settings.values["output_dir"] == "outputs/2026-11-16/16-49-10"
    assert not settings.touched
    launcher = settings.children["launcher"].values
    assert launcher["submitit_folder"] == "outputs/2026-11-16/16-49-10/slurm"
    assert launcher["name"] == "log-info"


def test_setting_refers_to_the_config() -> None:
    root = compose_tree(
        Config,
        overrides=[
            "nematocyte.launcher=submitit_slurm",
            "nematocyte.launcher.cpus_per_task=${seed}",
        ],
    )
    resolve(root, datetime(2026, 11, 16, 16, 49, 10))
    assert (
        root.children["nematocyte"].children["launcher"].values["cpus_per_task"] == 42
    )


@pytest.mark.parametrize(
    ("reference", "hint"),
    [
        ("${nematocyte.output_dir}/data", "${nematocyte:job.dir}"),
        ("${nematocyte.job_subdir}", "${nematocyte:job.dir}"),
        ("${nematocyte.log}", "${nematocyte:job.log_level}"),
        ("${nematocyte.launcher}", "nematocyte.launcher.cpus_per_task: ${workers}"),
        ("${nematocyte.nope}", "nematocyte.launcher.cpus_per_task: ${workers}"),
    ],
)
def test_config_cannot_refer_to_settings(
    reference: str, hint: str, tmp_path: Path
) -> None:
    configs = write_files(
        tmp_path / "configs", {"run.yaml": f"wandb:\n  name: {reference}\n"}
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, configs, config_name="run")
    message = str(excinfo.value)
    assert "wandb.name" in message
    assert "run.yaml" in message
    assert reference.partition("}")[0] + "}" in message
    assert "nematocyte's own settings" in message
    assert hint in message


def test_config_cannot_refer_to_settings_in_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_values(["wandb.name=${nematocyte.output_dir}"])
    err = capsys.readouterr().err
    assert "wandb.name" in err
    assert "${nematocyte.output_dir}" in err
    assert not (tmp_path / "outputs").exists()


def test_config_cannot_refer_to_settings_through_a_setting() -> None:
    # The setting may refer to the config, but the config value may not
    # refer back to the settings.
    with pytest.raises(ConfigError, match="'wandb.name'"):
        nematocyte.compose(
            Config,
            overrides=[
                "nematocyte.output_dir=runs/${wandb.name}",
                "wandb.name=${nematocyte.log}",
            ],
        )


@pytest.mark.parametrize("multirun", [False, True])
def test_settings_cannot_refer_to_job_subdir(
    multirun: bool,  # noqa: FBT001
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["nematocyte.output_dir=runs/${nematocyte.job_subdir}"]
    with pytest.raises(SystemExit):
        run_values(["-m", *args, "seed=1,2"] if multirun else args)
    err = capsys.readouterr().err
    assert "nematocyte.output_dir" in err
    assert "${nematocyte.job_subdir}" in err
    assert "in 'nematocyte.output_dir':" in err
    assert "before any job exists" in err
    assert not (tmp_path / "runs").exists()


def test_reference_into_a_dict_value() -> None:
    config = nematocyte.compose(
        Root, overrides=["extra={res:64}", "model.hidden_dim=${extra.res}"]
    )
    assert config.model.hidden_dim == 64
    with pytest.raises(ConfigError, match="'nope'"):
        nematocyte.compose(Root, overrides=["extra={res:64}", "seed=${extra.nope}"])


# -- the nematocyte resolver ----------------------------------------------------


class FixedTime(datetime):
    @classmethod
    def now(cls, tz: object = None) -> FixedTime:  # noqa: ARG003
        return cls(2026, 11, 16, 16, 49, 10)


@pytest.fixture
def fixed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nematocyte._cli.datetime", FixedTime)


def run_values(args: list[str]) -> list[tuple[Config, Path, int]]:
    """Run a program; return the config, directory and number of each job."""
    seen: list[tuple[Config, Path, int]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        seen.append((config, nematocyte.job()["dir"], nematocyte.job()["num"]))

    main(args)
    return seen


def test_job_dir_in_the_config() -> None:
    [(config, directory, _)] = run_values(
        ["wandb.name=${nematocyte:job.dir}/ckpt", "dm.root=${nematocyte:job.dir}"]
    )
    assert config.wandb.name == f"{directory}/ckpt"
    assert config.dm.root == directory
    assert directory.is_absolute()


def test_job_num_in_the_config(capsys: pytest.CaptureFixture[str]) -> None:
    seen = run_values(["-m", "seed=${nematocyte:job.num}", "flag=true,false"])
    capsys.readouterr()
    # A single interpolation keeps the type of the number.
    assert [(config.seed, number) for config, _, number in seen] == [(0, 0), (1, 1)]


def test_job_log_level_in_the_config(capsys: pytest.CaptureFixture[str]) -> None:
    [(config, _, _)] = run_values(["seed=${nematocyte:job.log_level}"])
    assert config.seed == logging.INFO
    seen = run_values(
        [
            "-m",
            "seed=${nematocyte:job.log_level}",
            "nematocyte.log=debug",
            "flag=true,false",
        ]
    )
    capsys.readouterr()
    assert [config.seed for config, _, _ in seen] == [logging.DEBUG] * 2


def test_job_log_level_is_the_level_of_the_job() -> None:
    seen: list[tuple[str | None, int]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        seen.append((config.wandb.name, nematocyte.job()["log_level"]))

    main(["wandb.name=level${nematocyte:job.log_level}", "nematocyte.log=warn"])
    assert seen == [("level30", logging.WARNING)]


def test_job_dir_of_each_job(capsys: pytest.CaptureFixture[str]) -> None:
    seen = run_values(
        [
            "-m",
            "wandb.name=${nematocyte:job.dir}",
            "nematocyte.job_subdir=s${seed}",
            "seed=1,2",
        ]
    )
    capsys.readouterr()
    assert [config.wandb.name for config, _, _ in seen] == [
        str(directory) for _, directory, _ in seen
    ]
    assert [directory.name for _, directory, _ in seen] == ["s1", "s2"]


@pytest.mark.usefixtures("fixed_time")
def test_job_dir_has_the_number_that_keeps_it_apart(tmp_path: Path) -> None:
    run_values([])
    [(config, directory, _)] = run_values(["wandb.name=${nematocyte:job.dir}"])
    expected = tmp_path / "outputs/2026-11-16/16-49-10-2/0"
    assert directory == expected
    assert config.wandb.name == str(expected)


def test_compose_with_a_run_value_is_an_error(tmp_path: Path) -> None:
    configs = write_files(
        tmp_path / "configs", {"run.yaml": "wandb:\n  name: run${nematocyte:job.num}\n"}
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Config, configs, config_name="run")
    message = str(excinfo.value)
    assert "wandb.name" in message
    assert "run.yaml" in message
    assert "nematocyte.compose()" in message
    with pytest.raises(ConfigError, match="no run"):
        nematocyte.compose(Config, overrides=["dm.root=${nematocyte:job.dir}"])
    with pytest.raises(ConfigError, match="no run"):
        nematocyte.compose(Config, overrides=["seed=${nematocyte:job.log_level}"])
    # An override replaces the value.
    config = nematocyte.compose(
        Config, configs, config_name="run", overrides=["wandb.name=test"]
    )
    assert config.wandb.name == "test"


def test_compose_leaves_job_subdir_alone() -> None:
    config = nematocyte.compose(
        Config, overrides=["nematocyte.job_subdir=${nematocyte:job.num}"]
    )
    assert isinstance(config, Config)


@pytest.mark.parametrize(
    "override",
    [
        "nematocyte.output_dir=${nope}",
        "nematocyte.output_dir=runs/${nematocyte:job.num}",
        "nematocyte.output_dir=${nematocyte.output_dir}",
    ],
)
def test_compose_does_not_resolve_the_settings(override: str) -> None:
    # The config cannot refer to the settings, so compose leaves them alone;
    # a run, --cfg and the validator find the error.
    config = nematocyte.compose(Config, overrides=[override, "wandb.group=g${seed}"])
    assert config.wandb.group == "g42"
    root = compose_tree(Config, overrides=[override])
    with pytest.raises(ConfigError, match="'nematocyte.output_dir'"):
        resolve(root, datetime(2026, 11, 16, 16, 49, 10))


@pytest.mark.parametrize(
    "args",
    [
        ["nematocyte.output_dir=runs/${nematocyte:job.num}"],
        [
            "nematocyte.output_dir=runs/${wandb.name}",
            "wandb.name=${nematocyte:job.num}",
        ],
        ["nematocyte.log=${nematocyte:job.dir}"],
    ],
)
def test_own_settings_cannot_use_run_values(
    args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_values(args)
    err = capsys.readouterr().err
    # The error names the setting, and why.
    assert f"in {args[0].split('=')[0]!r}:" in err
    assert "before any job exists" in err
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("name", ["job.number", "job_dir", "job_num"])
def test_unknown_run_value(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    # `job_dir` and `job_num` are the names up to version 0.4.
    with pytest.raises(SystemExit):
        run_values([f"wandb.name=${{nematocyte:{name}}}"])
    err = capsys.readouterr().err
    assert f"{name!r}" in err
    assert "job.num" in err
    assert "job.dir" in err
    assert "job.log_level" in err


def test_job_log_level_in_settings_points_to_the_setting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run_values(["nematocyte.output_dir=runs/${nematocyte:job.log_level}"])
    err = capsys.readouterr().err
    assert "in 'nematocyte.output_dir'" in err
    assert "${nematocyte.log}" in err
    with pytest.raises(SystemExit):
        run_values(["nematocyte.job_subdir=${nematocyte:job.log_level}"])
    assert "${nematocyte.log}" in capsys.readouterr().err


@pytest.mark.usefixtures("fixed_time")
def test_cfg_resolves_run_values_without_creating_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_values(
        [
            "--cfg",
            "job",
            "dm.root=${nematocyte:job.dir}",
            "seed=${nematocyte:job.num}",
            "wandb.name=${nematocyte:job.log_level}",
        ]
    )
    out = capsys.readouterr().out
    # The interpolations are shown as written.
    assert "${nematocyte:job.dir}" in out
    assert not (tmp_path / "outputs").exists()
    # An error is still found.
    with pytest.raises(SystemExit):
        run_values(["--cfg", "job", "wandb.name=${nematocyte:output}"])
    assert "'output'" in capsys.readouterr().err
