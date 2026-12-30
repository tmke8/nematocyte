"""The public Python API (`design/api.md`)."""

import importlib
import logging
from pathlib import Path
import subprocess
import sys

import pytest

import nematocyte

from .helpers import Cnn, Config, empty_config_dir, write_files


def test_public_names() -> None:
    for name in (
        "main",
        "compose",
        "from_run_config",
        "run_config",
        "overrides",
        "configure_logging",
        "set_global",
        "pick",
        "validate_configs",
        "Validator",
    ):
        assert callable(getattr(nematocyte, name))


def test_compose_returns_an_instance_of_the_class(config_dir: Path) -> None:
    config = nematocyte.compose(Config, config_dir, overrides=["model=cnn", "seed=1"])
    assert isinstance(config, Config)
    assert config.model == Cnn()
    assert config.seed == 1


def test_config_path_is_relative_to_the_file_of_the_function(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    write_files(
        project,
        {
            "app.py": """\
from dataclasses import dataclass

import nematocyte

seen = []


@dataclass
class Config:
    seed: int = 0


@nematocyte.main(Config, config_path="conf", config_name="primary")
def main(config: Config) -> None:
    seen.append(config.seed)
""",
            "conf/primary.yaml": "seed: 11\n",
            "conf/other.yaml": "seed: 12\n",
        },
    )
    monkeypatch.syspath_prepend(str(project))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    app = importlib.import_module("app")

    # `config_name` names the default primary config ...
    app.main([])
    # ... which `--config-name` replaces.
    app.main(["--config-name", "other"])
    app.main(["--config-name", ""])
    assert app.seen == [11, 12, 0]


def test_entry_point_with_a_missing_config_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    @nematocyte.main(Config, config_path="no_such_directory")
    def main(config: Config) -> None:
        del config

    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 1
    assert "no_such_directory" in capsys.readouterr().err


def test_decorated_function_keeps_its_name() -> None:
    @nematocyte.main(Config, config_path=empty_config_dir())
    def my_entry_point(config: Config) -> float:
        """Docstring."""
        return float(config.seed)

    assert getattr(my_entry_point, "__name__", None) == "my_entry_point"
    assert my_entry_point.__doc__ == "Docstring."
    assert my_entry_point([]) is None


def test_importing_nematocyte_imports_no_optional_or_reference_package() -> None:
    # submitit and Optuna are imported only when their option is selected,
    # and Hydra, OmegaConf and PyYAML are never needed.
    code = (
        "import sys, nematocyte; "
        "banned = {'hydra', 'omegaconf', 'yaml', 'antlr4', 'submitit', 'optuna'}; "
        "print(sorted(banned & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_logging_is_not_set_up() -> None:
    root = logging.getLogger()
    before = (root.level, list(root.handlers))

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> None:
        del config

    main([])
    assert (root.level, list(root.handlers)) == before
