"""`${env:NAME}` and `${env:NAME,default}` (`design/interpolation.md`)."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field
import pytest

import nematocyte
from nematocyte import ConfigError

from .helpers import Config, empty_config_dir, write_files


def _with_suffix(value: object) -> object:
    if isinstance(value, str) and value.endswith("k"):
        return int(value[:-1]) * 1000
    return value


@dataclass(kw_only=True)
class Root:
    text: str = ""
    text_or_none: str | None = None
    path: Path = Path("/data")
    number: int = 0
    number_or_none: int | None = 0
    positive: Annotated[int, Field(ge=1)] = 1
    with_suffix: Annotated[int, BeforeValidator(_with_suffix)] = 1
    ratio: float = 0.0
    flag: bool = False
    either: int | str = 0
    choice: Literal[1, 2] = 1
    anything: Any = None
    numbers: list[int] | None = None
    kwargs: dict[str, Any] | None = None


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEMA_TEST", raising=False)


def compose(*overrides: str) -> Root:
    return nematocyte.compose(Root, overrides=overrides)


def test_value_of_a_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEMA_TEST", "/scratch")
    config = compose("path=${env:NEMA_TEST}", "text=${env:NEMA_TEST,other}/x")
    assert config.path == Path("/scratch")
    assert config.text == "/scratch/x"


def test_variable_in_a_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = "path: ${env:NEMA_TEST,/data/sets}\nnumber: ${env:NEMA_TEST_N,4}\n"
    directory = write_files(tmp_path / "c", {"primary.yaml": content})
    config = nematocyte.compose(Root, directory, config_name="primary")
    assert config.path == Path("/data/sets")
    assert config.number == 4
    monkeypatch.setenv("NEMA_TEST_N", "8")
    config = nematocyte.compose(Root, directory, config_name="primary")
    assert config.number == 8


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("NEMA_TEST,a", "a"),
        (" NEMA_TEST , a b ", "a b"),
        ("NEMA_TEST,", ""),
        ("NEMA_TEST,a,b", "a,b"),
        ("NEMA_TEST,http://host:80", "http://host:80"),
    ],
)
def test_default(argument: str, expected: str) -> None:
    assert compose(f"text=${{env:{argument}}}").text == expected


def test_default_is_not_used_for_an_empty_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEMA_TEST", "")
    assert compose("text=${env:NEMA_TEST,default}").text == ""


def test_unset_variable_is_an_error(tmp_path: Path) -> None:
    directory = write_files(tmp_path / "c", {"primary.yaml": "text: ${env:NEMA_TEST}"})
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, directory, config_name="primary")
    message = str(excinfo.value)
    assert "'NEMA_TEST'" in message
    assert "'text'" in message
    assert "primary.yaml" in message


def test_variable_without_a_name_is_an_error() -> None:
    with pytest.raises(ConfigError, match="does not name an environment variable"):
        compose("text=${env:,default}")


@pytest.mark.parametrize(
    ("field", "text", "expected"),
    [
        ("number", "4", 4),
        ("number", "1_000", 1000),
        ("number", " 4 ", 4),
        ("number_or_none", "4", 4),
        ("number_or_none", "null", None),
        ("positive", "4", 4),
        ("with_suffix", "4", 4),
        ("with_suffix", "4k", 4000),
        ("ratio", "1e-3", 0.001),
        ("ratio", "1", 1.0),
        ("flag", "true", True),
        ("flag", "FALSE", False),
    ],
)
@pytest.mark.parametrize("use_default", [False, True])
def test_number_or_bool_is_read_as_an_override(
    field: str,
    text: str,
    expected: object,
    *,
    use_default: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if use_default:
        override = f"{field}=${{env:NEMA_TEST,{text}}}"
    else:
        monkeypatch.setenv("NEMA_TEST", text)
        override = f"{field}=${{env:NEMA_TEST}}"
    value = getattr(compose(override), field)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("number", "abc"),
        ("number", "1.0"),
        ("number", "007"),
        ("number", "true"),
        ("number", "null"),
        ("number", ""),
        ("number_or_none", ""),
        ("positive", "x"),
        ("ratio", "true"),
        ("flag", "yes"),
        ("flag", "1"),
    ],
)
def test_text_that_does_not_fit_a_number_or_bool(
    field: str, text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMA_TEST", text)
    directory = write_files(
        tmp_path / "c", {"primary.yaml": f"{field}: ${{env:NEMA_TEST}}\n"}
    )
    with pytest.raises(ConfigError) as excinfo:
        nematocyte.compose(Root, directory, config_name="primary")
    message = str(excinfo.value)
    assert "'NEMA_TEST'" in message
    assert repr(text) in message
    assert repr(field) in message
    assert f"Root.{field}" in message
    assert "primary.yaml" in message


def test_default_that_does_not_fit_is_named_as_the_default() -> None:
    with pytest.raises(ConfigError, match="is not set, and the default is 'four'"):
        compose("number=${env:NEMA_TEST,four}")


def test_constraint_of_a_number_is_checked() -> None:
    with pytest.raises(ConfigError, match="greater than or equal to 1"):
        compose("positive=${env:NEMA_TEST,0}")


@pytest.mark.parametrize("text", ["007", "1.50", "true", "null", "123"])
@pytest.mark.parametrize("field", ["text", "text_or_none", "either", "anything"])
def test_any_other_field_gets_the_text(
    field: str, text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMA_TEST", text)
    assert getattr(compose(f"{field}=${{env:NEMA_TEST}}"), field) == text


def test_text_is_not_converted_for_a_literal_or_in_a_list_or_dict() -> None:
    with pytest.raises(ConfigError, match="choice"):
        compose("choice=${env:NEMA_TEST,1}")
    with pytest.raises(ConfigError, match="numbers"):
        compose("numbers=[${env:NEMA_TEST,1}]")
    config = compose("kwargs={eps:${env:NEMA_TEST,1e-8}}")
    assert config.kwargs == {"eps": "1e-8"}


@pytest.mark.parametrize("null", ["null", "NULL", " null "])
@pytest.mark.parametrize("field", ["text_or_none", "number_or_none", "anything"])
def test_default_of_null_is_none_as_on_the_command_line(field: str, null: str) -> None:
    assert getattr(compose(f"{field}=1", f"{field}={null}"), field) is None
    override = f"{field}=${{env:NEMA_TEST,{null}}}"
    assert getattr(compose(f"{field}=1", override), field) is None


def test_default_of_null_in_a_dict() -> None:
    config = compose("kwargs={a:null,b:${env:NEMA_TEST,null}}")
    assert config.kwargs == {"a": None, "b": None}


@pytest.mark.parametrize("field", ["text", "path", "number"])
def test_default_of_null_for_a_field_that_cannot_be_none(field: str) -> None:
    for value in ["null", "${env:NEMA_TEST,null}"]:
        with pytest.raises(ConfigError, match=rf"\b{field}\b"):
            compose(f"{field}={value}")


def test_default_of_null_inside_a_longer_text_is_text() -> None:
    assert compose("text=run-${env:NEMA_TEST,null}").text == "run-null"


def test_variable_that_is_set_to_null_is_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEMA_TEST", "null")
    assert compose("text_or_none=${env:NEMA_TEST,null}").text_or_none == "null"


def test_unset_variable_without_a_default_is_an_error_for_an_optional_field() -> None:
    with pytest.raises(ConfigError, match="'NEMA_TEST' is not set"):
        compose("text_or_none=${env:NEMA_TEST}")


def test_longer_text_is_not_converted() -> None:
    with pytest.raises(ConfigError, match="number"):
        compose("number=1${env:NEMA_TEST,2}")


def test_reference_to_a_typed_field_gets_its_type() -> None:
    # Whichever of the two is resolved first.
    config = compose(
        "ratio=${env:NEMA_TEST,1e-8}", "kwargs={eps:${ratio}}", "anything=${ratio}"
    )
    assert config.kwargs == {"eps": 1e-8}
    assert config.anything == 1e-8
    config = compose("number=${number_or_none}", "number_or_none=${env:NEMA_TEST,3}")
    assert config.number == 3


def test_interpolation_in_a_variable_is_not_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEMA_TEST", "${number}")
    config = compose("text=${env:NEMA_TEST}", "text_or_none=${text}")
    assert config.text == "${number}"
    assert config.text_or_none == "${number}"


# -- in a run -------------------------------------------------------------------


def run(args: list[str], *, change_to: str | None = None) -> list[tuple[Config, Path]]:
    """Run a program, whose jobs set the variable to `change_to`."""
    seen: list[tuple[Config, Path]] = []

    @nematocyte.main(Config, config_path=empty_config_dir())
    def main(config: Config) -> float:
        seen.append((config, nematocyte.job()["dir"]))
        if change_to is not None:
            os.environ["NEMA_TEST"] = change_to
        return 0.0

    main(args)
    return seen


def test_the_value_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEMA_TEST", "7")
    [(config, directory)] = run(["seed=${env:NEMA_TEST}"])
    assert config.seed == 7
    saved = json.loads((directory / ".nematocyte/config.json").read_text())
    assert saved["seed"] == 7


def test_variable_in_the_run_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMA_TEST", str(tmp_path / "scratch"))
    [(_, directory)] = run(["run.output_dir=${env:NEMA_TEST}/runs"])
    assert directory == tmp_path / "scratch/runs/0"


def test_every_job_sees_the_environment_of_the_start(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # With Optuna, the second batch is composed after the first has run, and
    # the `basic` launcher runs the jobs in the launching process.
    pytest.importorskip("optuna")
    monkeypatch.setenv("NEMA_TEST", "before")
    seen = run(
        [
            "-m",
            "run.sweeper=optuna",
            "run.sweeper.n_trials=2",
            "run.sweeper.n_jobs=1",
            "seed=1,2",
            "wandb.name=${env:NEMA_TEST}",
        ],
        change_to="after",
    )
    capsys.readouterr()
    assert [config.wandb.name for config, _ in seen] == ["before", "before"]


def test_cfg_shows_it_as_written_and_reports_an_unset_variable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(["--cfg", "job", "wandb.name=${env:NEMA_TEST,x}"])
    assert "${env:NEMA_TEST,x}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(["--cfg", "job", "wandb.name=${env:NEMA_TEST}"])
    captured = capsys.readouterr()
    assert "${env:NEMA_TEST}" in captured.out
    assert "'NEMA_TEST'" in captured.err


def test_help_does_not_read_the_variable(capsys: pytest.CaptureFixture[str]) -> None:
    run(["--help", "wandb.name=${env:NEMA_TEST}"])
    assert "${env:NEMA_TEST}" in capsys.readouterr().out


def test_validate_configs_reads_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = write_files(
        tmp_path / "c", {"primary.yaml": "wandb:\n  name: ${env:NEMA_TEST}\n"}
    )
    [result] = nematocyte.validate_configs(Config, directory)
    assert result.error is not None
    assert "'NEMA_TEST'" in str(result.error)
    monkeypatch.setenv("NEMA_TEST", "x")
    [result] = nematocyte.validate_configs(Config, directory)
    assert result.error is None
