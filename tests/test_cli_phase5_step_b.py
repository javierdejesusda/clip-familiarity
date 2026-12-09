"""Tests for the `clipfam phase5-step-b` command."""

import pathlib
from typing import Any

import pytest

from clipfam import cli
from clipfam import phase4_registry as p4
from clipfam import phase5_step_b_run as sb


def _record(seen: list[Any], status: int = 0) -> Any:
    def run(args: Any) -> int:
        seen.append(args)
        return status

    return run


def test_phase5_step_b_runs_the_stage_with_its_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(sb, "run", _record(seen))

    status = cli.main(
        [
            "phase5-step-b",
            "--stage",
            "train",
            "--device",
            "cpu",
            "--cap-hours",
            "20.5",
            "--micro-replay",
            "32",
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )

    assert status == 0
    (args,) = seen
    assert args.stage == "train"
    assert args.cap_hours == 20.5
    assert args.micro_replay == 32
    assert args.results_dir == tmp_path / "results"


def test_phase5_step_b_defaults_to_the_clipfam_results_dir_and_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    seen: list[Any] = []
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path / "env"))
    monkeypatch.setattr(sb, "run", _record(seen))

    assert cli.main(["phase5-step-b", "--stage", "eval"]) == 0

    assert seen[0].results_dir == tmp_path / "env"
    assert seen[0].cap_hours == 22.0


@pytest.mark.parametrize(
    "error",
    [
        sb.BudgetExceededError("smoke projects 0.25 L4 h but only 0.10"),
        p4.IntegrityError("b0.json was written from other inputs"),
    ],
)
def test_phase5_step_b_reports_a_refusal_as_exit_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    def fail(args: Any) -> int:
        raise error

    monkeypatch.setattr(sb, "run", fail)

    assert cli.main(["phase5-step-b", "--stage", "smoke"]) == 1
    assert f"clipfam phase5-step-b: {error}" in capsys.readouterr().err


def test_phase5_step_b_help_names_every_stage_and_the_cap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["phase5-step-b", "--help"])

    text = capsys.readouterr().out
    for stage in sb.STAGES:
        assert stage in text
    assert "--cap-hours" in text
    assert "--grad-checkpointing" in text
