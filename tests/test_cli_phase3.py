"""Tests the Phase 3 commands and that the existing commands keep their help."""

import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from clipfam import cli
from clipfam import phase3_pipeline

_GOLDEN = Path(__file__).parent / "fixtures" / "phase3" / "help"
_EXISTING = sorted(path.stem for path in _GOLDEN.glob("*.txt"))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CLIPFAM_RESULTS_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **_: "deadbeef" if args[1] == "rev-parse" else "",
    )
    return tmp_path


def _subcommands() -> dict[str, argparse.ArgumentParser]:
    parser = cli._parser()
    action = next(
        item
        for item in parser._actions
        if isinstance(item, argparse._SubParsersAction)
    )
    return dict(action.choices)


def _without_phase3_option(text: str) -> str:
    lines = text.splitlines(keepends=True)
    kept = []
    skipping = False
    for line in lines:
        if line.startswith("  --phase3"):
            skipping = True
            continue
        if skipping and line.startswith(" " * 24):
            continue
        skipping = False
        kept.append(line)
    return "".join(kept).replace(" [--phase3]", "")


def test_the_golden_help_covers_every_existing_command() -> None:
    assert (
        sorted(
            [
                "countbench",
                "diagnostics",
                "embed-images",
                "embed-text",
                "fetch",
                "figures",
                "gates",
                "known",
                "ladder",
                "number",
                "number-replication",
                "pilot",
                "seen",
                "smoke",
                "stimuli",
            ]
        )
        == _EXISTING
    )


@pytest.mark.parametrize("command", _EXISTING)
def test_existing_command_help_is_unchanged(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    golden = (_GOLDEN / f"{command}.txt").read_text(encoding="utf-8")

    text = _subcommands()[command].format_help()

    if command == "fetch":
        assert "--phase3" in text
        text = _without_phase3_option(text)
    assert text == golden


def _fetch_result(tmp_path: Path) -> phase3_pipeline.FetchResult:
    files = {}
    for name in ("siglip2-b16-webli", "owlv2", "pixmo-test"):
        path = tmp_path / f"{name}.bin"
        path.write_bytes(b"x" * 7)
        files[name] = (path,)
    return phase3_pipeline.FetchResult(
        files,
        {
            "pixmo-test": {"rows": 464, "matched": 464},
            "tallyqa-simple": {"rows_considered": 22_262, "retention": 0.95},
        },
    )


def test_fetch_phase3_writes_assets_and_integrity_without_counts(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _fetch_result(workspace)
    calls: list[str] = []
    monkeypatch.setattr(
        phase3_pipeline, "fetch_phase3", lambda: calls.append("p3") or result
    )
    monkeypatch.setattr(
        cli.fetch, "fetch_counts", lambda path: calls.append("counts") or ()
    )

    assert cli.main(["fetch", "--phase3"]) == 0

    body = json.loads(Path("results/fetch/fetch.json").read_text("utf-8"))
    assert calls == ["p3"]
    assert set(body["metrics"]["assets"]) == {
        "siglip2-b16-webli",
        "owlv2",
        "pixmo-test",
    }
    assert body["metrics"]["total_bytes"] == 21
    assert body["metrics"]["phase3_integrity"] == result.integrity
    assert body["inputs"]["selected"] == list(result.assets)


def test_fetch_phase3_stops_with_the_gate_error_and_writes_nothing(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> None:
        raise ValueError("TallyQA rows considered 21000, expected 22262")

    monkeypatch.setattr(phase3_pipeline, "fetch_phase3", fail)

    assert cli.main(["fetch", "--phase3"]) == 1

    assert capsys.readouterr().err == (
        "clipfam fetch: TallyQA rows considered 21000, expected 22262\n"
    )
    assert not Path("results/fetch/fetch.json").exists()


def test_fetch_without_options_keeps_fetching_only_the_counts(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = workspace / "counts.json"
    counts.write_bytes(b"12345")
    calls: list[str] = []
    monkeypatch.setattr(
        cli.fetch,
        "fetch_counts",
        lambda path: calls.append("counts") or (counts,),
    )
    monkeypatch.setattr(
        phase3_pipeline, "fetch_phase3", lambda: calls.append("p3")
    )

    assert cli.main(["fetch"]) == 0

    body = json.loads(Path("results/fetch/fetch.json").read_text("utf-8"))
    assert calls == ["counts"]
    assert set(body["metrics"]) == {"assets", "total_bytes"}


def _stub_covariates(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, object]]
) -> None:
    benchmarks = {
        key: SimpleNamespace(key=key, paths=(Path(f"{key}.parquet"),))
        for key in phase3_pipeline.BENCHMARKS
    }

    class Detector:
        def __init__(self, device: str) -> None:
            calls.append(("device", device))

    def compute(benchmark: Any, detector: Any, *, batch_size: int) -> Any:
        calls.append((benchmark.key, batch_size))
        return {"benchmark": benchmark.key, "instrument": {"valid": True}}

    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", lambda: benchmarks)
    monkeypatch.setattr(cli.covariates, "OwlDetector", Detector)
    monkeypatch.setattr(phase3_pipeline, "compute_covariates", compute)


def test_covariates_writes_one_step_per_benchmark(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_covariates(monkeypatch, calls)

    assert cli.main(["covariates", "--device", "cuda:1"]) == 0

    assert calls == [
        ("device", "cuda:1"),
        ("countbench", 4),
        ("pixmo-test", 4),
        ("tallyqa-simple", 4),
    ]
    folder = Path("results/phase3-covariates")
    assert sorted(path.name for path in folder.iterdir()) == [
        "countbench.json",
        "pixmo-test.json",
        "summary.md",
        "tallyqa-simple.json",
    ]
    body = json.loads((folder / "pixmo-test.json").read_text("utf-8"))
    assert body["metrics"] == {
        "benchmark": "pixmo-test",
        "instrument": {"valid": True},
    }
    assert body["inputs"]["device"] == "cuda:1"
    assert body["inputs"]["batch_size"] == 4
    assert body["inputs"]["detector"] == {
        "repo_id": "google/owlv2-base-patch16-ensemble",
        "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
    }
    assert body["inputs"]["shards"] == ["pixmo-test.parquet"]


def test_covariates_takes_run_and_batch_size(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_covariates(monkeypatch, calls)

    assert cli.main(["covariates", "--run", "cov-b", "--batch-size", "2"]) == 0

    assert calls[0] == ("device", "cpu")
    assert {size for _, size in calls[1:]} == {2}
    assert Path("results/cov-b/tallyqa-simple.json").is_file()


def test_covariates_stops_on_a_failed_integrity_gate(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> None:
        raise ValueError("pixmo-test: 463 mirror rows, expected 464")

    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", fail)

    assert cli.main(["covariates"]) == 1

    assert capsys.readouterr().err == (
        "clipfam covariates: pixmo-test: 463 mirror rows, expected 464\n"
    )
    assert not Path("results/phase3-covariates").exists()


def test_covariates_help_documents_its_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["covariates", "--help"])

    text = capsys.readouterr().out
    for option in ("--device", "--run", "--batch-size", "phase3-covariates"):
        assert option in text
    assert "--seed" not in text
    assert "--model" not in text
