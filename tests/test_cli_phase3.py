"""Tests the Phase 3 commands and that the existing commands keep their help."""

import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from clipfam import cli
from clipfam import phase3_pipeline
from clipfam.analysis import phase3_decision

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


def _portable_help(text: str) -> str:
    # The fixtures were captured on Windows, where default paths print with
    # a backslash; both separators have one character, so wrapping matches.
    return text.replace("\\", "/")


def test_portable_help_matches_a_windows_fixture_on_posix() -> None:
    fixture = "  --out OUT    Output directory (default: data\\stimuli).\n"
    printed = "  --out OUT    Output directory (default: data/stimuli).\n"

    assert _portable_help(fixture) == _portable_help(printed)
    assert _portable_help(printed) != _portable_help(
        printed.replace("stimuli", "stimulus")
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
    assert _portable_help(text) == _portable_help(golden)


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


def test_top_level_help_adds_the_two_phase3_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    for command in [*_EXISTING, "covariates", "phase3"]:
        assert command in text
    later = (
        "phase4-reference",
        "phase4",
        "phase5-split",
        "phase5",
        "phase5-step-b",
    )
    names = [n for n in _subcommands() if n not in later]
    assert names[-2:] == ["covariates", "phase3"]
    assert sorted(names[:-2]) == _EXISTING


def _stub_phase3(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, object]],
    failing: tuple[str, ...] = (),
) -> None:
    benchmarks = {
        key: SimpleNamespace(key=key, paths=(Path(f"{key}.parquet"),))
        for key in phase3_pipeline.BENCHMARKS
    }

    def measure(
        encoder: Any,
        found: Any,
        covariates: Any,
        *,
        seed: int,
        settings: phase3_pipeline.Settings,
    ) -> dict[str, object]:
        name = encoder._run.spec.name
        calls.append(("measure", name))
        if name in failing:
            encoder.logit_scale()
        assert found is benchmarks
        assert covariates == {"pixmo-test": {"instrument": {}}}
        assert settings == phase3_pipeline.Settings()
        return {"model": name, "seed": seed}

    monkeypatch.setattr(
        phase3_pipeline,
        "read_covariates",
        lambda results_dir: {"pixmo-test": {"instrument": {}}},
    )
    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", lambda: benchmarks)
    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)
    monkeypatch.setattr(
        cli.phase3_registry,
        "fetch_model_files",
        lambda spec: calls.append(("fetch", spec.name)) or (),
    )

    def update(results_dir: Path, run: str, covariates: Any) -> None:
        calls.append(("decide", run))
        assert covariates == {"pixmo-test": {"instrument": {}}}

    monkeypatch.setattr(phase3_pipeline, "update_decision", update)

    def load(spec: Any, device: str) -> None:
        raise RuntimeError(f"size mismatch in {spec.name}")

    monkeypatch.setattr(cli.models, "load_model", load)


def test_phase3_writes_the_json_of_one_checkpoint(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    argv = [
        "phase3",
        "--model",
        "b32-openai",
        "--device",
        "cuda",
        "--seed",
        "1",
        "--run",
        "p3-s1",
        "--batch-size",
        "8",
        "--stimuli-root",
        "stim",
    ]
    monkeypatch.setattr(cli, "_check_device", lambda device: None)
    assert cli.main(argv) == 0

    assert calls == [("measure", "b32-openai"), ("decide", "p3-s1")]
    body = json.loads(Path("results/p3-s1/b32-openai.json").read_text("utf-8"))
    assert body["metrics"] == {"model": "b32-openai", "seed": 1}
    assert body["seeds"] == {"seed": 1}
    assert body["model_spec"]["name"] == "b32-openai"
    assert body["inputs"]["device"] == "cuda"
    assert body["inputs"]["batch_size"] == 8
    assert body["inputs"]["stimuli_root"] == "stim"
    assert body["inputs"]["covariates_run"] == "phase3-covariates"
    assert body["inputs"]["shards"]["pixmo-test"] == ["pixmo-test.parquet"]


def test_phase3_all_measures_the_decision_then_the_context_checkpoints(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    assert cli.main(["phase3", "--model", "all", "--seed", "0"]) == 0

    measured = [name for kind, name in calls if kind == "measure"]
    assert measured == [
        *phase3_pipeline.DECISION_MODELS,
        *phase3_pipeline.CONTEXT_MODELS,
    ]
    fetched = [name for kind, name in calls if kind == "fetch"]
    assert fetched == [
        name
        for name in measured
        if name in cli.phase3_registry.PHASE3_MODEL_SPECS
        or name in cli.phase3_registry.PHASE3_CONTEXT_SPECS
    ]
    assert len(list(Path("results/phase3").glob("*.json"))) == 20
    assert calls[-1] == ("decide", "phase3")


def test_phase3_stops_when_the_covariates_are_missing(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def never() -> None:
        raise AssertionError("benchmarks must not load")

    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", never)

    assert cli.main(["phase3", "--model", "b32-openai"]) == 1

    error = capsys.readouterr().err
    assert error.startswith("clipfam phase3: no covariates at ")
    assert "run clipfam covariates first" in error
    assert not Path("results/phase3/b32-openai.json").exists()


def test_phase3_rejects_an_unknown_model() -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["phase3", "--model", "b32-unknown"])

    assert exit_info.value.code == 2


def test_phase3_help_documents_its_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["phase3", "--help"])

    text = capsys.readouterr().out
    for option in (
        "--model",
        "--device",
        "--seed",
        "--run",
        "--batch-size",
        "--stimuli-root",
        "phase3",
    ):
        assert option in text


def test_phase3_encoder_refuses_stimuli_of_another_seed(
    workspace: Path,
) -> None:
    folder = Path("data/stimuli-s1")
    folder.mkdir(parents=True)
    (folder / "manifest.jsonl").write_text(
        json.dumps({"file": "a.png", "seed": 0}) + "\n", encoding="utf-8"
    )
    spec = cli.models.NUMBER_MODEL_SPECS["b32-openai"]
    args = argparse.Namespace(
        command="phase3", batch_size=None, seed=0, device="cpu"
    )
    encoder = cli._Phase3Encoder(cli._Run(args, spec), Path("data"))

    with pytest.raises(ValueError, match="seed 0, expected 1"):
        encoder.stimuli(1)


def test_phase3_keeps_the_verdict_in_the_run_summary(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    def update(results_dir: Path, run: str, covariates: Any) -> None:
        summary = results_dir / run / "summary.md"
        summary.write_text(
            f"# Run: {run}\n\nDecision: **hold**\n\nTransfer: x.\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(phase3_pipeline, "update_decision", update)

    assert cli.main(["phase3", "--model", "b32-openai"]) == 0

    summary = Path("results/phase3/summary.md").read_text("utf-8")
    assert summary.startswith(
        "# Run: phase3\n\nDecision: **hold**\n\nTransfer: x.\n"
    )
    assert "- [b32-openai.json](b32-openai.json)" in summary


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_phase3_measures_one_checkpoint_on_cuda_with_32_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root = Path("data")
    for folder in ("stimuli", "stimuli-s1", "stimuli-s2"):
        if not (root / folder / "manifest.jsonl").is_file():
            pytest.skip(f"{root / folder} holds no stimuli")
    try:
        benchmarks = phase3_pipeline.load_benchmarks()
        detector = cli.covariates.OwlDetector("cuda")
    except Exception as error:
        pytest.skip(f"Phase 3 data is not in the local cache: {error}")
    limited = {
        key: item if key == phase3_pipeline.POOL else item.limited(32)
        for key, item in benchmarks.items()
    }
    found = {
        key: json.loads(
            json.dumps(
                cli.report._json_value(
                    phase3_pipeline.compute_covariates(
                        limited[key], detector, batch_size=4
                    )
                )
            )
        )
        for key in phase3_pipeline.EVAL_BENCHMARKS
    }
    monkeypatch.setattr(cli, "_CACHE_DIR", tmp_path / "cache")
    args = argparse.Namespace(
        command="phase3", batch_size=None, seed=0, device="cuda"
    )
    spec = cli.models.NUMBER_MODEL_SPECS["b32-openai"]
    encoder = cli._Phase3Encoder(cli._Run(args, spec), root)
    small = phase3_pipeline.Settings(
        null_samples=20, bootstrap=50, kshot_draws=5, thinning_subsamples=5
    )

    result = phase3_pipeline.measure_model(
        encoder, limited, found, seed=0, settings=small
    )

    inputs = result["decision_inputs"]
    for bench in phase3_decision.DECISION_BENCHMARKS:
        phase3_decision.P1Result(**inputs["p1"][bench])
        for rung in phase3_decision.RUNGS:
            phase3_decision.P2Result(**inputs["p2"][rung][bench])
    assert len(inputs["p3"]["seed_rho_t"]) == 3
    assert result["logit_scale"] > 1


def test_phase3_refuses_another_seed_in_the_default_run(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    assert cli.main(["phase3", "--model", "b32-openai", "--seed", "2"]) == 1

    error = capsys.readouterr().err
    assert error.startswith("clipfam phase3: --seed 2 would overwrite")
    assert "pass another --run for seed 2" in error
    assert calls == []
    assert not Path("results/phase3").exists()


def test_phase3_records_a_checkpoint_that_fails_to_load_and_continues(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    broken = phase3_pipeline.DECISION_MODELS[1]
    _stub_phase3(monkeypatch, calls, failing=(broken,))

    assert cli.main(["phase3", "--model", "all"]) == 1

    measured = [name for kind, name in calls if kind == "measure"]
    assert measured == list(phase3_pipeline.PHASE3_MODELS)
    assert calls[-1] == ("decide", "phase3")
    body = json.loads(Path(f"results/phase3/{broken}.json").read_text("utf-8"))
    assert body["metrics"] == {
        "model": broken,
        "seed": 0,
        "load_failed": f"RuntimeError: size mismatch in {broken}",
    }
    assert body["model_spec"]["name"] == broken
    assert len(list(Path("results/phase3").glob("*.json"))) == 20
    error = capsys.readouterr().err
    assert error.startswith(
        f"clipfam phase3: 1 checkpoint could not be loaded or embedded: "
        f"{broken}"
    )
    summary = Path("results/phase3/summary.md").read_text("utf-8")
    assert f"- [{broken}.json]({broken}.json)" in summary


def test_phase3_rerun_replaces_the_failure_record(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls, failing=("b32-openai",))
    assert cli.main(["phase3", "--model", "b32-openai"]) == 1
    _stub_phase3(monkeypatch, calls)

    assert cli.main(["phase3", "--model", "b32-openai"]) == 0

    body = json.loads(Path("results/phase3/b32-openai.json").read_text("utf-8"))
    assert body["metrics"] == {"model": "b32-openai", "seed": 0}


def test_phase3_stops_on_an_analysis_error_without_a_failure_record(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    def measure(encoder: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(("measure", encoder._run.spec.name))
        raise ValueError("covariates of tallyqa-simple lack 1 items")

    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)

    assert cli.main(["phase3", "--model", "all"]) == 1

    assert capsys.readouterr().err == (
        "clipfam phase3: covariates of tallyqa-simple lack 1 items\n"
    )
    assert calls == [("measure", phase3_pipeline.DECISION_MODELS[0])]
    assert not list(Path("results/phase3").glob("*.json"))


def test_phase3_stops_on_a_download_failure_without_a_failure_record(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)
    name = next(iter(cli.phase3_registry.PHASE3_MODEL_SPECS))

    def fetch(spec: Any) -> None:
        raise OSError(f"{spec.name}: connection reset")

    monkeypatch.setattr(cli.phase3_registry, "fetch_model_files", fetch)

    assert cli.main(["phase3", "--model", name]) == 1

    assert capsys.readouterr().err == (
        f"clipfam phase3: {name}: connection reset\n"
    )
    assert calls == []
    assert not Path(f"results/phase3/{name}.json").exists()


def _encoder(monkeypatch: pytest.MonkeyPatch) -> cli._Phase3Encoder:
    monkeypatch.setattr(
        cli.models,
        "load_model",
        lambda spec, device: SimpleNamespace(logit_scale=50.0),
    )
    spec = cli.models.NUMBER_MODEL_SPECS["b32-openai"]
    args = argparse.Namespace(
        command="phase3", batch_size=None, seed=0, device="cpu"
    )
    return cli._Phase3Encoder(cli._Run(args, spec), Path("data"))


def test_phase3_encoder_reports_an_embedding_failure_as_a_checkpoint_error(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = _encoder(monkeypatch)

    def embed_texts(*args: Any) -> None:
        raise RuntimeError("expected scalar type Half but found Float")

    monkeypatch.setattr(cli.embed, "embed_texts", embed_texts)

    with pytest.raises(
        phase3_pipeline.CheckpointError,
        match=r"^RuntimeError: expected scalar type Half but found Float$",
    ):
        encoder.embed_texts(["two dogs"])


def test_phase3_encoder_lets_an_image_input_error_through_unchanged(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = _encoder(monkeypatch)
    monkeypatch.setattr(
        cli.embed,
        "embed_images",
        lambda handle, images, batch: list(images),
    )

    def images() -> Any:
        yield "first"
        raise ValueError("cannot identify image file")

    with pytest.raises(ValueError, match="cannot identify image file"):
        encoder.embed_images(images())
    assert encoder.logit_scale() == 50.0


def test_phase3_stops_on_an_unusable_device_without_a_record(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    assert cli.main(["phase3", "--model", "all", "--device", "nodevice"]) == 1

    error = capsys.readouterr().err
    assert error.startswith(
        "clipfam phase3: device nodevice is not usable: RuntimeError: "
    )
    assert calls == []
    assert not Path("results/phase3").exists()


def test_phase3_lets_a_disk_or_network_error_through_without_a_record(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, object]] = []
    first = phase3_pipeline.DECISION_MODELS[0]
    _stub_phase3(monkeypatch, calls, failing=(first,))

    def load(spec: Any, device: str) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(cli.models, "load_model", load)

    assert cli.main(["phase3", "--model", "all"]) == 1

    assert capsys.readouterr().err == (
        "clipfam phase3: No space left on device\n"
    )
    assert calls == [("measure", first)]
    assert not list(Path("results/phase3").glob("*.json"))


def test_phase3_lets_a_cuda_out_of_memory_error_through_without_a_record(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls, failing=("b32-openai",))

    def load(spec: Any, device: str) -> None:
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cli.models, "load_model", load)

    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory"):
        cli.main(["phase3", "--model", "b32-openai"])

    assert not Path("results/phase3/b32-openai.json").exists()


def test_phase3_keeps_a_measured_result_when_a_later_load_fails(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    def measure(encoder: Any, *args: Any, seed: int, **_: Any) -> Any:
        return {"model": "b32-openai", "seed": seed, "decision_inputs": {}}

    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)
    assert cli.main(["phase3", "--model", "b32-openai"]) == 0
    path = Path("results/phase3/b32-openai.json")
    kept = path.read_bytes()
    _stub_phase3(monkeypatch, calls, failing=("b32-openai",))

    with pytest.raises(RuntimeError, match=r"^size mismatch in b32-openai$"):
        cli.main(["phase3", "--model", "b32-openai"])

    assert path.read_bytes() == kept


def test_phase3_records_a_load_failure_beside_a_result_of_another_seed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []
    _stub_phase3(monkeypatch, calls)

    def measure(encoder: Any, *args: Any, seed: int, **_: Any) -> Any:
        return {"model": "b32-openai", "seed": seed, "decision_inputs": {}}

    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)
    argv = ["phase3", "--model", "b32-openai", "--run", "p3-s1"]
    assert cli.main([*argv, "--seed", "1"]) == 0
    _stub_phase3(monkeypatch, calls, failing=("b32-openai",))

    assert cli.main([*argv, "--seed", "0"]) == 1

    body = json.loads(Path("results/p3-s1/b32-openai.json").read_text("utf-8"))
    assert body["metrics"]["load_failed"] == (
        "RuntimeError: size mismatch in b32-openai"
    )
