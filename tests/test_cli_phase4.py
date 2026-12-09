"""Tests the Phase 4 commands and that every existing command is unchanged."""

import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from clipfam import cli
from clipfam import phase3_pipeline
from clipfam import phase4_pipeline
from clipfam import phase4_registry
from clipfam import phase4_run

_FIXTURES = Path(__file__).parent / "fixtures" / "phase4_cli"
_HELP = _FIXTURES / "help"
_TOP_LEVEL = "clipfam"
_EXISTING = sorted(
    path.stem for path in _HELP.glob("*.txt") if path.stem != _TOP_LEVEL
)
_NEW_COMMANDS = ("phase4-reference", "phase4")
_LATER_COMMANDS = ("phase5-split", "phase5", "phase5-step-b")
"""Commands added after Phase 4; the snapshots predate them."""
_PROVENANCE = ("git_dirty", "git_sha", "package_versions")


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


def _portable(text: str) -> str:
    # The snapshots were captured on Windows, where default paths print with
    # a backslash; both separators have one character, so wrapping matches.
    return text.replace("\\", "/")


def _without_new_commands(text: str) -> str:
    added = (*_NEW_COMMANDS, *_LATER_COMMANDS)
    for name in added:
        text = text.replace(f",{name}}}", "}").replace(f",{name},", ",")
    kept = []
    skipping = False
    for line in text.splitlines(keepends=True):
        if any(line.startswith(f"    {name} ") for name in added):
            skipping = True
            continue
        if skipping and line.startswith(" " * 24):
            continue
        skipping = False
        kept.append(line)
    return "".join(kept)


def test_the_snapshots_cover_every_existing_command() -> None:
    new = {*_NEW_COMMANDS, *_LATER_COMMANDS}

    assert sorted(set(_subcommands()) - new) == _EXISTING
    assert len(_EXISTING) == 17


@pytest.mark.parametrize("command", _EXISTING)
def test_existing_command_help_is_byte_identical(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    snapshot = (_HELP / f"{command}.txt").read_text(encoding="utf-8")

    text = _subcommands()[command].format_help()

    assert _portable(text) == _portable(snapshot)


def test_top_level_help_differs_only_by_the_new_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    snapshot = (_HELP / f"{_TOP_LEVEL}.txt").read_text(encoding="utf-8")

    text = cli._parser().format_help()

    assert all(f"    {name} " in text for name in _NEW_COMMANDS)
    assert _without_new_commands(text) == snapshot


def test_fetch_without_phase4_keeps_fetching_only_the_counts(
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
        cli.phase4_run,
        "load_pinned_tables",
        lambda: calls.append("phase4"),
    )

    assert cli.main(["fetch"]) == 0

    body = json.loads(Path("results/fetch/fetch.json").read_text("utf-8"))
    assert calls == ["counts"]
    assert body["metrics"]["assets"]["counts"] == [
        {"path": str(counts), "bytes": 5}
    ]
    assert not Path("results/phase4-fetch").exists()


def _stub_phase3(monkeypatch: pytest.MonkeyPatch) -> None:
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
        return {
            "model": encoder._run.spec.name,
            "seed": seed,
            "settings": str(settings),
            "rho": [0.125, -0.5, 1e-9],
        }

    monkeypatch.setattr(
        phase3_pipeline, "read_covariates", lambda results_dir: {}
    )
    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", lambda: benchmarks)
    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)
    monkeypatch.setattr(
        cli.phase3_registry, "fetch_model_files", lambda spec: ()
    )
    monkeypatch.setattr(phase3_pipeline, "update_decision", lambda *args: None)
    monkeypatch.setattr(cli, "_check_device", lambda device: None)


def test_a_cached_phase3_rerun_writes_the_same_json(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_phase3(monkeypatch)
    snapshot = json.loads(
        (_FIXTURES / "phase3-b32-openai.json").read_text(encoding="utf-8")
    )

    assert cli.main(["phase3", "--model", "b32-openai"]) == 0

    body = json.loads(Path("results/phase3/b32-openai.json").read_text("utf-8"))
    for key in _PROVENANCE:
        body.pop(key)
        snapshot.pop(key)
    assert body == snapshot


@pytest.mark.parametrize("command", _NEW_COMMANDS)
def test_new_command_help_names_the_phase4_fetch(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "200")

    text = _subcommands()[command].format_help()

    assert "clipfam fetch --phase4 [--replay]" in text


def test_phase4_reference_exports_from_the_committed_results(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    loaded: list[str] = []

    def export(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(cli.phase4_run, "export_references", export)
    monkeypatch.setattr(cli, "_check_device", lambda device: None)
    monkeypatch.setattr(
        cli.phase3_registry,
        "fetch_model_files",
        lambda spec: loaded.append(spec.name) or (),
    )

    assert cli.main(["phase4-reference"]) == 0

    (call,) = calls
    assert call["results_dir"] == Path("results")
    assert call["cache_dir"] == Path("cache")
    assert call["out_dir"] == Path("results") / phase4_run.REFERENCE_RUN
    assert loaded == []
    call["embedder"]("dfn-b16-dfn2b")
    assert loaded == ["dfn-b16-dfn2b"]
    assert not Path("results/phase4-reference/summary.md").exists()


def _stub_phase4_fetch(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    prepared = SimpleNamespace(name="prepared")
    monkeypatch.setattr(
        cli.phase4_run,
        "load_pinned_tables",
        lambda folder: calls.append(f"tables {folder.as_posix()}") or "tables",
    )
    monkeypatch.setattr(cli.phase4_run, "prepare", lambda tables: prepared)
    monkeypatch.setattr(
        cli.phase4_run,
        "load_coverage",
        lambda results_dir: calls.append("coverage") or {"pool": 1},
    )
    monkeypatch.setattr(
        cli.phase4_run,
        "phase3_images",
        lambda: calls.append("phase3 images") or iter(()),
    )
    monkeypatch.setattr(
        cli.phase4_benchmarks, "build_inventory", lambda images: ("inventory",)
    )
    monkeypatch.setattr(
        cli.phase4_run, "coco_reader", lambda found: "read coco"
    )

    def obtainer(found: Any, store: Any, **kwargs: Any) -> str:
        assert found is prepared
        assert store.root == Path("data/phase4")
        assert kwargs == {
            "read_coco": "read coco",
            "fetch_pixmo_many": phase4_registry.fetch_images,
        }
        calls.append("obtainer")
        return "obtain"

    def fetch(found: Any, **kwargs: Any) -> Any:
        assert found is prepared
        assert kwargs == {
            "inventory": ("inventory",),
            "coverage": {"pool": 1},
            "obtain": "obtain",
            "out_dir": Path("results") / phase4_run.FETCH_RUN,
        }
        calls.append("fetch")
        return SimpleNamespace(status={"coco-fresh": "available"})

    def replay(found: Any, **kwargs: Any) -> dict[str, Any]:
        assert found is prepared
        assert kwargs == {
            "coverage": {"pool": 1},
            "fetch_dir": Path("results") / phase4_run.FETCH_RUN,
        }
        calls.append("replay")
        return {}

    monkeypatch.setattr(cli.phase4_run, "obtainer", obtainer)
    monkeypatch.setattr(cli.phase4_run, "fetch", fetch)
    monkeypatch.setattr(cli.phase4_run, "replay_fetch", replay)


def test_fetch_phase4_runs_the_walk_and_nothing_else(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _stub_phase4_fetch(monkeypatch, calls)
    monkeypatch.setattr(
        cli.fetch, "fetch_counts", lambda path: calls.append("counts") or ()
    )

    assert cli.main(["fetch", "--phase4"]) == 0

    assert calls == [
        "tables data/phase4/reference",
        "coverage",
        "phase3 images",
        "obtainer",
        "fetch",
    ]
    assert not Path("results/fetch").exists()


def test_fetch_phase4_replay_runs_only_the_replay(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _stub_phase4_fetch(monkeypatch, calls)

    assert cli.main(["fetch", "--phase4", "--replay"]) == 0

    assert calls == ["tables data/phase4/reference", "coverage", "replay"]
    assert not Path("results/fetch").exists()


def test_a_failed_replay_exits_1_with_the_gate_message(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []
    _stub_phase4_fetch(monkeypatch, calls)

    def replay(found: Any, **kwargs: Any) -> dict[str, Any]:
        raise phase4_registry.IntegrityError("Gate G4: an overlap")

    monkeypatch.setattr(cli.phase4_run, "replay_fetch", replay)

    assert cli.main(["fetch", "--phase4", "--replay"]) == 1

    assert capsys.readouterr().err == "clipfam fetch: Gate G4: an overlap\n"
    assert not Path("results/phase4-fetch").exists()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["fetch", "--replay"], "--replay requires --phase4"),
        (["fetch", "--phase4", "--counts"], "--phase4 takes no other option"),
        (["fetch", "--phase4", "--all"], "--phase4 takes no other option"),
        (["fetch", "--phase4", "--run", "x"], "--phase4 takes no other option"),
        (
            ["fetch", "--phase4", "--seed", "1"],
            "--phase4 takes no other option",
        ),
        (
            ["fetch", "--phase4", "--replay", "--model", "all"],
            "--phase4 takes no other option",
        ),
        (
            ["fetch", "--phase4", "--device", "cuda"],
            "--phase4 takes no other option",
        ),
    ],
)
def test_fetch_refuses_a_replay_or_mix_outside_phase4(
    argv: list[str],
    message: str,
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)

    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def _stub_phase4(monkeypatch: pytest.MonkeyPatch, calls: list[Any]) -> None:
    manifests = {"coco-fresh": "manifest"}
    monkeypatch.setattr(cli, "_check_device", lambda device: None)
    monkeypatch.setattr(
        cli.phase4_pipeline, "load_manifests", lambda folder: manifests
    )
    monkeypatch.setattr(
        cli.phase4_run,
        "check_freshness",
        lambda folder, found: calls.append(("fresh", folder, found)),
    )
    monkeypatch.setattr(
        cli.phase4_pipeline, "load_references", lambda folder: {"refs": folder}
    )
    monkeypatch.setattr(
        cli.phase4_pipeline,
        "committed_scalars",
        lambda result: {"from": result["checkpoint"]},
    )
    monkeypatch.setattr(
        cli.phase3_registry,
        "fetch_model_files",
        lambda spec: calls.append(("files", spec.name)) or (),
    )

    def run_checkpoint(encoder: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(("run", kwargs))
        return {"checkpoint": kwargs["checkpoint"], "seed": 0, "x": 0.5}

    monkeypatch.setattr(cli.phase4_run, "run_checkpoint", run_checkpoint)
    monkeypatch.setattr(
        cli.phase4_run,
        "update_decision",
        lambda folder, found: calls.append(("decision", folder, found)),
    )


def _phase3_result(name: str) -> None:
    path = Path("results/phase3") / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"checkpoint": name}), encoding="utf-8")


def test_phase4_writes_the_record_and_updates_the_decision(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    _phase3_result("dfn-b16-dfn2b")
    spec = cli.phase3_registry.PHASE3_MODEL_SPECS["dfn-b16-dfn2b"]
    fetch_dir = Path("results") / phase4_run.FETCH_RUN
    manifests = {"coco-fresh": "manifest"}

    assert cli.main(["phase4", "--model", "dfn-b16-dfn2b"]) == 0

    record = Path("results/phase4/dfn-b16-dfn2b.json").read_text("utf-8")
    assert record == phase4_pipeline.metrics_json(
        {"checkpoint": "dfn-b16-dfn2b", "seed": 0, "x": 0.5}
    )
    (fresh, files, (_, run), decision) = calls
    assert fresh == ("fresh", fetch_dir, manifests)
    assert files == ("files", "dfn-b16-dfn2b")
    assert run["checkpoint"] == "dfn-b16-dfn2b"
    assert run["references"] == {
        "refs": Path("results") / phase4_run.REFERENCE_RUN
    }
    assert run["manifests"] == manifests
    assert run["committed"] == {"from": "dfn-b16-dfn2b"}
    assert run["cache_dir"] == Path("cache/dfn-b16-dfn2b")
    assert run["checkpoint_pin"] == phase4_run.checkpoint_pin(spec)
    assert run["preprocess"] == phase4_run.preprocess_id(
        cli.metadata.version("open-clip-torch")
    )
    assert run["read_image"].__self__.root == Path("data/phase4")
    assert decision == ("decision", Path("results/phase4"), manifests)
    assert Path("results/phase4/summary.md").is_file()


def test_phase4_all_runs_the_18_checkpoints_in_order(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    for name in phase4_pipeline.CHECKPOINTS:
        _phase3_result(name)

    assert cli.main(["phase4", "--run", "phase4-try"]) == 0

    ran = [call[1]["checkpoint"] for call in calls if call[0] == "run"]
    assert ran == list(phase4_pipeline.CHECKPOINTS)
    assert sorted(
        path.stem for path in Path("results/phase4-try").glob("*.json")
    ) == sorted(phase4_pipeline.CHECKPOINTS)


def test_phase4_refuses_to_run_without_the_g4_record(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[Any] = []
    check_freshness = phase4_run.check_freshness
    _stub_phase4(monkeypatch, calls)
    monkeypatch.setattr(cli.phase4_run, "check_freshness", check_freshness)
    _phase3_result("b32-openai")

    assert cli.main(["phase4", "--model", "b32-openai"]) == 1

    assert "Gate G4: no " in capsys.readouterr().err
    assert calls == []
    assert not Path("results/phase4").exists()


def test_a_checkpoint_that_fails_to_embed_stops_the_run(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    _phase3_result("b32-openai")

    def run_checkpoint(encoder: Any, **kwargs: Any) -> dict[str, Any]:
        with phase3_pipeline.checkpoint_errors():
            raise KeyError("visual.proj")

    monkeypatch.setattr(cli.phase4_run, "run_checkpoint", run_checkpoint)

    assert cli.main(["phase4", "--model", "b32-openai"]) == 1

    assert "b32-openai could not be loaded or embedded" in (
        capsys.readouterr().err
    )
    assert not Path("results/phase4/b32-openai.json").exists()


def test_phase4_reference_reports_a_checkpoint_error_in_one_line(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def export(**kwargs: Any) -> dict[str, Any]:
        with phase3_pipeline.checkpoint_errors():
            raise KeyError("visual.proj")

    monkeypatch.setattr(cli.phase4_run, "export_references", export)
    monkeypatch.setattr(cli, "_check_device", lambda device: None)

    assert cli.main(["phase4-reference"]) == 1

    err = capsys.readouterr().err
    assert err.startswith("clipfam phase4-reference: ")
    assert "could not be loaded or embedded" in err
    assert err.count("\n") == 1
    assert not Path("results/phase4-reference").exists()


def _references(reconstructed: tuple[str, ...]) -> dict[str, Any]:
    return {
        name: SimpleNamespace(
            route="reconstructed" if name in reconstructed else "verified"
        )
        for name in phase4_pipeline.CHECKPOINTS
    }


def test_phase4_writes_the_verdict_and_the_reconstructed_checkpoints(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    _phase3_result("b32-openai")
    rebuilt = phase4_pipeline.CHECKPOINTS[4:6]
    monkeypatch.setattr(
        cli.phase4_pipeline, "load_references", lambda f: _references(rebuilt)
    )
    decided = SimpleNamespace(
        decision="HOLD",
        reasons=("P1: 9 of 18 checkpoints pass", "P3: undefined"),
    )
    monkeypatch.setattr(
        cli.phase4_run, "update_decision", lambda folder, found: decided
    )

    assert cli.main(["phase4", "--model", "b32-openai"]) == 0

    text = Path("results/phase4/summary.md").read_text("utf-8")
    assert "Decision: **HOLD**" in text
    assert "- P1: 9 of 18 checkpoints pass\n- P3: undefined\n" in text
    assert (
        "- Reconstructed reference directions (Route B): "
        f"{rebuilt[0]}, {rebuilt[1]}\n"
    ) in text


def test_a_partial_phase4_run_keeps_no_earlier_verdict(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    _phase3_result("b32-openai")
    run_dir = Path("results/phase4")
    run_dir.mkdir(parents=True)
    (run_dir / "summary.md").write_text(
        "# Run: phase4\n\nDecision: **CONTINUE**\n\n- old\n", "utf-8"
    )

    assert cli.main(["phase4", "--model", "b32-openai"]) == 0

    text = (run_dir / "summary.md").read_text("utf-8")
    assert "Decision:" not in text
    assert "- [b32-openai.json](b32-openai.json)" in text


def test_a_failed_checkpoint_removes_the_earlier_decision_first(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    _phase3_result("b32-openai")
    run_dir = Path("results/phase4")
    run_dir.mkdir(parents=True)
    (run_dir / phase4_run.DECISION).write_text("{}", "utf-8")
    (run_dir / "summary.md").write_text(
        "# Run: phase4\n\nDecision: **CONTINUE**\n", "utf-8"
    )
    (run_dir / "b32-openai.json").write_text("{}", "utf-8")

    def run_checkpoint(encoder: Any, **kwargs: Any) -> dict[str, Any]:
        with phase3_pipeline.checkpoint_errors():
            raise KeyError("visual.proj")

    monkeypatch.setattr(cli.phase4_run, "run_checkpoint", run_checkpoint)

    assert cli.main(["phase4", "--model", "b32-openai"]) == 1

    assert not (run_dir / phase4_run.DECISION).exists()
    assert not (run_dir / "summary.md").exists()


def test_phase4_all_stopped_at_a_checkpoint_resumes_with_the_same_records(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []
    _stub_phase4(monkeypatch, calls)
    for name in phase4_pipeline.CHECKPOINTS:
        _phase3_result(name)
    stops = [phase4_pipeline.CHECKPOINTS[7]]

    def run_checkpoint(encoder: Any, **kwargs: Any) -> dict[str, Any]:
        name = kwargs["checkpoint"]
        if name in stops:
            stops.remove(name)
            with phase3_pipeline.checkpoint_errors():
                raise RuntimeError("out of memory")
        return {"checkpoint": name, "seed": 0, "x": len(name) / 10}

    monkeypatch.setattr(cli.phase4_run, "run_checkpoint", run_checkpoint)
    stops.clear()
    assert cli.main(["phase4", "--run", "straight"]) == 0
    stops.append(phase4_pipeline.CHECKPOINTS[7])
    calls.clear()

    assert cli.main(["phase4", "--run", "resumed"]) == 1
    written = sorted(p.stem for p in Path("results/resumed").glob("*.json"))
    assert written == sorted(phase4_pipeline.CHECKPOINTS[:7])
    assert (
        "decision",
        Path("results/resumed"),
        {"coco-fresh": "manifest"},
    ) not in calls
    assert cli.main(["phase4", "--run", "resumed"]) == 0

    for name in phase4_pipeline.CHECKPOINTS:
        assert Path(f"results/resumed/{name}.json").read_bytes() == (
            Path(f"results/straight/{name}.json").read_bytes()
        )
    assert (
        "decision",
        Path("results/resumed"),
        {"coco-fresh": "manifest"},
    ) in calls
