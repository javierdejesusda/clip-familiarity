"""Exercises run commands against tiny local fixtures and stub CLIP towers."""

import functools
import hashlib
from importlib import metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import wordfreq

from clipfam import captions
from clipfam import concepts
from clipfam import countbench as countbench_data
from clipfam import dotarrays
from clipfam import embed
from clipfam import features
from clipfam import fetch
from clipfam import figures
from clipfam import letitwag
from clipfam import models
from clipfam.analysis import countbench as countbench_analysis
from clipfam.analysis import gates
from clipfam.analysis import number


def test_entry_point_module_exists() -> None:
    assert importlib.util.find_spec("clipfam.cli") is not None


@pytest.fixture
def cli() -> Any:
    assert importlib.util.find_spec("clipfam.cli") is not None
    return importlib.import_module("clipfam.cli")


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **_: "deadbeef" if args[1] == "rev-parse" else "",
    )
    class_names = tuple(f"class {i}" for i in range(14))
    names = [*class_names, *(f"item {i}" for i in range(46))]
    table = pd.DataFrame(
        {
            "concept": names,
            "group": ["first"] * 20 + ["second"] * 20 + ["third"] * 20,
            "log_count": np.log1p(np.arange(1, 61)),
        }
    )
    calls: list[tuple[Any, ...]] = []

    def asset(name: str, size: int) -> Path:
        path = tmp_path / name
        path.write_bytes(bytes(size))
        return path

    def fetch_counts(path: Path) -> tuple[Path, ...]:
        calls.append(("counts", path))
        return (asset("counts.json", 5),)

    def fetch_weights(spec: models.ModelSpec) -> Path:
        calls.append(("weights", spec.name))
        return asset(spec.name, 11)

    def fetch_shards(
        dataset: str, shard_indices: tuple[int, ...] | None = None
    ) -> tuple[Path, ...]:
        calls.append(("shards", dataset, shard_indices))
        return (asset(f"{dataset}.parquet", 13),)

    def shard_rows(
        paths: tuple[Path, ...], per_class_cap: int | None = None
    ) -> Any:
        calls.append(("rows", paths[0].stem, per_class_cap))
        for j in range(2):
            for label in range(2, 14):
                color = (label, j, 0)
                yield letitwag.ImageRow(
                    Image.new("RGB", (1, 1), color), label, class_names[label]
                )

    def make_handle(spec: models.ModelSpec, device: str) -> SimpleNamespace:
        calls.append(("model", spec.name, device))
        return SimpleNamespace(logit_scale=10.0)

    def embed_texts(
        handle: Any, texts: tuple[str, ...], templates: str, batch_size: int
    ) -> np.ndarray:
        calls.append(("text", templates, len(texts), batch_size))
        matrix = np.eye(len(class_names))
        rng = np.random.default_rng(0)
        return np.stack(
            [
                matrix[class_names.index(text)]
                if text in class_names
                else rng.normal(size=len(class_names))
                for text in texts
            ]
        )

    def embed_images(handle: Any, images: Any, batch_size: int) -> np.ndarray:
        calls.append(("image", batch_size))
        matrix = np.eye(len(class_names))
        return np.stack(
            [
                (1.0 + j) * matrix[(label + j) % len(class_names)]
                for label, j, _ in (image.getpixel((0, 0)) for image in images)
            ]
        )

    def wordnet_rows(texts: tuple[str, ...]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "depth": [
                    0 if i % 3 == 0 else i % 7 for i in range(len(texts))
                ],
                "polysemy": np.arange(len(texts)) % 5,
                "has_synset": np.arange(len(texts)) % 3 != 0,
                "has_head_synset": np.arange(len(texts)) % 6 == 0,
                "supersense": [
                    "noun.food" if i < len(texts) // 2 else "noun.animal"
                    for i in range(len(texts))
                ],
            }
        )

    monkeypatch.setattr(
        concepts, "load_counts", lambda *a: (table, {"count_conflicts": {}})
    )
    monkeypatch.setattr(fetch, "fetch_counts", fetch_counts)
    monkeypatch.setattr(fetch, "fetch_image_shards", fetch_shards)
    monkeypatch.setattr(models, "fetch_model", fetch_weights)
    monkeypatch.setattr(models, "load_model", make_handle)
    monkeypatch.setattr(letitwag, "shard_class_names", lambda path: class_names)
    monkeypatch.setattr(letitwag, "iter_image_rows", shard_rows)
    monkeypatch.setattr(embed, "embed_texts", embed_texts)
    monkeypatch.setattr(embed, "embed_images", embed_images)
    monkeypatch.setattr(
        embed, "token_counts", lambda handle, texts: np.arange(len(texts)) % 3
    )
    monkeypatch.setattr(features, "wordnet_features", wordnet_rows)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return calls


def _artifact(run: str, step: str) -> dict[str, Any]:
    path = Path("results", run, f"{step}.json")
    body = json.loads(
        path.read_text(encoding="utf-8"), parse_constant=pytest.fail
    )
    assert set(body) == {
        "count_kind",
        "git_sha",
        "git_dirty",
        "inputs",
        "metrics",
        "model_spec",
        "package_versions",
        "seeds",
    }
    assert body["git_sha"] == "deadbeef"
    assert body["git_dirty"] is False
    assert body["package_versions"]["clipfam"]
    return body


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["invalid"],
        ["seen", "--count-kind", "invalid"],
        ["smoke", "--run", "../x"],
    ],
)
def test_parser_rejects_invalid_arguments(
    cli: Any, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_help_lists_commands(
    cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "fetch",
        "embed-text",
        "embed-images",
        "seen",
        "known",
        "ladder",
        "pilot",
        "smoke",
        "gates",
    ):
        assert command in help_text


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("seen", ["--count-kind", "lemmatized", "--template", "photo"]),
        ("known", ["--dataset", "cifar100"]),
        ("embed-text", ["--count-kind", "lemmatized", "--template", "photo"]),
        ("embed-images", ["--dataset", "cifar100"]),
    ],
)
def test_single_step_uses_its_own_results_directory(
    cli: Any, workspace: Any, command: str, args: list[str]
) -> None:
    root = Path("results/pilot")
    root.mkdir(parents=True)
    prior = root / f"{command}.json"
    prior.write_text('{"original": true}\n', encoding="utf-8")
    summary = root / "summary.md"
    summary.write_text("# Run: pilot\n\nDecision: **kill**\n", encoding="utf-8")

    assert cli.main([command, *args]) == 0
    assert json.loads(prior.read_text(encoding="utf-8")) == {"original": True}
    _artifact(command, command)
    assert Path("results", command, "summary.md").is_file()
    assert "Decision: **kill**" in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("options", "weight_count", "datasets"),
    [
        (["--counts"], 0, []),
        (["--weights", "--model", "b32-400m-3b"], 1, []),
        (["--weights", "--model", "all"], 4, []),
        (["--let-it-wag", "--cifar100"], 0, ["let-it-wag", "cifar100"]),
        (["--all"], 4, ["let-it-wag", "cifar100"]),
    ],
)
def test_fetch_reports_requested_assets(
    cli: Any,
    workspace: Any,
    options: list[str],
    weight_count: int,
    datasets: list[str],
) -> None:
    assert cli.main(["fetch", "--run", "offline", *options]) == 0
    body = _artifact("offline", "fetch")
    counts = bool({"--counts", "--all"}.intersection(options))
    assert len([call for call in workspace if call[0] == "counts"]) == counts
    assert (
        len([call for call in workspace if call[0] == "weights"])
        == weight_count
    )
    assert [call[1] for call in workspace if call[0] == "shards"] == datasets
    assert body["metrics"]["total_bytes"] == (
        counts * 5 + weight_count * 11 + len(datasets) * 13
    )
    assert Path("results/offline/summary.md").is_file()


def test_fetch_can_write_to_an_external_results_directory(
    cli: Any, workspace: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "external"
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(output))
    assert cli.main(["fetch", "--counts"]) == 0
    assert (output / "fetch" / "fetch.json").is_file()
    assert (output / "fetch" / "summary.md").is_file()
    assert not Path("results").exists()


def test_text_embedding_cache_is_reused_by_seen(
    cli: Any, workspace: Any
) -> None:
    args = [
        "--run",
        "offline",
        "--count-kind",
        "lemmatized",
        "--template",
        "raw",
    ]
    assert (
        cli.main(["embed-text", "--device", "cpu", "--seed", "9", *args]) == 0
    )
    body = _artifact("offline", "embed-text")
    assert body["seeds"] == {"seed": 9}
    assert body["inputs"]["device"] == "cpu"
    assert body["count_kind"] == "lemmatized"
    cache = Path(body["metrics"]["lemmatized"]["raw"]["cache"])
    assert cache.is_file()
    assert (
        json.loads(cache.with_suffix(".json").read_text())["template"] == "raw"
    )
    with np.load(cache) as arrays:
        assert arrays["raw"].shape == (60, 14)
        assert len(arrays["token_counts"]) == 60
    assert cli.main(["seen", "--grouping", "supersense", *args]) == 0
    seen_body = _artifact("offline", "seen")
    metrics = seen_body["metrics"]["lemmatized"]["raw"]
    ridge = metrics["methods"]["ridge"]
    assert set(ridge["schemes"]) == {"kfold", "logo"}
    assert set(ridge["schemes"]["logo"]["within_group"]["per_group"]) == {
        "noun.animal",
        "noun.food",
    }
    assert set(metrics["control_spearman"]) == {
        "norm",
        "token_count",
        "wordnet_depth",
        "polysemy",
        "has_synset",
        "has_head_synset",
        "centroid_proximity",
    }
    assert sum(call[0] == "text" for call in workspace) == 1
    assert sum(call[0] == "model" for call in workspace) == 1


def test_image_embeddings_feed_class_held_out_known(
    cli: Any, workspace: Any
) -> None:
    args = ["--run", "offline", "--dataset", "cifar100", "--device", "cpu"]
    assert cli.main(["embed-images", *args]) == 0
    body = _artifact("offline", "embed-images")
    cache = Path(body["metrics"]["cifar100"]["cache"])
    assert body["metrics"]["cifar100"]["shards"] == ["cifar100.parquet"]
    with np.load(cache) as arrays:
        assert arrays["raw"].shape == (24, 14)
        assert arrays["labels"].tolist() == list(range(2, 14)) * 2
    assert cli.main(["known", *args]) == 0
    body = _artifact("offline", "known")
    assert body["count_kind"] == "rampp0.7"
    result = body["metrics"]["cifar100"]
    assert result["zero_shot_accuracy"] == 0.5
    assert result["zero_shot"]["correct"] == [True] * 12 + [False] * 12
    assert len(result["zero_shot"]["msp"]) == 24
    assert body["inputs"]["class_text_representation"] == "normalized_ensemble"
    assert result["norm"] == [1.0] * 12 + [2.0] * 12
    assert set(result["auroc"]) == {
        "mcm",
        "norm",
        "mcm+norm",
        "mcm+norm+seen_image",
        "mcm+norm+seen_text",
        "mcm+norm+known",
        "msp",
        "msp+norm",
        "msp+norm+seen_image",
        "msp+norm+seen_text",
        "msp+norm+known",
    }
    assert set(result["cosines"]) == {
        "known_vs_seen_image",
        "known_vs_seen_text",
        "seen_image_vs_seen_text",
    }
    assert (
        len(result["cosines"]["known_vs_seen_text"]["permutation_samples"])
        == 100
    )
    assert sum(call[0] == "image" for call in workspace) == 1


def test_embedding_cache_version_invalidates_all_cache_types(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def caches(run: str) -> set[Path]:
        assert cli.main(["embed-text", "--run", run]) == 0
        assert cli.main(["embed-images", "--run", run]) == 0
        text = _artifact(run, "embed-text")["metrics"]
        images = _artifact(run, "embed-images")["metrics"]
        return {
            Path(entry["cache"])
            for templates in text.values()
            for entry in templates.values()
        } | {
            Path(entry[key])
            for entry in images.values()
            for key in ("cache", "class_text_cache")
        }

    before = caches("current")
    monkeypatch.setattr(cli, "_CACHE_VERSION", 9999, raising=False)
    after = caches("next")
    assert len(before) == len(after) == 7
    assert before.isdisjoint(after)
    assert all(path.is_file() for path in before | after)


def test_supersense_within_group_metrics_skip_unknown_concepts(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    wordnet_features = features.wordnet_features

    def lexical_rows(texts: tuple[str, ...]) -> pd.DataFrame:
        words = wordnet_features(texts)
        words["supersense"] = (
            ["noun.food"] * 20 + ["noun.animal"] * 20 + [None] * 20
        )
        words["has_head_synset"] = np.arange(len(texts)) % 3 == 0
        return words

    monkeypatch.setattr(features, "wordnet_features", lexical_rows)
    assert (
        cli.main(
            [
                "seen",
                "--grouping",
                "supersense",
                "--count-kind",
                "lemmatized",
                "--template",
                "photo",
                "--run",
                "lexical",
            ]
        )
        == 0
    )
    metrics = _artifact("lexical", "seen")["metrics"]["lemmatized"]["photo"]
    logo = metrics["methods"]["ridge"]["schemes"]["logo"]
    assert logo["partial_spearman_n"] == 60
    for within in (
        logo["within_group"],
        logo["permutation_null"]["within_group"],
        metrics["random_band"]["within_group"],
        metrics["control_within_group"]["norm"],
    ):
        assert set(within["per_group"]) == {"noun.food", "noun.animal"}
    within = logo["within_group"]
    assert within["mean"] == pytest.approx(
        sum(within["per_group"].values()) / 2
    )
    assert {"has_synset", "has_head_synset"} <= set(metrics["control_spearman"])


def test_let_it_wag_class_prompts_keep_label_suffixes_and_map_counts(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_names = letitwag.shard_class_names
    load_counts = concepts.load_counts
    encode = embed.embed_texts
    labels = ("707-320_aircraft", "Acadian_Flycatcher_bird")
    seen_prompts = []

    def names(path: Path) -> tuple[str, ...]:
        original = original_names(path)
        return (
            original[:2] + labels + original[4:]
            if path.stem == "let-it-wag"
            else original
        )

    def counts(path, kind):
        table, count_report = load_counts(path, kind)
        table = table.copy()
        table.loc[2:3, "concept"] = ["707-320", "Acadian Flycatcher"]
        return table, count_report

    def record_prompts(handle, texts, template, batch_size):
        if template == "ensemble":
            seen_prompts.append(texts)
        return encode(handle, texts, template, batch_size)

    monkeypatch.setattr(letitwag, "shard_class_names", names)
    monkeypatch.setattr(concepts, "load_counts", counts)
    monkeypatch.setattr(embed, "embed_texts", record_prompts)
    assert cli.main(["known", "--dataset", "let-it-wag", "--run", "wag"]) == 0
    result = _artifact("wag", "known")["metrics"]["let-it-wag"]
    assert result["unmatched_labels"] == []
    assert result["class_log_counts"]["2"] == pytest.approx(np.log1p(3))
    assert result["class_log_counts"]["3"] == pytest.approx(np.log1p(4))
    assert seen_prompts[0][2:4] == (
        "707-320 aircraft",
        "Acadian Flycatcher bird",
    )


def test_smoke_text_refit_includes_sampled_image_classes(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_SMOKE_CONCEPTS", 30)
    assert cli.main(["smoke"]) == 0
    text = _artifact("smoke", "seen")["metrics"]["integrated_tlemmatized_i0.7"][
        "photo"
    ]
    assert (
        text["methods"]["ridge"]["schemes"]["logo"]["partial_spearman_n"] == 30
    )
    images = _artifact("smoke", "known")["metrics"]["cifar100"]
    refit = images["text_refit"]
    assert 30 < refit["concepts"] <= 42
    assert Path(refit["embedding_cache"]).is_file()
    assert all(score is not None for score in images["seen_text_scores"])


def test_missing_counts_is_a_failed_command(
    cli: Any,
    workspace: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def missing(*args: Any) -> None:
        raise FileNotFoundError("No count files. Run fetch first.")

    monkeypatch.setattr(concepts, "load_counts", missing)
    assert cli.main(["seen", "--run", "offline"]) == 1
    assert "Run fetch first" in capsys.readouterr().err
    assert not Path("results/offline").exists()


def test_ladder_reports_four_sample_budgets(cli: Any, workspace: Any) -> None:
    assert cli.main(["ladder", "--run", "offline"]) == 0
    body = _artifact("offline", "ladder")
    entries = body["metrics"]["checkpoints"]
    assert {entry["model_spec"]["name"] for entry in entries} == set(
        models.MODEL_SPECS
    )
    assert [entry["samples_seen"] for entry in entries] == sorted(
        spec.samples_seen for spec in models.MODEL_SPECS.values()
    )
    assert all(
        {"held_out_spearman", "within_group_spearman", "seen"} <= entry.keys()
        for entry in entries
    )
    assert all(call[1] == "photo" for call in workspace if call[0] == "text")
    assert Path("results/offline/summary.md").is_file()


@pytest.mark.parametrize("command", ["pilot", "smoke"])
def test_pipeline_writes_steps_and_decision(
    cli: Any, workspace: Any, command: str
) -> None:
    assert cli.main([command, "--device", "cpu"]) == 0
    for step in ("embed-text", "embed-images", "seen", "known", command):
        _artifact(command, step)
    body = _artifact(command, "seen")
    assert set(body["metrics"]) == set(fetch.COUNT_KINDS)
    assert all(
        set(variants) == {"photo", "raw", "ensemble"}
        for variants in body["metrics"].values()
    )
    if command == "smoke":
        primary = body["metrics"]["integrated_tlemmatized_i0.7"]["photo"]
        assert len(primary["random_band"]["overall_samples"]) == 20
        assert (
            len(
                primary["methods"]["ridge"]["schemes"]["logo"][
                    "permutation_null"
                ]["overall_samples"]
            )
            == 10
        )
        ensemble = body["metrics"]["integrated_tlemmatized_i0.7"]["ensemble"]
        assert (
            ensemble["control_spearman"]["norm"]
            == (primary["control_spearman"]["norm"])
        )
        assert "has_synset" in primary["control_spearman"]
        assert (
            primary["methods"]["ridge"]["schemes"]["logo"]["partial_spearman_n"]
            == 60
        )
        assert ("shards", "let-it-wag", (0,)) in workspace
        assert ("rows", "let-it-wag", 20) in workspace
        assert ("rows", "cifar100", 4) in workspace
    result = _artifact(command, command)["metrics"]
    assert result["decision"] in {"kill", "continue", "unclear"}
    summary = Path("results", command, "summary.md").read_text(encoding="utf-8")
    assert f"Decision: **{result['decision']}**" in summary
    assert "[known.json](known.json)" in summary
    assert sum(call[0] == "model" for call in workspace) == 1


@pytest.mark.slow
@pytest.mark.network
def test_real_cuda_smoke() -> None:
    completed = subprocess.run(
        ["clipfam", "smoke", "--device", "cuda"], check=False
    )
    assert completed.returncode == 0
    root = Path(os.environ.get("CLIPFAM_RESULTS_DIR", "results"), "smoke")
    for path in root.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    body = json.loads((root / "known.json").read_text(encoding="utf-8"))
    for result in body["metrics"].values():
        assert 0 < result["zero_shot_accuracy"] < 1
        assert all(0 <= auc <= 1 for auc in result["auroc"].values())
    body = json.loads((root / "seen.json").read_text(encoding="utf-8"))
    assert set(body["metrics"]) == set(fetch.COUNT_KINDS)
    assert all(
        set(variants) == {"photo", "raw", "ensemble"}
        for variants in body["metrics"].values()
    )
    primary = body["metrics"]["integrated_tlemmatized_i0.7"]["photo"]
    logo = primary["methods"]["ridge"]["schemes"]["logo"]
    assert -1 <= logo["overall"] <= 1
    assert -1 <= logo["within_group"]["mean"] <= 1
    assert "Decision:" in (root / "summary.md").read_text(encoding="utf-8")


def test_fetch_gates_selects_gate_counts_and_rn50_weights_only(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls: list[str] = []

    def download(url: str, timeout: int) -> io.BytesIO:
        urls.append(url)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    assert cli.main(["fetch", "--gates", "--run", "offline"]) == 0
    body = _artifact("offline", "fetch")
    assets = body["metrics"]["assets"]
    assert set(assets) == {"gate_counts", "rn50-cc12m", "rn50-yfcc15m"}
    assert set(body["inputs"]["selected"]) == set(assets)
    assert {Path(file["path"]).name for file in assets["gate_counts"]} == {
        f"{dataset}_{corpus}_lowercased_search_counts.json"
        for dataset in fetch.GATE_DATASETS
        for corpus in ("cc12m", "yfcc15m", "laion400m")
    }
    assert len(urls) == 27
    assert [call[1] for call in workspace if call[0] == "weights"] == [
        "rn50-cc12m",
        "rn50-yfcc15m",
    ]
    assert not [call for call in workspace if call[0] in {"counts", "shards"}]


def test_fetch_all_keeps_its_ladder_selection(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        fetch, "fetch_gate_counts", lambda *args: pytest.fail("gate counts")
    )
    assert cli.main(["fetch", "--all", "--run", "offline"]) == 0
    assets = _artifact("offline", "fetch")["metrics"]["assets"]
    assert set(assets) == {
        "counts",
        "b32-laion400m-e32",
        "b32-400m-3b",
        "b32-400m-13b",
        "b32-400m-34b",
        "let-it-wag",
        "cifar100",
    }


@pytest.mark.parametrize(
    "args",
    [
        ["seen", "--model", "rn50-cc12m"],
        ["fetch", "--weights", "--model", "rn50-yfcc15m"],
        ["gates", "--model", "b32-laion400m-e32"],
    ],
)
def test_gate_models_stay_out_of_model_choices(
    cli: Any, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def _corpus_counts(
    table: pd.DataFrame, corpus: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    shift = {"cc12m": 0, "yfcc15m": 7, "laion400m": 13}[corpus]
    counts = (np.arange(len(table)) * 5 + shift) % 61
    frame = pd.DataFrame(
        {
            "concept": table["concept"],
            "name": table["concept"],
            "group": table["group"],
            "count": counts,
            "log_count": np.log1p(counts),
        }
    )
    return frame, {
        "duplicates": {},
        "count_conflicts": {"item 1": {corpus: shift}},
    }


def test_gates_write_both_gates_and_the_decision(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary_counts = concepts.load_counts
    loads: list[tuple[str, str]] = []

    def load_counts(
        path: Path, kind: str, *, corpus: str = "laion400m", datasets=None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        table, report = primary_counts(path, kind)
        loads.append((kind, corpus))
        if kind != "lowercased":
            return table, report
        assert tuple(datasets) == fetch.GATE_DATASETS
        return _corpus_counts(table, corpus)

    monkeypatch.setattr(concepts, "load_counts", load_counts)
    monkeypatch.setattr(gates, "BOOTSTRAP_RESAMPLES", 20)
    assert cli.main(["gates", "--device", "cpu", "--seed", "3"]) == 0

    word = _artifact("gates", "wordfreq")
    assert word["count_kind"] == "integrated_tlemmatized_i0.7"
    assert word["model_spec"]["name"] == "b32-laion400m-e32"
    assert word["seeds"] == {"seed": 3}
    assert word["inputs"]["template"] == "photo"
    assert word["inputs"]["method"] == "ridge"
    assert word["inputs"]["scheme"] == "logo"
    assert word["inputs"]["grouping"] == "dataset"
    assert word["inputs"]["wordfreq_version"] == metadata.version("wordfreq")
    assert word["metrics"]["control_names"][-2:] == [
        "word_frequency",
        "has_word_frequency",
    ]
    assert {item["name"] for item in word["metrics"]["conditions"]} == {
        "partial_spearman",
        "beats_word_frequency",
    }

    specificity = _artifact("gates", "specificity")
    metrics = specificity["metrics"]
    assert specificity["count_kind"] == "lowercased"
    assert metrics["models"] == [
        "rn50-cc12m",
        "rn50-yfcc15m",
        "b32-laion400m-e32",
    ]
    assert set(specificity["model_spec"]) == set(metrics["models"])
    assert metrics["corpora"] == ["cc12m", "yfcc15m", "laion400m"]
    assert np.asarray(metrics["matrix"], dtype=float).shape == (3, 3)
    assert len(metrics["bootstrap_samples"]) == 20
    assert "fit variance is not resampled" in metrics["note"]
    inputs = specificity["inputs"]
    assert inputs["datasets"] == list(fetch.GATE_DATASETS)
    assert inputs["group_corpus"] == "laion400m"
    assert inputs["concepts"] == 60
    assert inputs["count_report"]["corpora"]["yfcc15m"]["count_conflicts"] == {
        "item 1": {"yfcc15m": 7}
    }
    assert set(inputs["embedding_caches"]) == set(metrics["models"])
    assert all(
        Path(path).is_file() for path in inputs["embedding_caches"].values()
    )
    assert {corpus for kind, corpus in loads if kind == "lowercased"} == {
        "cc12m",
        "yfcc15m",
        "laion400m",
    }

    verdict = _artifact("gates", "gates")
    result = verdict["metrics"]
    assert set(verdict["model_spec"]) == set(metrics["models"])
    assert verdict["inputs"]["count_kinds"] == {
        "wordfreq": "integrated_tlemmatized_i0.7",
        "specificity": "lowercased",
    }
    assert verdict["inputs"]["thresholds"] == {
        "min_partial_spearman": 0.15,
        "interval_level": 0.95,
        "bootstrap_resamples": 20,
        "min_group_size": 20,
    }
    failed = [item for item in result["conditions"] if not item["passed"]]
    assert result["decision"] == "move to P3"
    assert {"diagonal_maxima"} <= {item["name"] for item in failed}
    assert len(result["reasons"]) == len(failed)
    summary = Path("results/gates/summary.md").read_text(encoding="utf-8")
    assert "Decision: **move to P3**" in summary
    for reason in result["reasons"]:
        assert f"- {reason}" in summary
    for step in ("wordfreq", "specificity", "gates"):
        assert f"[{step}.json]({step}.json)" in summary
    assert [call[1] for call in workspace if call[0] == "model"] == [
        "b32-laion400m-e32",
        "rn50-cc12m",
        "rn50-yfcc15m",
    ]


def test_help_documents_stimuli_and_fetch_number(
    cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    for args in (["--help"], ["fetch", "--help"], ["stimuli", "--help"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(args)
        assert exit_info.value.code == 0
        assert {
            "--help": "stimuli",
            "fetch": "--number",
            "stimuli": "--out",
        }[args[0]] in capsys.readouterr().out


def test_fetch_number_selects_the_openai_b32_weights_only(
    cli: Any, workspace: Any
) -> None:
    assert cli.main(["fetch", "--number", "--run", "offline"]) == 0
    body = _artifact("offline", "fetch")
    assert set(body["metrics"]["assets"]) == {"b32-openai"}
    assert body["inputs"]["selected"] == ["b32-openai"]
    assert [call[1] for call in workspace if call[0] == "weights"] == [
        "b32-openai"
    ]
    assert not [call for call in workspace if call[0] in {"counts", "shards"}]


def test_fetch_without_options_still_fetches_only_the_counts(
    cli: Any, workspace: Any
) -> None:
    assert cli.main(["fetch", "--run", "offline"]) == 0
    assert set(_artifact("offline", "fetch")["metrics"]["assets"]) == {"counts"}
    assert [call[0] for call in workspace] == ["counts"]


@pytest.mark.parametrize(
    "args",
    [
        ["seen", "--model", "b32-openai"],
        ["fetch", "--weights", "--model", "b32-openai"],
    ],
)
def test_number_model_stays_out_of_model_choices(
    cli: Any, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.fixture
def tiny_grid(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    grid = dotarrays.grid_params
    picked = [params for _, params in zip(range(3), grid(5), strict=False)]
    monkeypatch.setattr(
        dotarrays,
        "grid_params",
        lambda seed: [p for _, p in zip(range(3), grid(seed), strict=False)],
    )
    return picked


def _manifest(folder: Path) -> list[dict[str, Any]]:
    lines = (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_stimuli_writes_pngs_with_a_matching_manifest(
    cli: Any, tiny_grid: list[Any], tmp_path: Path
) -> None:
    out = tmp_path / "stimuli"
    assert cli.main(["stimuli", "--seed", "5", "--out", str(out)]) == 0
    records = _manifest(out)
    assert len(records) == len(tiny_grid)
    for record, params in zip(records, tiny_grid, strict=True):
        image = dotarrays.render(params)
        assert record == {
            "file": record["file"],
            **dotarrays.manifest_record(
                params, image, dotarrays.png_bytes(image)
            ),
        }
        assert record["seed"] == 5
        data = (out / record["file"]).read_bytes()
        assert data == dotarrays.png_bytes(image)
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
    assert len({record["file"] for record in records}) == len(records)
    assert sorted(path.name for path in out.glob("*.png")) == sorted(
        record["file"] for record in records
    )


def test_stimuli_rerun_skips_files_whose_hash_matches(
    cli: Any,
    tiny_grid: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "stimuli"
    assert cli.main(["stimuli", "--out", str(out)]) == 0
    manifest = (out / "manifest.jsonl").read_bytes()
    first, second, third = _manifest(out)
    (out / second["file"]).write_bytes(b"corrupt")
    (out / third["file"]).unlink()
    rendered: list[Any] = []
    render = dotarrays.render
    monkeypatch.setattr(
        dotarrays,
        "render",
        lambda params: rendered.append(params) or render(params),
    )
    stamp = (out / first["file"]).stat().st_mtime_ns

    assert cli.main(["stimuli", "--out", str(out)]) == 0
    assert [params.replicate for params in rendered] == [
        second["replicate"],
        third["replicate"],
    ]
    assert (out / first["file"]).stat().st_mtime_ns == stamp
    assert (out / "manifest.jsonl").read_bytes() == manifest
    for record in _manifest(out):
        data = (out / record["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]


def test_stimuli_rerenders_when_the_seed_changes(
    cli: Any, tiny_grid: list[Any], tmp_path: Path
) -> None:
    out = tmp_path / "stimuli"
    assert cli.main(["stimuli", "--out", str(out)]) == 0
    assert cli.main(["stimuli", "--seed", "5", "--out", str(out)]) == 0
    assert {record["seed"] for record in _manifest(out)} == {5}
    assert [record["sha256"] for record in _manifest(out)] == [
        hashlib.sha256(
            dotarrays.png_bytes(dotarrays.render(params))
        ).hexdigest()
        for params in tiny_grid
    ]


def test_stimuli_defaults_to_the_data_directory_without_results(
    cli: Any,
    tiny_grid: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["stimuli"]) == 0
    records = _manifest(Path("data/stimuli"))
    assert {record["seed"] for record in records} == {0}
    assert not Path("results").exists()


_NUMBER_MODELS = (
    "b32-laion400m-e32",
    "b32-openai",
    "b32-400m-3b",
    "b32-400m-13b",
    "b32-400m-34b",
)
_NUMBER_SECTIONS = {
    "primary",
    "image_reader",
    "text_reader",
    "shared_axis",
    "transfer",
    "scale",
    "zero_shot",
    "readout",
}


@functools.cache
def _stub_text(model: str, template: str, text: str) -> np.ndarray:
    key = list(f"{model}|{template}|{text}".encode())
    return np.random.default_rng(key).normal(size=8)


def _stub_image(model: str, pixel: tuple[int, int, int]) -> np.ndarray:
    rng = np.random.default_rng([*pixel, *model.encode()])
    return np.array([np.log2(pixel[0]), *rng.normal(size=7)])


def _tiny_number_stimuli(
    folder: Path,
    seed: int = 0,
    shade: int = 0,
    shapes: tuple[str, str] = ("dot", "square"),
) -> None:
    folder.mkdir(parents=True)
    lines = []
    for code, shape in enumerate(shapes):
        for n in (*dotarrays.PRIMARY_N_VALUES, 13, 16):
            for replicate in range(2):
                size_level = (n + replicate) % 3
                spacing_level = (n + 2 * replicate + code) % 3
                name = f"{shape}-{n}-{replicate}.png"
                buffer = io.BytesIO()
                pixel = (n, replicate, code + shade)
                Image.new("RGB", (2, 2), pixel).save(buffer, format="PNG")
                (folder / name).write_bytes(buffer.getvalue())
                record = {
                    "file": name,
                    "n": n,
                    "size_level": size_level,
                    "spacing_level": spacing_level,
                    "shape": shape,
                    "replicate": replicate,
                    "seed": seed,
                    "size": dotarrays.SIZE_LEVELS[size_level],
                    "spacing": dotarrays.SPACING_LEVELS[spacing_level],
                    "sha256": hashlib.sha256(buffer.getvalue()).hexdigest(),
                }
                lines.append(json.dumps(record) + "\n")
    (folder / "manifest.jsonl").write_text("".join(lines), encoding="utf-8")


@pytest.fixture
def number_workspace(
    cli: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[Any, ...]]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **_: "deadbeef" if args[1] == "rev-parse" else "",
    )
    for name, value in (
        ("NULL_SAMPLES", 4),
        ("ISOTROPIC_PAIRS", 50),
        ("AXIS_RESAMPLES", 10),
        ("SCALE_RESAMPLES", 10),
    ):
        monkeypatch.setattr(number, name, value)
    _tiny_number_stimuli(Path("data/stimuli"))
    calls: list[tuple[Any, ...]] = []

    def make_handle(spec: models.ModelSpec, device: str) -> SimpleNamespace:
        calls.append(("model", spec.name, device))
        return SimpleNamespace(logit_scale=10.0, name=spec.name)

    def embed_images(handle: Any, images: Any, batch_size: int) -> np.ndarray:
        rows = [
            _stub_image(handle.name, image.getpixel((0, 0))) for image in images
        ]
        calls.append(("image", len(rows)))
        return np.asarray(rows)

    def embed_texts(
        handle: Any, texts: tuple[str, ...], templates: str, batch_size: int
    ) -> np.ndarray:
        calls.append(("text", templates, len(texts)))
        return np.stack(
            [_stub_text(handle.name, templates, text) for text in texts]
        )

    monkeypatch.setattr(models, "load_model", make_handle)
    monkeypatch.setattr(embed, "embed_images", embed_images)
    monkeypatch.setattr(embed, "embed_texts", embed_texts)
    monkeypatch.setattr(
        embed,
        "token_counts",
        lambda handle, texts: np.array([len(text.split()) for text in texts]),
    )
    return calls


@pytest.fixture
def decision_models(cli: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_NUMBER_MODELS", _NUMBER_MODELS[:2])


def test_help_documents_the_number_command(
    cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "\n    number " in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["number", "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for option in ("--model", "--device", "--seed", "--run", "--stimuli"):
        assert option in help_text


def test_number_writes_model_steps_decision_and_summary(
    cli: Any, number_workspace: Any
) -> None:
    assert cli.main(["number"]) == 0
    for name in _NUMBER_MODELS:
        body = _artifact("number", name)
        metrics = body["metrics"]
        assert set(metrics) == _NUMBER_SECTIONS
        assert body["model_spec"]["name"] == name
        assert set(metrics["primary"]) == {
            "rho_I",
            "rho_X",
            "rho_T",
            "tau",
            "c",
        }
        assert set(metrics["shared_axis"]) == {"difference_of_means", "ridge"}
        assert set(metrics["transfer"]) == {"difference_of_means", "ridge"}
        assert set(metrics["scale"]) == {"image", "text"}
        assert all(
            set(tower) == {"primary", "wide"}
            for tower in metrics["scale"].values()
        )
        assert metrics["scale"]["image"]["wide"]["n_values"][-1] == 16
        assert metrics["scale"]["image"]["primary"]["n_values"][-1] == 10
        assert set(metrics["zero_shot"]["shapes"]) == {"dot", "square"}
        assert {"top1", "mean_deviation", "within_shape_spearman"} <= set(
            metrics["zero_shot"]["pooled"]
        )
        arms = metrics["readout"]["arms"]
        assert set(arms) == set(number.GAP_ARMS)
        for arm in arms.values():
            assert set(arm["phrases"]) == set(captions.READOUT_PHRASES)
            assert len(arm["calibration"]["positions"]) == 10
        assert (
            arms["centered_zscored"]["calibration"]["positions"]
            != arms["none"]["calibration"]["positions"]
        )
        assert set(
            metrics["shared_axis"]["difference_of_means"]["comparisons"]
        ) == {"plural", "label"}
    verdict = _artifact("number", "decision")
    decision = verdict["metrics"]["decision"]
    assert decision in {"kill", "hold", "continue"}
    assert set(verdict["model_spec"]) == {"b32-laion400m-e32", "b32-openai"}
    summary = Path("results/number/summary.md").read_text(encoding="utf-8")
    assert summary.startswith(f"# Run: number\n\nDecision: **{decision}**\n")
    failed = verdict["metrics"]["failed"]
    assert failed
    for reason in verdict["metrics"]["reasons"]:
        assert f"- {reason}\n" in summary
    for name in failed:
        assert f"- {name}: " in summary


def test_number_decision_inputs_hold_only_counts_up_to_ten(
    cli: Any,
    number_workspace: Any,
    decision_models: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_n: dict[str, list[int]] = {}

    def spy(name: str) -> None:
        original = getattr(number, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            for value in args:
                if isinstance(value, (number.Images, number.Captions)):
                    seen_n.setdefault(name, []).append(int(value.n.max()))
            if name == "scale":
                seen_n.setdefault(name, []).append(int(np.max(args[1])))
            return original(*args, **kwargs)

        monkeypatch.setattr(number, name, wrapped)

    for name in ("image_reader", "text_reader", "shared_axis", "transfer"):
        spy(name)
    spy("scale")
    decided: list[Any] = []
    decide = number.decide_number
    monkeypatch.setattr(
        number,
        "decide_number",
        lambda *args: decided.append(args) or decide(*args),
    )
    assert cli.main(["number", "--model", "all"]) == 0
    assert len(decided) == 1
    for name in ("image_reader", "text_reader", "shared_axis", "transfer"):
        assert seen_n[name]
        assert max(seen_n[name]) == 10
    assert 16 in seen_n["scale"]
    assert max(seen_n["scale"]) == max(dotarrays.N_VALUES)


@pytest.mark.parametrize(
    ("options", "stimulus_seed"),
    [
        (["--model", "b32-openai"], 0),
        (["--model", "b32-laion400m-e32"], 0),
        (["--seed", "1"], 0),
        ([], 3),
    ],
)
def test_number_decides_only_with_both_models_at_seed_zero(
    cli: Any,
    number_workspace: Any,
    decision_models: None,
    options: list[str],
    stimulus_seed: int,
) -> None:
    if stimulus_seed:
        for path in Path("data/stimuli").iterdir():
            path.unlink()
        Path("data/stimuli").rmdir()
        _tiny_number_stimuli(Path("data/stimuli"), stimulus_seed)
    assert cli.main(["number", *options]) == 0
    assert not Path("results/number/decision.json").exists()
    summary = Path("results/number/summary.md").read_text(encoding="utf-8")
    assert "Decision:" not in summary
    steps = {path.stem for path in Path("results/number").glob("*.json")}
    expected = {options[1]} if "--model" in options else set(_NUMBER_MODELS[:2])
    assert steps == expected


def test_number_without_a_manifest_fails_cleanly(
    cli: Any, number_workspace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("data/stimuli/manifest.jsonl").unlink()
    assert cli.main(["number"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("clipfam number: ")
    assert "clipfam stimuli" in error
    assert not [call for call in number_workspace if call[0] == "model"]
    assert not Path("results/number").exists()


def test_number_rejects_a_png_that_does_not_match_its_hash(
    cli: Any, number_workspace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("data/stimuli/dot-3-1.png").write_bytes(b"changed")
    assert cli.main(["number", "--model", "b32-openai"]) == 1
    assert "dot-3-1.png" in capsys.readouterr().err


def test_number_reads_stimuli_from_another_directory(
    cli: Any, number_workspace: Any
) -> None:
    Path("data/stimuli").rename("elsewhere")
    assert cli.main(["number", "--model", "b32-openai"]) == 1
    assert (
        cli.main(["number", "--model", "b32-openai", "--stimuli", "elsewhere"])
        == 0
    )
    body = _artifact("number", "b32-openai")
    assert body["inputs"]["stimuli"] == "elsewhere"
    assert body["inputs"]["images"] == 48


def test_number_rerun_reuses_cached_embeddings(
    cli: Any, number_workspace: Any
) -> None:
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    first = _artifact("number", "b32-openai")["metrics"]
    del number_workspace[:]
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    assert number_workspace == []
    assert _artifact("number", "b32-openai")["metrics"] == first


@pytest.mark.slow
@pytest.mark.network
def test_number_runs_end_to_end_on_cuda(
    cli: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for five checkpoints")
    grid = dotarrays.grid_params
    monkeypatch.setattr(
        dotarrays,
        "grid_params",
        lambda seed: (
            params
            for params in grid(seed)
            if params.replicate == 0 and params.shape in {"dot", "square"}
        ),
    )
    stimuli = tmp_path / "stimuli"
    assert cli.main(["stimuli", "--out", str(stimuli)]) == 0
    for name, value in (
        ("NULL_SAMPLES", 10),
        ("ISOTROPIC_PAIRS", 500),
        ("AXIS_RESAMPLES", 50),
        ("SCALE_RESAMPLES", 50),
    ):
        monkeypatch.setattr(number, name, value)
    monkeypatch.setattr(cli, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path / "results"))
    assert (
        cli.main(["number", "--device", "cuda", "--stimuli", str(stimuli)]) == 0
    )
    root = tmp_path / "results" / "number"
    for name in _NUMBER_MODELS:
        body = json.loads(
            (root / f"{name}.json").read_text(encoding="utf-8"),
            parse_constant=pytest.fail,
        )
        assert body["inputs"]["images"] == 360
        print(name, body["metrics"]["primary"])
    verdict = json.loads((root / "decision.json").read_text(encoding="utf-8"))
    assert verdict["metrics"]["decision"] in {"kill", "hold", "continue"}
    summary = (root / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# Run: number\n\nDecision: **")


def _unit(x: np.ndarray) -> np.ndarray:
    return np.asarray(x / np.linalg.norm(x, axis=-1, keepdims=True))


def _stub_units(model: str, texts: list[str]) -> np.ndarray:
    return _unit(np.stack([_stub_text(model, "raw", text) for text in texts]))


_SPIED = (
    "image_reader",
    "text_reader",
    "shared_axis",
    "transfer",
    "zero_shot_counting",
    "decide_number",
)


def _spy_number(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[tuple[tuple[Any, ...], dict[str, Any], Any]]]:
    calls: dict[str, list[tuple[tuple[Any, ...], dict[str, Any], Any]]] = {
        name: [] for name in _SPIED
    }
    for name in _SPIED:
        original = getattr(number, name)

        def wrapped(
            *args: Any, _name: str = name, _call: Any = original, **kwargs: Any
        ) -> Any:
            result = _call(*args, **kwargs)
            calls[_name].append((args, kwargs, result))
            return result

        monkeypatch.setattr(number, name, wrapped)
    return calls


@pytest.mark.parametrize("tamper", ["change", "delete"])
def test_number_rerun_detects_a_changed_or_missing_png(
    cli: Any,
    number_workspace: Any,
    capsys: pytest.CaptureFixture[str],
    tamper: str,
) -> None:
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    path = Path("data/stimuli/dot-3-1.png")
    if tamper == "change":
        path.write_bytes(b"changed")
    else:
        path.unlink()
    capsys.readouterr()
    assert cli.main(["number", "--model", "b32-openai"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("clipfam number: ")
    assert "dot-3-1.png" in error
    assert "clipfam stimuli" in error


def test_number_rejects_stimuli_without_a_known_shape(
    cli: Any, number_workspace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree("data/stimuli")
    _tiny_number_stimuli(Path("data/stimuli"), shapes=("blob", "drop"))
    assert cli.main(["number", "--model", "b32-openai"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("clipfam number: ")
    assert "shape" in error
    assert not [call for call in number_workspace if call[0] == "model"]


def test_number_fits_w_txt_on_object_noun_captions_only(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    for name in ("shared_axis", "transfer"):
        assert len(calls[name]) == 2
        for args, _, _ in calls[name]:
            assert set(args[0].nouns.tolist()) == set(captions.OBJECT_NOUNS)
            assert set(args[0].n.tolist()) == set(dotarrays.PRIMARY_N_VALUES)


def test_number_text_reader_controls_are_tokens_numeral_zipf_and_raw_norm(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    ((args, _, _),) = calls["text_reader"]
    fit, controls, names = args
    items = [item for item in captions.count_captions() if (item.n or 0) <= 10]
    numerals = [
        str(item.n)
        if item.format == "digit"
        else captions.number_word(item.n or 0)
        for item in items
    ]
    raw = np.stack(
        [_stub_text("b32-openai", "raw", item.text) for item in items]
    )
    assert tuple(names) == ("token_count", "numeral_zipf", "norm")
    np.testing.assert_array_equal(
        controls[:, 0], [len(item.text.split()) for item in items]
    )
    np.testing.assert_allclose(
        controls[:, 1],
        [wordfreq.zipf_frequency(text, "en") for text in numerals],
    )
    np.testing.assert_allclose(controls[:, 2], np.linalg.norm(raw, axis=1))
    np.testing.assert_allclose(fit.x, _unit(raw))
    assert {call[1] for call in number_workspace if call[0] == "text"} == {
        "raw"
    }


def test_number_compares_the_plural_and_label_directions(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    plurals = captions.plural_captions()
    singular = _stub_units(
        "b32-openai", [c.text for c in plurals if c.format == "singular"]
    )
    plural = _stub_units(
        "b32-openai", [c.text for c in plurals if c.format == "plural"]
    )
    expected_plural = _unit(plural.mean(axis=0) - singular.mean(axis=0))
    labels = [c for c in captions.label_captions() if (c.n or 0) <= 10]
    label_n = np.array([c.n for c in labels])
    label_data = number.Captions(
        _stub_units("b32-openai", [c.text for c in labels]),
        label_n,
        label_n,
        label_n,
    )
    methods = []
    for args, kwargs, _ in calls["shared_axis"]:
        methods.append(kwargs["method"])
        comparisons = args[2]
        np.testing.assert_allclose(comparisons["plural"], expected_plural)
        np.testing.assert_allclose(
            comparisons["label"],
            number.count_direction(label_data, kwargs["method"]),
        )
    assert methods == ["difference_of_means", "ridge"]
    for args, _, _ in calls["transfer"]:
        np.testing.assert_allclose(args[3], expected_plural)


def test_number_zero_shot_class_text_is_the_mean_of_unit_shape_captions(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    by_shape = {}
    for args, _, _ in calls["zero_shot_counting"]:
        (shape,) = set(args[0].shapes.tolist())
        by_shape[shape] = args[1]
    assert set(by_shape) == {"dot", "square"}
    texts = [
        c.text for c in captions.count_captions() if (c.noun, c.n) == ("dot", 3)
    ]
    assert len(texts) == 12
    units = _stub_units("b32-openai", texts)
    np.testing.assert_allclose(by_shape["dot"][2], _unit(units.mean(axis=0)))


def test_number_images_carry_log2_size_and_spacing(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    ((args, _, _),) = calls["image_reader"]
    images = args[0]
    records = [
        record
        for record in _manifest(Path("data/stimuli"))
        if record["n"] <= 10
    ]
    np.testing.assert_allclose(
        images.log_size, np.log2([record["size"] for record in records])
    )
    np.testing.assert_allclose(
        images.log_spacing, np.log2([record["spacing"] for record in records])
    )
    assert images.cells.tolist() == [
        f"sz{record['size_level']}-sp{record['spacing_level']}"
        for record in records
    ]


def test_number_image_cache_misses_when_the_stimuli_change(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    shutil.rmtree("data/stimuli")
    _tiny_number_stimuli(Path("data/stimuli"), shade=5)
    del number_workspace[:]
    assert cli.main(["number", "--model", "b32-openai"]) == 0
    assert ("image", 48) in number_workspace
    first, second = (args[0].x for args, _, _ in calls["image_reader"])
    assert not np.allclose(first, second)


def test_number_decides_on_the_decision_model_then_openai(
    cli: Any,
    number_workspace: Any,
    decision_models: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _spy_number(monkeypatch)
    assert cli.main(["number"]) == 0
    loaded = [call[1] for call in number_workspace if call[0] == "model"]
    assert loaded == ["b32-laion400m-e32", "b32-openai"]
    ((args, _, _),) = calls["decide_number"]
    readers, texts, shared, transfers = (
        [result for _, _, result in calls[name]]
        for name in ("image_reader", "text_reader", "shared_axis", "transfer")
    )
    assert args[0] is readers[0]
    assert args[1] is texts[0]
    assert args[2] is shared[0]
    assert args[3] is transfers[0]
    assert args[4] is shared[2]
    assert args[5] is transfers[2]
    assert shared[0].cosine != shared[2].cosine


def test_stimuli_encodes_each_png_once(
    cli: Any,
    tiny_grid: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded: list[Any] = []
    png_bytes = dotarrays.png_bytes
    monkeypatch.setattr(
        dotarrays,
        "png_bytes",
        lambda image: encoded.append(image) or png_bytes(image),
    )
    out = tmp_path / "stimuli"
    assert cli.main(["stimuli", "--out", str(out)]) == 0
    assert len(encoded) == len(tiny_grid)
    for record in _manifest(out):
        data = (out / record["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]


_REPLICATION_MODELS = (
    "b16-laion400m-e32",
    "b16-openai",
    "l14-laion400m-e32",
    "l14-openai",
    "siglip-b16-webli",
)


def test_help_documents_replication_commands(
    cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    assert "\n    number-replication " in capsys.readouterr().out

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "--help"])
    assert exit_info.value.code == 0
    assert "--replication" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["number-replication", "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for option in (
        "--model",
        "--device",
        "--seed",
        "--run",
        "--batch-size",
        "--stimuli",
    ):
        assert option in help_text


def test_fetch_replication_selects_five_checkpoints_and_tokenizer_assets(
    cli: Any,
    workspace: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fetch_hub_file(repo: str, filename: str, revision: str) -> Path:
        workspace.append(("hub_file", repo, filename, revision))
        path = tmp_path / f"tok_{filename}"
        path.write_bytes(bytes(7))
        return path

    monkeypatch.setattr(fetch, "fetch_model_weights", fetch_hub_file)
    assert cli.main(["fetch", "--replication", "--run", "offline"]) == 0
    body = _artifact("offline", "fetch")
    assets = body["metrics"]["assets"]
    assert set(assets) == set(_REPLICATION_MODELS)
    assert body["inputs"]["selected"] == list(_REPLICATION_MODELS)
    assert [Path(item["path"]).name for item in assets["siglip-b16-webli"]] == [
        "siglip-b16-webli",
        "tok_tokenizer_config.json",
        "tok_tokenizer.json",
        "tok_special_tokens_map.json",
    ]
    for name in _REPLICATION_MODELS:
        expected_len = 4 if name == "siglip-b16-webli" else 1
        assert len(assets[name]) == expected_len
    assert [call[1] for call in workspace if call[0] == "weights"] == list(
        _REPLICATION_MODELS
    )
    assert body["metrics"]["total_bytes"] == 5 * 11 + 3 * 7
    assert not [call for call in workspace if call[0] in {"counts", "shards"}]


def test_fetch_all_and_default_fetch_leave_replication_models_out(
    cli: Any, workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        fetch, "fetch_gate_counts", lambda *args: pytest.fail("gate counts")
    )
    assert cli.main(["fetch", "--all", "--run", "all-run"]) == 0
    all_assets = _artifact("all-run", "fetch")["metrics"]["assets"]
    assert set(all_assets).isdisjoint(_REPLICATION_MODELS)

    del workspace[:]
    assert cli.main(["fetch", "--run", "default-run"]) == 0
    default_assets = _artifact("default-run", "fetch")["metrics"]["assets"]
    assert set(default_assets) == {"counts"}
    assert [call[0] for call in workspace] == ["counts"]


@pytest.mark.parametrize(
    "args",
    [
        ["seen", "--model", "b16-openai"],
        ["fetch", "--weights", "--model", "siglip-b16-webli"],
        ["number", "--model", "l14-openai"],
        ["number-replication", "--model", "b32-openai"],
        ["number-replication", "--model", "b32-laion400m-e32"],
    ],
)
def test_replication_models_stay_out_of_other_model_choices(
    cli: Any, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_number_replication_writes_model_steps_decision_and_summary(
    cli: Any, number_workspace: Any
) -> None:
    assert cli.main(["number-replication"]) == 0
    for name in _REPLICATION_MODELS:
        body = _artifact("number-replication", name)
        metrics = body["metrics"]
        assert set(metrics) == _NUMBER_SECTIONS
        assert body["model_spec"]["name"] == name
        assert set(metrics["primary"]) == {
            "rho_I",
            "rho_X",
            "rho_T",
            "tau",
            "c",
        }
        assert set(metrics["shared_axis"]) == {"difference_of_means", "ridge"}
        assert set(metrics["transfer"]) == {"difference_of_means", "ridge"}
        assert set(metrics["scale"]) == {"image", "text"}
        assert set(metrics["zero_shot"]["shapes"]) == {"dot", "square"}
        assert set(metrics["readout"]["arms"]) == set(number.GAP_ARMS)
    verdict = _artifact("number-replication", "decision")
    metrics = verdict["metrics"]
    decision = metrics["decision"]
    assert decision in {"kill", "hold", "continue"}
    assert [item["name"] for item in metrics["conditions"]] == [
        "RK1",
        "RC1_models",
        "RC2_families",
    ]
    assert set(metrics["models"]) == set(_REPLICATION_MODELS)
    assert metrics["families"] == dict(models.REPLICATION_FAMILIES)
    assert verdict["inputs"]["models"] == list(_REPLICATION_MODELS)
    assert verdict["inputs"]["families"] == dict(models.REPLICATION_FAMILIES)
    assert verdict["inputs"]["thresholds"] == {
        "kill_rho": number.KILL_RHO,
        "continue_rho": number.CONTINUE_RHO,
        "continue_tau": number.CONTINUE_TAU,
        "axis_min_fraction": number.AXIS_MIN_FRACTION,
        "min_passing_models": number.REPLICATION_MIN_PASSING_MODELS,
        "min_passing_families": number.REPLICATION_MIN_PASSING_FAMILIES,
    }
    assert set(verdict["model_spec"]) == set(_REPLICATION_MODELS)
    summary = Path("results/number-replication/summary.md").read_text(
        encoding="utf-8"
    )
    assert summary.startswith(
        f"# Run: number-replication\n\nDecision: **{decision}**\n"
    )
    for reason in metrics["reasons"]:
        assert f"- {reason}\n" in summary


@pytest.mark.parametrize(
    ("options", "stimulus_seed"),
    [
        (["--model", "b16-openai"], 0),
        (["--model", "siglip-b16-webli"], 0),
        (["--seed", "1"], 0),
        ([], 3),
    ],
)
def test_number_replication_decides_only_with_all_five_at_seed_zero(
    cli: Any,
    number_workspace: Any,
    options: list[str],
    stimulus_seed: int,
) -> None:
    if stimulus_seed:
        for path in Path("data/stimuli").iterdir():
            path.unlink()
        Path("data/stimuli").rmdir()
        _tiny_number_stimuli(Path("data/stimuli"), stimulus_seed)
    assert cli.main(["number-replication", *options]) == 0
    assert not Path("results/number-replication/decision.json").exists()
    summary = Path("results/number-replication/summary.md").read_text(
        encoding="utf-8"
    )
    assert "Decision:" not in summary
    steps = {
        path.stem for path in Path("results/number-replication").glob("*.json")
    }
    expected = (
        {options[1]} if "--model" in options else set(_REPLICATION_MODELS)
    )
    assert steps == expected


def test_number_replication_wires_models_into_replication_decision(
    cli: Any, number_workspace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_number(monkeypatch)
    model_calls: list[tuple[tuple[Any, ...], Any]] = []
    rep_calls: list[tuple[tuple[Any, ...], Any]] = []
    orig_model = number.decide_number_model
    orig_rep = number.decide_number_replication

    def spy_model(*args: Any) -> Any:
        result = orig_model(*args)
        model_calls.append((args, result))
        return result

    def spy_rep(*args: Any) -> Any:
        result = orig_rep(*args)
        rep_calls.append((args, result))
        return result

    monkeypatch.setattr(number, "decide_number_model", spy_model)
    monkeypatch.setattr(number, "decide_number_replication", spy_rep)
    assert cli.main(["number-replication"]) == 0
    loaded = [call[1] for call in number_workspace if call[0] == "model"]
    assert loaded == list(_REPLICATION_MODELS)
    readers, texts, shared, transfers = (
        [result for _, _, result in calls[name]]
        for name in ("image_reader", "text_reader", "shared_axis", "transfer")
    )
    assert len(model_calls) == 5
    for index, (args, _) in enumerate(model_calls):
        assert args[0] is readers[index]
        assert args[1] is texts[index]
        assert args[2] is shared[2 * index]
        assert args[3] is transfers[2 * index]
    assert len(rep_calls) == 1
    (verdicts_arg, families_arg), _ = rep_calls[0]
    assert list(verdicts_arg) == list(_REPLICATION_MODELS)
    for index, name in enumerate(_REPLICATION_MODELS):
        assert verdicts_arg[name] is model_calls[index][1]
    assert families_arg == models.REPLICATION_FAMILIES


def test_number_replication_verifies_stimuli_before_loading_any_model(
    cli: Any, number_workspace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("data/stimuli/dot-3-1.png").write_bytes(b"changed")
    assert cli.main(["number-replication", "--model", "siglip-b16-webli"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("clipfam number-replication: ")
    assert "dot-3-1.png" in error
    assert not [call for call in number_workspace if call[0] == "model"]

    Path("data/stimuli/manifest.jsonl").unlink()
    assert cli.main(["number-replication"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("clipfam number-replication: ")
    assert "clipfam stimuli" in error
    assert not Path("results/number-replication").exists()


def test_number_replication_rerun_reuses_cached_embeddings(
    cli: Any, number_workspace: Any
) -> None:
    assert cli.main(["number-replication", "--model", "siglip-b16-webli"]) == 0
    first = _artifact("number-replication", "siglip-b16-webli")["metrics"]
    del number_workspace[:]
    assert cli.main(["number-replication", "--model", "siglip-b16-webli"]) == 0
    assert number_workspace == []
    assert (
        _artifact("number-replication", "siglip-b16-webli")["metrics"] == first
    )


_ALL_NUMBER_MODELS = (
    "b32-laion400m-e32",
    "b32-openai",
    "b32-400m-3b",
    "b32-400m-13b",
    "b32-400m-34b",
    "b16-laion400m-e32",
    "b16-openai",
    "l14-laion400m-e32",
    "l14-openai",
    "siglip-b16-webli",
)


def test_help_documents_countbench_diagnostics_and_figures(
    cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for command in ("countbench", "diagnostics", "figures"):
        assert f"\n    {command} " in help_text

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["fetch", "--help"])
    assert exit_info.value.code == 0
    assert "--countbench" in capsys.readouterr().out

    for command in ("countbench", "diagnostics"):
        with pytest.raises(SystemExit) as exit_info:
            cli.main([command, "--help"])
        assert exit_info.value.code == 0
        sub_help = capsys.readouterr().out
        for option in (
            "--model",
            "--device",
            "--seed",
            "--run",
            "--batch-size",
        ):
            assert option in sub_help

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["figures", "--help"])
    assert exit_info.value.code == 0
    fig_help = capsys.readouterr().out
    assert "--out" in fig_help
    assert "--results" in fig_help


def test_fetch_countbench_selects_only_countbench_shard(
    cli: Any, workspace: Any
) -> None:
    assert cli.main(["fetch", "--countbench", "--run", "offline"]) == 0
    body = _artifact("offline", "fetch")
    assets = body["metrics"]["assets"]
    assert set(assets) == {"countbench"}
    assert [call for call in workspace if call[0] == "shards"] == [
        ("shards", "countbench", None)
    ]
    assert not [call for call in workspace if call[0] in {"counts", "weights"}]

    del workspace[:]
    assert cli.main(["fetch", "--all", "--run", "all-run"]) == 0
    assert (
        "countbench" not in _artifact("all-run", "fetch")["metrics"]["assets"]
    )


@pytest.fixture
def countbench_workspace(
    number_workspace: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    shard = tmp_path / "countbench.parquet"
    shard.write_bytes(b"parquet")

    def stub_shards(
        dataset: str, shard_indices: tuple[int, ...] | None = None
    ) -> tuple[Path, ...]:
        number_workspace.append(("shards", dataset, shard_indices))
        return (shard,)

    def stub_rows(path: str | Path, *, batch_size: int = 64) -> Any:
        number_workspace.append(("cb_rows", Path(path).stem, batch_size))
        for rep in range(5):
            for count in countbench_data.COUNTBENCH_COUNTS:
                word = captions.number_word(count)
                yield countbench_data.CountBenchRow(
                    image=Image.new("RGB", (4, 4), (count, rep, 0)),
                    text=f"A photo of {word} dogs on grass.",
                    question="How many dogs are in the photo?",
                    number=count,
                )

    def stub_meta(path: str | Path) -> list[tuple[str, int]]:
        number_workspace.append(("cb_meta", Path(path).stem))
        return [
            (f"A photo of {captions.number_word(count)} dogs on grass.", count)
            for _ in range(5)
            for count in countbench_data.COUNTBENCH_COUNTS
        ]

    monkeypatch.setattr(fetch, "fetch_image_shards", stub_shards)
    monkeypatch.setattr(countbench_data, "iter_countbench_rows", stub_rows)
    monkeypatch.setattr(countbench_data, "read_countbench_metadata", stub_meta)
    monkeypatch.setattr(countbench_analysis, "BOOTSTRAP_RESAMPLES", 20)
    return number_workspace


def test_countbench_writes_all_models_decision_and_reuses_cache(
    cli: Any, countbench_workspace: Any
) -> None:
    assert cli.main(["countbench"]) == 0
    for name in _ALL_NUMBER_MODELS:
        body = _artifact("countbench", name)
        assert body["model_spec"]["name"] == name
        assert set(body["metrics"]) == {"transfer", "counting"}
        assert set(body["metrics"]["transfer"]) == {
            "difference_of_means",
            "ridge",
        }
        assert body["inputs"]["n_images"] == 45
    verdict = _artifact("countbench", "decision")
    decision = verdict["metrics"]["decision"]
    assert decision in {"continue", "transfer_only", "kill"}
    assert set(verdict["metrics"]["models"]) == set(_ALL_NUMBER_MODELS)
    summary = Path("results/countbench/summary.md").read_text(encoding="utf-8")
    assert summary.startswith(
        f"# Run: countbench\n\nDecision: **{decision}**\n"
    )

    del countbench_workspace[:]
    assert cli.main(["countbench", "--model", "siglip-b16-webli"]) == 0
    assert not [
        call
        for call in countbench_workspace
        if call[0] in {"model", "text", "image", "cb_rows"}
    ]


@pytest.mark.parametrize(
    "options",
    [["--model", "b32-openai"], ["--seed", "1"]],
)
def test_countbench_decides_only_with_all_ten_models_at_seed_zero(
    cli: Any, countbench_workspace: Any, options: list[str]
) -> None:
    assert cli.main(["countbench", *options]) == 0
    assert not Path("results/countbench/decision.json").exists()
    summary = Path("results/countbench/summary.md").read_text(encoding="utf-8")
    assert "Decision:" not in summary


def test_diagnostics_writes_model_metrics_and_reuses_cache(
    cli: Any, number_workspace: Any
) -> None:
    assert cli.main(["diagnostics", "--model", "b16-openai"]) == 0
    body = _artifact("diagnostics", "b16-openai")
    assert body["model_spec"]["name"] == "b16-openai"
    assert set(body["metrics"]) == {
        "format_scale",
        "method_geometry",
        "text_reader",
    }
    assert Path("results/diagnostics/summary.md").is_file()
    assert not Path("results/diagnostics/decision.json").exists()

    del number_workspace[:]
    assert cli.main(["diagnostics", "--model", "b16-openai"]) == 0
    assert number_workspace == []


def test_figures_cli_calls_generator_without_writing_results(
    cli: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, Path]] = []

    def fake_generate(results_dir: Path, out_dir: Path) -> list[Path]:
        calls.append((results_dir, out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "fig1.png"
        out.write_bytes(b"png")
        return [out]

    monkeypatch.setattr(figures, "generate_figures", fake_generate)
    res_dir = tmp_path / "res"
    fig_dir = tmp_path / "figs"
    assert (
        cli.main(["figures", "--results", str(res_dir), "--out", str(fig_dir)])
        == 0
    )
    assert calls == [(res_dir, fig_dir)]
    assert (fig_dir / "fig1.png").is_file()


def test_phase5_split_passes_its_own_directories(cli, monkeypatch, tmp_path):
    from clipfam import phase5_data

    calls = []
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setattr(
        phase5_data, "prepare_split", lambda **kwargs: calls.append(kwargs)
    )

    status = cli.main(
        [
            "phase5-split",
            "--results-dir",
            str(tmp_path / "root"),
            "--data-dir",
            str(tmp_path / "data"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--workers",
            "2",
        ]
    )

    assert status == 0
    assert calls == [
        {
            "results_dir": tmp_path / "root" / "phase5-split",
            "manifests_dir": tmp_path / "root" / "phase4-fetch",
            "data_dir": tmp_path / "data",
            "cache_dir": tmp_path / "cache",
            "workers": 2,
        }
    ]


def test_phase5_runs_the_stage_with_its_own_results_root(
    cli, monkeypatch, tmp_path
):
    from clipfam import phase5_run

    seen = []
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setattr(phase5_run, "run", lambda args: seen.append(args) or 3)

    status = cli.main(
        [
            "phase5",
            "--stage",
            "decide",
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )

    assert status == 3
    assert [(a.stage, a.results_dir) for a in seen] == [
        ("decide", tmp_path / "results")
    ]


def test_phase5_reports_an_integrity_error_as_exit_1(cli, monkeypatch, capsys):
    from clipfam import phase4_registry
    from clipfam import phase5_run

    def fail(args):
        raise phase4_registry.IntegrityError("cache key mismatch")

    monkeypatch.setattr(phase5_run, "run", fail)

    assert cli.main(["phase5", "--stage", "decide"]) == 1
    assert "clipfam phase5: cache key mismatch" in capsys.readouterr().err


def test_phase5_split_writes_where_phase5_reads(cli, monkeypatch, tmp_path):
    from clipfam import phase5_data
    from clipfam import phase5_run

    written = []
    read = []

    def load_split(path):
        read.append(path)
        raise ValueError("stop once the split path is known")

    monkeypatch.setattr(
        phase5_data,
        "prepare_split",
        lambda **kwargs: written.append(kwargs["results_dir"]),
    )
    monkeypatch.setattr(phase5_run, "_split_loader", lambda: load_split)
    root = ["--results-dir", str(tmp_path / "root")]

    assert cli.main(["phase5-split", *root]) == 0
    assert (
        cli.main(["phase5", "--stage", "smoke", "--device", "cpu", *root]) == 1
    )

    assert written == read == [tmp_path / "root" / "phase5-split"]


def test_phase5_commands_default_to_the_clipfam_results_dir(
    cli, monkeypatch, tmp_path
):
    from clipfam import phase5_data
    from clipfam import phase5_run

    split_calls = []
    stage_roots = []
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path / "env"))
    monkeypatch.setattr(
        phase5_data,
        "prepare_split",
        lambda **kwargs: split_calls.append(kwargs),
    )
    monkeypatch.setattr(
        phase5_run,
        "run",
        lambda args: stage_roots.append(args.results_dir) or 0,
    )

    assert cli.main(["phase5-split"]) == 0
    assert cli.main(["phase5", "--stage", "decide"]) == 0

    assert split_calls[0]["results_dir"] == tmp_path / "env" / "phase5-split"
    assert split_calls[0]["manifests_dir"] == tmp_path / "env" / "phase4-fetch"
    assert stage_roots == [tmp_path / "env"]
