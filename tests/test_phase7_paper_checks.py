"""Tests of the descriptive paper checks."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest

from clipfam.analysis import phase7_paper_checks as checks

RECORD = pathlib.Path("results/phase7-recheck/paper-checks.json")
PREDICTIONS = pathlib.Path("results/phase7-recheck/pixmo-predictions.json")


def _write(path: pathlib.Path, record: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _category(per_count: int) -> tuple[np.ndarray, list[str]]:
    count = np.tile(np.repeat(np.arange(2, 11), per_count), 2)
    return count, ["cat"] * (count.size // 2) + ["dog"] * (count.size // 2)


def test_perfect_similarity_retrieves_only_exact_counts() -> None:
    count, category = _category(5)
    metrics = checks.retrieval_metrics(np.eye(9)[count - 2], count, category)
    assert metrics["mrr"].shape == (18,)
    assert metrics["mrr"].min() == 1.0
    assert metrics["p@5"].min() == 1.0
    assert metrics["p@10"].tolist() == [0.5] * 18


def test_retrieval_ranks_within_one_category() -> None:
    count, category = _category(1)
    similarity = np.eye(9)[count - 2]
    similarity[0] = 5.0
    metrics = checks.retrieval_metrics(similarity, count, category)
    assert metrics["mrr"][:9].tolist() == [1.0] + [0.5] * 8
    assert metrics["mrr"][9:].min() == 1.0


def test_error_summary_measures_distance() -> None:
    summary = checks.error_summary([2, 4, 9, 9], [2, 3, 5, 9])
    assert summary["correct"] == 2
    assert summary["mae"] == pytest.approx(1.25)
    assert summary["within_1"] == pytest.approx(0.75)
    assert summary["per_count"] == {"2": 1.0, "3": 0.0, "5": 0.0, "9": 1.0}


def test_mean_interval_is_a_t_interval() -> None:
    result = checks.mean_interval([1.0, 2.0, 3.0])
    assert result["mean"] == 2.0
    assert result["ci95"] == pytest.approx([-0.4841, 4.4841], abs=1e-3)


def test_unpaired_drop_is_positive_for_a_loss() -> None:
    result = checks.unpaired_drop_interval(8_000, 7_900, 10_000)
    assert result["drop"] == pytest.approx(1.0)
    assert result["ci95"] == pytest.approx([-0.117, 2.117], abs=5e-3)


def test_seed_query_interval_reflects_seed_noise() -> None:
    base = np.zeros(200)
    same = checks.seed_query_interval(np.full((3, 200), 0.1), base)
    assert same == pytest.approx([0.1, 0.1])
    seeds = np.array([[0.0], [0.1], [0.2]]) + np.zeros((3, 200))
    low, high = checks.seed_query_interval(seeds, base)
    assert low < 0.05 < 0.15 < high


def test_seed_query_interval_reflects_query_noise() -> None:
    gain = np.tile(np.repeat([0.0, 1.0], 50), (3, 1))
    low, high = checks.seed_query_interval(gain, np.zeros(100))
    assert low == pytest.approx(0.4, abs=0.03)
    assert high == pytest.approx(0.6, abs=0.03)


def test_predictions_drop_overlap_and_mark_the_test_split(
    tmp_path: pathlib.Path,
) -> None:
    items = checks.PIXMO_TEST_ITEMS + 3
    truth = np.full(items, 4)
    truth[-1] = 7
    (tmp_path / "scores").mkdir()
    np.savez(
        tmp_path / "scores" / "model.npz",
        **{
            "PixMo-Count.shows": np.eye(9)[truth - 2],
            "PixMo-Count.truth": truth,
            "PixMo-Count.image_sha256": [f"h{i}" for i in range(items)],
        },
    )
    predicted, kept_truth, in_test = checks._predictions(
        tmp_path, "model", "PixMo-Count", ["h0", f"h{items - 2}"]
    )
    assert predicted.tolist() == kept_truth.tolist()
    assert kept_truth.tolist() == [4] * (items - 3) + [7]
    assert in_test.tolist() == [True] * (items - 4) + [False] * 2


def test_retention_drops_are_positive_for_a_loss(
    tmp_path: pathlib.Path,
) -> None:
    def scores(top1: float, r1: float) -> dict[str, Any]:
        full = {"n_correct": int(top1 * 500), "n_images": 50_000}
        return {
            "imagenet_10k": {"top1": top1},
            "flickr_1k": {"r1": r1},
            "imagenet_50k": full,
        }

    base, tuned = scores(80.0, 90.0), scores(78.0, 85.0)
    for model in checks.ARMS["core"]:
        _write(
            tmp_path / "phase7-casp" / model / "eval_merged.json",
            {"scores": tuned},
        )
    audit = tmp_path / "phase6-audit"
    _write(
        audit / "siglip2-gopt-384.json",
        {"parity": {"measured_top1": 80.0}, "flickr_1k": base["flickr_1k"]},
    )
    _write(audit / "imagenet-50k.json", {checks.BASE: base["imagenet_50k"]})
    stage = tmp_path / "phase7-stage7e"
    for root in ("l14-openai", "dfn-l14-dfn2b"):
        _write(stage / "base" / f"{root}.json", {"scores": base})
    for names in checks.STAGE7E.values():
        for model in names:
            _write(
                stage / "arms" / model / "eval_merged.json", {"scores": tuned}
            )
    record = checks._retention(tmp_path)
    assert set(record) == {"gopt-core", *checks.STAGE7E}
    for arm in record.values():
        assert arm["imagenet_10k"]["per_seed"] == pytest.approx([2.0] * 3)
        assert arm["flickr"]["per_seed"] == pytest.approx([5.0] * 3)
        assert arm["imagenet_50k_seed1"]["drop"] == pytest.approx(2.0)


def test_axis_share_divides_the_axis_by_the_probe(
    tmp_path: pathlib.Path,
) -> None:
    for name, axis in (("a", 0.2), ("b", 0.3)):
        entry = {
            "q1": {"rho_wc": {"value": axis}},
            "q4": {"probe": {"rho_wc": 0.4}},
        }
        sets = {"coco-fresh": entry, "pixmo-points": entry}
        _write(tmp_path / "phase4" / f"{name}.json", {"sets": sets})
    _write(tmp_path / "phase4" / "summary.json", {"verdict": "none"})
    share = checks._axis_share(tmp_path)["coco-fresh"]
    assert share["checkpoints"] == 2
    assert share["share_median"] == pytest.approx(0.625)
    assert share["share_range"] == pytest.approx([0.5, 0.75])


def test_unscaled_weights_are_read_at_the_last_step(
    tmp_path: pathlib.Path,
) -> None:
    model = {
        "t2": {"correct": 1, "step200": 2, "step400": 3},
        "pixmo_count": {
            "primary_metrics": {"correct": 4},
            "step200": 5,
            "step400": 6,
        },
    }
    names = [m for arm in checks.STAGE7E.values() for m in arm]
    _write(
        tmp_path / "phase7-stage7e" / "controls.json",
        {"models": {name: model for name in names}},
    )
    for record in checks._unscaled(tmp_path).values():
        assert record == {
            "t2_selected": [1] * 3,
            "t2_step400": [3] * 3,
            "pixmo_selected": [4] * 3,
            "pixmo_step400": [6] * 3,
        }


def test_record_agrees_with_the_stored_decisions() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    controls = json.loads(
        pathlib.Path("results/phase7-stage7c/controls.json").read_text(
            encoding="utf-8"
        )
    )["models"]
    for model, stored in controls.items():
        assert (
            record["errors"]["PixMo-Count"][model]["correct"]
            == stored["pixmo_count"]["correct"]["shows"]
        )
        assert (
            record["errors"]["T2"][model]["correct"] == stored["t2"]["correct"]
        )
        assert record["retrieval_coco_fresh"]["models"][model][
            "mrr"
        ] == pytest.approx(stored["ranking"]["T1"]["count_aware_mrr"])


def test_exported_predictions_reproduce_the_totals() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    exported = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    truth = np.asarray(exported["truth"])
    assert len(exported["image_sha256"]) == len(truth) == 962
    for model, predicted in exported["predictions"].items():
        assert (
            int((np.asarray(predicted) == truth).sum())
            == record["errors"]["PixMo-Count"][model]["correct"]
        )
