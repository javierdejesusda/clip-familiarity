"""Tests of the descriptive paper checks."""

import json
import pathlib

import numpy as np
import pytest

from clipfam.analysis import phase7_paper_checks as checks

RECORD = pathlib.Path("results/phase7-recheck/paper-checks.json")
PREDICTIONS = pathlib.Path("results/phase7-recheck/pixmo-predictions.json")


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
