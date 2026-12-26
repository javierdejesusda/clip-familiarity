"""Tests of the Phase 7 item-level rechecks."""

import json
import pathlib

import numpy as np
import pytest

from clipfam import phase7e_run
from clipfam.analysis import phase7_recheck as recheck
from clipfam.analysis import phase7c_controls as ctl


def _items(per_count: int) -> np.ndarray:
    return np.repeat(np.arange(2, 11), per_count)


def test_offsets_remove_a_pure_number_prior() -> None:
    truth = _items(20)
    cosines = 0.1 * np.eye(9)[truth - 2]
    cosines[:, 0] += 0.5
    correct = recheck.out_of_fold_correct(cosines, truth, 20.0, (0, 1))
    assert correct.shape == (2, truth.size)
    assert correct.all()


def test_offsets_cannot_help_scores_without_count_signal() -> None:
    truth = _items(20)
    noise = np.random.default_rng(0).normal(size=(truth.size, 9))
    correct = recheck.out_of_fold_correct(0.01 * noise, truth, 20.0, (0,))
    assert correct.mean() < 0.25


def test_mcnemar_counts_discordant_items() -> None:
    first = np.array([1] * 9 + [0] + [1] * 5)
    second = np.array([0] * 9 + [1] + [1] * 5)
    result = recheck.mcnemar(first, second)
    assert (result["won"], result["lost"]) == (9, 1)
    assert result["p"] == pytest.approx(22 / 1024)
    assert recheck.mcnemar(first, first)["p"] == 1.0


def test_interval_includes_item_noise_when_seeds_agree() -> None:
    arm = np.tile(np.array([1.0] * 60 + [0.0] * 40), (3, 1))
    reference = np.array([0.0] * 40 + [1.0] * 10 + [0.0] * 50)
    result = recheck.seed_item_interval(arm, reference, draws=2_000)
    low, high = result["ci95"]
    assert result["difference"] == pytest.approx(50.0)
    assert 35 < low < 45
    assert 55 < high < 65


def test_share_is_relative_to_the_base() -> None:
    arm = np.array([[1.0] * 80 + [0.0] * 20] * 3)
    reference = np.array([[1.0] * 60 + [0.0] * 40] * 3)
    base = np.array([1.0] * 40 + [0.0] * 60)
    result = recheck.seed_item_interval(arm, reference, base, draws=2_000)
    low, high = result["share_ci95"]
    assert result["share"] == pytest.approx(0.5)
    assert low < 0.5 < high


def test_reordered_predictions_are_rejected() -> None:
    truth = _items(1)
    record = {"predictions": truth[::-1].tolist(), "correct": 9}
    with pytest.raises(ValueError, match="item order"):
        recheck._t2_correct(record, truth)


def test_scale_ranks_only_the_frozen_dual_encoders() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    result = recheck._scale(root / "results")
    assert result["encoders"] == 35
    assert result["values"]["siglip2-gopt-384"] == [1_871_885_426, 407]
    assert "vismin-l14" not in result["values"]
    assert result["spearman"] == pytest.approx(0.68, abs=0.01)


def test_the_stored_record_matches_the_stored_arm_scores() -> None:
    root = pathlib.Path(__file__).resolve().parents[1] / "results"
    record = json.loads(
        (root / "phase7-recheck" / "recheck.json").read_text(encoding="utf-8")
    )
    raw = record["cv_offsets"]["models"]["T2"]
    assert raw["siglip2-gopt-384"]["raw_correct"] == 407
    seeds = [raw[m]["raw_correct"] for m in recheck.ARMS["core"]]
    assert seeds == [434, 434, 441]
    assert record["balance"]["difference"] == pytest.approx(98 / 3)


def test_interval_resamples_the_seeds_of_both_models() -> None:
    split = np.array([[1.0] * 50, [0.0] * 50])
    none = np.zeros((1, 50))
    low, high = recheck.seed_item_interval(split, none, draws=2_000)["ci95"]
    assert (low, high) == (0.0, 50.0)
    low, high = recheck.seed_item_interval(none, split, draws=2_000)["ci95"]
    assert (low, high) == (-50.0, 0.0)


def test_interval_pairs_the_items() -> None:
    model = np.array([1.0] * 50 + [0.0] * 50)
    result = recheck.seed_item_interval(model, model, draws=500)
    assert result["ci95"] == [0.0, 0.0]


def test_offsets_never_see_the_scored_item() -> None:
    truth = _items(10)
    noise = np.random.default_rng(3).normal(size=(truth.size, 9))
    noise[np.arange(truth.size), truth - 2] += 0.5
    seeds = (0, 3)
    correct = recheck.out_of_fold_correct(0.05 * noise, truth, 20.0, seeds)
    expected = [
        phase7e_run.cv_offset_correct(0.05 * noise, truth, 20.0, seed=s)
        for s in seeds
    ]
    offsets = ctl.fit_offsets(0.05 * noise, truth, 20.0)
    in_sample = ctl.correct_count(noise + offsets, truth)
    assert correct.sum(axis=1).tolist() == expected
    assert in_sample not in expected


def test_calibration_drops_removed_images_and_averages_folds(
    tmp_path: pathlib.Path,
) -> None:
    truth = np.append(_items(10), 2)
    noise = np.random.default_rng(2).normal(size=(truth.size, 9))
    noise[np.arange(truth.size), truth - 2] += 1.0
    hashes = np.array([f"h{i}" for i in range(truth.size)])
    for folder in ("scores", "controls"):
        (tmp_path / folder).mkdir()
    np.savez(
        tmp_path / "scores" / "m.npz",
        **{
            f"PixMo-Count.{ctl.PRIMARY_TEMPLATE}": 0.05 * noise,
            "PixMo-Count.truth": truth,
            "PixMo-Count.image_sha256": hashes,
        },
    )
    (tmp_path / "controls" / "m.json").write_text(
        json.dumps({"logit_scale": 20.0}), encoding="utf-8"
    )
    job = (tmp_path, "m", "PixMo-Count", [str(hashes[-1])])
    _, _, record, by_item = recheck._calibrate(job)
    expected = recheck.out_of_fold_correct(0.05 * noise[:-1], truth[:-1], 20.0)
    assert record["items"] == truth.size - 1
    np.testing.assert_allclose(by_item, expected.mean(axis=0))
    assert record["calibrated_mean"] == pytest.approx(by_item.sum())
