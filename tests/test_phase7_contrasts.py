"""Tests of the contrasts between arms that the paper reports."""

import json
import pathlib
from typing import Any

import pytest
from scipy import stats

from clipfam.analysis import phase7_contrasts as contrasts

RESULTS = pathlib.Path("results")
RECORD = RESULTS / "phase7-recheck" / "contrasts.json"


def test_welch_does_not_pair_the_seeds() -> None:
    first, second = [10.0, 14.0, 21.0], [1.0, 9.0, 5.0]
    result = contrasts.welch(first, second)
    reference = stats.ttest_ind(first, second, equal_var=False)
    interval = reference.confidence_interval(0.95)
    assert result["difference"] == pytest.approx(10.0)
    assert result["ci95"] == pytest.approx([interval.low, interval.high])
    assert result["p"] == pytest.approx(reference.pvalue)
    assert contrasts.welch(first, second[::-1]) == result


def test_paired_uses_the_difference_of_each_seed() -> None:
    result = contrasts.paired([10.0, 20.0, 30.0], [9.0, 18.0, 27.0])
    assert result["per_seed"] == [1.0, 2.0, 3.0]
    assert result["difference"] == pytest.approx(2.0)
    assert result["ci95"] == pytest.approx([-0.4841, 4.4841], abs=1e-3)


def test_recovery_is_positive_when_offsets_help_the_first_arm_more() -> None:
    result = contrasts.offset_interaction(
        raw_first=[100.0, 100.0, 100.0],
        offset_first=[120.0, 121.0, 122.0],
        raw_second=[200.0, 200.0, 200.0],
        offset_second=[201.0, 202.0, 203.0],
    )
    assert result["recovered_first"] == [20.0, 21.0, 22.0]
    assert result["recovered_second"] == [1.0, 2.0, 3.0]
    assert result["difference"] == pytest.approx(19.0)


def test_kept_answers_are_the_gain_that_stays_without_the_image() -> None:
    base = {"seen": 118, "mean_image": 53, "wrong_image": 51.75}
    arm = {"seen": 162, "mean_image": 78, "wrong_image": 55.75}
    result = contrasts.kept_without_image(arm, base)
    assert result == {"gain": 44, "mean_image": 25, "wrong_image": 4.0}


def _assert_close(fresh: Any, stored: Any) -> None:
    if isinstance(fresh, dict):
        assert fresh.keys() == stored.keys()
        for key, value in fresh.items():
            _assert_close(value, stored[key])
    elif isinstance(fresh, list):
        assert len(fresh) == len(stored)
        for value, other in zip(fresh, stored, strict=True):
            _assert_close(value, other)
    elif isinstance(fresh, float):
        assert fresh == pytest.approx(stored, rel=1e-9, abs=1e-9)
    else:
        assert fresh == stored


def test_record_matches_a_fresh_run() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(contrasts.run_tracked(RESULTS)))
    _assert_close(fresh, {key: record[key] for key in fresh})


# The expected values below are subtracted by hand from the printed tables
# `reports/paper/t16b*.csv` (SigLIP 2) and `t17b*.csv` (CLIP and DFN-2B).
def test_towers_subtract_the_text_tower_from_the_image_tower() -> None:
    towers = contrasts.run_tracked(RESULTS)["towers"]
    assert towers["core"]["T2"]["per_seed"] == [10.0, 15.0, 16.0]
    assert towers["core"]["PixMo-Count"]["per_seed"] == [108.0, 160.0, 138.0]
    assert towers["l14-core"]["T2"]["per_seed"] == [24.0, -4.0, 11.0]
    assert towers["l14-nat"]["T2"]["per_seed"] == [10.0, 1.0, 21.0]
    assert towers["l14-norep"]["PixMo-Count"]["per_seed"] == [
        127.0,
        133.0,
        108.0,
    ]


def test_offsets_compare_natural_with_balanced_counts() -> None:
    effects = contrasts.run_tracked(RESULTS)["offset_interaction"]["T2"]
    crossed, dev = effects["cross_validated"], effects["development"]
    assert crossed["recovered_first"] == [26.0, 17.0, 7.0]
    assert crossed["recovered_second"] == [3.0, -2.0, 6.0]
    assert dev["recovered_first"] == [-17.0, -8.0, -2.0]
    assert dev["recovered_second"] == [0.0, -4.0, -14.0]


def test_unscaled_balance_is_balanced_minus_natural_at_step_400() -> None:
    effects = contrasts.run_tracked(RESULTS)["balance_unscaled"]
    count_bench = (227 + 228 + 232 - 191 - 190 - 197) / 3
    pixmo = (349 + 325 + 354 - 300 - 300 - 320) / 3
    assert effects["T2"]["difference"] == pytest.approx(count_bench)
    assert effects["PixMo-Count"]["difference"] == pytest.approx(pixmo)


def test_no_image_totals_belong_to_their_arm_and_base() -> None:
    arms = contrasts.run_tracked(RESULTS)["without_image"]
    expected = {
        "core": (118, 53, [(162, 78), (165, 67), (171, 66)]),
        "l14-core": (77, 41, [(114, 52), (104, 49), (111, 56)]),
        "l14-nat": (77, 41, [(86, 51), (90, 52), (86, 51)]),
        "l14-norep": (77, 41, [(114, 56), (114, 59), (97, 58)]),
    }
    for arm, (seen, mean_image, seeds) in expected.items():
        frozen = arms[arm]["frozen"]
        assert (frozen["seen"], frozen["mean_image"]) == (seen, mean_image)
        totals = [(s["seen"], s["mean_image"]) for s in arms[arm]["per_seed"]]
        assert totals == seeds


def test_record_holds_the_gains_of_the_paper() -> None:
    gains = json.loads(RECORD.read_text(encoding="utf-8"))[
        "gain_seeds_and_items"
    ]
    for encoder, benchmark, difference, low, high in (
        ("siglip2", "T2", 29.333, 14.7, 44.3),
        ("siglip2", "PixMo-Count", 150.333, 121.0, 180.0),
        ("l14", "T2", 67.333, 45.7, 89.7),
    ):
        gain = gains[encoder][benchmark]
        assert gain["difference"] == pytest.approx(difference, abs=0.01)
        assert gain["ci95"] == pytest.approx([low, high], abs=0.7)
