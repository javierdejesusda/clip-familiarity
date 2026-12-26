"""Tests of the contrasts between arms that the paper reports."""

import json
import pathlib

import numpy as np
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


def test_record_matches_a_fresh_run() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    fresh = contrasts.run_tracked(RESULTS)
    assert json.loads(json.dumps(fresh)) == {k: record[k] for k in fresh}


def test_record_holds_the_values_of_the_paper() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    gains = record["gain_seeds_and_items"]
    assert gains["siglip2"]["T2"]["difference"] == pytest.approx(
        29.333, abs=0.01
    )
    assert gains["siglip2"]["PixMo-Count"]["difference"] == pytest.approx(
        150.333, abs=0.01
    )
    assert gains["l14"]["T2"]["difference"] == pytest.approx(67.333, abs=0.01)
    for by_benchmark in gains.values():
        for interval in by_benchmark.values():
            assert np.diff(interval["ci95"])[0] > 0
