"""Tests for the rules of Stage 7F."""

import pytest

from clipfam import phase7f_run as run7f
from clipfam.analysis import phase7f_decision as rules

ITEMS = {
    rules.IMAGENET_TEST: 10_000,
    rules.FLICKR_TEST: 5_000,
    rules.IMAGENET_DEV: 10_000,
    rules.FLICKR_DEV: 5_070,
    rules.PIXMO: 962,
}
FROZEN = {
    rules.IMAGENET_TEST: 8_212,
    rules.FLICKR_TEST: 3_767,
    rules.IMAGENET_DEV: 8_200,
    rules.FLICKR_DEV: 3_800,
    rules.PIXMO: 317,
}


def _point(
    vis: float = 0.5,
    text: float = 0.5,
    d_nat: float = 0.3,
    **change: int,
) -> rules.WeightPoint:
    return rules.WeightPoint(
        vis,
        text,
        {name: FROZEN[name] + change.get(name, 0) for name in FROZEN},
        d_nat_top1=d_nat,
    )


@pytest.mark.parametrize(
    ("change", "holds"),
    [
        ({"imagenet_test": -100}, True),
        ({"imagenet_test": -101}, False),
        ({"flickr_test": -100}, True),
        ({"flickr_test": -101}, False),
        ({"imagenet_test": 50, "flickr_test": -101}, False),
        ({"imagenet_dev": -900}, True),
    ],
)
def test_test_limits_hold_at_exactly_the_limit(
    change: dict[str, int], holds: bool
) -> None:
    point = _point(**change)
    assert rules.within_limits(point, FROZEN, ITEMS, rules.TEST_LIMITS) is holds


def test_guarded_selection_takes_the_best_allowed_pair_blind_to_tests() -> None:
    frozen = _point(0.0, 0.0, d_nat=0.20)
    safe = _point(0.4, 0.5, d_nat=0.28, imagenet_test=-900)
    unsafe = _point(0.9, 1.0, d_nat=0.33, imagenet_dev=-101)
    unsafe_flickr = _point(1.0, 1.0, d_nat=0.34, flickr_dev=-102)
    points = [frozen, unsafe, safe, unsafe_flickr]
    assert rules.select_guarded(points, FROZEN, ITEMS) is safe


def test_guarded_selection_prefers_smaller_weights_on_a_tie() -> None:
    small, large = _point(0.4, 0.5), _point(0.8, 0.5)
    assert rules.select_guarded([large, small], FROZEN, ITEMS) is small


def test_guarded_selection_needs_an_allowed_pair() -> None:
    with pytest.raises(ValueError, match="no pair"):
        rules.select_guarded([_point(imagenet_dev=-500)], FROZEN, ITEMS)


@pytest.mark.parametrize(("gain", "advice"), [(18, "stop"), (19, "go")])
def test_reach_ignores_gains_of_unsafe_pairs(gain: int, advice: str) -> None:
    points = [
        _point(0.0, 0.0),
        _point(0.4, 0.2, pixmo_count=gain),
        _point(1.0, 1.0, pixmo_count=90, imagenet_test=-700),
    ]
    got = rules.reach_verdict(points, FROZEN, ITEMS)
    assert got["pairs_within_test_limits"] == 2
    assert got["best_safe_pair"] == [0.4, 0.2]
    assert got["best_safe_pixmo_gain"] == gain
    assert got["advice"] == advice


def test_reach_stops_without_any_safe_pair() -> None:
    got = rules.reach_verdict([_point(flickr_test=-400)], FROZEN, ITEMS)
    assert (got["best_safe_pixmo_gain"], got["advice"]) == (None, "stop")


def test_seeds_verdict_separates_safe_gain_no_gain_and_unsafe() -> None:
    gains = [_point(pixmo_count=g) for g in (30, 40, 50)]
    got = rules.seeds_verdict(gains, FROZEN, ITEMS)
    assert got["verdict"] == "safe_gain"
    assert got["ci95"] == pytest.approx([15.159, 64.841], abs=1e-3)
    noisy = [_point(pixmo_count=g) for g in (1, 40, 90)]
    assert (
        rules.seeds_verdict(noisy, FROZEN, ITEMS)["verdict"] == "safe_no_gain"
    )
    broken = [*gains[:2], _point(pixmo_count=50, flickr_test=-101)]
    assert rules.seeds_verdict(broken, FROZEN, ITEMS)["verdict"] == "unsafe"
    with pytest.raises(ValueError, match="two seeds"):
        rules.seeds_verdict(gains[:1], FROZEN, ITEMS)


def test_vismin_activation_must_reproduce_the_published_value() -> None:
    assert rules.vismin_verdict({"gelu": 68.9, "quickgelu": 61.0}) == "gelu"
    assert rules.vismin_verdict({"gelu": 70.1, "quickgelu": 66.0}) is None


@pytest.mark.parametrize(
    ("replay_only", "advice"), [(7_900, "stop"), (7_899, "go"), (8_101, "go")]
)
def test_cause_needs_more_than_one_point_between_the_losses(
    replay_only: int, advice: str
) -> None:
    out = rules.cause_verdict(8_200, replay_only, 8_000, 10_000)
    assert out["advice"] == advice
    assert out["larger"] == (
        "replay_only" if replay_only < 8_000 else "counting_only"
    )


@pytest.mark.parametrize(("countbench", "advice"), [(222, "stop"), (223, "go")])
def test_arm_stops_below_the_mean_of_the_recipe(
    countbench: int, advice: str
) -> None:
    assert rules.arm_verdict(countbench)["advice"] == advice


def test_recipe_scores_are_the_recorded_ones() -> None:
    assert (
        tuple(
            run7f.recorded_counts(f"p7e-l14-core-seed{seed}")[rules.COUNTBENCH]
            for seed in (1, 2, 3)
        )
        == rules.RECIPE_COUNTBENCH
    )


def test_arm_difference_uses_the_welch_interval() -> None:
    out = rules.arm_difference([10, 12, 14], [1, 2, 3])
    # Standard error sqrt(4/3 + 1/3), 2.94 degrees of freedom, t = 3.2205.
    assert out["difference"] == pytest.approx(10.0)
    assert out["ci95"] == pytest.approx([5.842, 14.158], abs=0.01)
    assert out["verdict"] == "better"
    assert rules.arm_difference([1, 9, 2], [3, 4, 6])["verdict"] == "open"
    assert rules.arm_difference([1, 2, 3], [10, 12, 14])["verdict"] == "worse"
    with pytest.raises(ValueError, match="two seeds"):
        rules.arm_difference([5], [1, 2])
