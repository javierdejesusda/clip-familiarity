"""Tests for the pre-launch decision rules of Phase 7 Stage 7C."""

from __future__ import annotations

import pytest

from clipfam.analysis import phase7c_decision as rules


def _seed(t2: int, *, in10k: float = 85.3, flickr: float = 85.0):
    return rules.SeedResult(t2_correct=t2, in10k_pct=in10k, flickr_pct=flickr)


def test_registered_constants_are_the_committed_ones() -> None:
    assert rules.SEEDS == (1, 2, 3)
    assert rules.BASE_T2_CORRECT == 407
    assert rules.BASE_T4_CORRECT == 118
    assert rules.CASP_T2_CORRECT == (438, 435, 444)
    assert rules.CASP_T4_CORRECT == (152, 150, 157)
    assert rules.EQUIVALENCE_MARGIN_ITEMS == 10
    assert rules.CALIBRATION_MARGIN_ITEMS == 10


def test_gain_holds_when_interval_and_caps_hold() -> None:
    out = rules.decide_gain(
        [_seed(427), _seed(430), _seed(425)], seed1_in50k_pct=84.9
    )
    assert out["verdict"] == "gain_within_caps"
    assert out["mean_gain_items"] == pytest.approx(20.333, abs=1e-3)
    assert out["ci95_items"][0] == pytest.approx(14.08, abs=0.02)


def test_gain_fails_when_seed_spread_is_wide() -> None:
    out = rules.decide_gain(
        [_seed(400), _seed(420), _seed(440)], seed1_in50k_pct=84.9
    )
    assert out["ci95_items"][0] < 0
    assert out["verdict"] == "no_gain_shown"


@pytest.mark.parametrize(
    ("results", "in50k", "broken"),
    [
        ([_seed(427), _seed(430), _seed(425, flickr=82.07)], 84.9, "flickr"),
        ([_seed(427), _seed(430, in10k=84.45), _seed(425)], 84.9, "in10k"),
        ([_seed(427), _seed(430), _seed(425)], 83.97, "in50k"),
    ],
)
def test_one_broken_cap_changes_the_verdict(results, in50k, broken) -> None:
    out = rules.decide_gain(results, seed1_in50k_pct=in50k)
    assert out["verdict"] == "gain_breaks_cap"
    assert out["caps"][broken] is False


def test_caps_are_inclusive_at_the_limit() -> None:
    results = [_seed(427, in10k=84.46, flickr=82.08), _seed(430), _seed(425)]
    out = rules.decide_gain(results, seed1_in50k_pct=83.976)
    assert out["verdict"] == "gain_within_caps"


@pytest.mark.parametrize("n", [1, 2, 4])
def test_gain_needs_exactly_three_seeds(n: int) -> None:
    with pytest.raises(ValueError, match="3 seeds"):
        rules.decide_gain([_seed(427)] * n, seed1_in50k_pct=84.9)


def test_comparison_reports_difference_direction() -> None:
    out = rules.compare_recipes([410, 411, 412], [438, 435, 444], p_holm=0.01)
    assert out["verdict"] == "second_better"
    out = rules.compare_recipes([438, 435, 444], [410, 411, 412], p_holm=0.01)
    assert out["verdict"] == "first_better"


def test_comparison_shows_equivalence_only_inside_margin() -> None:
    tight = rules.compare_recipes([436, 437, 438], [437, 438, 439], p_holm=0.6)
    assert tight["verdict"] == "equivalent"
    wide = rules.compare_recipes([420, 427, 436], [438, 435, 444], p_holm=0.3)
    assert wide["verdict"] == "unresolved"


def test_significant_difference_wins_over_equivalence() -> None:
    out = rules.compare_recipes([430, 431, 432], [437, 438, 439], p_holm=0.01)
    assert abs(out["ci90_items"][0]) < 10
    assert out["verdict"] == "second_better"


def test_identical_constant_seeds_do_not_crash() -> None:
    out = rules.compare_recipes([430, 430, 430], [430, 430, 430], p_holm=1.0)
    assert out["verdict"] == "equivalent"
    assert out["p_welch"] == 1.0


def test_holm_adjusts_the_two_secondary_comparisons() -> None:
    assert rules.holm([0.02, 0.04]) == pytest.approx([0.04, 0.04])
    assert rules.holm([0.04, 0.02]) == pytest.approx([0.04, 0.04])
    assert rules.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_calibration_rule_compares_base_offsets_with_seed_mean() -> None:
    assert (
        rules.decide_calibration(418, [427, 430, 425])["verdict"]
        == "gain_is_calibration"
    )
    out = rules.decide_calibration(416, [427, 430, 425])
    assert out["verdict"] == "gain_exceeds_calibration"
    assert out["share_explained"] == pytest.approx(9 / 20.3333, abs=1e-4)


def test_text_prior_thresholds_are_exact_binomial() -> None:
    assert rules.blind_threshold(450) == 62
    assert rules.has_text_prior(62, 450)
    assert not rules.has_text_prior(61, 450)


def test_t4_leaves_the_abstract_when_text_explains_half_the_gain() -> None:
    keep = rules.decide_t4_headline(
        blind_base=50, blind_model=60, seen_base=118, seen_model=152
    )
    assert keep["verdict"] == "t4_stays"
    drop = rules.decide_t4_headline(
        blind_base=50, blind_model=67, seen_base=118, seen_model=152
    )
    assert drop["verdict"] == "t4_leaves_abstract"


def test_t4_headline_needs_a_positive_gain() -> None:
    out = rules.decide_t4_headline(
        blind_base=50, blind_model=50, seen_base=118, seen_model=118
    )
    assert out["verdict"] == "t4_leaves_abstract"


def test_template_rule_needs_every_unseen_template() -> None:
    good = {f"u{i}": (0.10, 0.20) for i in range(5)}
    assert rules.decide_templates(good)["verdict"] == "robust"
    bad = dict(good, u3=(-0.01, 0.12))
    out = rules.decide_templates(bad)
    assert out["verdict"] == "template_dependent"
    assert out["failing"] == ["u3"]
    with pytest.raises(ValueError, match="no unseen template"):
        rules.decide_templates({})


def test_outside_set_rule_uses_seed_interval() -> None:
    out = rules.decide_outside_set(300, [340, 345, 338])
    assert out["verdict"] == "transfers"
    out = rules.decide_outside_set(300, [290, 320, 345])
    assert out["verdict"] == "transfer_not_shown"
