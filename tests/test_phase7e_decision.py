"""Tests for the pre-launch decision rules of Phase 7 Stage 7E."""

from __future__ import annotations

import pytest

from clipfam.analysis import phase7e_decision as rules


def _base(
    *,
    name: str = rules.L14_OPENAI,
    t2: int = rules.L14_OPENAI_BASE_T2_CORRECT,
    in10k: float = 75.8,
    in50k: float = 75.54,
    flickr: float = 65.2,
    pixmo: int = 240,
) -> rules.BaseAnchors:
    return rules.BaseAnchors(
        base_name=name,
        t2_correct=t2,
        in10k_pct=in10k,
        in50k_pct=in50k,
        flickr_pct=flickr,
        pixmo_correct=pixmo,
    )


def _seed(
    t2: int,
    *,
    t2_dev: int | None = None,
    t2_cv: int | None = None,
    pixmo: int = 420,
    pixmo_cv: int | None = None,
    in10k: float = 75.5,
    flickr: float = 64.5,
) -> rules.SeedEndpoints:
    return rules.SeedEndpoints(
        t2_correct=t2,
        t2_with_dev_offsets=t2 if t2_dev is None else t2_dev,
        t2_with_cv_offsets=t2 if t2_cv is None else t2_cv,
        pixmo_correct=pixmo,
        pixmo_with_cv_offsets=pixmo if pixmo_cv is None else pixmo_cv,
        in10k_pct=in10k,
        flickr_pct=flickr,
    )


def test_registered_constants_match_committed_phase5a_anchors() -> None:
    assert rules.SEEDS == (1, 2, 3)
    assert rules.L14_OPENAI_BASE_T2_CORRECT == 155
    assert rules.DFN_L14_BASE_T2_CORRECT == 309
    assert rules.VISMIN_L14_T2_CORRECT == 201
    assert rules.MAX_IMAGENET_DROP == 1.0
    assert rules.MAX_FLICKR_DROP == 2.0
    assert rules.APPROVED_BUDGET_UNITS == 85.0


def test_seed1_gate_passes_only_strictly_above_vismin_and_inside_caps() -> None:
    base = _base()
    go = rules.check_seed1_gate(
        _seed(202, in10k=74.8, flickr=63.2),
        base=base,
        seed1_in50k_pct=74.54,
    )
    assert go["go_on"] is True
    assert go["advice"] == "go"
    assert go["reasons"] == []
    assert go["t2_gain_over_base"] == 47
    assert go["t2_margin_over_threshold"] == 1

    at_vismin = rules.check_seed1_gate(
        _seed(201), base=base, seed1_in50k_pct=75.2
    )
    assert at_vismin["go_on"] is False
    assert at_vismin["advice"] == "stop"
    assert at_vismin["reasons"] == ["t2_not_above_threshold"]


@pytest.mark.parametrize(
    ("in10k", "in50k", "flickr", "expected_reason"),
    [
        (74.79, 75.0, 64.5, "in10k_cap_broken"),
        (75.5, 74.53, 64.5, "in50k_cap_broken"),
        (75.5, 75.0, 63.19, "flickr_cap_broken"),
    ],
)
def test_seed1_gate_stops_when_any_retention_cap_breaks(
    in10k: float, in50k: float, flickr: float, expected_reason: str
) -> None:
    out = rules.check_seed1_gate(
        _seed(280, in10k=in10k, flickr=flickr),
        base=_base(),
        seed1_in50k_pct=in50k,
    )
    assert out["go_on"] is False
    assert out["advice"] == "stop"
    assert out["reasons"] == [expected_reason]


def test_transfer_gain_passes_within_caps_and_checks_comparator() -> None:
    out = rules.decide_transfer_gain(
        [_seed(270), _seed(276), _seed(268)],
        base=_base(),
        seed1_in50k_pct=75.0,
        comparator_t2_correct=rules.VISMIN_L14_T2_CORRECT,
    )
    assert out["verdict"] == "gain_within_caps"
    assert out["mean_gain_items"] == pytest.approx(116.333, abs=1e-3)
    assert out["ci95_items"][0] > 0.0
    assert out["vs_comparator"]["beats_comparator"] is True


def test_transfer_gain_flags_broken_cap_and_no_gain() -> None:
    broken = rules.decide_transfer_gain(
        [_seed(270), _seed(276, in10k=74.7), _seed(268)],
        base=_base(),
        seed1_in50k_pct=75.0,
    )
    assert broken["verdict"] == "gain_breaks_cap"
    assert broken["caps"]["in10k"] is False

    noisy = rules.decide_transfer_gain(
        [_seed(140), _seed(160), _seed(200)],
        base=_base(),
        seed1_in50k_pct=75.0,
    )
    assert noisy["verdict"] == "no_gain_shown"


def test_transfer_gain_supports_second_dfn_lineage() -> None:
    dfn = _base(
        name=rules.DFN_L14,
        t2=rules.DFN_L14_BASE_T2_CORRECT,
        in10k=81.4,
        in50k=81.41,
        flickr=75.0,
        pixmo=360,
    )
    out = rules.decide_transfer_gain(
        [
            _seed(360, in10k=81.0, flickr=74.2),
            _seed(365, in10k=80.9, flickr=74.1),
            _seed(358, in10k=81.1, flickr=74.0),
        ],
        base=dfn,
        seed1_in50k_pct=80.8,
    )
    assert out["base_name"] == rules.DFN_L14
    assert out["verdict"] == "gain_within_caps"


@pytest.mark.parametrize("n", [1, 2, 4])
def test_three_seeds_required_across_stage7e_decisions(n: int) -> None:
    base = _base()
    with pytest.raises(ValueError, match="3 seeds"):
        rules.decide_transfer_gain(
            [_seed(260)] * n, base=base, seed1_in50k_pct=75.0
        )
    with pytest.raises(ValueError, match="3 seeds"):
        rules.decide_calibration(200, [260] * n, base_t2_correct=155)
    with pytest.raises(ValueError, match="3 seeds"):
        rules.decide_balance_ablation(
            [_seed(260)] * n, [_seed(240)] * 3, base=base
        )
    with pytest.raises(ValueError, match="3 seeds"):
        rules.decide_replay_ablation(
            [_seed(260)] * 3, [_seed(260)] * n, base=base
        )


def test_calibration_checks_whether_offsets_explain_gain() -> None:
    exceeds = rules.decide_calibration(
        195, [270, 275, 268], base_t2_correct=155
    )
    assert exceeds["verdict"] == "gain_exceeds_calibration"
    assert exceeds["share_explained"] == pytest.approx(40 / 116.0, abs=1e-4)

    cal = rules.decide_calibration(262, [270, 275, 268], base_t2_correct=155)
    assert cal["verdict"] == "gain_is_calibration"

    no_gain = rules.decide_calibration(
        330, [300, 305, 302], base_t2_correct=309
    )
    assert no_gain["verdict"] == "no_gain"
    assert no_gain["share_explained"] is None

    hurt_offsets = rules.decide_calibration(
        306, [315, 315, 315], base_t2_correct=309
    )
    assert hurt_offsets["verdict"] == "gain_exceeds_calibration"
    assert hurt_offsets["share_explained"] == pytest.approx(-0.5, abs=1e-6)

    flat_offsets = rules.decide_calibration(
        309, [315, 315, 315], base_t2_correct=309
    )
    assert flat_offsets["verdict"] == "gain_exceeds_calibration"
    assert flat_offsets["share_explained"] == pytest.approx(0.0, abs=1e-6)


def test_balance_ablation_distinguishes_true_gain_from_label_shift() -> None:
    base = _base()
    core = [
        _seed(280, t2_cv=278, pixmo=460, pixmo_cv=458),
        _seed(282, t2_cv=280, pixmo=465, pixmo_cv=462),
        _seed(284, t2_cv=282, pixmo=462, pixmo_cv=460),
    ]
    nat_worse_both = [
        _seed(240, t2_cv=244, pixmo=380, pixmo_cv=384),
        _seed(242, t2_cv=246, pixmo=385, pixmo_cv=388),
        _seed(244, t2_cv=248, pixmo=382, pixmo_cv=386),
    ]
    beyond = rules.decide_balance_ablation(core, nat_worse_both, base=base)
    assert beyond["verdict"] == "balance_helps_beyond_prior"
    assert beyond["share_of_t2_gain"] == pytest.approx(40.0 / 127.0, abs=1e-4)

    nat_label_shift = [
        _seed(240, t2_cv=277, pixmo=455, pixmo_cv=457),
        _seed(242, t2_cv=279, pixmo=458, pixmo_cv=459),
        _seed(244, t2_cv=281, pixmo=456, pixmo_cv=458),
    ]
    shift = rules.decide_balance_ablation(core, nat_label_shift, base=base)
    assert shift["verdict"] == "balance_label_shift_only"
    assert shift["co_primary"]["t2_raw"]["verdict"] == "balance_helps"
    assert shift["co_primary"]["t2_with_cv_offsets"]["verdict"] == "equivalent"

    nat_cv_unresolved = [
        _seed(240, t2_cv=245, pixmo=399, pixmo_cv=399),
        _seed(242, t2_cv=262, pixmo=400, pixmo_cv=400),
        _seed(244, t2_cv=273, pixmo=401, pixmo_cv=401),
    ]
    unres = rules.decide_balance_ablation(core, nat_cv_unresolved, base=base)
    assert unres["co_primary"]["t2_raw"]["verdict"] == "balance_helps"
    assert unres["co_primary"]["t2_with_cv_offsets"]["verdict"] == "unresolved"
    assert unres["verdict"] == "balance_helps_raw_only_unresolved"

    nat_cv_hurts = [
        _seed(240, t2_cv=300, pixmo=398, pixmo_cv=398),
        _seed(242, t2_cv=302, pixmo=400, pixmo_cv=400),
        _seed(244, t2_cv=304, pixmo=402, pixmo_cv=402),
    ]
    mixed = rules.decide_balance_ablation(core, nat_cv_hurts, base=base)
    assert mixed["co_primary"]["t2_raw"]["verdict"] == "balance_helps"
    assert (
        mixed["co_primary"]["t2_with_cv_offsets"]["verdict"] == "balance_hurts"
    )
    assert mixed["verdict"] == "mixed"


def test_balance_ablation_never_marks_pixmo_equivalent_and_handles_hurts() -> (
    None
):
    base = _base()
    core = [
        _seed(270, t2_cv=270, pixmo=450, pixmo_cv=450),
        _seed(271, t2_cv=271, pixmo=451, pixmo_cv=451),
        _seed(272, t2_cv=272, pixmo=452, pixmo_cv=452),
    ]
    tie = rules.decide_balance_ablation(core, core, base=base)
    assert tie["verdict"] == "equivalent"
    assert tie["secondary"]["pixmo_raw"]["verdict"] == "unresolved"
    assert tie["secondary"]["pixmo_with_cv_offsets"]["verdict"] == "unresolved"

    nat_better = [
        _seed(305, t2_cv=305, pixmo=490, pixmo_cv=490),
        _seed(307, t2_cv=307, pixmo=492, pixmo_cv=492),
        _seed(309, t2_cv=309, pixmo=494, pixmo_cv=494),
    ]
    hurts = rules.decide_balance_ablation(core, nat_better, base=base)
    assert hurts["verdict"] == "balance_hurts"


def test_replay_ablation_detects_protection_unnecessary_and_insufficient() -> (
    None
):
    base = _base()
    core = [
        _seed(270, in10k=75.4, flickr=64.5),
        _seed(272, in10k=75.3, flickr=64.4),
        _seed(274, in10k=75.5, flickr=64.6),
    ]
    norep_drops = [
        _seed(271, in10k=73.0, flickr=60.0),
        _seed(273, in10k=72.8, flickr=59.8),
        _seed(275, in10k=73.2, flickr=60.2),
    ]
    prot = rules.decide_replay_ablation(
        core,
        norep_drops,
        base=base,
        core_seed1_in50k_pct=75.1,
        norep_seed1_in50k_pct=72.9,
    )
    assert prot["verdict"] == "replay_protects_retention"
    assert prot["core_caps"]["in50k"] is True
    assert prot["norep_caps"]["in50k"] is False
    assert prot["retention"]["in10k"]["verdict"] == "replay_higher"
    assert prot["counting"]["t2_raw"]["verdict"] == "equivalent"

    norep_safe = [
        _seed(271, in10k=75.3, flickr=64.4),
        _seed(273, in10k=75.4, flickr=64.5),
        _seed(275, in10k=75.5, flickr=64.6),
    ]
    unnec = rules.decide_replay_ablation(core, norep_safe, base=base)
    assert unnec["verdict"] == "replay_unnecessary_for_caps"

    core_bad = [
        _seed(270, in10k=74.0, flickr=64.5),
        _seed(272, in10k=75.3, flickr=64.4),
        _seed(274, in10k=75.5, flickr=64.6),
    ]
    insuff = rules.decide_replay_ablation(core_bad, norep_drops, base=base)
    assert insuff["verdict"] == "replay_insufficient"
