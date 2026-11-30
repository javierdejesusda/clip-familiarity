"""Tests for the pre-registered Phase 3 decision rule."""

import dataclasses
import json

import numpy as np
import pytest

from clipfam import phase3_registry
from clipfam.analysis import countbench
from clipfam.analysis import crossmodel
from clipfam.analysis import phase3_decision as d

_NAMES = tuple(phase3_registry.PHASE3_LINEAGES)
_PIXMO = "pixmo-test"
_TALLY = "tallyqa-simple"
_BENCHES = (_PIXMO, _TALLY)
_RUNGS = ("R0", "R1", "R2", "R3")
_BANDS = {"random": 0.1, "permuted_text": 0.1, "covariance_matched": 0.1}
_SETTINGS = {
    "null_samples": 1000,
    "alpha": 0.5,
    "kshot": 4,
    "kshot_draws": 100,
    "bootstrap": 2000,
    "level": 0.95,
    "min_category": 20,
    "min_distinct": 3,
    "det_score": 0.2,
    "nms_iou": 0.5,
    "objectness": 0.3,
}
_REAL_REML = crossmodel.random_intercept_test


def _members(lineage):
    return [
        name
        for name, label in phase3_registry.PHASE3_LINEAGES.items()
        if label == lineage
    ]


_LAION = _members("laion400m")
_TWELVE_OF_FIVE = [*_members("dfn"), *_members("eva02"), *_LAION[:2]]
_TWELVE_OF_FOUR = [
    *_members("siglip"),
    *_members("dfn"),
    *_members("eva02"),
    _LAION[0],
]


def _jitter(name):
    return 0.01 * (_NAMES.index(name) % 4)


def _p1(rho=0.6, *, bands=None, many=0.6, plural=0.1, partial=0.2):
    return d.P1Result(
        rho_wc=rho,
        null_q95=dict(_BANDS if bands is None else bands),
        rho_wc_many=many,
        plural_rho_wc=plural,
        partial_lower=partial,
    )


def _p2(mae=1.0, *, mae_b2=1.5, perm=1.4, uppers=None, top1=0.02):
    return d.P2Result(
        mae=mae,
        mae_b2=mae_b2,
        perm_mae_q05=perm,
        mae_diff_upper=dict(
            {"B1": -0.1, "B2": -0.1, "B4": -0.1} if uppers is None else uppers
        ),
        top1_diff_upper=top1,
    )


def _ranking(rho=0.6):
    return d.Ranking(rho, dict(_BANDS))


def _p3(
    *,
    halves=None,
    held_out=(0.7, 0.7),
    seed_rho=(0.6, 0.61, 0.62),
    seed_k3=(True, True, True),
):
    if halves is None:
        halves = {
            half: {bench: _ranking() for bench in _BENCHES}
            for half in ("w_AA", "w_BB")
        }
    return d.P3Result(
        halves=halves,
        held_out_rho=held_out,
        seed_rho_t=seed_rho,
        seed_k3=seed_k3,
    )


def _inputs():
    return {
        "p1": {
            bench: {name: _p1(0.6 + _jitter(name)) for name in _NAMES}
            for bench in _BENCHES
        },
        "p2": {
            rung: {
                bench: {name: _p2(1.0 + _jitter(name)) for name in _NAMES}
                for bench in _BENCHES
            }
            for rung in _RUNGS
        },
        "p3": {name: _p3() for name in _NAMES},
        "instrument_rho": {bench: 0.7 for bench in _BENCHES},
    }


def _decide(inputs=None, settings=None):
    inputs = _inputs() if inputs is None else inputs
    return d.decide_phase3(
        **inputs, settings=_SETTINGS if settings is None else settings
    )


def _fail_p1(inputs, bench, names):
    # The split halves fail with w, so P3 (a) still agrees.
    for name in names:
        inputs["p1"][bench][name] = _p1(0.2 + _jitter(name))
        for half in inputs["p3"][name].halves.values():
            half[bench] = _ranking(0.2)


def test_constants_are_the_preregistered_values():
    assert d.MIN_RHO == 0.30
    assert d.STRONG_RHO == 0.50
    assert d.NULL_SAMPLES == 1000
    assert d.MIN_MODELS == 12
    assert d.MIN_LINEAGES == 5
    assert d.ALPHA == 0.5
    assert d.KSHOT == 4
    assert d.KSHOT_DRAWS == 100
    assert d.BOOTSTRAP == 2000
    assert d.LEVEL == 0.95
    assert d.P_MAX == 0.05
    assert d.MIN_CATEGORY == 20
    assert d.MIN_DISTINCT == 3
    assert d.DET_SCORE == 0.2
    assert d.NMS_IOU == 0.5
    assert d.OBJECTNESS == 0.3
    assert d.INSTRUMENT_MIN_RHO == 0.50
    assert d.HELD_OUT_TEXT_RHO == 0.50
    assert d.SEED_RANGE_MAX == 0.05


def test_alpha_is_the_committed_primary_alpha():
    assert d.ALPHA == countbench.PRIMARY_ALPHA


def test_vocabulary_and_scope_are_preregistered():
    assert d.DECISION_BENCHMARKS == (_PIXMO, _TALLY)
    assert d.RUNGS == _RUNGS
    assert d.NULL_BANDS == ("random", "permuted_text", "covariance_matched")
    assert (d.GENERAL, d.CURATED_ONLY, d.NOT_REPLICATED) == (
        "general",
        "curated_only",
        "not_replicated",
    )
    assert d.REPAIR_VERDICTS == {
        "R0": "text_calibrated",
        "R1": "synthetic_calibrated",
        "R2": "pool_calibrated",
        "R3": "few_shot_calibrated",
    }
    assert d.NO_REPAIR == "none"
    assert (d.CONTINUE, d.HOLD, d.KILL) == ("continue", "hold", "kill")
    assert d.REQUIRED_BASELINES == {
        "R0": ("B1", "B2"),
        "R1": ("B1", "B2"),
        "R2": ("B1", "B2", "B4"),
        "R3": ("B1", "B2"),
    }
    assert d.preregistered_settings() == _SETTINGS


def test_continue_when_every_condition_holds():
    result = _decide()
    assert result.decision == d.CONTINUE
    assert result.transfer == d.GENERAL
    assert result.repair == "text_calibrated"
    assert result.failed == ()
    names = [item.name for item in result.conditions]
    assert names[:6] == [
        "P1_pixmo-test_instrument",
        "P1_pixmo-test_count",
        "P1_pixmo-test_reml",
        "P1_tallyqa-simple_instrument",
        "P1_tallyqa-simple_count",
        "P1_tallyqa-simple_reml",
    ]
    assert names[6:9] == [
        "P2_R0_pixmo-test_count",
        "P2_R0_tallyqa-simple_count",
        "P2_R0_holm",
    ]
    assert names[-1] == "P3"
    assert len(names) == 6 + 4 * 3 + 1
    assert len(result.reasons) == len(names)
    assert all(result.models[name]["P3"] for name in _NAMES)
    assert result.strong_share == {_PIXMO: 1.0, _TALLY: 1.0}


def test_p1_holds_at_twelve_checkpoints_across_five_lineages():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, _TWELVE_OF_FIVE)
    result = _decide(inputs)
    assert result.transfer == d.GENERAL
    detail = _detail(result, "P1_pixmo-test_count")
    assert "12 of 18 checkpoints" in detail
    assert "5 of 7 lineages" in detail


def test_p1_fails_with_eleven_checkpoints():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, [*_TWELVE_OF_FIVE, _LAION[2]])
    result = _decide(inputs)
    assert result.transfer == d.NOT_REPLICATED
    assert result.decision == d.KILL
    assert result.failed == ("P1_pixmo-test_count",)
    assert "11 of 18 checkpoints" in result.reasons[0]
    assert "T1 fails in 7" in result.reasons[0]


def test_p1_fails_with_twelve_checkpoints_across_four_lineages():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, _TWELVE_OF_FOUR)
    result = _decide(inputs)
    assert result.failed == ("P1_pixmo-test_count",)
    assert "4 of 7 lineages" in result.reasons[0]


def _detail(result, name):
    return next(item.detail for item in result.conditions if item.name == name)


def _flag(result, name, key):
    return result.models[name][key]


def test_t1_floor_is_inclusive():
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.30)
    inputs["p1"][_PIXMO]["b16-openai"] = _p1(0.2999)
    result = _decide(inputs)
    assert _flag(result, "b32-openai", "P1_pixmo-test")
    assert not _flag(result, "b16-openai", "P1_pixmo-test")
    assert result.failures["b16-openai"][0].startswith("pixmo-test T1:")


@pytest.mark.parametrize(
    "bands",
    [
        {"random": 0.6, "permuted_text": 0.1, "covariance_matched": 0.1},
        {"random": 0.1, "permuted_text": 0.7, "covariance_matched": 0.1},
        {"random": 0.1, "permuted_text": 0.1, "covariance_matched": None},
        {"random": 0.1, "permuted_text": 0.1},
    ],
)
def test_t2_requires_strictly_exceeding_each_defined_band(bands):
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.6, bands=bands)
    result = _decide(inputs)
    assert not _flag(result, "b32-openai", "P1_pixmo-test")
    assert result.failures["b32-openai"][0].startswith("pixmo-test T2:")


@pytest.mark.parametrize(
    ("many", "plural"), [(0.4, 0.4), (None, 0.1), (0.4, None)]
)
def test_t3_requires_exceeding_the_plural_direction(many, plural):
    inputs = _inputs()
    inputs["p1"][_TALLY]["b32-openai"] = _p1(many=many, plural=plural)
    result = _decide(inputs)
    assert not _flag(result, "b32-openai", "P1_tallyqa-simple")
    assert result.failures["b32-openai"][0].startswith("tallyqa-simple T3:")


@pytest.mark.parametrize("partial", [0.0, -0.1, None])
def test_t4_fails_on_the_axis_when_the_lower_bound_is_not_above_zero(partial):
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(partial=partial)
    result = _decide(inputs)
    assert not _flag(result, "b32-openai", "P1_pixmo-test")
    assert result.t4[_PIXMO]["b32-openai"] == d.T4_FAIL
    assert result.failures["b32-openai"][0].startswith("pixmo-test T4:")
    assert "instrument" not in result.failures["b32-openai"][0]


def test_invalid_instrument_makes_t4_not_assessable_and_names_the_cause():
    inputs = _inputs()
    inputs["instrument_rho"][_TALLY] = 0.49
    inputs["p1"][_TALLY]["b32-openai"] = _p1(partial=-0.1)
    result = _decide(inputs)
    assert result.transfer == d.CURATED_ONLY
    assert result.decision == d.HOLD
    assert result.failed == (
        "P1_tallyqa-simple_instrument",
        "P1_tallyqa-simple_count",
    )
    assert (
        "instrument invalid, Spearman(det_count, N) = 0.490"
        in result.reasons[0]
    )
    count = result.reasons[1]
    assert "T4 not assessable (instrument invalid" in count
    assert "in 18" in count
    assert "T4 fails on the axis" not in count
    assert set(result.t4[_TALLY].values()) == {d.T4_NOT_ASSESSABLE}
    assert set(result.t4[_PIXMO].values()) == {d.T4_PASS}
    assert (
        "tallyqa-simple T4: not assessable, instrument invalid, "
        "Spearman(det_count, N) = 0.490."
    ) in result.failures["b32-openai"]


def test_instrument_floor_is_inclusive_and_undefined_is_invalid():
    inputs = _inputs()
    inputs["instrument_rho"] = {_PIXMO: 0.50}
    result = _decide(inputs)
    assert result.failed[0] == "P1_tallyqa-simple_instrument"
    assert "Spearman(det_count, N) = undefined" in result.reasons[0]
    assert result.transfer == d.CURATED_ONLY


def test_t4_outcome_is_tristate():
    assert d.t4_outcome(0.1, 0.5)[0] == d.T4_PASS
    assert d.t4_outcome(0.0, 0.5)[0] == d.T4_FAIL
    state, cause = d.t4_outcome(0.1, 0.3)
    assert state == d.T4_NOT_ASSESSABLE
    assert cause == "instrument invalid, Spearman(det_count, N) = 0.300"
    assert (d.T4_PASS, d.T4_FAIL, d.T4_NOT_ASSESSABLE) == (
        "pass",
        "fail",
        "not_assessable",
    )


def test_p1_fails_when_the_random_intercept_test_fails_alone():
    inputs = _inputs()
    for name in _NAMES:
        rho = inputs["p1"][_PIXMO][name].rho_wc
        band = 1.1 if name in _LAION else rho - 0.01
        inputs["p1"][_PIXMO][name] = _p1(rho, bands=dict.fromkeys(_BANDS, band))
    result = _decide(inputs)
    assert result.failed == ("P1_pixmo-test_reml",)
    assert result.transfer == d.NOT_REPLICATED
    assert "mu > 0" in result.reasons[0]


def _fake_reml(p_greater=None):
    def fake(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        real = _REAL_REML(values, lineages, alternative=alternative)
        if alternative == "greater" and p_greater is not None:
            return dataclasses.replace(real, p=p_greater)
        if alternative == "less":
            defined = [v for v in values.values() if v is not None]
            return dataclasses.replace(real, p=-float(np.mean(defined)))
        return real

    return fake


@pytest.mark.parametrize(
    ("p", "transfer"), [(0.05, "not_replicated"), (0.0499, "general")]
)
def test_p1_random_intercept_p_must_be_strictly_below_p_max(
    monkeypatch, p, transfer
):
    monkeypatch.setattr(crossmodel, "random_intercept_test", _fake_reml(p))
    assert _decide().transfer == transfer


def _rung_p(inputs, rung, bench, p):
    for name in _NAMES:
        inputs["p2"][rung][bench][name] = _p2(1.0, mae_b2=1.0 + p)


@pytest.mark.parametrize(
    ("p_values", "repair"),
    [
        ({"R0": (0.001, 0.001)}, "text_calibrated"),
        ({"R0": (0.001, 0.06)}, "synthetic_calibrated"),
        ({"R0": (0.06, 0.001)}, "synthetic_calibrated"),
    ],
)
def test_rung_p_is_the_larger_benchmark_p_after_holm(
    monkeypatch, p_values, repair
):
    monkeypatch.setattr(crossmodel, "random_intercept_test", _fake_reml())
    inputs = _inputs()
    for rung in _RUNGS:
        pair = p_values.get(rung, (0.001, 0.001))
        for bench, p in zip(_BENCHES, pair, strict=True):
            _rung_p(inputs, rung, bench, p)
    result = _decide(inputs)
    if repair == "synthetic_calibrated":
        assert "P2_R0_holm" in result.failed
        assert "Holm-adjusted" in _detail(result, "P2_R0_holm")
    assert result.repair == repair


def test_holm_can_reject_rungs_whose_raw_p_is_below_p_max(monkeypatch):
    monkeypatch.setattr(crossmodel, "random_intercept_test", _fake_reml())
    inputs = _inputs()
    for rung, p in zip(_RUNGS, (0.02, 0.013, 0.03, 0.04), strict=True):
        for bench in _BENCHES:
            _rung_p(inputs, rung, bench, p)
    result = _decide(inputs)
    assert result.repair == d.NO_REPAIR
    assert result.decision == d.CONTINUE
    for rung in _RUNGS:
        assert f"P2_{rung}_holm" in result.failed


def _fail_rung(inputs, rung, bench="tallyqa-simple", names=_NAMES):
    for name in names:
        inputs["p2"][rung][bench][name] = _p2(perm=0.5)


@pytest.mark.parametrize(
    ("failing", "repair"),
    [
        ((), "text_calibrated"),
        (("R0",), "synthetic_calibrated"),
        (("R0", "R1"), "pool_calibrated"),
        (("R0", "R1", "R2"), "few_shot_calibrated"),
        (("R0", "R1", "R2", "R3"), "none"),
        (("R1", "R2", "R3"), "text_calibrated"),
    ],
)
def test_repair_names_the_lowest_holding_rung(failing, repair):
    inputs = _inputs()
    for rung in failing:
        _fail_rung(inputs, rung)
    result = _decide(inputs)
    assert result.repair == repair
    assert result.decision == d.CONTINUE
    for rung in failing:
        assert f"P2_{rung}_tallyqa-simple_count" in result.failed


def test_a_rung_needs_both_decision_benchmarks():
    inputs = _inputs()
    _fail_rung(inputs, "R0", bench=_PIXMO)
    assert _decide(inputs).repair == "synthetic_calibrated"


def test_a_rung_holds_at_twelve_of_five_and_fails_at_eleven():
    inputs = _inputs()
    _fail_rung(inputs, "R0", names=_TWELVE_OF_FIVE)
    assert _decide(inputs).repair == "text_calibrated"
    _fail_rung(inputs, "R0", names=[_LAION[2]])
    result = _decide(inputs)
    assert result.repair == "synthetic_calibrated"
    assert "11 of 18 checkpoints" in _detail(
        result, "P2_R0_tallyqa-simple_count"
    )


@pytest.mark.parametrize(
    ("rung", "result", "passes"),
    [
        ("R0", _p2(uppers={"B1": 0.0, "B2": -0.1}), False),
        ("R0", _p2(uppers={"B1": -0.1, "B2": 0.0}), False),
        ("R0", _p2(uppers={"B1": -0.1, "B2": None}), False),
        ("R0", _p2(uppers={"B1": -0.1, "B2": -0.1}), True),
        ("R2", _p2(uppers={"B1": -0.1, "B2": -0.1, "B4": 0.0}), False),
        ("R2", _p2(uppers={"B1": -0.1, "B2": -0.1}), False),
        ("R1", _p2(mae=1.4, perm=1.4), False),
        ("R1", _p2(mae=None), False),
        ("R3", _p2(top1=0.0), True),
        ("R3", _p2(top1=-0.01), False),
        ("R3", _p2(top1=None), False),
    ],
)
def test_c1_to_c3_per_checkpoint(rung, result, passes):
    inputs = _inputs()
    inputs["p2"][rung][_PIXMO]["b32-openai"] = result
    decision = _decide(inputs)
    assert _flag(decision, "b32-openai", f"P2_{rung}_pixmo-test") is passes
    if not passes:
        line = decision.failures["b32-openai"][0]
        assert line.startswith(f"{rung} pixmo-test C")


def test_transfer_is_curated_only_when_tallyqa_fails():
    inputs = _inputs()
    _fail_p1(inputs, _TALLY, _NAMES)
    result = _decide(inputs)
    assert result.transfer == d.CURATED_ONLY
    assert result.decision == d.HOLD
    assert result.failed == ("P1_tallyqa-simple_count",)


def test_transfer_is_not_replicated_when_both_fail():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, _NAMES)
    _fail_p1(inputs, _TALLY, _NAMES)
    result = _decide(inputs)
    assert result.transfer == d.NOT_REPLICATED
    assert result.decision == d.KILL


def test_a_tallyqa_pass_with_a_pixmo_fail_is_not_replicated_and_listed():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, _NAMES)
    result = _decide(inputs)
    assert result.transfer == d.NOT_REPLICATED
    assert result.decision == d.KILL
    listed = [reason.split(":")[0] for reason in result.reasons]
    assert listed == [
        "P1_pixmo-test_count",
        "P1_tallyqa-simple_instrument",
        "P1_tallyqa-simple_count",
        "P1_tallyqa-simple_reml",
    ]
    assert result.failed == ("P1_pixmo-test_count",)


def test_general_transfer_with_a_failing_p3_holds():
    inputs = _inputs()
    for name in _NAMES[:7]:
        inputs["p3"][name] = _p3(held_out=(0.4, 0.7))
    result = _decide(inputs)
    assert result.transfer == d.GENERAL
    assert result.decision == d.HOLD
    assert result.failed == ("P3",)
    assert "11 of 18 checkpoints" in result.reasons[0]


def test_p3_passes_at_twelve_checkpoints():
    inputs = _inputs()
    for name in _NAMES[:6]:
        inputs["p3"][name] = _p3(held_out=(0.4, 0.7))
    assert _decide(inputs).decision == d.CONTINUE


def _halves(aa_pixmo=0.6, bb_tally=0.6, drop=None):
    halves = {
        "w_AA": {_PIXMO: _ranking(aa_pixmo), _TALLY: _ranking()},
        "w_BB": {_PIXMO: _ranking(), _TALLY: _ranking(bb_tally)},
    }
    if drop is not None:
        del halves[drop[0]][drop[1]]
    return halves


@pytest.mark.parametrize(
    ("p3", "passes", "part"),
    [
        (_p3(halves=_halves(aa_pixmo=0.2)), False, "(a)"),
        (_p3(halves=_halves(bb_tally=None)), False, "(a)"),
        (_p3(halves=_halves(drop=("w_BB", _PIXMO))), False, "(a)"),
        (_p3(held_out=(0.50, 0.50)), True, None),
        (_p3(held_out=(0.4999, 0.7)), False, "(b)"),
        (_p3(held_out=(0.7, None)), False, "(b)"),
        (_p3(seed_rho=(0.0, 0.05, 0.02)), True, None),
        (_p3(seed_rho=(0.0, 0.06, 0.02)), False, "(c)"),
        (_p3(seed_rho=(0.6, None, 0.6)), False, "(c)"),
        (_p3(seed_rho=(0.6, 0.6)), False, "(c)"),
        (_p3(seed_k3=(True, False, True)), False, "(c)"),
        (_p3(seed_k3=(True, None, True)), False, "(c)"),
        (_p3(seed_k3=(False, False, False)), True, None),
    ],
)
def test_p3_parts_per_checkpoint(p3, passes, part):
    inputs = _inputs()
    inputs["p3"]["b32-openai"] = p3
    result = _decide(inputs)
    assert _flag(result, "b32-openai", "P3") is passes
    if part is not None:
        assert result.failures["b32-openai"][0].startswith(f"P3 {part}")


def test_p3_a_holds_when_both_halves_fail_like_w():
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.2)
    inputs["p3"]["b32-openai"] = _p3(halves=_halves(aa_pixmo=0.25))
    halves = inputs["p3"]["b32-openai"].halves
    halves["w_BB"][_PIXMO] = _ranking(0.1)
    result = _decide(inputs)
    assert _flag(result, "b32-openai", "P3")


def test_missing_checkpoints_fail_every_condition_with_fixed_thresholds():
    inputs = _inputs()
    for name in _TWELVE_OF_FIVE:
        del inputs["p1"][_PIXMO][name]
    assert _decide(inputs).transfer == d.GENERAL
    del inputs["p1"][_PIXMO][_LAION[2]]
    result = _decide(inputs)
    assert result.transfer == d.NOT_REPLICATED
    assert "missing: 7" in result.reasons[0]
    assert result.t4[_PIXMO][_LAION[2]] == d.T4_MISSING
    assert (
        "pixmo-test: no result, counts as failing."
        in result.failures[_LAION[2]]
    )
    assert not _flag(result, _LAION[2], "P3")


def test_missing_benchmarks_rungs_and_p3_entries_fail():
    inputs = _inputs()
    del inputs["p1"][_TALLY]
    del inputs["p2"]["R0"]
    for name in _NAMES[:7]:
        del inputs["p3"][name]
    result = _decide(inputs)
    assert result.transfer == d.CURATED_ONLY
    assert result.repair == "synthetic_calibrated"
    assert "P3" in result.failed


@pytest.mark.parametrize(
    "mutate",
    [
        lambda inputs: inputs["p1"].update({"countbench": {}}),
        lambda inputs: inputs["p2"].update({"R4": {}}),
        lambda inputs: inputs["p1"][_PIXMO].update({"zz": _p1()}),
        lambda inputs: inputs["p2"]["R0"][_PIXMO].update({"zz": _p2()}),
        lambda inputs: inputs["p2"]["R0"].update({"countbench": {}}),
        lambda inputs: inputs["p3"].update({"zz": _p3()}),
        lambda inputs: inputs["instrument_rho"].update({"countbench": 0.7}),
    ],
    ids=[
        "p1_benchmark",
        "p2_rung",
        "p1_checkpoint",
        "p2_checkpoint",
        "p2_benchmark",
        "p3_checkpoint",
        "instrument_benchmark",
    ],
)
def test_unknown_keys_are_rejected(mutate):
    inputs = _inputs()
    mutate(inputs)
    with pytest.raises(ValueError, match="Unknown"):
        _decide(inputs)


@pytest.mark.parametrize(
    "settings",
    [
        _SETTINGS | {"null_samples": 100},
        _SETTINGS | {"alpha": 0.25},
        {key: value for key, value in _SETTINGS.items() if key != "kshot"},
        _SETTINGS | {"extra": 1},
    ],
)
def test_settings_other_than_the_preregistered_ones_are_rejected(settings):
    with pytest.raises(ValueError, match="Pre-registered"):
        _decide(settings=settings)


def _boundary_inputs():
    inputs = _inputs()
    _fail_p1(inputs, _PIXMO, _TWELVE_OF_FIVE)
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.30)
    inputs["p1"][_PIXMO]["b16-openai"] = _p1(0.50)
    inputs["instrument_rho"][_TALLY] = 0.50
    inputs["p3"]["l14-openai"] = _p3(held_out=(0.50, 0.7))
    inputs["p3"]["siglip-b16-webli"] = _p3(seed_rho=(0.0, 0.05, 0.02))
    return inputs


_THRESHOLD_MUTANTS = [
    ("MIN_RHO", 0.31),
    ("STRONG_RHO", 0.51),
    ("MIN_MODELS", 13),
    ("MIN_LINEAGES", 6),
    ("P_MAX", 0.0),
    ("INSTRUMENT_MIN_RHO", 0.51),
    ("HELD_OUT_TEXT_RHO", 0.51),
    ("SEED_RANGE_MAX", 0.04),
]
_SETTING_MUTANTS = [
    ("NULL_SAMPLES", 999),
    ("ALPHA", 0.25),
    ("KSHOT", 8),
    ("KSHOT_DRAWS", 99),
    ("BOOTSTRAP", 1000),
    ("LEVEL", 0.9),
    ("MIN_CATEGORY", 19),
    ("MIN_DISTINCT", 2),
    ("DET_SCORE", 0.1),
    ("NMS_IOU", 0.4),
    ("OBJECTNESS", 0.2),
]


def test_mutation_pass_covers_every_constant():
    covered = {name for name, _ in _THRESHOLD_MUTANTS + _SETTING_MUTANTS}
    assert covered == set(d.CONSTANTS)
    assert len(d.CONSTANTS) == 19


@pytest.mark.parametrize(("name", "value"), _THRESHOLD_MUTANTS)
def test_mutating_a_threshold_changes_the_decision(monkeypatch, name, value):
    baseline = _decide(_boundary_inputs()).to_dict()
    monkeypatch.setattr(d, name, value)
    assert _decide(_boundary_inputs()).to_dict() != baseline


@pytest.mark.parametrize(("name", "value"), _SETTING_MUTANTS)
def test_mutating_a_setting_rejects_the_recorded_settings(
    monkeypatch, name, value
):
    _decide(_boundary_inputs())
    monkeypatch.setattr(d, name, value)
    with pytest.raises(ValueError, match="Pre-registered"):
        _decide(_boundary_inputs())


def test_strong_share_counts_inclusive_and_over_all_eighteen():
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.50)
    inputs["p1"][_PIXMO]["b16-openai"] = _p1(0.4999)
    del inputs["p1"][_TALLY]["b32-openai"]
    result = _decide(inputs)
    assert result.strong_share == {_PIXMO: 17 / 18, _TALLY: 17 / 18}


def test_to_dict_is_json_ready_and_complete():
    inputs = _inputs()
    inputs["instrument_rho"][_TALLY] = None
    payload = _decide(inputs).to_dict()
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == payload
    assert payload["decision"] == "hold"
    assert payload["transfer"] == "curated_only"
    assert payload["repair"] == "text_calibrated"
    assert payload["failed"][0] == "P1_tallyqa-simple_instrument"
    assert payload["t4"][_TALLY]["b32-openai"] == "not_assessable"
    assert payload["strong_share"] == {_PIXMO: 1.0, _TALLY: 1.0}
    assert set(payload["models"]) == set(_NAMES)
    assert payload["settings"] == _SETTINGS
    assert {item["gate"] for item in payload["conditions"]} == {
        "P1",
        "P2",
        "P3",
    }


def test_summary_text_lists_verdicts_and_every_failed_condition():
    inputs = _inputs()
    inputs["instrument_rho"][_TALLY] = 0.2
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.2)
    result = _decide(inputs)
    text = d.summary_text(result)
    lines = text.splitlines()
    assert lines[:4] == [
        "Decision: **hold**",
        "",
        "Transfer: curated_only. Repair: text_calibrated.",
        "",
    ]
    assert (
        "- P1_tallyqa-simple_instrument: instrument invalid, "
        "Spearman(det_count, N) = 0.200"
    ) in text
    assert "- P1_tallyqa-simple_count:" in text
    assert "Failed conditions per checkpoint:" in text
    assert "- b32-openai: pixmo-test T1: rho_wc = 0.200 is below 0.30." in text
    assert text.endswith("\n")


@pytest.mark.parametrize(
    ("bench", "result", "key"),
    [
        (_PIXMO, _p1(float("nan")), "P1_pixmo-test"),
        (_PIXMO, _p1(many=float("nan")), "P1_pixmo-test"),
        (
            _TALLY,
            _p1(bands=dict.fromkeys(_BANDS, float("nan"))),
            "P1_tallyqa-simple",
        ),
    ],
    ids=["t1", "t3", "t2"],
)
def test_nan_counts_as_undefined_in_p1(bench, result, key):
    inputs = _inputs()
    inputs["p1"][bench]["b32-openai"] = result
    assert not _flag(_decide(inputs), "b32-openai", key)


@pytest.mark.parametrize(
    "result",
    [
        _p2(mae=float("nan")),
        _p2(uppers={"B1": float("nan"), "B2": -0.1}),
        _p2(top1=float("nan")),
    ],
    ids=["c2", "c1", "c3"],
)
def test_nan_counts_as_undefined_in_p2(result):
    inputs = _inputs()
    inputs["p2"]["R0"][_PIXMO]["b32-openai"] = result
    assert not _flag(_decide(inputs), "b32-openai", "P2_R0_pixmo-test")


@pytest.mark.parametrize(
    "result",
    [
        _p3(held_out=(float("nan"), 0.7)),
        _p3(seed_rho=(0.6, float("nan"), 0.6)),
        _p3(halves=_halves(aa_pixmo=float("nan"))),
    ],
    ids=["b", "c", "a"],
)
def test_nan_counts_as_undefined_in_p3(result):
    inputs = _inputs()
    inputs["p3"]["b32-openai"] = result
    assert not _flag(_decide(inputs), "b32-openai", "P3")


def _spy_reml(monkeypatch):
    calls = []

    def spy(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        calls.append((alternative, dict(values)))
        return _REAL_REML(values, lineages, alternative=alternative)

    monkeypatch.setattr(crossmodel, "random_intercept_test", spy)
    return calls


@pytest.mark.parametrize(
    "bands",
    [
        {
            "random": 0.1,
            "permuted_text": float("nan"),
            "covariance_matched": 0.2,
        },
        {
            "random": float("nan"),
            "permuted_text": 0.1,
            "covariance_matched": 0.2,
        },
        {"random": 0.1, "permuted_text": None, "covariance_matched": 0.2},
    ],
    ids=["nan_middle", "nan_first", "none"],
)
def test_an_undefined_band_leaves_the_checkpoint_out_of_the_p1_fit(
    monkeypatch, bands
):
    calls = _spy_reml(monkeypatch)
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(0.6, bands=bands)
    _decide(inputs)
    pixmo_values = next(values for alt, values in calls if alt == "greater")
    assert pixmo_values["b32-openai"] is None
    assert pixmo_values["b16-openai"] is not None


def test_a_nan_rho_leaves_the_checkpoint_out_of_the_p1_fit(monkeypatch):
    calls = _spy_reml(monkeypatch)
    inputs = _inputs()
    inputs["p1"][_PIXMO]["b32-openai"] = _p1(float("nan"))
    _decide(inputs)
    pixmo_values = next(values for alt, values in calls if alt == "greater")
    assert pixmo_values["b32-openai"] is None


def test_reml_details_show_how_many_checkpoints_and_lineages_entered():
    inputs = _inputs()
    del inputs["p1"][_PIXMO]["b32-openai"]
    del inputs["p2"]["R1"][_TALLY]["siglip-b16-webli"]
    result = _decide(inputs)
    p1_detail = _detail(result, "P1_pixmo-test_reml")
    assert "17 checkpoints, 7 lineages, df 6" in p1_detail
    assert "18 checkpoints, 7 lineages, df 6" in _detail(
        result, "P1_tallyqa-simple_reml"
    )
    holm = _detail(result, "P2_R1_holm")
    assert "tallyqa-simple 17 checkpoints, 6 lineages, df 5" in holm
    assert "pixmo-test 18 checkpoints, 7 lineages, df 6" in holm
    payload = result.to_dict()
    assert any(
        "17 checkpoints, 7 lineages, df 6" in item["detail"]
        for item in payload["conditions"]
    )


def test_sign_tests_are_reported_for_every_p1_benchmark_and_p2_rung():
    result = _decide()
    keys = [
        "P1_pixmo-test",
        "P1_tallyqa-simple",
        *(f"P2_{rung}_{bench}" for rung in _RUNGS for bench in _BENCHES),
    ]
    assert list(result.sign_tests) == keys
    p1 = result.sign_tests["P1_pixmo-test"]
    assert p1.alternative == "greater"
    assert p1.positive == 7
    assert p1.p == pytest.approx(1 / 128)
    p2 = result.sign_tests["P2_R0_pixmo-test"]
    assert p2.alternative == "less"
    assert p2.negative == 7
    payload = result.to_dict()
    assert payload["sign_tests"]["P2_R3_tallyqa-simple"]["p"] == (
        pytest.approx(1 / 128)
    )
    assert payload["sign_tests"]["P1_pixmo-test"]["medians"]["openai"] > 0
    json.dumps(payload, allow_nan=False)
    text = d.summary_text(result)
    assert "Sign tests on lineage medians (reported, not decisive):" in text
    assert (
        "- P1_pixmo-test: 7 of 7 lineage medians above 0, one-sided p = "
        "0.00781." in text
    )
    assert (
        "- P2_R0_tallyqa-simple: 7 of 7 lineage medians below 0, one-sided "
        "p = 0.00781." in text
    )


@pytest.mark.parametrize(
    "inputs", [_inputs(), _boundary_inputs()], ids=["all", "boundary"]
)
def test_the_sign_test_never_changes_any_verdict(monkeypatch, inputs):
    baseline = d.decide_phase3(**inputs, settings=_SETTINGS)

    def mutated(
        values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative
    ):
        return crossmodel.SignTest({}, 0, 7, 1.0, alternative)

    monkeypatch.setattr(crossmodel, "lineage_sign_test", mutated)
    changed = d.decide_phase3(**inputs, settings=_SETTINGS)
    assert changed.sign_tests != baseline.sign_tests
    for field in ("decision", "transfer", "repair", "failed", "reasons"):
        assert getattr(changed, field) == getattr(baseline, field)
    assert changed.conditions == baseline.conditions
    assert changed.models == baseline.models
