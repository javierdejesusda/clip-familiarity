"""Tests for the Phase 5 step-B endpoints, family F and claim tiers."""

import json
from typing import Any

import numpy as np
from numpy import typing as npt
import pytest
from scipy import stats

from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_decision as pd
from clipfam.analysis import phase5_metrics
from clipfam.analysis import phase5_step_b_decision as sb

T2 = pd.T2_ITEMS
REPLICATES = 40
T3_QUOTAS = {f"t3c{i}": 20 if i < 2 else 19 for i in range(10)}
T1_QUOTAS = {"apple": 3, "bird": 3}
STEP_A = {
    "kill_rule": {
        "fired": False,
        "firing": [],
        "items": 491,
        "threshold": 394,
    },
    "c_star": {
        "name": "siglip2-so400m-384",
        "t2_correct": 378,
        "tied": ["siglip2-so400m-384"],
        "total_params": 1136039602,
    },
    "parity_labels": {
        "at_or_above_c_star": [],
        "c_star": "siglip2-so400m-384",
        "c_star_t2": 378,
        "failed": [],
        "label": "measured under a load that failed parity",
        "sentences": [],
    },
}


def _correct(n_correct: int, n: int = T2) -> npt.NDArray[np.bool_]:
    flags = np.zeros(n, dtype=np.bool_)
    flags[:n_correct] = True
    return flags


def _set(
    quotas: dict[str, int], kind: str, offset: int = 0, seed: int = 1
) -> ps.Items:
    counts, categories = [], []
    for name, m in quotas.items():
        for n in ps.RANKING_COUNTS:
            counts += [n] * m
            categories += [name] * m
    count = np.array(counts)
    noise = np.random.default_rng(seed).normal(size=len(count))
    score = {"count": count + 0.01 * noise, "noise": noise}[kind]
    return ps.Items(
        score=score,
        count=count,
        category=np.array(categories),
        image=np.arange(len(count)) + offset,
    )


def _context(
    *,
    firing: tuple[tuple[str, int], ...] = (),
    failed: tuple[tuple[str, int], ...] = (),
    at_or_above: tuple[str, ...] = (),
) -> sb.StepAContext:
    return sb.StepAContext(
        kill_rule=pd.KillRule(firing),
        labels=pd.ParityLabels(
            c_star="cstar",
            c_star_t2=378,
            failed=failed,
            at_or_above_c_star=at_or_above,
        ),
    )


def _refs(**kwargs: Any) -> sb.References:
    t1_b0 = _set(T1_QUOTAS, "noise", seed=2)
    t3_b0 = _set(T3_QUOTAS, "noise", seed=3)
    values: dict[str, Any] = {
        "b0_t2": _correct(300),
        "b0_t1": t1_b0,
        "b0_probe_t1": _set(T1_QUOTAS, "noise", seed=4),
        "b0_t3": t3_b0,
        "b0_probe_t3": _set(T3_QUOTAS, "noise", seed=5),
        "c_star_t2": _correct(378),
        "parity_failed_t2": {},
        "t1_quotas": T1_QUOTAS,
        "t3_quotas": T3_QUOTAS,
        "t1_draws": phase5_metrics.set_draws(t1_b0.image, REPLICATES),
        "t3_draws": phase5_metrics.set_draws(t3_b0.image, REPLICATES),
        "context": _context(),
    }
    values.update(kwargs)
    return sb.References(**values)


def _arm(name: str = "B4a", **kwargs: Any) -> sb.ArmInputs:
    values: dict[str, Any] = {
        "name": name,
        "t2_correct": _correct(394),
        "t1": _set(T1_QUOTAS, "count"),
        "t3": _set(T3_QUOTAS, "count"),
        "d_b_rho_wc": 0.7,
        "guards_passed": True,
    }
    values.update(kwargs)
    return sb.ArmInputs(**values)


def _mcnemar(passed: bool, level: float = 0.025) -> sb.McNemar:
    return sb.McNemar(
        other="B0",
        arm_correct=394 if passed else 300,
        other_correct=300,
        arm_only=94 if passed else 0,
        other_only=0,
        p_value=1e-6 if passed else 1.0,
        level=level,
    )


def _bound(low: float, point: float = 0.3) -> sb.Bound:
    return sb.Bound(point=point, low=low, high=0.5, undefined=0)


def _iu(passed: bool, level: float = 0.025) -> sb.IuTest:
    low = 0.1 if passed else -0.1
    return sb.IuTest(
        level=level,
        min_point=sb.H2_MIN_POINT,
        delta_s=_bound(low),
        delta_p=_bound(low),
        reasons=() if passed else ("delta_s lower bound -0.1 not above 0",),
    )


def _result(
    name: str = "B4a",
    *,
    level: float = 0.05,
    fail_at: str | None = None,
    guards: bool = True,
    d_b: float | None = 0.7,
    t2: int = 394,
) -> sb.ArmResult:
    order = sb.HYPOTHESES
    stop = order.index(fail_at) if fail_at else len(order)

    def ran(h: str) -> bool:
        return order.index(h) <= stop

    def ok(h: str) -> bool:
        return order.index(h) < stop

    return sb.ArmResult(
        name=name,
        level=level,
        h1=_mcnemar(ok("H1"), level) if ran("H1") else None,
        h2=_iu(ok("H2"), level) if ran("H2") else None,
        h3=_iu(ok("H3"), level) if ran("H3") else None,
        h4=sb.H4Result((_mcnemar(ok("H4"), level),)) if ran("H4") else None,
        guards_passed=guards,
        d_b_rho_wc=d_b,
        t2_correct=t2,
    )


class TestFamily:
    def test_members_are_the_arms_that_reach_test_evaluation(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": False})
        assert family.members == ("B4a",)
        assert family.stopped == ("B4b",)
        assert family.m == 1
        assert family.level == pytest.approx(0.05)

    def test_level_is_alpha_over_m(self) -> None:
        family = sb.confirmatory_family({"B4b": True, "B4a": True})
        assert family.members == ("B4a", "B4b")
        assert family.m == 2
        assert family.level == pytest.approx(0.025)

    def test_m_zero_has_no_level(self) -> None:
        family = sb.confirmatory_family({"B4a": False, "B4b": False})
        assert family.m == 0
        assert family.level is None

    @pytest.mark.parametrize("arm", ["B2", "B3", "CD"])
    def test_only_single_embedding_arms_enter(self, arm: str) -> None:
        with pytest.raises(ValueError, match="single-embedding"):
            sb.confirmatory_family({arm: True})

    def test_as_dict(self) -> None:
        data = sb.confirmatory_family({"B4a": True, "B4b": False}).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data == {
            "members": ["B4a"],
            "stopped_by_futility": ["B4b"],
            "m": 1,
            "alpha": 0.05,
            "level": 0.05,
        }


class TestMcNemar:
    def test_exact_two_sided_binomial_on_discordant_pairs(self) -> None:
        arm = np.array([1, 1, 1, 1, 0, 1, 0], dtype=bool)
        other = np.array([0, 0, 0, 1, 1, 1, 0], dtype=bool)
        result = sb.mcnemar(arm, other, other="B0", level=0.05)
        assert result.arm_correct == 5
        assert result.other_correct == 3
        assert result.arm_only == 3
        assert result.other_only == 1
        assert result.p_value == pytest.approx(
            stats.binomtest(3, 4, 0.5).pvalue
        )
        assert result.passed is False

    def test_passes_when_significant_with_a_gain(self) -> None:
        result = sb.mcnemar(
            _correct(394), _correct(378), other="C*", level=0.025
        )
        assert result.p_value == pytest.approx(2 * 0.5**16)
        assert result.passed is True

    def test_a_significant_loss_fails(self) -> None:
        result = sb.mcnemar(
            _correct(300), _correct(394), other="B0", level=0.05
        )
        assert result.p_value < 0.05
        assert result.passed is False

    def test_p_equal_to_level_fails(self) -> None:
        result = sb.mcnemar(
            _correct(5, 10), _correct(0, 10), other="B0", level=2 * 0.5**5
        )
        assert result.p_value == pytest.approx(result.level)
        assert result.passed is False

    def test_no_discordant_pair_gives_p_one(self) -> None:
        result = sb.mcnemar(_correct(3), _correct(3), other="B0", level=0.05)
        assert result.p_value == 1.0
        assert result.passed is False

    def test_lengths_must_match(self) -> None:
        with pytest.raises(ValueError, match="same items"):
            sb.mcnemar(_correct(3, 5), _correct(3, 6), other="B0", level=0.05)

    def test_as_dict(self) -> None:
        data = sb.mcnemar(
            _correct(394), _correct(378), other="C*", level=0.025
        ).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["other"] == "C*"
        assert data["passed"] is True
        assert data["arm_only"] == 16


class TestDeltas:
    def test_points_and_bounds_at_level(self) -> None:
        arm = _set(T1_QUOTAS, "count")
        b0 = _set(T1_QUOTAS, "noise", seed=2)
        probe = _set(T1_QUOTAS, "noise", seed=4)
        draws = phase5_metrics.set_draws(b0.image, REPLICATES)
        deltas = sb.rho_wc_deltas(arm, b0, probe, T1_QUOTAS, draws, level=0.025)
        rho = ps.rho_wc(arm, T1_QUOTAS)
        assert rho is not None
        b0_rho = ps.rho_wc(b0, T1_QUOTAS)
        probe_rho = ps.rho_wc(probe, T1_QUOTAS)
        assert b0_rho is not None
        assert probe_rho is not None
        assert deltas.delta_s.point == pytest.approx(rho - b0_rho)
        assert deltas.delta_p.point == pytest.approx(rho - probe_rho)
        assert deltas.level == 0.025
        expected = phase5_metrics.paired_contrast(
            lambda a, b: ps.rho_wc(a, T1_QUOTAS) - ps.rho_wc(b, T1_QUOTAS),
            draws,
            arm,
            b0,
        )
        assert deltas.delta_s.replicates == pytest.approx(expected.replicates)
        assert deltas.delta_s.interval.low == pytest.approx(
            np.percentile(expected.replicates, 1.25)
        )


class TestIuTests:
    def _deltas(
        self,
        s: tuple[float | None, float | None],
        p: tuple[float | None, float | None],
        level: float = 0.025,
        undefined: int = 0,
    ) -> sb.Deltas:
        def contrast(
            point: float | None, low: float | None
        ) -> phase5_metrics.Contrast:
            return phase5_metrics.Contrast(
                point=point,
                replicates=[],
                interval=ps.Interval(
                    low=low,
                    high=None if low is None else low + 1,
                    undefined=undefined,
                ),
            )

        return sb.Deltas(
            level=level, delta_s=contrast(*s), delta_p=contrast(*p)
        )

    def test_h2_passes(self) -> None:
        result = sb.h2_test(self._deltas((0.2, 0.01), (0.1, 0.02)))
        assert result.passed is True
        assert result.reasons == ()
        assert result.min_point == 0.05
        assert result.percentile == pytest.approx(1.25)

    def test_h2_min_point_boundary_passes(self) -> None:
        result = sb.h2_test(self._deltas((0.3 - 0.25, 0.01), (0.2, 0.02)))
        assert result.passed is True

    def test_h2_min_point_below_margin_fails(self) -> None:
        result = sb.h2_test(self._deltas((0.2, 0.01), (0.0499, 0.02)))
        assert result.passed is False
        assert result.reasons == ("min(delta_s, delta_p) 0.0499 below 0.05",)

    def test_lower_bound_at_zero_fails(self) -> None:
        result = sb.h2_test(self._deltas((0.2, 0.0), (0.2, 0.01)))
        assert result.passed is False
        assert result.reasons == ("delta_s lower bound 0 not above 0",)

    def test_undefined_interval_fails(self) -> None:
        result = sb.h2_test(
            self._deltas((0.2, None), (0.2, 0.01), undefined=101)
        )
        assert result.passed is False
        assert "delta_s interval undefined (101 undefined replicates)" in (
            result.reasons
        )

    def test_undefined_point_fails(self) -> None:
        result = sb.h2_test(self._deltas((None, 0.01), (0.2, 0.01)))
        assert result.passed is False
        assert "delta_s point undefined" in result.reasons

    def test_h3_has_no_margin(self) -> None:
        result = sb.h3_test(self._deltas((0.01, 0.001), (0.02, 0.01)))
        assert result.passed is True
        assert result.min_point is None

    def test_h3_needs_both_bounds_above_zero(self) -> None:
        result = sb.h3_test(self._deltas((0.2, 0.01), (0.2, -0.01)))
        assert result.passed is False
        assert result.reasons == ("delta_p lower bound -0.01 not above 0",)

    def test_as_dict(self) -> None:
        data = sb.h2_test(self._deltas((0.2, 0.01), (0.1, 0.02))).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["passed"] is True
        assert data["delta_s"] == {
            "point": 0.2,
            "low": 0.01,
            "high": 1.01,
            "undefined": 0,
        }
        assert data["level"] == 0.025
        assert data["percentile"] == pytest.approx(1.25)


class TestEvaluateArm:
    def test_all_four_hypotheses_pass(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        result = sb.evaluate_arm(_arm(), _refs(), family)
        assert result.level == pytest.approx(0.025)
        assert result.h1 is not None
        assert result.h1.passed
        assert result.h1.other == "B0"
        assert result.h2 is not None
        assert result.h2.passed
        assert result.h3 is not None
        assert result.h3.passed
        assert result.h4 is not None
        assert result.h4.passed
        assert [t.other for t in result.h4.tests] == ["cstar"]
        assert result.first_failure is None
        assert result.passes is True
        assert result.t2_correct == 394

    def test_sequence_stops_at_h1_and_reads_nothing_more(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        unread = _set(T1_QUOTAS, "count", offset=10_000)
        arm = _arm(t2_correct=_correct(300), t1=unread)
        result = sb.evaluate_arm(arm, _refs(), family)
        assert result.h1 is not None
        assert not result.h1.passed
        assert (result.h2, result.h3, result.h4) == (None, None, None)
        assert result.first_failure == "H1"
        assert result.passes is False
        assert result.as_dict()["not_run"] == ["H2", "H3", "H4"]

    def test_sequence_stops_at_h2(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        refs = _refs()
        unread = _set(T3_QUOTAS, "count", offset=10_000)
        arm = _arm(t1=refs.b0_t1, t3=unread)
        result = sb.evaluate_arm(arm, refs, family)
        assert result.h2 is not None
        assert not result.h2.passed
        assert (result.h3, result.h4) == (None, None)
        assert result.first_failure == "H2"
        assert result.passes is False

    def test_h3_failure_keeps_the_arm_passing(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        refs = _refs()
        result = sb.evaluate_arm(_arm(t3=refs.b0_t3), refs, family)
        assert result.h3 is not None
        assert not result.h3.passed
        assert result.h4 is None
        assert result.first_failure == "H3"
        assert result.passes is True

    def test_failed_guard_blocks_passing(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        result = sb.evaluate_arm(_arm(guards_passed=False), _refs(), family)
        assert result.first_failure is None
        assert result.passes is False

    def test_h4_also_tests_parity_failed_encoders_at_or_above(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        refs = _refs(
            parity_failed_t2={"pf": _correct(390)},
            context=_context(failed=(("pf", 390),), at_or_above=("pf",)),
        )
        result = sb.evaluate_arm(_arm(), refs, family)
        assert result.h4 is not None
        assert [t.other for t in result.h4.tests] == ["cstar", "pf"]
        assert [t.passed for t in result.h4.tests] == [True, False]
        assert result.h4.passed is False
        assert result.first_failure == "H4"

    def test_arm_outside_the_family_raises(self) -> None:
        family = sb.confirmatory_family({"B4a": False, "B4b": True})
        with pytest.raises(ValueError, match="not in family F"):
            sb.evaluate_arm(_arm(), _refs(), family)

    def test_m_zero_reads_no_test(self) -> None:
        family = sb.confirmatory_family({"B4a": False})
        with pytest.raises(ValueError, match="m = 0"):
            sb.evaluate_arm(_arm(), _refs(), family)

    def test_c_star_t2_must_match_step_a(self) -> None:
        with pytest.raises(ValueError, match="C\\*"):
            _refs(c_star_t2=_correct(377))

    def test_parity_failed_vectors_must_match_step_a(self) -> None:
        with pytest.raises(ValueError, match="parity-failed"):
            _refs(parity_failed_t2={"pf": _correct(390)})

    def test_t3_must_hold_the_scored_items(self) -> None:
        quotas = dict(T3_QUOTAS, t3c0=19)
        b0 = _set(quotas, "noise")
        with pytest.raises(ValueError, match="1728"):
            _refs(b0_t3=b0, t3_quotas=quotas)

    def test_t2_vectors_hold_491_items(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        with pytest.raises(ValueError, match="491"):
            sb.evaluate_arm(_arm(t2_correct=_correct(3, 10)), _refs(), family)

    def test_as_dict(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        data = sb.evaluate_arm(_arm(), _refs(), family).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["name"] == "B4a"
        assert data["passes"] is True
        assert data["first_failure"] is None
        assert data["not_run"] == []
        assert data["h4"]["passed"] is True
        assert data["replicates"] == {"T1": REPLICATES, "T3": REPLICATES}


class TestPaiss:
    @pytest.mark.parametrize(
        ("correct", "z_p", "fisher_p"),
        [(394, 0.0473, 0.0551), (395, 0.0398, 0.0465)],
    )
    def test_protocol_numbers(
        self, correct: int, z_p: float, fisher_p: float
    ) -> None:
        result = sb.paiss_comparison(correct)
        assert round(result.z_p, 4) == z_p
        assert round(result.fisher_p, 4) == fisher_p
        assert result.above_paiss is True

    def test_below_the_boundary_is_not_above(self) -> None:
        result = sb.paiss_comparison(393)
        assert result.z_p > 0.05
        assert result.above_paiss is False

    @pytest.mark.parametrize(
        ("correct", "dominant"), [(410, False), (411, True)]
    )
    def test_dominance_bound(self, correct: int, dominant: bool) -> None:
        assert sb.paiss_comparison(correct).dominance is dominant

    def test_as_dict(self) -> None:
        data = sb.paiss_comparison(394).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["paiss"] == {"correct": 410, "items": 540}
        assert data["items"] == 491
        assert data["dominance_bound"] == 411


class TestDecision:
    def test_tier_a(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        decision = sb.step_b_decision(family, [_result()], _context())
        assert decision.tier == "A"
        assert decision.selected == "B4a"
        assert decision.passing == ("B4a",)
        assert decision.paiss is not None
        assert decision.paiss.above_paiss
        assert decision.kill_rule_sentence is None

    def test_tier_b_when_t2_below_394(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        decision = sb.step_b_decision(family, [_result(t2=393)], _context())
        assert decision.tier == "B"
        assert "T2 393/491 below 394" in decision.tier_reasons

    def test_tier_b_when_h3_fails(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        decision = sb.step_b_decision(
            family, [_result(fail_at="H3")], _context()
        )
        assert decision.tier == "B"
        assert "H3 failed or not run" in decision.tier_reasons

    def test_tier_b_when_h4_fails(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        decision = sb.step_b_decision(
            family, [_result(fail_at="H4")], _context()
        )
        assert decision.tier == "B"
        assert "H4 failed or not run" in decision.tier_reasons

    def test_tier_c_when_no_arm_passes(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        results = [
            _result("B4a", level=0.025, fail_at="H1"),
            _result("B4b", level=0.025, guards=False),
        ]
        decision = sb.step_b_decision(family, results, _context())
        assert decision.tier == "C"
        assert decision.selected is None
        assert decision.paiss is None

    def test_tier_c_when_m_is_zero(self) -> None:
        family = sb.confirmatory_family({"B4a": False, "B4b": False})
        decision = sb.step_b_decision(family, [], _context())
        assert decision.tier == "C"
        assert decision.tier_reasons == ("m = 0: no test is read",)

    def test_one_arm_failure_never_stops_another(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        results = [
            _result("B4a", level=0.025, fail_at="H1"),
            _result("B4b", level=0.025),
        ]
        decision = sb.step_b_decision(family, results, _context())
        assert decision.passing == ("B4b",)
        assert decision.selected == "B4b"

    def test_selection_by_highest_d_b_rho_wc(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        results = [
            _result("B4a", level=0.025, d_b=0.61, t2=393),
            _result("B4b", level=0.025, d_b=0.62, fail_at="H3"),
        ]
        decision = sb.step_b_decision(family, results, _context())
        assert decision.selected == "B4b"
        assert decision.tier == "B"

    def test_selection_tie_goes_to_the_name(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        results = [
            _result("B4b", level=0.025, d_b=0.6),
            _result("B4a", level=0.025, d_b=0.6),
        ]
        decision = sb.step_b_decision(family, results, _context())
        assert decision.selected == "B4a"

    @pytest.mark.parametrize("d_b", [None, float("nan")], ids=["none", "nan"])
    def test_passing_arm_needs_a_finite_d_b_rho_wc(
        self, d_b: float | None
    ) -> None:
        family = sb.confirmatory_family({"B4a": True})
        with pytest.raises(ValueError, match="D_b"):
            sb.step_b_decision(family, [_result(d_b=d_b)], _context())

    def test_results_must_cover_family_f(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": True})
        with pytest.raises(ValueError, match="family F"):
            sb.step_b_decision(family, [_result(level=0.025)], _context())

    def test_results_must_use_level_alpha_over_m(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        with pytest.raises(ValueError, match="level"):
            sb.step_b_decision(family, [_result(level=0.025)], _context())

    def test_kill_rule_sentence_is_shared(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        context = _context(
            firing=(("pf", 400), ("enc", 395)),
            failed=(("pf", 400),),
            at_or_above=("pf",),
        )
        decision = sb.step_b_decision(family, [_result()], context)
        assert decision.kill_rule_sentence == (
            "The step-A kill rule fired: the T2 result is shared with pf "
            "(T2 400/491), enc (T2 395/491) (no novelty); the SOTA claim "
            "rests on H4."
        )
        assert decision.parity_sentences == (
            "pf: T2 400/491, measured under a load that failed parity",
        )

    def test_cd_generalization_needs_tier_a_and_cd_h2(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        cd = sb.CdResult(h2=_iu(True, 0.05), cd_minus_dm=0.03)
        decision = sb.step_b_decision(family, [_result()], _context(), cd=cd)
        assert decision.cd_passes_h2 is True
        assert decision.generalization_claim is True
        tier_b = sb.step_b_decision(
            family, [_result(t2=393)], _context(), cd=cd
        )
        assert tier_b.cd_passes_h2 is True
        assert tier_b.generalization_claim is False

    def test_cd_failing_h2_gives_no_generalization(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        cd = sb.CdResult(h2=_iu(False, 0.05), cd_minus_dm=-0.01)
        decision = sb.step_b_decision(family, [_result()], _context(), cd=cd)
        assert decision.cd_passes_h2 is False
        assert decision.generalization_claim is False

    def test_cd_h2_must_use_level_alpha_over_m(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        cd = sb.CdResult(h2=_iu(True, 0.025), cd_minus_dm=0.0)
        with pytest.raises(ValueError, match="level"):
            sb.step_b_decision(family, [_result()], _context(), cd=cd)

    def test_as_dict(self) -> None:
        family = sb.confirmatory_family({"B4a": True, "B4b": False})
        cd = sb.CdResult(h2=_iu(True, 0.05), cd_minus_dm=0.03)
        data = sb.step_b_decision(
            family, [_result(level=0.05)], _context(), cd=cd
        ).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["tier"] == "A"
        assert data["family"]["m"] == 1
        assert data["alpha"] == 0.05
        assert data["selected"] == "B4a"
        assert data["arms"][0]["name"] == "B4a"
        assert data["paiss"]["z_p"] == pytest.approx(0.0473, abs=1e-4)
        assert data["tier_a_min_t2"] == 394
        assert data["cd"]["cd_minus_dm"] == 0.03
        assert data["generalization_claim"] is True
        assert data["kill_rule"]["fired"] is False


class TestStepAContext:
    def test_from_decision_record(self) -> None:
        context = sb.StepAContext.from_decision(STEP_A)
        assert context.labels.c_star == "siglip2-so400m-384"
        assert context.labels.c_star_t2 == 378
        assert context.kill_rule.fired is False
        assert context.labels.at_or_above_c_star == ()

    def test_from_decision_reads_firing_and_failed(self) -> None:
        record = json.loads(json.dumps(STEP_A))
        record["kill_rule"]["firing"] = [{"name": "x", "t2_correct": 400}]
        record["parity_labels"]["failed"] = [{"name": "x", "t2_correct": 400}]
        record["parity_labels"]["at_or_above_c_star"] = ["x"]
        context = sb.StepAContext.from_decision(record)
        assert context.kill_rule.firing_t2 == (("x", 400),)
        assert context.labels.failed == (("x", 400),)
        assert context.labels.at_or_above_c_star == ("x",)


class TestSecondary:
    def test_count_aware_mrr(self) -> None:
        count = np.array([2, 3, 2, 3])
        category = np.array(["a", "a", "b", "b"])
        similarity = np.zeros((4, 9))
        similarity[:, 0] = [0.1, 0.9, 0.8, 0.2]
        similarity[:, 1] = [0.9, 0.1, 0.1, 0.2]
        result = sb.count_aware_mrr(similarity, count, category)
        assert result == pytest.approx((0.5 + 0.5 + 1.0 + 1.0) / 4)

    def test_count_aware_mrr_shape_checked(self) -> None:
        with pytest.raises(ValueError, match="9"):
            sb.count_aware_mrr(np.zeros((2, 8)), [2, 3], ["a", "a"])

    def test_count_aware_mrr_needs_an_exact_count_image(self) -> None:
        assert sb.count_aware_mrr(np.zeros((0, 9)), [], []) is None

    def test_secondary_metrics(self) -> None:
        t1 = _set(T1_QUOTAS, "count")
        controls = np.random.default_rng(0).normal(size=(len(t1.score), 2))
        t1 = ps.Items(
            score=t1.count,
            count=t1.count,
            category=t1.category,
            image=t1.image,
            controls=controls,
        )
        quotas = {name: 2 for name in sb.TRANSFER_CATEGORIES}
        quotas["other"] = 2
        t3 = _set(quotas, "count")
        mask = t3.category == "other"
        t3 = ps.Items(
            score=np.where(mask, -t3.count, t3.count),
            count=t3.count,
            category=t3.category,
            image=t3.image,
        )
        similarity = np.eye(9)[t1.count - 2]
        result = sb.secondary_metrics(t1, t3, T1_QUOTAS, quotas, similarity)
        assert result.transfer_t3.weighted == pytest.approx(1.0)
        assert result.count_mrr_t1 == pytest.approx(1.0)
        assert result.partial_wc_t1 == pytest.approx(
            ps.partial_wc(t1, T1_QUOTAS)
        )
        assert result.unweighted_t1 == pytest.approx(1.0)
        assert result.unweighted_t3 == pytest.approx((5 - 1) / 6)
        data = result.as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["transfer_categories"] == list(sb.TRANSFER_CATEGORIES)

    def test_decision_carries_secondary(self) -> None:
        family = sb.confirmatory_family({"B4a": True})
        t1 = _set(T1_QUOTAS, "count")
        t1 = ps.Items(
            score=t1.score,
            count=t1.count,
            category=t1.category,
            image=t1.image,
            controls=np.random.default_rng(0).normal(size=(len(t1.score), 1)),
        )
        quotas = {name: 2 for name in sb.TRANSFER_CATEGORIES}
        secondary = sb.secondary_metrics(
            t1,
            _set(quotas, "count"),
            T1_QUOTAS,
            quotas,
            np.eye(9)[t1.count - 2],
        )
        data = sb.step_b_decision(
            family,
            [_result(level=0.05)],
            _context(),
            secondary={"B4a": secondary},
        ).as_dict()
        assert data["secondary"]["B4a"]["count_mrr_t1"] == pytest.approx(1.0)
