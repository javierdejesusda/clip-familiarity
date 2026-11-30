"""Tests for the cross-checkpoint statistics of Phase 3."""

import math

import numpy as np
import pytest
from scipy import optimize
from scipy import stats

from clipfam import phase3_registry
from clipfam.analysis import crossmodel

_BALANCED = {
    "a": (1.0, 1.4, 0.9),
    "b": (0.2, 0.5, 0.1),
    "c": (0.8, 1.3, 1.2),
    "d": (-0.1, 0.4, 0.3),
}


def _flatten(groups):
    values = {}
    lineages = {}
    for lineage, items in groups.items():
        for index, value in enumerate(items):
            name = f"{lineage}{index}"
            values[name] = value
            lineages[name] = lineage
    return values, lineages


def _balanced_closed_form(groups):
    data = np.array(list(groups.values()))
    k, n = data.shape
    grand = data.mean()
    msb = n * ((data.mean(axis=1) - grand) ** 2).sum() / (k - 1)
    msw = ((data - data.mean(axis=1, keepdims=True)) ** 2).sum() / (k * (n - 1))
    return grand, msw, (msb - msw) / n, math.sqrt(msb / (k * n)), k - 1


def _reml_loglik(values, lineages, var_lineage, var_residual):
    y = np.array(list(values.values()))
    labels = [lineages[name] for name in values]
    same = np.array([[a == b for b in labels] for a in labels], dtype=float)
    v = var_residual * np.eye(len(y)) + var_lineage * same
    inv = np.linalg.inv(v)
    ones = np.ones(len(y))
    weight = ones @ inv @ ones
    mu = (ones @ inv @ y) / weight
    r = y - mu
    return -0.5 * (np.linalg.slogdet(v)[1] + math.log(weight) + r @ inv @ r)


def test_reml_matches_the_closed_form_of_a_balanced_design():
    values, lineages = _flatten(_BALANCED)
    mu, msw, var_u, se, df = _balanced_closed_form(_BALANCED)
    result = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    assert result.mu == pytest.approx(mu, abs=1e-9)
    assert result.var_residual == pytest.approx(msw, rel=1e-4)
    assert result.var_lineage == pytest.approx(var_u, rel=1e-4)
    assert result.se == pytest.approx(se, rel=1e-4)
    assert result.df == df == 3
    assert result.t == pytest.approx(mu / se, rel=1e-4)
    assert result.p == pytest.approx(stats.t.sf(mu / se, df), rel=1e-4)
    assert result.n_models == 12
    assert result.n_lineages == 4
    assert result.alternative == "greater"


def test_reml_alternatives_are_complementary():
    values, lineages = _flatten(_BALANCED)
    greater = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    less = crossmodel.random_intercept_test(
        values, lineages, alternative="less"
    )
    assert greater.p + less.p == pytest.approx(1.0)
    assert less.p > 0.5


def test_reml_maximizes_the_restricted_likelihood_when_unbalanced():
    groups = {
        "a": (0.4, 0.9, 0.7, 0.2, 0.6, 0.5),
        "b": (1.1,),
        "c": (0.3, -0.2),
        "d": (0.8, 0.6),
    }
    values, lineages = _flatten(groups)
    result = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    best = _reml_loglik(
        values, lineages, result.var_lineage, result.var_residual
    )
    for scale_u, scale_e in ((1.2, 1.0), (0.8, 1.0), (1.0, 1.2), (1.0, 0.8)):
        other = _reml_loglik(
            values,
            lineages,
            result.var_lineage * scale_u,
            result.var_residual * scale_e,
        )
        assert best >= other - 1e-9
    inv = 1.0 / (
        result.var_residual + np.array([6, 1, 2, 2]) * result.var_lineage
    )
    sizes = np.array([6, 1, 2, 2])
    sums = np.array([sum(items) for items in groups.values()])
    assert result.mu == pytest.approx((inv * sums).sum() / (inv * sizes).sum())
    assert result.se == pytest.approx((inv * sizes).sum() ** -0.5)


def test_reml_uses_lineages_minus_one_degrees_of_freedom_for_phase3():
    rng = np.random.default_rng(0)
    values = {
        name: float(rng.normal(0.3, 0.2))
        for name in phase3_registry.PHASE3_LINEAGES
    }
    result = crossmodel.random_intercept_test(values, alternative="greater")
    assert result.n_lineages == 7
    assert result.df == 6


def test_reml_drops_undefined_values_and_rejects_unknown_checkpoints():
    values, lineages = _flatten(_BALANCED)
    with_none = values | {"d2": None}
    result = crossmodel.random_intercept_test(
        with_none, lineages, alternative="greater"
    )
    assert result.n_models == 11
    with pytest.raises(ValueError, match="lineage"):
        crossmodel.random_intercept_test(
            values | {"zz": 1.0}, lineages, alternative="greater"
        )
    with pytest.raises(ValueError, match="alternative"):
        crossmodel.random_intercept_test(
            values, lineages, alternative="two-sided"
        )


@pytest.mark.parametrize(
    ("values", "lineages"),
    [
        ({"a0": 0.1, "a1": 0.3}, {"a0": "a", "a1": "a"}),
        ({"a0": 0.2, "b0": 0.2}, {"a0": "a", "b0": "b"}),
        ({"a0": float("nan"), "b0": 0.2}, {"a0": "a", "b0": "b"}),
        ({}, {}),
    ],
)
def test_reml_is_undefined_without_two_lineages_or_spread(values, lineages):
    result = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    assert result.p is None
    assert result.mu is None


def test_sign_test_on_lineage_medians_gives_the_exact_values():
    lineages = {f"m{i}": f"l{i}" for i in range(7)}
    all_up = {name: 0.2 for name in lineages}
    result = crossmodel.lineage_sign_test(
        all_up, lineages, alternative="greater"
    )
    assert result.p == pytest.approx(1 / 128)
    assert result.positive == 7
    assert result.negative == 0
    six = all_up | {"m6": -0.1}
    assert crossmodel.lineage_sign_test(
        six, lineages, alternative="greater"
    ).p == pytest.approx(8 / 128)
    assert crossmodel.lineage_sign_test(
        all_up, lineages, alternative="less"
    ).p == pytest.approx(1.0)


def test_sign_test_uses_lineage_medians_and_drops_zero_medians():
    lineages = {"a0": "a", "a1": "a", "a2": "a", "b0": "b", "c0": "c"}
    values = {"a0": -1.0, "a1": 0.1, "a2": 0.2, "b0": 0.0, "c0": 0.4}
    result = crossmodel.lineage_sign_test(
        values, lineages, alternative="greater"
    )
    assert dict(result.medians) == {"a": 0.1, "b": 0.0, "c": 0.4}
    assert result.positive == 2
    assert result.negative == 0
    assert result.p == pytest.approx(0.25)


def test_sign_test_is_undefined_without_nonzero_medians():
    result = crossmodel.lineage_sign_test(
        {"a0": None}, {"a0": "a"}, alternative="greater"
    )
    assert result.p is None


def test_holm_matches_a_worked_example():
    adjusted = crossmodel.holm((0.01, 0.04, 0.03, 0.005))
    assert adjusted == pytest.approx((0.03, 0.06, 0.06, 0.02))


def test_holm_caps_at_one_and_keeps_undefined_values_undefined():
    adjusted = crossmodel.holm((0.4, None, 0.01, 0.6))
    assert adjusted[1] is None
    assert adjusted[2] == pytest.approx(0.04)
    assert adjusted[0] == pytest.approx(1.0)
    assert adjusted[3] == pytest.approx(1.0)
    assert crossmodel.holm(()) == ()


def test_counting_rule_counts_passing_checkpoints_and_lineages():
    passed = {"b32-openai": True, "b16-openai": True, "siglip-b16-webli": True}
    result = crossmodel.count_passing(passed)
    assert result.passing == ("b32-openai", "b16-openai", "siglip-b16-webli")
    assert result.lineages == ("openai", "siglip")
    assert result.total_models == 18
    assert result.total_lineages == 7


def test_counting_rule_treats_missing_and_undefined_as_failures():
    lineages = {"a0": "a", "a1": "a", "b0": "b"}
    result = crossmodel.count_passing({"a0": None, "a1": False}, lineages)
    assert result.passing == ()
    assert result.lineages == ()
    assert result.missing == ("b0",)
    assert result.total_models == 3
    with pytest.raises(ValueError, match="lineage"):
        crossmodel.count_passing({"zz": True}, lineages)


def test_reml_records_convergence_of_a_successful_fit():
    values, lineages = _flatten(_BALANCED)
    result = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    assert result.converged is True
    assert result.message


def test_reml_is_undefined_when_the_optimizer_does_not_converge(monkeypatch):
    values, lineages = _flatten(_BALANCED)

    def no_convergence(fun, x0, **kwargs):
        return optimize.OptimizeResult(
            x=np.asarray(x0), success=False, message="forced stop"
        )

    monkeypatch.setattr(crossmodel.optimize, "minimize", no_convergence)
    result = crossmodel.random_intercept_test(
        values, lineages, alternative="greater"
    )
    assert result.converged is False
    assert result.message == "forced stop"
    assert result.p is None
    assert result.mu is None
    assert result.n_models == 12


def test_reml_without_a_fit_is_not_converged():
    result = crossmodel.random_intercept_test(
        {"a0": 0.1}, {"a0": "a"}, alternative="greater"
    )
    assert result.converged is False
    assert "not fitted" in result.message
