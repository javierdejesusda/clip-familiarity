"""Tests for the pre-registered Phase 4 decision rule."""

import dataclasses
import json
import math

import pytest

from clipfam import phase3_registry
from clipfam import phase4_registry
from clipfam.analysis import crossmodel
from clipfam.analysis import phase4_decision as d

_NAMES = tuple(phase3_registry.PHASE3_LINEAGES)
_COCO = "coco-fresh"
_PIXMO = "pixmo-points"
_BENCHES = (_COCO, _PIXMO)
_SETTINGS = {
    "null_samples": 1000,
    "bootstrap": 2000,
    "max_undefined_replicates": 20,
    "level": 0.95,
    "min_category": 20,
    "min_distinct": 3,
    "permutations": 1000,
    "prominence_low": 0.02,
}
_REAL_REML = crossmodel.random_intercept_test


def _members(lineage):
    return [
        name
        for name, label in phase3_registry.PHASE3_LINEAGES.items()
        if label == lineage
    ]


_TWELVE_OF_FIVE = [
    *_members("laion400m"),
    *_members("openai"),
    _members("metaclip")[0],
    _members("dfn")[0],
    _members("eva02")[0],
]
_TWELVE_OF_FOUR = [
    *_members("laion400m"),
    *_members("openai"),
    *_members("siglip2"),
    *_members("siglip"),
]


def _jitter(name):
    return 0.001 * _NAMES.index(name)


def _direction(rho=0.6, band=0.2, *, bands=None):
    return d.DirectionResult(
        rho_wc=rho,
        null_q95=(
            dict.fromkeys(d.NULL_BANDS, band) if bands is None else bands
        ),
    )


def _result(name, **overrides):
    j = _jitter(name)
    fields = {
        "directions": {
            direction: _direction(0.6 + j) for direction in d.DIRECTIONS
        },
        "a_adj_lower": 0.52,
        "partial_lower": 0.1,
        "plural_rho_wc": 0.2,
        "a12": 0.40 + j,
        "a12_lower": 0.38 + j,
        "a12_upper": 0.42 + j,
        "a12_plural": 0.72 + 2 * j,
        "a12_plural_lower": 0.70 + 2 * j,
        "d_lower": 0.25,
    }
    fields.update(overrides)
    return d.BenchmarkResult(**fields)


def _inputs():
    return {
        bench: {name: _result(name) for name in _NAMES} for bench in _BENCHES
    }


def _replace(inputs, bench, names, **overrides):
    for name in names:
        inputs[bench][name] = dataclasses.replace(
            inputs[bench][name], **overrides
        )


def _set_direction(inputs, bench, names, direction, **values):
    for name in names:
        result = inputs[bench][name]
        directions = dict(result.directions)
        directions[direction] = _direction(**values)
        inputs[bench][name] = dataclasses.replace(result, directions=directions)


def _decide(inputs=None, *, settings=None):
    return d.decide_phase4(
        _inputs() if inputs is None else inputs,
        settings=dict(_SETTINGS if settings is None else settings),
    )


def _others(names):
    return [name for name in _NAMES if name not in names]


def test_constants_are_the_preregistered_values():
    assert d.MIN_RHO == 0.30
    assert d.STRONG_RHO == 0.50
    assert d.NULL_SAMPLES == 1000
    assert d.MIN_MODELS == 12
    assert d.MIN_LINEAGES == 5
    assert d.BOOTSTRAP == 2000
    assert d.MAX_UNDEFINED_REPLICATES == 20
    assert d.LEVEL == 0.95
    assert d.P_MAX == 0.05
    assert d.FORMAL_CLAIMS == 2
    assert d.P_FORMAL == 0.025
    assert d.P_FORMAL == d.P_MAX / d.FORMAL_CLAIMS
    assert d.MIN_CATEGORY == 20
    assert d.MIN_DISTINCT == 3
    assert d.CHANCE == 0.5
    assert d.EQUIVALENCE_MARGIN == 0.05
    assert d.PERMUTATIONS == 1000
    assert not hasattr(d, "PROMINENCE_LOW")
    assert phase4_registry.PROMINENCE_LOW == 0.02
    assert d.DECISION_BENCHMARKS == _BENCHES
    assert d.DIRECTIONS == ("w", "w_AA", "w_BB")
    assert d.NULL_BANDS == ("random", "permuted_text", "covariance_matched")


def test_preregistered_settings_lists_the_input_settings():
    assert d.preregistered_settings() == _SETTINGS


def test_planted_pass_gives_continue_and_both_formal_claims():
    result = _decide()
    assert result.decision == d.CONTINUE
    assert result.transfer == d.BOTH_BENCHMARKS
    assert result.one_vs_many == d.CONFIRMED
    assert dict(result.labels) == dict.fromkeys(_BENCHES, d.DISSOCIATED)
    assert dict(result.sub_labels) == dict.fromkeys(_BENCHES, d.INVERTED)
    assert dict(result.formal_claims) == {"FC1": True, "FC2": True}
    assert result.failed == ()
    assert result.reasons == ()
    assert all(not lines for lines in result.failures.values())
    assert all(all(flags.values()) for flags in result.models.values())


def test_to_dict_is_json_serializable():
    payload = json.loads(json.dumps(_decide().to_dict()))
    assert payload["decision"] == d.CONTINUE
    assert payload["formal_claims"] == {"FC1": True, "FC2": True}
    assert payload["random_intercepts"][f"P1_{_COCO}"]["df"] == 6
    assert payload["settings"] == _SETTINGS


@pytest.mark.parametrize("bench", _BENCHES)
def test_fewer_than_eighteen_checkpoints_are_refused(bench):
    inputs = _inputs()
    del inputs[bench][_NAMES[5]]
    with pytest.raises(ValueError, match="all 18 checkpoints"):
        _decide(inputs)


def test_a_missing_benchmark_is_refused():
    inputs = _inputs()
    del inputs[_PIXMO]
    with pytest.raises(ValueError, match="all 18 checkpoints"):
        _decide(inputs)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda inputs: inputs.update({"pixmo-mixed": {}}),
        lambda inputs: inputs[_COCO].update({"zz": _result(_NAMES[0])}),
        lambda inputs: _replace(
            inputs, _COCO, _NAMES[:1], directions={"w": _direction()}
        ),
        lambda inputs: _set_direction(
            inputs, _COCO, _NAMES[:1], "w", bands={"random": 0.1}
        ),
    ],
    ids=["benchmark", "checkpoint", "directions", "bands"],
)
def test_unknown_or_incomplete_keys_are_rejected(mutate):
    inputs = _inputs()
    mutate(inputs)
    with pytest.raises(ValueError, match=r"Unknown|Expected"):
        _decide(inputs)


@pytest.mark.parametrize(
    "settings",
    [
        _SETTINGS | {"null_samples": 100},
        _SETTINGS | {"bootstrap": 1000},
        {k: v for k, v in _SETTINGS.items() if k != "level"},
        _SETTINGS | {"extra": 1},
    ],
)
def test_settings_other_than_the_preregistered_ones_are_rejected(settings):
    with pytest.raises(ValueError, match="Pre-registered"):
        _decide(settings=settings)


def test_non_finite_values_count_as_undefined():
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], a_adj_lower=math.nan)
    result = _decide(inputs)
    assert not result.models[_NAMES[0]][f"P1_{_COCO}"]
    assert any(
        line.startswith(f"{_COCO} T3") for line in result.failures[_NAMES[0]]
    )


def _fail_p1(inputs, bench, names):
    _replace(inputs, bench, names, a_adj_lower=0.5)


@pytest.mark.parametrize(
    ("failing", "transfer", "decision"),
    [
        ((), d.BOTH_BENCHMARKS, d.CONTINUE),
        ((_COCO,), d.PIXMO_POINTS_ONLY, d.HOLD),
        ((_PIXMO,), d.COCO_FRESH_ONLY, d.HOLD),
        ((_COCO, _PIXMO), d.NOT_REPLICATED, d.KILL),
    ],
)
def test_transfer_and_overall_verdicts(failing, transfer, decision):
    inputs = _inputs()
    for bench in failing:
        _fail_p1(inputs, bench, _NAMES[:7])
    result = _decide(inputs)
    assert result.transfer == transfer
    assert result.decision == decision
    assert result.formal_claims["FC1"] is (decision == d.CONTINUE)
    for bench in failing:
        assert f"P1_{bench}_count" in result.failed


def test_both_benchmarks_with_p3_failing_is_hold_without_fc1():
    inputs = _inputs()
    _set_direction(inputs, _PIXMO, _NAMES[:7], "w_AA", rho=0.1)
    result = _decide(inputs)
    assert result.transfer == d.BOTH_BENCHMARKS
    assert result.decision == d.HOLD
    assert result.formal_claims["FC1"] is False
    assert result.failed == ("P3",)


def _spy_reml(monkeypatch):
    calls = []

    def spy(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        calls.append(dict(values))
        return _REAL_REML(values, lineages, alternative=alternative)

    monkeypatch.setattr(crossmodel, "random_intercept_test", spy)
    return calls


def test_an_undefined_value_fails_without_a_subset_fit(monkeypatch):
    calls = _spy_reml(monkeypatch)
    inputs = _inputs()
    _set_direction(inputs, _COCO, _NAMES[17:], "w", rho=0.6, band=None)
    result = _decide(inputs)
    assert result.models[_NAMES[0]][f"P1_{_COCO}"]
    assert f"P1_{_COCO}_count" not in result.failed
    assert f"P1_{_COCO}" in result.failed
    assert result.random_intercepts[f"P1_{_COCO}"] is None
    assert result.transfer == d.PIXMO_POINTS_ONLY
    assert all(len(call) == 18 for call in calls)
    assert all(None not in call.values() for call in calls)


@pytest.mark.parametrize(
    ("field", "key"),
    [
        ("a12", "margin"),
        ("a12_plural", "plural"),
    ],
)
def test_an_undefined_boundary_value_fails_its_contrast(field, key):
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], **{field: None})
    result = _decide(inputs)
    assert f"P2_{_COCO}_{key}" in result.failed
    assert f"P2_{_COCO}_d" in result.failed
    assert result.random_intercepts[f"P2_{_COCO}_d"] is None
    assert result.labels[_COCO] == d.INCONCLUSIVE


def _orders_one(inputs, bench, names):
    _replace(
        inputs,
        bench,
        names,
        a12=0.7,
        a12_lower=0.56,
        a12_upper=0.8,
    )


def test_axis_orders_one_refutes_and_never_coexists_with_dissociated():
    inputs = _inputs()
    _orders_one(inputs, _COCO, _TWELVE_OF_FIVE)
    result = _decide(inputs)
    assert result.labels[_COCO] == d.AXIS_ORDERS_ONE
    assert result.sub_labels[_COCO] is None
    assert result.labels[_PIXMO] == d.DISSOCIATED
    assert result.one_vs_many == d.REFUTED
    assert result.formal_claims["FC2"] is False
    assert dict(result.orders_one) == {_COCO: 12, _PIXMO: 0}
    assert result.decision == d.CONTINUE


def test_axis_orders_one_needs_five_lineages():
    inputs = _inputs()
    _orders_one(inputs, _COCO, _TWELVE_OF_FOUR)
    result = _decide(inputs)
    assert result.labels[_COCO] == d.INCONCLUSIVE
    assert result.one_vs_many == d.PARTIAL


def test_an_interval_with_lower_above_upper_is_refused():
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], a12_lower=0.6, a12_upper=0.5)
    with pytest.raises(ValueError, match="lower bound"):
        _decide(inputs)


def test_above_chance_counts_lower_bounds_strictly_above_chance():
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:3], a12_lower=0.51, a12_upper=0.54)
    _replace(inputs, _COCO, _NAMES[3:4], a12_lower=0.5, a12_upper=0.54)
    result = _decide(inputs)
    assert dict(result.above_chance) == {_COCO: 3, _PIXMO: 0}


def test_p3_counts_stable_positives_not_shared_failures():
    inputs = _inputs()
    for bench in _BENCHES:
        for direction in d.DIRECTIONS:
            _set_direction(inputs, bench, _NAMES, direction, rho=0.1)
    result = _decide(inputs)
    assert result.p3_same_outcome == 18
    assert "P3" in result.failed
    assert not any(flags["P3"] for flags in result.models.values())


def test_p3_same_outcome_is_context_only():
    inputs = _inputs()
    _set_direction(inputs, _COCO, _NAMES[:2], "w_BB", rho=0.1)
    result = _decide(inputs)
    assert result.p3_same_outcome == 16
    assert "P3" not in result.failed


@pytest.mark.parametrize("undefined", [d.DIRECTIONS, d.DIRECTIONS[1:2]])
def test_p3_same_outcome_needs_every_direction_defined(undefined):
    inputs = _inputs()
    for direction in undefined:
        _set_direction(inputs, _COCO, _NAMES[:1], direction, rho=None)
    result = _decide(inputs)
    assert result.p3_same_outcome == 17
    assert not _flag(result, _NAMES[0], "P3")


def test_strong_share_is_inclusive_and_over_all_eighteen():
    inputs = _inputs()
    _set_direction(inputs, _COCO, _NAMES[:9], "w", rho=0.49)
    _set_direction(inputs, _COCO, _NAMES[9:10], "w", rho=0.50)
    _set_direction(inputs, _PIXMO, _NAMES[:3], "w", rho=None)
    result = _decide(inputs)
    assert dict(result.strong_share) == {_COCO: 9 / 18, _PIXMO: 15 / 18}


def test_formal_claims_must_match_the_number_of_claims(monkeypatch):
    monkeypatch.setattr(d, "FORMAL_CLAIMS", 3)
    with pytest.raises(ValueError, match="FORMAL_CLAIMS"):
        _decide()


def _fake_reml(p_by_first=None, *, default_p=0.001, mu_sign=1.0):
    """Returns a fit whose p depends on the first checkpoint's value."""
    p_by_first = p_by_first or {}

    def fake(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        sign = 1.0 if alternative == "greater" else -1.0
        return crossmodel.RandomIntercept(
            mu=sign * mu_sign * 0.1,
            se=0.01,
            t=sign * mu_sign * 10.0,
            df=6,
            p=p_by_first.get(round(values[_NAMES[0]], 6), default_p),
            var_lineage=0.0,
            var_residual=0.0,
            n_models=18,
            n_lineages=7,
            alternative=alternative,
            converged=True,
            message="fake",
        )

    return fake


_P1_FIRST = 0.4
_MARGIN_FIRST = 0.15
_PLURAL_FIRST = 0.22
_D_FIRST = 0.32
_INVERTED_FIRST = -0.1


def _flag(result, name, key):
    return result.models[name][key]


def _lines(result, name, prefix):
    return [line for line in result.failures[name] if line.startswith(prefix)]


@pytest.mark.parametrize(("rho", "passes"), [(0.30, True), (0.2999, False)])
def test_t1_is_inclusive_at_min_rho(rho, passes):
    inputs = _inputs()
    _set_direction(inputs, _COCO, _NAMES[:1], "w", rho=rho, band=0.1)
    result = _decide(inputs)
    assert _flag(result, _NAMES[0], f"P1_{_COCO}") is passes
    assert bool(_lines(result, _NAMES[0], f"{_COCO} T1")) is not passes


@pytest.mark.parametrize("band", d.NULL_BANDS)
def test_t2_is_strict_against_each_band(band):
    inputs = _inputs()
    bands = dict.fromkeys(d.NULL_BANDS, 0.1) | {band: 0.6}
    _set_direction(inputs, _COCO, _NAMES[:1], "w", rho=0.6, bands=bands)
    result = _decide(inputs)
    (line,) = _lines(result, _NAMES[0], f"{_COCO} T2")
    assert band in line


def test_t2_uses_the_absolute_value_and_fails_an_undefined_band():
    inputs = _inputs()
    _set_direction(inputs, _COCO, _NAMES[:1], "w", rho=-0.6)
    bands = dict.fromkeys(d.NULL_BANDS, 0.1) | {"random": None}
    _set_direction(inputs, _COCO, _NAMES[1:2], "w", rho=0.6, bands=bands)
    result = _decide(inputs)
    assert _lines(result, _NAMES[0], f"{_COCO} T1")
    assert not _lines(result, _NAMES[0], f"{_COCO} T2")
    assert _lines(result, _NAMES[1], f"{_COCO} T2")


@pytest.mark.parametrize(
    ("field", "value", "test"),
    [
        ("a_adj_lower", 0.5, "T3"),
        ("a_adj_lower", None, "T3"),
        ("partial_lower", 0.0, "T4"),
        ("partial_lower", None, "T4"),
        ("plural_rho_wc", 0.6, "T5"),
        ("plural_rho_wc", None, "T5"),
    ],
)
def test_t3_t4_t5_are_strict_and_fail_undefined(field, value, test):
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], **{field: value})
    _replace(inputs, _COCO, _NAMES[1:2], a_adj_lower=0.5001)
    result = _decide(inputs)
    assert _lines(result, _NAMES[0], f"{_COCO} {test}")
    assert not _flag(result, _NAMES[0], f"P1_{_COCO}")
    assert _flag(result, _NAMES[1], f"P1_{_COCO}")


@pytest.mark.parametrize(
    ("passing", "holds"),
    [
        (_TWELVE_OF_FIVE, True),
        (_TWELVE_OF_FOUR, False),
        (_TWELVE_OF_FIVE[:11], False),
    ],
)
def test_p1_count_rule_needs_twelve_checkpoints_and_five_lineages(
    passing, holds
):
    inputs = _inputs()
    _fail_p1(inputs, _COCO, _others(passing))
    result = _decide(inputs)
    assert (f"P1_{_COCO}_count" not in result.failed) is holds
    assert (result.transfer == d.BOTH_BENCHMARKS) is holds


@pytest.mark.parametrize(
    ("p", "holds"), [(0.0249, True), (0.025, False), (0.03, False)]
)
def test_p1_random_intercept_uses_p_formal(monkeypatch, p, holds):
    monkeypatch.setattr(
        crossmodel, "random_intercept_test", _fake_reml({_P1_FIRST: p})
    )
    result = _decide()
    assert (f"P1_{_COCO}" not in result.failed) is holds
    assert (f"P1_{_PIXMO}" not in result.failed) is holds
    assert result.formal_claims["FC1"] is holds


def test_a_random_intercept_mean_on_the_wrong_side_fails(monkeypatch):
    monkeypatch.setattr(
        crossmodel, "random_intercept_test", _fake_reml(mu_sign=-1.0)
    )
    result = _decide()
    assert result.decision == d.KILL
    assert result.one_vs_many == d.PARTIAL


def test_p1_random_intercept_takes_all_eighteen_values(monkeypatch):
    calls = _spy_reml(monkeypatch)
    inputs = _inputs()
    bands = {"random": 0.1, "permuted_text": 0.3, "covariance_matched": 0.2}
    _set_direction(inputs, _COCO, _NAMES[:1], "w", rho=0.25, bands=bands)
    _decide(inputs)
    first = calls[0]
    assert len(first) == 18
    assert first[_NAMES[0]] == pytest.approx(0.25 - 0.3)
    assert first[_NAMES[1]] == pytest.approx(0.6 + _jitter(_NAMES[1]) - 0.2)


@pytest.mark.parametrize(
    ("overrides", "test"),
    [
        ({"a12_upper": 0.55}, "P2 (a)"),
        ({"a12_plural_lower": 0.5}, "P2 (b)"),
        ({"d_lower": 0.0}, "P2 (c)"),
        ({"d_lower": None}, "P2 (c)"),
    ],
)
def test_p2_conditions_are_strict(overrides, test):
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], **overrides)
    result = _decide(inputs)
    assert _lines(result, _NAMES[0], f"{_COCO} {test}")
    assert not _flag(result, _NAMES[0], f"P2_{_COCO}")


@pytest.mark.parametrize(("lower", "counted"), [(0.55, 0), (0.5501, 1)])
def test_orders_one_condition_is_strict(lower, counted):
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES[:1], a12_lower=lower, a12_upper=0.6)
    assert _decide(inputs).orders_one[_COCO] == counted


@pytest.mark.parametrize(
    ("passing", "label"),
    [
        (_TWELVE_OF_FIVE, d.DISSOCIATED),
        (_TWELVE_OF_FOUR, d.INCONCLUSIVE),
    ],
)
def test_dissociated_count_needs_five_lineages(passing, label):
    inputs = _inputs()
    _replace(inputs, _COCO, _others(passing), d_lower=0.0)
    result = _decide(inputs)
    assert result.labels[_COCO] == label
    assert result.one_vs_many == (
        d.CONFIRMED if label == d.DISSOCIATED else d.PARTIAL
    )


@pytest.mark.parametrize(
    ("first", "key"),
    [
        (_MARGIN_FIRST, "margin"),
        (_PLURAL_FIRST, "plural"),
        (_D_FIRST, "d"),
    ],
)
def test_dissociated_needs_all_three_mean_contrasts(monkeypatch, first, key):
    monkeypatch.setattr(
        crossmodel, "random_intercept_test", _fake_reml({first: 0.03})
    )
    result = _decide()
    assert all(result.labels[bench] == d.INCONCLUSIVE for bench in _BENCHES)
    assert all(f"P2_{bench}_{key}" in result.failed for bench in _BENCHES)
    assert result.one_vs_many == d.PARTIAL
    assert result.formal_claims["FC2"] is False
    assert result.decision == d.CONTINUE


@pytest.mark.parametrize(
    ("p", "sub_label"),
    [(0.03, d.INVERTED), (0.05, d.INVERSION_NOT_ESTABLISHED)],
)
def test_inverted_sub_label_uses_p_max(monkeypatch, p, sub_label):
    monkeypatch.setattr(
        crossmodel, "random_intercept_test", _fake_reml({_INVERTED_FIRST: p})
    )
    result = _decide()
    assert dict(result.sub_labels) == dict.fromkeys(_BENCHES, sub_label)
    assert result.one_vs_many == d.CONFIRMED


@pytest.mark.parametrize(
    ("not_below", "sub_label"),
    [
        (_others(_TWELVE_OF_FOUR), d.INVERTED),
        (_NAMES[:7], d.INVERSION_NOT_ESTABLISHED),
    ],
)
def test_inverted_count_needs_twelve_without_a_lineage_rule(
    not_below, sub_label
):
    inputs = _inputs()
    _replace(inputs, _COCO, not_below, a12_lower=0.45, a12_upper=0.5)
    result = _decide(inputs)
    assert result.labels[_COCO] == d.DISSOCIATED
    assert result.sub_labels[_COCO] == sub_label


def test_inverted_is_not_assessed_without_dissociation():
    inputs = _inputs()
    _replace(inputs, _COCO, _NAMES, d_lower=0.0)
    result = _decide(inputs)
    assert result.sub_labels[_COCO] is None
    assert f"P2_{_COCO}_inverted" not in result.random_intercepts
    assert f"P2_{_PIXMO}_inverted" in result.random_intercepts


def test_p3_halves_are_judged_against_their_own_bands():
    inputs = _inputs()
    _set_direction(inputs, _PIXMO, _NAMES[:1], "w_AA", rho=0.6, band=0.6)
    result = _decide(inputs)
    assert not _flag(result, _NAMES[0], "P3")
    assert _lines(result, _NAMES[0], f"{_PIXMO} P3 w_AA T2")
    assert _flag(result, _NAMES[0], f"P1_{_PIXMO}")


@pytest.mark.parametrize(
    ("stable", "holds"),
    [(_TWELVE_OF_FOUR, True), (_TWELVE_OF_FIVE[:11], False)],
)
def test_p3_needs_twelve_stable_positives_without_a_lineage_rule(stable, holds):
    inputs = _inputs()
    _set_direction(inputs, _COCO, _others(stable), "w_BB", rho=0.1)
    result = _decide(inputs)
    assert ("P3" not in result.failed) is holds
    assert result.decision == (d.CONTINUE if holds else d.HOLD)


def _flat_inputs():
    """Returns inputs whose 18 checkpoints are identical, without jitter."""
    result = d.BenchmarkResult(
        directions={direction: _direction() for direction in d.DIRECTIONS},
        a_adj_lower=0.52,
        partial_lower=0.1,
        plural_rho_wc=0.2,
        a12=0.40,
        a12_lower=0.38,
        a12_upper=0.42,
        a12_plural=0.72,
        a12_plural_lower=0.70,
        d_lower=0.25,
    )
    return {bench: dict.fromkeys(_NAMES, result) for bench in _BENCHES}


@pytest.mark.parametrize(
    "key",
    [f"P1_{_COCO}", f"P2_{_COCO}_plural", f"P2_{_COCO}_d"],
    ids=["all-0.4", "all-0.22", "all-0.32"],
)
def test_a_contrast_without_spread_fails_unfitted(monkeypatch, key):
    calls = _spy_reml(monkeypatch)
    result = _decide(_flat_inputs())
    assert key in result.failed
    assert result.random_intercepts[key] is None
    detail = next(item.detail for item in result.conditions if item.name == key)
    assert "no spread" in detail
    assert calls == []
    assert result.decision == d.KILL


def test_a_contrast_constant_within_each_lineage_fails_without_raising():
    inputs = _inputs()
    labels = sorted(set(phase3_registry.PHASE3_LINEAGES.values()))
    for name, label in phase3_registry.PHASE3_LINEAGES.items():
        rho = 0.5 + 0.01 * labels.index(label)
        _set_direction(inputs, _COCO, [name], "w", rho=rho)
    result = _decide(inputs)
    key = f"P1_{_COCO}"
    assert key in result.failed
    assert result.random_intercepts[key] is None
    assert result.transfer == d.PIXMO_POINTS_ONLY


def _fixed_fit(**overrides):
    """Returns a fit that answers every call with the given fields."""

    def fake(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        sign = 1.0 if alternative == "greater" else -1.0
        fields = {
            "mu": sign * 0.1,
            "se": 0.01,
            "t": sign * 10.0,
            "df": 6,
            "p": 0.001,
            "var_lineage": 0.0,
            "var_residual": 0.0,
            "n_models": 18,
            "n_lineages": 7,
            "alternative": alternative,
            "converged": True,
            "message": "fake",
        }
        fields.update(overrides)
        return crossmodel.RandomIntercept(**fields)

    return fake


@pytest.mark.parametrize(
    "overrides",
    [
        {"p": math.nan},
        {"mu": math.nan},
        {"se": math.nan},
        {"se": math.inf},
        {"converged": False},
        {"p": None, "mu": None, "se": None, "converged": False},
    ],
    ids=["p-nan", "mu-nan", "se-nan", "se-inf", "not-converged", "no-fit"],
)
def test_a_fit_that_is_not_finite_or_not_converged_fails(
    monkeypatch, overrides
):
    monkeypatch.setattr(
        crossmodel, "random_intercept_test", _fixed_fit(**overrides)
    )
    result = _decide()
    for bench in _BENCHES:
        assert f"P1_{bench}" in result.failed
        assert f"P2_{bench}_d" in result.failed
    assert result.decision == d.KILL
    assert result.one_vs_many == d.PARTIAL


@pytest.mark.parametrize(
    "error", [ZeroDivisionError, OverflowError, ValueError, FloatingPointError]
)
def test_a_fit_that_raises_fails_its_condition(monkeypatch, error):
    def broken(
        values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative
    ):
        raise error("math domain error")

    monkeypatch.setattr(crossmodel, "random_intercept_test", broken)
    result = _decide()
    key = f"P1_{_COCO}"
    assert key in result.failed
    assert result.random_intercepts[key] is None
    detail = next(item.detail for item in result.conditions if item.name == key)
    assert error.__name__ in detail
    assert result.decision == d.KILL


def test_a_positive_mean_is_never_inverted(monkeypatch):
    def fake(values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative):
        return _fixed_fit(mu=0.1, t=10.0)(
            values, lineages, alternative=alternative
        )

    monkeypatch.setattr(crossmodel, "random_intercept_test", fake)
    result = _decide()
    assert dict(result.labels) == dict.fromkeys(_BENCHES, d.DISSOCIATED)
    assert dict(result.sub_labels) == dict.fromkeys(
        _BENCHES, d.INVERSION_NOT_ESTABLISHED
    )
    assert all(f"P2_{bench}_inverted" in result.failed for bench in _BENCHES)


def test_reasons_carry_the_numbers():
    inputs = _inputs()
    _fail_p1(inputs, _COCO, _NAMES[:7])
    result = _decide(inputs)
    (reason,) = result.reasons
    assert reason.startswith(f"P1_{_COCO}_count: 11 of 18 checkpoints pass")
    assert "lower bound of A_adj = 0.5000" in result.failures[_NAMES[0]][0]


def _boundary_inputs():
    """Returns inputs that sit on every threshold of the decision rule.

    On coco-fresh exactly 12 checkpoints over exactly 5 lineages pass P1,
    one at rho_wc = MIN_RHO and one at STRONG_RHO. On pixmo-points the same
    12 pass P1 with the lower bound of A_adj just above CHANCE and pass P2
    (a) with the upper bound of A12(p) just below CHANCE plus the margin;
    the other 6 fail both.
    """
    inputs = _inputs()
    others = _others(_TWELVE_OF_FIVE)
    _fail_p1(inputs, _COCO, others)
    _set_direction(inputs, _COCO, _TWELVE_OF_FIVE[:1], "w", rho=0.30)
    _set_direction(inputs, _COCO, _TWELVE_OF_FIVE[1:2], "w", rho=0.50)
    _replace(inputs, _PIXMO, _TWELVE_OF_FIVE, a_adj_lower=0.505)
    _replace(inputs, _PIXMO, _TWELVE_OF_FIVE, a12_upper=0.545)
    _fail_p1(inputs, _PIXMO, others)
    _replace(inputs, _PIXMO, others, a12_upper=0.55)
    return inputs


_FORMAL_P = 0.0249
_INVERTED_P = 0.0499


def _boundary_fit(
    values, lineages=phase3_registry.PHASE3_LINEAGES, *, alternative
):
    """Returns a fit whose p sits just below P_FORMAL or P_MAX."""
    p = _FORMAL_P if alternative == "greater" else _INVERTED_P
    return _fixed_fit(p=p)(values, lineages, alternative=alternative)


_THRESHOLD_MUTANTS = [
    ("MIN_RHO", 0.31, "transfer"),
    ("STRONG_RHO", 0.51, "strong_share"),
    ("MIN_MODELS", 13, "transfer"),
    ("MIN_LINEAGES", 6, "transfer"),
    ("P_MAX", _INVERTED_P, "sub_labels"),
    ("P_FORMAL", _FORMAL_P, "transfer"),
    ("CHANCE", 0.51, "transfer"),
    ("EQUIVALENCE_MARGIN", 0.04, "labels"),
]
"""Name, mutant value and the structured outcome the mutant must flip."""
_SETTING_MUTANTS = [
    ("NULL_SAMPLES", 999),
    ("BOOTSTRAP", 1000),
    ("MAX_UNDEFINED_REPLICATES", 21),
    ("LEVEL", 0.9),
    ("MIN_CATEGORY", 19),
    ("MIN_DISTINCT", 2),
    ("PERMUTATIONS", 999),
]


def test_mutation_pass_covers_every_constant():
    covered = {name for name, *_ in _THRESHOLD_MUTANTS + _SETTING_MUTANTS}
    assert covered | {"FORMAL_CLAIMS"} == set(d.CONSTANTS)
    assert len(d.CONSTANTS) == 16


def _structured(result):
    """Returns the outcomes of a decision without any prose."""
    return {
        "decision": result.decision,
        "transfer": result.transfer,
        "one_vs_many": result.one_vs_many,
        "labels": dict(result.labels),
        "sub_labels": dict(result.sub_labels),
        "formal_claims": dict(result.formal_claims),
        "models": {name: dict(flags) for name, flags in result.models.items()},
        "conditions": {item.name: item.passed for item in result.conditions},
        "above_chance": dict(result.above_chance),
        "orders_one": dict(result.orders_one),
        "p3_same_outcome": result.p3_same_outcome,
        "strong_share": dict(result.strong_share),
    }


@pytest.mark.parametrize(("name", "value", "flipped"), _THRESHOLD_MUTANTS)
def test_mutating_a_threshold_changes_the_decision(
    monkeypatch, name, value, flipped
):
    monkeypatch.setattr(crossmodel, "random_intercept_test", _boundary_fit)
    baseline = _structured(_decide(_boundary_inputs()))
    assert baseline["decision"] == d.CONTINUE
    assert baseline["one_vs_many"] == d.CONFIRMED
    monkeypatch.setattr(d, name, value)
    mutant = _structured(_decide(_boundary_inputs()))
    assert mutant[flipped] != baseline[flipped]


@pytest.mark.parametrize(("name", "value"), _SETTING_MUTANTS)
def test_mutating_a_setting_rejects_the_recorded_settings(
    monkeypatch, name, value
):
    _decide(_boundary_inputs())
    monkeypatch.setattr(d, name, value)
    with pytest.raises(ValueError, match="Pre-registered"):
        _decide(_boundary_inputs())


def test_mutating_the_registry_prominence_rejects_the_recorded_settings(
    monkeypatch,
):
    _decide(_boundary_inputs())
    monkeypatch.setattr(phase4_registry, "PROMINENCE_LOW", 0.03)
    with pytest.raises(ValueError, match="Pre-registered"):
        _decide(_boundary_inputs())
