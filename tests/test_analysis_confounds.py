import dataclasses

import numpy as np
import pytest

from clipfam.analysis import confounds
from clipfam.analysis import seen

_ELIGIBILITY = {"min_category": 20, "min_distinct": 3}
_BOOT = {"n_resamples": 200, "level": 0.95, "seed": 0}


def _planted(follows, instrument="valid", n_images=300, seed=7):
    rng = np.random.default_rng(seed)
    count = rng.integers(2, 11, size=n_images)
    log_area = -np.log(count) + rng.normal(0, 0.5, size=n_images)
    if follows == "n":
        score = np.log(count) + rng.normal(0, 0.3, size=n_images)
    else:
        score = -log_area + rng.normal(0, 0.05, size=n_images)
    det_count = (
        count.copy()
        if instrument == "valid"
        else rng.integers(0, 3, size=n_images)
    )
    return {
        "score": score,
        "count": count,
        "category": np.repeat(["a", "b"], n_images // 2),
        "image_ids": np.array([f"img{i}" for i in range(n_images)]),
        "det_count": det_count,
        "item_area": 0.1 * np.exp(log_area),
        "n_objects": rng.integers(1, 20, size=n_images).astype(float),
        "mean_gradient": rng.normal(0.1, 0.02, size=n_images),
        "jpeg_bpp": rng.normal(2.0, 0.3, size=n_images),
    }


def _partial(data, **kwargs):
    return confounds.partial_within_category(
        **data, **_ELIGIBILITY, **_BOOT, **kwargs
    )


def test_within_category_rho_weights_categories_by_items():
    count_a = np.tile(np.arange(2, 8), 10)
    count_b = np.tile(np.arange(2, 6), 5)
    count = np.concatenate(
        (count_a, count_b, np.arange(2, 12), np.tile([2, 3], 15))
    )
    score = np.concatenate(
        (
            count_a + 0.01 * np.arange(60),
            -count_b - 0.01 * np.arange(20),
            np.arange(10.0),
            np.arange(30.0),
        )
    )
    category = np.repeat(["a", "b", "small", "flat"], [60, 20, 10, 30])
    result = confounds.within_category_rho(
        score, count, category, **_ELIGIBILITY
    )
    rho_a = seen.spearman(score[:60], count[:60])
    rho_b = seen.spearman(score[60:80], count[60:80])
    assert result.categories == ("a", "b")
    assert result.sizes == (60, 20)
    assert result.rhos == pytest.approx((rho_a, rho_b))
    assert result.rho == pytest.approx((60 * rho_a + 20 * rho_b) / 80)
    assert result.rho != pytest.approx((rho_a + rho_b) / 2)
    assert result.pooled == pytest.approx(seen.spearman(score, count))
    assert result.n_items == 80


def test_within_category_rho_is_undefined_without_an_eligible_category():
    count = np.tile([2, 3, 4], 5)
    result = confounds.within_category_rho(
        np.arange(15.0), count, np.repeat("a", 15), **_ELIGIBILITY
    )
    assert result.rho is None
    assert result.categories == ()
    assert result.pooled is not None


def test_within_category_rho_is_undefined_when_a_category_is_undefined():
    count = np.tile([2, 3, 4, 5], 10)
    score = np.concatenate((count[:20] * 1.0, np.zeros(20)))
    result = confounds.within_category_rho(
        score, count, np.repeat(["a", "b"], 20), **_ELIGIBILITY
    )
    assert result.categories == ("a", "b")
    assert result.rhos[1] is None
    assert result.rho is None


def test_within_category_rho_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        confounds.within_category_rho(
            np.zeros(3), np.zeros(2), np.zeros(3), **_ELIGIBILITY
        )


def test_instrument_check_reports_rate_share_and_validity():
    det = np.array([2, 3, 0, 5, 6, 7])
    count = np.array([2, 3, 4, 5, 6, 8])
    result = confounds.instrument_check(det, count, min_rho=0.5)
    assert result.spearman == pytest.approx(seen.spearman(det, count))
    assert result.exact_match == pytest.approx(4 / 6)
    assert result.detected_share == pytest.approx(5 / 6)
    assert result.valid
    strict = confounds.instrument_check(det, count, min_rho=0.99)
    assert not strict.valid


def test_instrument_check_with_undefined_spearman_is_invalid():
    result = confounds.instrument_check(np.zeros(5), np.arange(5), min_rho=0.5)
    assert result.spearman is None
    assert not result.valid


def test_t4_passes_when_the_score_follows_n():
    result = confounds.assess_t4(
        **_planted("n"), **_ELIGIBILITY, **_BOOT, instrument_min_rho=0.5
    )
    assert result.status == "pass"
    assert result.partial.interval[0] > 0
    assert result.instrument.valid


def test_t4_fails_when_the_score_follows_item_area():
    data = _planted("area")
    pooled = confounds.within_category_rho(
        data["score"], data["count"], data["category"], **_ELIGIBILITY
    )
    assert pooled.rho > 0.5
    result = confounds.assess_t4(
        **data, **_ELIGIBILITY, **_BOOT, instrument_min_rho=0.5
    )
    assert result.status == "fail"
    assert result.partial.interval[0] <= 0
    assert "lower bound" in result.cause


def test_t4_is_not_assessable_with_an_invalid_instrument():
    result = confounds.assess_t4(
        **_planted("n", instrument="invalid"),
        **_ELIGIBILITY,
        **_BOOT,
        instrument_min_rho=0.5,
    )
    assert result.status == "not_assessable"
    assert not result.instrument.valid
    expected = f"{result.instrument.spearman:.3f}"
    assert result.cause == (
        f"instrument invalid, Spearman(det_count, N) = {expected}"
    )


def test_evaluate_t4_fails_on_an_undefined_interval():
    instrument = confounds.Instrument(
        spearman=0.9, exact_match=1.0, detected_share=1.0, valid=True, n_items=5
    )
    partial = confounds.PartialSpearman(
        estimate=None,
        interval=(None, None),
        n_items=5,
        n_images=5,
        n_resamples=10,
        n_undefined=10,
        categories=(),
    )
    result = confounds.evaluate_t4(partial, instrument)
    assert result.status == "fail"
    assert "undefined" in result.cause
    invalid = dataclasses.replace(instrument, spearman=None, valid=False)
    undefined = confounds.evaluate_t4(partial, invalid)
    assert undefined.status == "not_assessable"
    assert undefined.cause == (
        "instrument invalid, Spearman(det_count, N) = undefined"
    )


def _two_categories(sizes, signs, seed=11):
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    count = rng.integers(2, 11, size=n)
    sign = np.repeat(signs, sizes)
    return {
        "score": sign * (count + rng.normal(0, 1.0, size=n)),
        "count": count,
        "category": np.repeat(["a", "edge"], sizes),
        "image_ids": np.array([f"img{i}" for i in range(n)]),
        "det_count": count.copy(),
        "item_area": np.exp(rng.normal(-3, 0.5, size=n)),
        "n_objects": rng.integers(1, 20, size=n).astype(float),
        "mean_gradient": rng.normal(0.1, 0.02, size=n),
        "jpeg_bpp": rng.normal(2.0, 0.3, size=n),
    }


def test_partial_weights_categories_by_items():
    data = _two_categories((60, 20), (1.0, -1.0))
    controls = np.column_stack(
        (
            np.log(data["item_area"]),
            data["n_objects"],
            data["mean_gradient"],
            data["jpeg_bpp"],
        )
    )
    parts = [
        seen.partial_spearman(
            data["score"][rows], data["count"][rows], controls[rows]
        )
        for rows in (slice(0, 60), slice(60, 80))
    ]
    result = _partial(data)
    assert result.categories == ("a", "edge")
    assert result.estimate == pytest.approx(
        (60 * parts[0] + 20 * parts[1]) / 80
    )
    assert result.estimate != pytest.approx((parts[0] + parts[1]) / 2)


def test_partial_keeps_an_edge_category_in_every_resample():
    data = _two_categories((60, 20), (1.0, -1.0))
    result = _partial(data)
    assert result.categories == ("a", "edge")
    assert result.estimate < 0.6
    assert result.n_undefined == 0
    assert result.interval[1] < 0.7


def test_ols_keeps_an_edge_category_in_every_resample():
    data = _two_categories((60, 20), (1.0, 0.0))
    edge = slice(60, 80)
    data["score"][edge] = -50.0 * np.log(data["item_area"][edge])
    result = confounds.dominance_ols(
        **data, **_ELIGIBILITY, **_BOOT, dominant_fraction=0.95
    )
    assert result.categories == ("a", "edge")
    assert result.n_undefined == 0
    assert result.dominant_fraction < 0.05


def test_partial_uses_detected_items_and_the_exact_only_variant():
    data = _planted("n")
    data["det_count"][:10] = 0
    data["item_area"][:10] = np.nan
    data["det_count"][10:30] = data["count"][10:30] + 1
    result = _partial(data)
    exact = _partial(data, exact_only=True)
    assert result.n_items == 290
    assert exact.n_items == 270
    assert result.estimate is not None
    assert result.interval[0] <= result.estimate <= result.interval[1]


def test_bootstraps_are_reproducible_and_seeded():
    data = _planted("n")
    first = _partial(data)
    assert _partial(data) == first
    other = confounds.partial_within_category(
        **data, **_ELIGIBILITY, n_resamples=200, level=0.95, seed=1
    )
    assert other.interval != first.interval
    assert first.n_resamples == 200
    assert first.n_undefined == 0


def test_bootstrap_resamples_images_not_items():
    single = _planted("n", n_images=120)
    doubled = {key: np.repeat(value, 2) for key, value in single.items()}
    one = _partial(single)
    two = _partial(doubled)
    assert two.n_images == one.n_images == 120
    assert two.n_items == 2 * one.n_items
    assert two.interval == pytest.approx(one.interval)


def test_ols_labels_n_dominant_when_the_score_follows_n():
    data = _planted("n")
    result = confounds.dominance_ols(
        **data, **_ELIGIBILITY, **_BOOT, dominant_fraction=0.95
    )
    assert result.regressors == confounds.REGRESSORS
    assert result.regressors[0] == "log_n"
    assert result.dominant_fraction >= 0.95
    assert result.n_dominant
    low, high = result.intervals[0]
    assert low <= result.coefficients[0] <= high
    assert result.coefficients[0] > 0.5


def test_ols_is_not_n_dominant_when_the_score_follows_item_area():
    result = confounds.dominance_ols(
        **_planted("area"), **_ELIGIBILITY, **_BOOT, dominant_fraction=0.95
    )
    assert result.dominant_fraction < 0.05
    assert not result.n_dominant
    area = result.regressors.index("log_item_area")
    assert abs(result.coefficients[area]) > abs(result.coefficients[0])


def test_ols_is_reproducible():
    data = _planted("n")
    args = {**_ELIGIBILITY, **_BOOT, "dominant_fraction": 0.95}
    assert confounds.dominance_ols(**data, **args) == confounds.dominance_ols(
        **data, **args
    )


def test_tercile_strata_split_defined_covariate_values():
    data = _planted("n")
    covariate = data["item_area"].copy()
    covariate[:6] = np.nan
    strata = confounds.tercile_strata(
        data["score"],
        data["count"],
        data["category"],
        covariate,
        **_ELIGIBILITY,
    )
    assert len(strata) == 3
    assert sum(s.n_items for s in strata) == 294
    assert [s.index for s in strata] == [0, 1, 2]
    assert strata[0].high == strata[1].low
    assert strata[1].high == strata[2].low
    edges = np.quantile(covariate[6:], [1 / 3, 2 / 3])
    assert strata[0].high == pytest.approx(edges[0])
    for stratum in strata:
        assert 90 <= stratum.n_items <= 106
        assert stratum.result.rho is not None


def test_tercile_strata_with_tied_integer_values_can_be_empty():
    count = np.tile(np.arange(2, 8), 10)
    covariate = np.ones(60)
    covariate[:6] = 2.0
    strata = confounds.tercile_strata(
        count + 0.01 * np.arange(60),
        count,
        np.repeat("a", 60),
        covariate,
        **_ELIGIBILITY,
    )
    assert [s.n_items for s in strata] == [54, 0, 6]
    assert strata[0].result.rho is not None
    assert strata[1].result.rho is None
    assert strata[1].result.n_items == 0


def test_share_of_images_whose_counts_differ():
    ids = np.array(["a", "a", "b", "b", "c", "d", "d"])
    counts = np.array([2, 3, 4, 4, 5, 1, 6])
    result = confounds.differing_counts(ids, counts)
    assert result.n_images == 4
    assert result.n_multi_item == 3
    assert result.n_differing == 2
    assert result.share == pytest.approx(0.5)
    np.testing.assert_array_equal(
        confounds.differing_count_mask(ids, counts),
        [True, True, False, False, False, True, True],
    )
