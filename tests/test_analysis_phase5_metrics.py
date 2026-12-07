"""Tests for the Phase 5 step A metrics."""

import math

import numpy as np
import pytest

from clipfam.analysis import countbench as cb
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm

_COUNTS = tuple(range(2, 11))


def test_wilson_interval_at_eight_of_ten():
    low, high = pm.wilson_interval(8, 10)

    assert low == pytest.approx(0.490163, abs=1e-6)
    assert high == pytest.approx(0.943317, abs=1e-6)


def test_wilson_interval_at_zero_successes_by_hand():
    z = 1.959963984540054
    low, high = pm.wilson_interval(0, 10)

    assert low == pytest.approx(0.0, abs=1e-15)
    assert high == pytest.approx(z**2 / (10 + z**2), rel=1e-12)


def test_wilson_interval_rejects_impossible_counts():
    with pytest.raises(ValueError, match="successes"):
        pm.wilson_interval(11, 10)
    with pytest.raises(ValueError, match="trials"):
        pm.wilson_interval(0, 0)


def test_truncated_items_flag_any_caption_beyond_the_context():
    token_counts = np.array([[5, 77, 6], [78, 3, 4], [77, 77, 77], [2, 2, 90]])

    flags = pm.truncated_items(token_counts, context_length=77)

    np.testing.assert_array_equal(flags, [False, True, False, True])


def _one_hot_t2(targets):
    dim = len(_COUNTS)
    image_x = np.eye(dim)[[_COUNTS.index(t) for t in targets]]
    candidates = np.broadcast_to(np.eye(dim), (len(targets), dim, dim))
    return image_x, np.array(candidates)


def test_t2_metrics_keep_predictions_and_count_truncation():
    true_count = np.array([2, 3, 4, 5])
    image_x, candidates = _one_hot_t2([2, 3, 9, 5])
    tokens = np.full((4, 9), 12)
    tokens[3, 4] = 33

    t2 = pm.t2_metrics(
        image_x, candidates, true_count, tokens, context_length=32
    )

    np.testing.assert_array_equal(t2.predictions, [2, 3, 9, 5])
    assert t2.top1 == 0.75
    assert t2.correct == 3
    assert t2.items == 4
    assert (t2.wilson_low, t2.wilson_high) == pm.wilson_interval(3, 4)
    assert t2.truncated_items == 1
    assert t2.top1_untruncated == pytest.approx(2 / 3)


def test_t2_metrics_count_every_truncated_caption():
    true_count = np.array([2, 3, 4])
    image_x, candidates = _one_hot_t2([2, 3, 4])
    tokens = np.full((3, 9), 12)
    tokens[1, 0] = 33
    tokens[1, 8] = 40
    tokens[2, 3] = 32

    t2 = pm.t2_metrics(
        image_x, candidates, true_count, tokens, context_length=32
    )

    assert t2.truncated_captions == 2
    assert t2.truncated_items == 1
    assert t2.top1_untruncated == 1.0


def test_t2_metrics_without_untruncated_items_has_no_sensitivity():
    image_x, candidates = _one_hot_t2([2, 3])

    t2 = pm.t2_metrics(
        image_x, candidates, [2, 3], np.full((2, 9), 9), context_length=8
    )

    assert t2.truncated_items == 2
    assert t2.top1_untruncated is None


def test_t2_top1_is_the_countbench_baseline_top1():
    rng = np.random.default_rng(5)
    image_x = rng.normal(size=(40, 16))
    candidates = rng.normal(size=(40, 9, 16))
    true_count = rng.choice(_COUNTS, size=40)

    t2 = pm.t2_metrics(
        image_x, candidates, true_count, np.ones((40, 9)), context_length=77
    )

    baseline = cb.axis_counting_eval(
        image_x,
        candidates,
        true_count,
        np.eye(16)[0],
        10.0,
        n_resamples=0,
        n_random=0,
    ).baseline
    assert t2.top1 == baseline.top1
    assert t2.top1_untruncated == baseline.top1


def test_t2_metrics_reject_mismatched_token_counts():
    image_x, candidates = _one_hot_t2([2, 3])

    with pytest.raises(ValueError, match="token_counts"):
        pm.t2_metrics(
            image_x, candidates, [2, 3], np.ones((2, 8)), context_length=77
        )


def test_t2_metrics_reject_counts_outside_the_candidates():
    image_x, candidates = _one_hot_t2([2, 3])

    with pytest.raises(ValueError, match="count"):
        pm.t2_metrics(
            image_x, candidates, [2, 11], np.ones((2, 9)), context_length=77
        )


def test_readout_captions_spell_two_to_ten():
    captions = pm.readout_captions("dogs")

    assert len(captions) == 9
    assert captions[0] == "a photo of two dogs."
    assert captions[-1] == "a photo of ten dogs."


def test_readout_s_is_the_mean_log2_count_under_equal_cosines():
    image_x = np.array([[1.0, 0.0]])
    captions = np.broadcast_to([0.6, 0.8], (1, 9, 2))

    s = pm.readout_s(image_x, captions, 100.0)

    np.testing.assert_allclose(s, [math.log2(math.factorial(10)) / 9])


def test_readout_s_matches_the_log2_zero_shot_expectation():
    rng = np.random.default_rng(2)
    image_x = rng.normal(size=(5, 8))
    captions = rng.normal(size=(5, 9, 8))

    np.testing.assert_array_equal(
        pm.readout_s(image_x, captions, 30.0),
        ps.zero_shot_log2_expectation(image_x, captions, 30.0),
    )


def test_readout_q4_is_the_phase4_zero_shot_expectation():
    rng = np.random.default_rng(4)
    image_x = rng.normal(size=(5, 8))
    captions = rng.normal(size=(5, 9, 8))

    np.testing.assert_array_equal(
        pm.readout_q4(image_x, captions, 30.0),
        ps.zero_shot_expectation(image_x, captions, 30.0),
    )


_Q = {"a": 5, "b": 15, "c": 6}


@pytest.mark.parametrize(
    ("named_set", "expected"),
    [
        ("T1", _Q),
        ("T3", _Q),
        ("D", _Q),
        ("D_a", {"a": 3, "b": 8, "c": 3}),
        ("D_b", {"a": 2, "b": 7, "c": 3}),
    ],
)
def test_quota_map_per_named_set(named_set, expected):
    assert pm.quota_map(named_set, _Q) == expected


def test_quota_map_rejects_unknown_sets_and_bad_quotas():
    with pytest.raises(ValueError, match="named set"):
        pm.quota_map("T2", _Q)
    with pytest.raises(ValueError, match="quota"):
        pm.quota_map("D", {"a": 0})


def _signed_items():
    score, count, category, image = [], [], [], []
    for name, sign, per_count in (("A", 1.0, 1), ("B", -1.0, 3)):
        for n in _COUNTS:
            for _ in range(per_count):
                score.append(sign * n)
                count.append(n)
                category.append(name)
                image.append(len(image))
    return ps.Items(score=score, count=count, category=category, image=image)


def test_rho_wc_report_uses_quota_weights_not_realized_items():
    items = _signed_items()
    quotas = pm.quota_map("D_b", {"A": 5, "B": 3})

    report = pm.rho_wc_report(items, quotas)

    assert report.weighted == pytest.approx((18 - 9) / 27)
    assert report.unweighted == pytest.approx(0.0)


def test_rho_wc_weights_stay_fixed_on_every_replicate():
    items = _signed_items()
    quotas = pm.quota_map("D_b", {"A": 5, "B": 3})
    draws = pm.set_draws(items.image, replicates=200)

    contrast = pm.paired_contrast(lambda x: ps.rho_wc(x, quotas), draws, items)

    defined = [v for v in contrast.replicates if v is not None]
    assert len(defined) > 150
    np.testing.assert_allclose(defined, 1 / 3)


def _d_items(seed):
    rng = np.random.default_rng(seed)
    q = {"cat": 6, "dog": 5}
    rows = [(c, n) for c, m in q.items() for n in _COUNTS for _ in range(m)]
    count = np.array([n for _, n in rows])
    image_x = 0.2 * rng.normal(size=(len(rows), 12))
    image_x[:, 0] += 10.0
    image_x[:, 1] += 3.0 * np.log2(count)
    category = np.array([c for c, _ in rows])
    image_ids = np.arange(1000, 1000 + len(rows))
    return image_x, count, category, image_ids, q


def test_d_probe_rho_wc_is_rho_wc_of_the_phase4_probe_with_q():
    image_x, count, category, image_ids, q = _d_items(0)

    report = pm.d_probe_rho_wc(image_x, count, category, image_ids, q)

    scores = ps.probe_scores(image_x, count, image_ids)
    items = ps.Items(
        score=scores, count=count, category=category, image=image_ids
    )
    assert report.weighted == ps.rho_wc(items, q)
    assert report.unweighted == ps.rho_wc(items, {"cat": 1, "dog": 1})
    assert report.weighted is not None
    assert report.weighted > 0.8


def test_phase5_bootstrap_constants():
    assert pm.PHASE5_BOOTSTRAP_SEED == (0, 5)
    assert pm.PHASE5_RESAMPLES == 10_000
    assert pm.PHASE5_MAX_UNDEFINED == 100


def test_set_draws_equal_direct_default_rng_0_5_rows():
    draws = pm.set_draws([42, 7, 7, 19, 3], replicates=60)

    rng = np.random.default_rng([0, 5])
    expected = np.stack(
        [
            np.bincount(rng.integers(0, 4, size=4), minlength=4)
            for _ in range(60)
        ]
    )
    np.testing.assert_array_equal(draws.ids, [3, 7, 19, 42])
    np.testing.assert_array_equal(draws.multiplicities, expected)


def test_set_draws_default_to_ten_thousand_replicates():
    assert pm.set_draws([1, 2, 3]).multiplicities.shape == (10_000, 3)


@pytest.mark.parametrize(
    ("level", "expected"),
    [(0.95, (2.5, 97.5)), (0.975, (1.25, 98.75)), (0.9, (5.0, 95.0))],
)
def test_two_sided_percentiles(level, expected):
    low, high = pm.two_sided_percentiles(level)

    assert (low, high) == expected


def test_phase5_interval_is_defined_with_100_undefined_of_10000():
    values = [float(v) for v in range(9_900)] + [None] * 100

    interval = pm.phase5_interval(values)

    low, high = np.percentile(values[:9_900], (2.5, 97.5))
    assert interval == ps.Interval(low=low, high=high, undefined=100)


def test_phase5_interval_is_undefined_with_101_undefined_of_10000():
    values = [float(v) for v in range(9_899)] + [None] * 101

    assert pm.phase5_interval(values) == ps.Interval(
        low=None, high=None, undefined=101
    )


def _three_readouts(seed):
    rng = np.random.default_rng(seed)
    base = _signed_items()
    n = len(base.score)
    return [
        ps.Items(
            score=base.count * weight + rng.normal(size=n),
            count=base.count,
            category=base.category,
            image=base.image,
        )
        for weight in (1.0, 0.5, 0.2)
    ]


def test_paired_contrast_recomputes_every_term_on_shared_draws():
    nl, lin, mid = _three_readouts(9)
    quotas = {"A": 2, "B": 1}

    def contrast(a, b, c):
        terms = [ps.rho_wc(x, quotas) for x in (a, b, c)]
        if any(t is None for t in terms):
            return None
        return terms[0] - max(terms[1], terms[2])

    draws = pm.set_draws(nl.image, replicates=100)

    result = pm.paired_contrast(contrast, draws, nl, lin, mid, level=0.9)

    assert result.point == contrast(nl, lin, mid)
    assert result.replicates == ps.replicate_values(
        contrast, draws, nl, lin, mid
    )
    assert result.interval == ps.percentile_interval(
        result.replicates, 100, percentiles=(5.0, 95.0)
    )
