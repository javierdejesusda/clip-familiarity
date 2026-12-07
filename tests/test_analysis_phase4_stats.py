import dataclasses
import hashlib
import math

import numpy as np
import pytest
from scipy import special
from sklearn import linear_model

from clipfam.analysis import axiscount
from clipfam.analysis import confounds
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import seen


def test_auc_counts_wins_and_half_credit_for_ties():
    assert ps.auc([3.0, 1.0], [1.0, 0.0]) == pytest.approx(0.875)
    assert ps.auc([1.0, 1.0], [1.0, 1.0, 1.0]) == 0.5
    assert ps.auc([0.0], [1.0, 2.0]) == 0.0


def test_auc_is_undefined_with_an_empty_side():
    assert ps.auc([], [1.0]) is None
    assert ps.auc([1.0], []) is None


def _sample(quotas, score_of, counts=range(2, 11), controls=None):
    score, count, category, image = [], [], [], []
    for name, m in quotas.items():
        for n in counts:
            for i in range(m):
                score.append(score_of(name, n, i))
                count.append(n)
                category.append(name)
                image.append(f"{name}-{n}-{i}")
    return ps.Items(
        score=score,
        count=count,
        category=category,
        image=image,
        controls=None if controls is None else controls(len(score)),
    )


def _noisy(seed=0, slope=1.0):
    rng = np.random.default_rng(seed)
    return lambda name, n, i: slope * np.log2(n) + rng.normal(0.0, 1.0)


def test_category_weights_are_the_manifest_quotas_times_items():
    quotas = {"a": 10, "b": 12}
    assert ps.category_weights(quotas, ps.RANKING_ITEMS) == {
        "a": 90.0,
        "b": 108.0,
    }
    assert ps.category_weights(quotas, ps.BOUNDARY_ITEMS) == {
        "a": 60.0,
        "b": 72.0,
    }
    assert ps.category_weights(quotas, ps.ONE_MANY_ITEMS) == {
        "a": 120.0,
        "b": 144.0,
    }


def test_a_adj_is_above_half_for_a_monotone_signal_and_half_for_a_constant():
    quotas = {"a": 4, "b": 5}
    monotone = _sample(quotas, lambda name, n, i: float(n))
    constant = _sample(quotas, lambda name, n, i: 1.0)
    assert ps.a_adj(monotone, quotas) == 1.0
    assert ps.a_adj(constant, quotas) == 0.5
    assert ps.a_adj(_sample(quotas, _noisy(slope=3.0)), quotas) > 0.5


def test_a_adj_leaves_out_an_adjacent_pair_with_an_empty_side():
    quotas = {"a": 3}
    items = _sample(quotas, _noisy(seed=1), counts=(2, 3, 5))
    two, three = items.score[items.count == 2], items.score[items.count == 3]
    assert ps.a_adj(items, quotas) == pytest.approx(ps.auc(three, two))


def test_a_adj_is_undefined_without_any_adjacent_pair():
    quotas = {"a": 3, "b": 3}
    items = _sample(quotas, _noisy(), counts=(2, 4, 6))
    assert ps.a_adj(items, quotas) is None


def test_rho_wc_equals_within_category_rho_on_the_full_sample():
    quotas = {"a": 3, "b": 5, "c": 4}
    items = _sample(quotas, _noisy(seed=2))
    expected = confounds.within_category_rho(
        items.score,
        items.count,
        items.category,
        min_category=20,
        min_distinct=3,
    ).rho
    assert ps.rho_wc(items, quotas) == pytest.approx(expected, abs=1e-12)


def test_rho_wc_keeps_the_manifest_weights_on_a_resampled_category():
    quotas = {"a": 3, "b": 3}
    items = _sample(quotas, _noisy(seed=3))
    rows = np.concatenate(
        [
            np.repeat(np.flatnonzero(items.category == "a"), 3),
            np.flatnonzero(items.category == "b"),
        ]
    )
    resampled = items.take(rows)
    per_category = [
        seen.spearman(
            resampled.score[resampled.category == name],
            resampled.count[resampled.category == name],
        )
        for name in ("a", "b")
    ]
    assert ps.rho_wc(resampled, quotas) == pytest.approx(
        np.mean(per_category), abs=1e-12
    )


def test_a_statistic_is_undefined_when_one_category_value_is_undefined():
    quotas = {"a": 3, "b": 3}
    items = _sample(quotas, lambda name, n, i: float(n) if name == "a" else 0.0)
    assert ps.rho_wc(items, quotas) is None


def test_a_category_outside_the_quotas_is_refused():
    items = _sample({"a": 3, "b": 3}, _noisy())
    with pytest.raises(ValueError, match="quotas"):
        ps.rho_wc(items, {"a": 3})


def _boundary(quotas, one, two):
    return ps.Items(
        score=[one] * sum(3 * m for m in quotas.values())
        + [two] * sum(3 * m for m in quotas.values()),
        count=[1] * sum(3 * m for m in quotas.values())
        + [2] * sum(3 * m for m in quotas.values()),
        category=[name for name, m in quotas.items() for _ in range(3 * m)] * 2,
        image=[f"img{i}" for i in range(6 * sum(quotas.values()))],
    )


def test_a12_is_below_half_for_an_inverted_boundary():
    quotas = {"a": 2, "b": 3}
    assert ps.a12(_boundary(quotas, one=1.0, two=0.0), quotas) == 0.0
    assert ps.a12(_boundary(quotas, one=0.0, two=1.0), quotas) == 1.0


def test_a12_is_undefined_with_an_empty_boundary_side():
    quotas = {"a": 2}
    items = _boundary(quotas, one=1.0, two=0.0)
    assert ps.a12(items.take(np.flatnonzero(items.count == 2)), quotas) is None


def test_a1m_compares_the_ranking_items_with_the_one_boundary_items():
    quotas = {"a": 2, "b": 4}
    ranking = _sample(quotas, lambda name, n, i: float(n))
    boundary = _boundary(quotas, one=5.5, two=0.0)
    # Counts 2..5 lie below 5.5 and 6..10 above, in both categories.
    assert ps.a1m(ranking, boundary, quotas) == pytest.approx(5 / 9)


def _controls(seed=4, columns=3):
    rng = np.random.default_rng(seed)
    return lambda n: rng.normal(size=(n, columns))


def test_partial_wc_is_the_weighted_mean_of_partial_spearman():
    quotas = {"a": 3, "b": 6}
    items = _sample(quotas, _noisy(seed=5), controls=_controls())
    per_category = {
        name: seen.partial_spearman(
            *items.of(name, "score", "count", "controls")
        )
        for name in quotas
    }
    expected = (27 * per_category["a"] + 54 * per_category["b"]) / 81
    assert ps.partial_wc(items, quotas) == pytest.approx(expected, abs=1e-12)


def test_partial_wc_removes_a_score_that_only_follows_a_control():
    rng = np.random.default_rng(6)
    quotas = {"a": 20, "b": 20}
    items = _sample(quotas, lambda name, n, i: n + rng.normal(0.0, 0.5))
    control = items.score + rng.normal(0.0, 0.001, len(items.score))
    with_controls = ps.Items(
        score=items.score,
        count=items.count,
        category=items.category,
        image=items.image,
        controls=control[:, None],
    )
    assert ps.rho_wc(with_controls, quotas) > 0.9
    assert abs(ps.partial_wc(with_controls, quotas)) < 0.2


def test_partial_wc_needs_control_columns():
    quotas = {"a": 3}
    with pytest.raises(ValueError, match="controls"):
        ps.partial_wc(_sample(quotas, _noisy()), quotas)


def test_snr_divides_the_within_category_slope_by_the_residual_sd():
    quotas = {"a": 3, "b": 4}
    rng = np.random.default_rng(7)
    offsets = {"a": 5.0, "b": -2.0}
    items = _sample(
        quotas,
        lambda name, n, i: offsets[name] + 0.8 * np.log2(n) + rng.normal(),
    )
    x = np.log2(items.count)
    dummies = (items.category[:, None] == np.array(["a", "b"])).astype(float)
    design = np.column_stack([x, dummies])
    beta, sse, *_ = np.linalg.lstsq(design, items.score, rcond=None)
    sd = np.sqrt(sse[0] / (len(x) - 2 - 1))
    result = ps.snr(items)
    assert result.slope == pytest.approx(beta[0], abs=1e-12)
    assert result.sd == pytest.approx(sd, abs=1e-12)
    assert result.snr == pytest.approx(beta[0] / sd, abs=1e-12)


def test_snr_is_undefined_without_residual_degrees_of_freedom():
    items = ps.Items(
        score=[1.0, 2.0], count=[2, 3], category=["a", "a"], image=["x", "y"]
    )
    result = ps.snr(items)
    assert result.snr is None
    assert result.sd is None
    assert result.slope == pytest.approx(1.0 / np.log2(1.5))


def test_draws_equal_default_rng_0_4_over_the_sorted_image_ids():
    draws = ps.image_draws([30, 4, 100, 4, 7])
    assert draws.ids.tolist() == [4, 7, 30, 100]
    assert draws.multiplicities.shape == (2000, 4)
    rng = np.random.default_rng([0, 4])
    for row in draws.multiplicities:
        index = rng.integers(0, 4, size=4)
        assert row.tolist() == np.bincount(index, minlength=4).tolist()


def test_pixmo_ids_are_sorted_as_hex_strings():
    draws = ps.image_draws(["b1", "0f", "a2"], replicates=3)
    assert draws.ids.tolist() == ["0f", "a2", "b1"]


def _recorder(seen_images):
    def statistic(items):
        seen_images.append(sorted(items.image.tolist()))
        return float(len(items.score))

    return statistic


def test_draws_are_identical_across_scores():
    images = ["x", "x", "y", "z"]
    first = ps.Items(
        score=[1, 2, 3, 4], count=[2] * 4, category=["a"] * 4, image=images
    )
    second = ps.Items(
        score=[9, 8, 7, 6], count=[2] * 4, category=["a"] * 4, image=images
    )
    seen_first, seen_second = [], []
    ps.replicate_values(_recorder(seen_first), ps.image_draws(images), first)
    ps.replicate_values(_recorder(seen_second), ps.image_draws(images), second)
    assert seen_first == seen_second
    assert len(seen_first) == 2000


def test_an_item_enters_as_often_as_its_image_was_drawn():
    images = ["x", "x", "y"]
    items = ps.Items(
        score=[1, 2, 3], count=[2] * 3, category=["a"] * 3, image=images
    )
    draws = ps.image_draws(images, replicates=50)
    sizes = ps.replicate_values(_recorder([]), draws, items)
    expected = 2 * draws.multiplicities[:, 0] + draws.multiplicities[:, 1]
    assert sizes == expected.astype(float).tolist()


def test_items_of_an_image_outside_the_manifest_are_refused():
    items = ps.Items(score=[1], count=[2], category=["a"], image=["q"])
    with pytest.raises(ValueError, match="manifest"):
        ps.replicate_values(_recorder([]), ps.image_draws(["x"]), items)


def test_interval_takes_the_percentiles_of_the_defined_replicates():
    values = [float(v) for v in range(1990)] + [None] * 10
    interval = ps.percentile_interval(values)
    low, high = np.percentile(np.arange(1990.0), [2.5, 97.5])
    assert interval == ps.Interval(low=low, high=high, undefined=10)


def test_more_than_20_undefined_replicates_give_an_undefined_interval():
    defined = [float(v) for v in range(1979)]
    assert ps.percentile_interval(defined + [None] * 21) == ps.Interval(
        low=None, high=None, undefined=21
    )
    assert ps.percentile_interval(defined + [1.0] + [None] * 20).low is not None


def test_a_difference_is_taken_inside_each_draw():
    assert ps.paired_difference([1.0, None, 3.0], [0.5, 1.0, None]) == [
        0.5,
        None,
        None,
    ]


def test_an_empty_boundary_side_makes_replicates_undefined():
    quotas = {"a": 1}
    one = ["one"] * 3
    items = ps.Items(
        score=[0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        count=[1, 1, 1, 2, 2, 2],
        category=["a"] * 6,
        image=[*one, "t1", "t2", "t3"],
    )
    draws = ps.image_draws(items.image)
    values = ps.replicate_values(lambda s: ps.a12(s, quotas), draws, items)
    counts = draws.multiplicities
    undrawn = int(np.sum((counts[:, 0] == 0) | (counts[:, 1:].sum(1) == 0)))
    assert values.count(None) == undrawn > 20
    assert ps.percentile_interval(values).low is None


def test_probe_folds_hash_the_image_identifier():
    assert ps.probe_fold("139") == 1
    assert ps.probe_fold(139) == 1
    assert ps.probe_fold("42") == 2


def _embedded(n_images=60, per_image=2, dim=6, seed=8):
    rng = np.random.default_rng(seed)
    image = np.repeat(np.arange(n_images) * 7 + 3, per_image)
    count = rng.integers(2, 11, size=len(image))
    x = rng.normal(size=(len(image), dim))
    x[:, 0] += np.log2(count)
    return x, count, image


def test_probe_rows_of_one_image_share_their_fold():
    _, _, image = _embedded()
    folds = ps.probe_folds(image)
    for value in np.unique(image):
        assert len(set(folds[image == value].tolist())) == 1
    assert set(folds.tolist()) == set(range(5))


def test_probe_scores_are_out_of_fold_ridge_predictions_of_log2_n():
    x, count, image = _embedded()
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    folds = ps.probe_folds(image)
    expected = np.empty(len(count))
    for fold in range(5):
        held = folds == fold
        model = linear_model.RidgeCV(alphas=np.logspace(-4, 4, 9))
        model.fit(unit[~held], np.log2(count[~held]))
        expected[held] = model.predict(unit[held])
    np.testing.assert_allclose(ps.probe_scores(x, count, image), expected)
    scaled = x * np.linspace(1.0, 3.0, len(count))[:, None]
    np.testing.assert_allclose(ps.probe_scores(scaled, count, image), expected)


def test_cross_probe_fits_one_benchmark_and_scores_the_other():
    x, count, _ = _embedded()
    other, _, _ = _embedded(seed=9)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    model = linear_model.RidgeCV(alphas=np.logspace(-4, 4, 9))
    model.fit(unit, np.log2(count))
    expected = model.predict(other / np.linalg.norm(other, axis=1)[:, None])
    np.testing.assert_allclose(ps.cross_probe_scores(x, count, other), expected)


def test_zero_shot_score_is_the_expected_count_over_2_to_10():
    rng = np.random.default_rng(10)
    image_x = rng.normal(size=(4, 5))
    text_x = rng.normal(size=(4, 9, 5))
    unit_x = image_x / np.linalg.norm(image_x, axis=1, keepdims=True)
    unit_t = text_x / np.linalg.norm(text_x, axis=2, keepdims=True)
    cosine = np.einsum("md,mkd->mk", unit_x, unit_t)
    expected = special.softmax(50.0 * cosine, axis=1) @ np.arange(2, 11)
    np.testing.assert_allclose(
        ps.zero_shot_expectation(image_x, text_x, 50.0), expected
    )
    flat = np.repeat(text_x[:, :1], 9, axis=1)
    np.testing.assert_allclose(
        ps.zero_shot_expectation(image_x, flat, 50.0), 6.0
    )


def _calibration_items(seed=11):
    rng = np.random.default_rng(seed)
    count = np.tile(np.arange(2, 11), 12)
    image = rng.permutation(len(count))
    projection = 0.1 * np.log2(count) + rng.normal(0.0, 0.05, len(count))
    return projection, count, image


def test_told_support_mae_uses_the_committed_r0_calibration():
    projection, count, image = _calibration_items()
    l_hat = 8.0 * projection + 0.5
    scores = axiscount.axis_prior_scores(l_hat, 0.4, range(2, 11), np.ones(9))
    prediction = axiscount.predict(scores, range(2, 11))
    result = ps.told_support(projection, count, image, 8.0, 0.5, 0.4)
    assert result.mae == pytest.approx(np.mean(np.abs(prediction - count)))
    assert result.constant_mae == pytest.approx(20 / 9)


def test_told_support_null_permutes_images_once_per_replicate():
    projection, count, image = _calibration_items()
    projection = np.concatenate([projection, projection[:5]])
    count = np.concatenate([count, count[:5] % 9 + 2])
    image = np.concatenate([image, image[:5]])
    ids, index = np.unique(image, return_inverse=True)
    per_image = np.empty(len(ids))
    per_image[index] = 8.0 * projection + 0.5
    rng = np.random.default_rng([0, 6])
    maes = []
    for _ in range(1000):
        perm = rng.permutation(len(ids))
        l_hat = per_image[perm][index]
        scores = axiscount.axis_prior_scores(
            l_hat, 0.4, range(2, 11), np.ones(9)
        )
        prediction = axiscount.predict(scores, range(2, 11))
        maes.append(np.mean(np.abs(prediction - count)))
    result = ps.told_support(projection, count, image, 8.0, 0.5, 0.4)
    assert result.null_p5 == pytest.approx(np.percentile(maes, 5))


def test_told_support_refuses_two_projections_on_one_image():
    with pytest.raises(ValueError, match="image"):
        ps.told_support([0.1, 0.2], [2, 3], [7, 7], 8.0, 0.5, 0.4)


def test_bootstrap_constant_carries_the_memo_name():
    assert ps.BOOTSTRAP == 2000
    assert not hasattr(ps, "BOOTSTRAP_REPLICATES")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_auc_refuses_a_non_finite_score(bad):
    with pytest.raises(ValueError, match="finite"):
        ps.auc([bad], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        ps.auc([1.0], [bad, 2.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_items_refuse_a_non_finite_score_or_control(bad):
    with pytest.raises(ValueError, match="finite"):
        ps.Items(
            score=[1.0, bad], count=[2, 3], category=["a"] * 2, image=[1, 2]
        )
    with pytest.raises(ValueError, match="finite"):
        ps.Items(
            score=[1.0, 2.0],
            count=[2, 3],
            category=["a"] * 2,
            image=[1, 2],
            controls=[[0.0], [bad]],
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"score": 1.0},
        {"score": [[1.0, 2.0]]},
        {"count": [[2, 3]]},
        {"category": [["a", "a"]]},
        {"image": [[1, 2]]},
        {"controls": [0.0, 1.0]},
        {"controls": [[[0.0]], [[1.0]]]},
    ],
)
def test_items_refuse_a_wrong_shape(fields):
    base = {
        "score": [1.0, 2.0],
        "count": [2, 3],
        "category": ["a", "a"],
        "image": [1, 2],
    }
    with pytest.raises(ValueError, match=r"shape|length"):
        ps.Items(**(base | fields))


@pytest.mark.parametrize("quotas", [{}, {"a": 0}, {"a": 3, "b": -1}])
def test_quotas_must_be_non_empty_and_positive(quotas):
    items = _sample({"a": 3}, _noisy())
    with pytest.raises(ValueError, match="quota"):
        ps.category_weights(quotas, ps.RANKING_ITEMS)
    with pytest.raises(ValueError, match="quota"):
        ps.a_adj(items.take(np.flatnonzero(items.category == "z")), quotas)


def test_snr_refuses_a_non_positive_count():
    items = ps.Items(
        score=[1.0, 2.0, 3.0],
        count=[0, 3, 4],
        category=["a"] * 3,
        image=[1, 2, 3],
    )
    with pytest.raises(ValueError, match="count"):
        ps.snr(items)


def test_snr_of_an_exact_fit_has_a_zero_sd_and_no_ratio():
    count = [2, 3, 4, 5]
    items = ps.Items(
        score=np.log2(count),
        count=count,
        category=["a"] * 4,
        image=[1, 2, 3, 4],
    )
    assert ps.snr(items) == ps.Snr(snr=None, slope=1.0, sd=0.0)


def test_probes_refuse_a_non_positive_count():
    x, count, image = _embedded()
    count = count.copy()
    count[0] = 0
    with pytest.raises(ValueError, match="count"):
        ps.probe_scores(x, count, image)
    with pytest.raises(ValueError, match="count"):
        ps.cross_probe_scores(x, count, x)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_replicate_value_is_undefined(bad):
    defined = [float(v) for v in range(1980)]
    interval = ps.percentile_interval(defined + [bad] * 20)
    low, high = np.percentile(np.arange(1980.0), [2.5, 97.5])
    assert interval == ps.Interval(low=low, high=high, undefined=20)
    assert ps.percentile_interval(
        defined[:-1] + [bad] * 20 + [None]
    ) == ps.Interval(low=None, high=None, undefined=21)


_HEX = [hashlib.sha256(bytes([i])).hexdigest() for i in range(3)]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (([[0.1, 0.2]], [2, 3], [1, 2]), "1D"),
        (([0.1, 0.2], [[2, 3]], [1, 2]), "1D"),
        (([0.1, 0.2], [2, 3], [[1, 2]]), "1D"),
        (([], [], []), "empty"),
        (([0.1, 0.2], [2, 3, 4], [1, 2]), "length"),
        (([0.1, 0.2], [2, 3], [1, 2, 3]), "length"),
        (([0.1, np.nan], [2, 3], [1, 2]), "finite"),
        (([0.1, np.inf], [2, 3], [1, 2]), "finite"),
    ],
)
def test_told_support_checks_its_arrays(args, message):
    with pytest.raises(ValueError, match=message):
        ps.told_support(*args, 8.0, 0.5, 0.4)


@pytest.mark.parametrize(
    ("slope", "intercept"), [(np.nan, 0.5), (8.0, np.inf), (np.inf, 0.5)]
)
def test_told_support_refuses_a_non_finite_calibration(slope, intercept):
    with pytest.raises(ValueError, match="finite"):
        ps.told_support([0.1, 0.2], [2, 3], [1, 2], slope, intercept, 0.4)


def test_told_support_checks_one_image_on_the_projection_itself():
    with pytest.raises(ValueError, match="image"):
        ps.told_support([0.1, 0.2], [2, 3], [7, 7], 0.0, 0.5, 0.4)


@pytest.mark.parametrize(
    "image_ids",
    [
        ["4", "100"],
        [4, _HEX[0]],
        [4.0, 100.0],
        [True, False],
        [_HEX[0].upper(), _HEX[1]],
        ["0f", "a2"],
    ],
)
def test_told_support_takes_int_coco_ids_or_lowercase_hex_pixmo_ids(image_ids):
    with pytest.raises(ValueError, match="identifier"):
        ps.told_support([0.1, 0.2], [2, 3], image_ids, 8.0, 0.5, 0.4)


def test_told_support_accepts_both_identifier_forms():
    coco = ps.told_support([0.1, 0.2], [2, 3], [100, 4], 8.0, 0.5, 0.4)
    pixmo = ps.told_support([0.1, 0.2], [2, 3], _HEX[:2], 8.0, 0.5, 0.4)
    assert coco.constant_mae == pixmo.constant_mae == 3.5


def _expand(items, draws, r):
    times = dict(
        zip(draws.ids.tolist(), draws.multiplicities[r].tolist(), strict=True)
    )
    rows = np.repeat(
        np.arange(len(items.score)), [times[i] for i in items.image.tolist()]
    )
    return items.take(rows)


def test_a1m_replicates_expand_both_samples_with_one_full_manifest_draw():
    quotas = {"a": 1, "b": 2}
    ranking = _sample(quotas, _noisy(seed=12, slope=2.0))
    ranking = dataclasses.replace(
        ranking, image=np.arange(len(ranking.score)) * 10 + 5
    )
    boundary = _boundary(quotas, one=1.0, two=0.0)
    boundary = dataclasses.replace(
        boundary,
        score=np.random.default_rng(13).normal(size=len(boundary.score)),
        image=np.concatenate([ranking.image[:4], 1000 + np.arange(14)]),
    )
    manifest = np.concatenate([ranking.image, boundary.image, [1, 2, 3]])
    draws = ps.image_draws(manifest, replicates=40)
    assert len(draws.ids) == len(ranking.score) + 14 + 3
    values = ps.replicate_values(
        lambda r, b: ps.a1m(r, b, quotas), draws, ranking, boundary
    )
    expected = [
        ps.a1m(_expand(ranking, draws, r), _expand(boundary, draws, r), quotas)
        for r in range(40)
    ]
    assert any(v is not None for v in expected)
    assert values == expected


def test_a_adj_weights_categories_by_unequal_quotas():
    quotas = {"a": 2, "b": 5}
    items = _sample(quotas, lambda name, n, i: float(n) if name == "a" else 1.0)
    expected = (9 * 2 * 1.0 + 9 * 5 * 0.5) / (9 * 7)
    assert ps.a_adj(items, quotas) == pytest.approx(expected)


def test_a12_weights_categories_by_unequal_quotas():
    quotas = {"a": 2, "b": 5}
    a = _boundary({"a": 2}, one=1.0, two=0.0)
    b = _boundary({"b": 5}, one=0.0, two=1.0)
    items = ps.Items(
        score=np.concatenate([a.score, b.score]),
        count=np.concatenate([a.count, b.count]),
        category=np.concatenate([a.category, b.category]),
        image=np.concatenate([a.image, np.char.add("b", b.image)]),
    )
    assert ps.a12(items, quotas) == pytest.approx(5 / 7)


def test_a1m_weights_categories_by_unequal_quotas():
    quotas = {"a": 2, "b": 5}
    ranking = _sample(quotas, lambda name, n, i: float(n))
    boundary = _boundary(quotas, one=5.5, two=0.0)
    boundary = dataclasses.replace(
        boundary,
        score=np.where(
            (boundary.category == "b") & (boundary.count == 1),
            0.0,
            boundary.score,
        ),
    )
    expected = (12 * 2 * 5 / 9 + 12 * 5 * 1.0) / (12 * 7)
    assert ps.a1m(ranking, boundary, quotas) == pytest.approx(expected)


def _direct_multiplicities(n, replicates, seed):
    rng = np.random.default_rng(list(seed))
    return np.stack(
        [
            np.bincount(rng.integers(0, n, size=n), minlength=n)
            for _ in range(replicates)
        ]
    )


def test_image_draws_default_seed_is_the_phase4_seed():
    draws = ps.image_draws([30, 4, 100, 4, 7], replicates=25)

    np.testing.assert_array_equal(draws.ids, [4, 7, 30, 100])
    np.testing.assert_array_equal(
        draws.multiplicities, _direct_multiplicities(4, 25, (0, 4))
    )
    assert draws.multiplicities.dtype == np.int32


def test_image_draws_default_equals_an_explicit_phase4_seed():
    images = ["b1", "0f", "a2", "c3"]

    default = ps.image_draws(images, replicates=40)
    explicit = ps.image_draws(images, replicates=40, seed=ps.BOOTSTRAP_SEED)

    np.testing.assert_array_equal(default.ids, explicit.ids)
    np.testing.assert_array_equal(
        default.multiplicities, explicit.multiplicities
    )


def test_image_draws_uses_the_given_seed():
    draws = ps.image_draws(range(6), replicates=30, seed=(0, 5))

    np.testing.assert_array_equal(
        draws.multiplicities, _direct_multiplicities(6, 30, (0, 5))
    )
    assert not np.array_equal(
        draws.multiplicities, ps.image_draws(range(6), 30).multiplicities
    )


def test_percentile_interval_default_percentiles_are_2_5_and_97_5():
    values = [float(v) for v in range(1, 101)]

    interval = ps.percentile_interval(values)

    low, high = np.percentile(values, (2.5, 97.5))
    assert interval == ps.Interval(low=low, high=high, undefined=0)


def test_percentile_interval_default_cap_is_unchanged():
    defined = [float(v) for v in range(100)]

    assert ps.percentile_interval(defined + [None] * 20).low is not None
    assert ps.percentile_interval(defined + [None] * 21).low is None


def test_percentile_interval_uses_the_given_percentiles():
    values = [float(v) for v in range(1, 101)]

    interval = ps.percentile_interval(values, percentiles=(5.0, 95.0))

    low, high = np.percentile(values, (5.0, 95.0))
    assert interval == ps.Interval(low=low, high=high, undefined=0)


def _toy_embeddings():
    rng = np.random.default_rng(3)
    image_x = rng.normal(size=(4, 6))
    class_text_x = rng.normal(size=(4, 9, 6))
    return image_x, class_text_x


def _toy_probabilities(image_x, class_text_x, logit_scale):
    x = image_x / np.linalg.norm(image_x, axis=1, keepdims=True)
    t = class_text_x / np.linalg.norm(class_text_x, axis=2, keepdims=True)
    return special.softmax(logit_scale * np.einsum("md,mkd->mk", x, t), axis=1)


def test_zero_shot_expectation_is_unchanged():
    image_x, class_text_x = _toy_embeddings()

    expected = _toy_probabilities(image_x, class_text_x, 50.0) @ np.arange(
        2.0, 11.0
    )

    np.testing.assert_allclose(
        ps.zero_shot_expectation(image_x, class_text_x, 50.0),
        expected,
        rtol=1e-12,
    )


def test_zero_shot_log2_expectation_on_two_candidates_by_hand():
    # softmax([0, ln 3]) = (1/4, 3/4); E[log2 N] over N in (2, 4) is
    # 1/4 * 1 + 3/4 * 2 = 1.75.
    image_x = np.array([[1.0, 0.0]])
    class_text_x = np.array([[[0.0, 1.0], [0.5, math.sqrt(0.75)]]])

    s = ps.zero_shot_log2_expectation(
        image_x, class_text_x, math.log(3.0) / 0.5, counts=(2, 4)
    )

    np.testing.assert_allclose(s, [1.75], rtol=1e-12)


def test_zero_shot_log2_expectation_defaults_to_counts_2_to_10():
    image_x, class_text_x = _toy_embeddings()

    expected = _toy_probabilities(image_x, class_text_x, 50.0) @ np.log2(
        np.arange(2.0, 11.0)
    )

    np.testing.assert_allclose(
        ps.zero_shot_log2_expectation(image_x, class_text_x, 50.0),
        expected,
        rtol=1e-12,
    )


def test_zero_shot_log2_expectation_rejects_mismatched_counts():
    image_x, class_text_x = _toy_embeddings()

    with pytest.raises(ValueError, match="counts"):
        ps.zero_shot_log2_expectation(
            image_x, class_text_x, 50.0, counts=(2, 3)
        )
