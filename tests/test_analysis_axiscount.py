"""Tests for non-transductive axis calibrations, baselines and metrics."""

from collections.abc import Callable
import inspect
import itertools
import math

import numpy as np
import pytest

from clipfam.analysis import axiscount as ac
from clipfam.analysis import countbench

_DIM = 16
_SIGNAL = 0
_COUNTS = np.arange(2, 11)
_LOGIT_SCALE = 14.285
_SLOPE = 1.7
_INTERCEPT = 0.3
_RUNGS = ("text", "synthetic", "pool", "kshot")
_SIGMA_RUNGS = ("text", "synthetic", "kshot")

type Method = Callable[[np.ndarray], np.ndarray]


def _unit(x: np.ndarray) -> np.ndarray:
    return np.asarray(
        x / np.linalg.norm(x, axis=-1, keepdims=True), dtype=np.float64
    )


def _axis(index: int) -> np.ndarray:
    return np.eye(_DIM)[index]


def _planted_projections(n: np.ndarray) -> np.ndarray:
    return np.asarray((np.log2(n) - _INTERCEPT) / _SLOPE, dtype=np.float64)


def _images(
    rng: np.random.Generator, n: np.ndarray, *, noise: float = 0.3
) -> np.ndarray:
    centered = np.log2(n) - np.log2(_COUNTS).mean()
    x = noise * rng.normal(size=(len(n), _DIM)) + 2.0 * _axis(_DIM - 1)
    x += np.outer(centered, _axis(_SIGNAL))
    return _unit(x)


def _pool(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = np.repeat(_COUNTS, 20)
    return _images(rng, n), n


class _Setup:
    def __init__(self, seed: int = 0, size: int = 72) -> None:
        rng = np.random.default_rng(seed)
        self.n = rng.choice(_COUNTS, size=size)
        self.image_x = _images(rng, self.n)
        self.single_x = rng.normal(size=(size, len(_COUNTS), _DIM))
        self.texts_x = rng.normal(size=(size, len(_COUNTS), 10, _DIM))
        self.ensemble_x = ac.ensemble_class_embeddings(self.texts_x)
        self.direction = _axis(_SIGNAL)
        self.pool_x, self.pool_n = _pool(seed + 1)
        pool_texts = rng.normal(size=(len(self.pool_n), len(_COUNTS), _DIM))
        self.pool_base = ac.zero_shot_scores(self.pool_x, pool_texts)
        pool_p = ac.projections(self.pool_x, self.direction)
        draw = ac.kshot_draws(
            self.pool_n, 4, counts=_COUNTS, n_draws=1, seed=0
        )[0]
        caption_n = np.tile(_COUNTS, 8)
        self.calibrations = {
            "text": ac.text_calibration(
                _planted_projections(caption_n), caption_n
            ),
            "synthetic": ac.synthetic_calibration(pool_p, self.pool_n),
            "pool": ac.pool_calibration(pool_p),
            "kshot": ac.kshot_calibration(pool_p, self.pool_n, draw),
        }
        self.draw = draw
        self.prior = np.linspace(1.0, 2.0, len(_COUNTS))

    def base(self, idx: np.ndarray) -> np.ndarray:
        return ac.zero_shot_scores(self.image_x[idx], self.ensemble_x[idx])

    def log2_counts(self, rung: str, idx: np.ndarray) -> np.ndarray:
        p = ac.projections(self.image_x[idx], self.direction)
        return self.calibrations[rung].log2_counts(p)


def _non_transductive(setup: _Setup) -> dict[str, Method]:
    methods: dict[str, Method] = {
        "zs_single": lambda idx: ac.zero_shot_scores(
            setup.image_x[idx], setup.single_x[idx]
        ),
        "zs_ensemble": setup.base,
        "zs_pool_debiased": lambda idx: ac.pool_debiased_scores(
            setup.base(idx),
            ac.pool_column_means(setup.pool_base, _COUNTS, _COUNTS),
        ),
        "kshot_probe": lambda idx: ac.ridge_probe_scores(
            setup.pool_x[setup.draw],
            setup.pool_n[setup.draw],
            setup.image_x[idx],
            _COUNTS,
        ),
        "logistic_probe": lambda idx: ac.logistic_probe_scores(
            setup.pool_x, setup.pool_n, setup.image_x[idx], _COUNTS
        ),
        "zs_prior": lambda idx: ac.zs_prior_scores(
            setup.base(idx), _LOGIT_SCALE, setup.prior
        ),
    }
    for rung in _RUNGS:
        cal = setup.calibrations[rung]

        def _axis_only(idx: np.ndarray, rung: str = rung) -> np.ndarray:
            return ac.axis_only_scores(setup.log2_counts(rung, idx), _COUNTS)

        def _fused(idx: np.ndarray, rung: str = rung) -> np.ndarray:
            return ac.axiscount_nt_scores(
                setup.base(idx), setup.log2_counts(rung, idx), _COUNTS
            )

        methods[f"axis_only_{rung}"] = _axis_only
        methods[f"axiscount_nt_{rung}"] = _fused
        if cal.sigma is not None:
            sigma = cal.sigma

            def _axis_prior(
                idx: np.ndarray, rung: str = rung, sigma: float = sigma
            ) -> np.ndarray:
                return ac.axis_prior_scores(
                    setup.log2_counts(rung, idx), sigma, _COUNTS, setup.prior
                )

            def _poe_prior(
                idx: np.ndarray, rung: str = rung, sigma: float = sigma
            ) -> np.ndarray:
                return ac.poe_prior_scores(
                    setup.base(idx),
                    setup.log2_counts(rung, idx),
                    sigma,
                    _COUNTS,
                    _LOGIT_SCALE,
                    setup.prior,
                )

            methods[f"axis_prior_{rung}"] = _axis_prior
            methods[f"poe_prior_{rung}"] = _poe_prior
    return methods


def _transductive(setup: _Setup) -> dict[str, Method]:
    return {
        "axiscount_transductive": lambda idx: ac.axiscount_transductive_scores(
            setup.base(idx),
            ac.projections(setup.image_x[idx], setup.direction),
            _COUNTS,
        ),
        "zs_prior_matched": lambda idx: ac.prior_matched_scores(
            setup.base(idx), _LOGIT_SCALE
        ),
        "zs_column_z": lambda idx: ac.column_z_scores(setup.base(idx)),
    }


_NON_TRANSDUCTIVE_KEYS = [
    "zs_single",
    "zs_ensemble",
    "zs_pool_debiased",
    "kshot_probe",
    "logistic_probe",
    "zs_prior",
    *(
        f"{kind}_{rung}"
        for kind in ("axis_only", "axiscount_nt")
        for rung in _RUNGS
    ),
    *(
        f"{kind}_{rung}"
        for kind in ("axis_prior", "poe_prior")
        for rung in _SIGMA_RUNGS
    ),
]
_TRANSDUCTIVE_KEYS = [
    "axiscount_transductive",
    "zs_prior_matched",
    "zs_column_z",
]


def test_log2_design_moments_match_counts_two_to_ten() -> None:
    log_grid = np.log2(np.arange(2, 11))
    assert pytest.approx(float(log_grid.mean()), abs=1e-9) == ac.MEAN_Y
    assert pytest.approx(float(log_grid.std()), abs=1e-9) == ac.SD_Y


def test_method_constants_match_the_memo() -> None:
    np.testing.assert_allclose(ac.RIDGE_ALPHAS, np.logspace(-4, 4, 9))
    np.testing.assert_allclose(ac.LOGISTIC_CS, np.logspace(-2, 2, 5))
    assert ac.LOGISTIC_FOLDS == 5
    assert ac.LOGISTIC_MAX_ITER == 2000
    assert ac.PRIOR_MATCH_ITERATIONS == 50
    assert ac.THINNING_SUBSAMPLES == 200
    assert (
        ac.STREAM_BOOTSTRAP,
        ac.STREAM_KSHOT,
        ac.STREAM_PERMUTATION,
        ac.STREAM_THINNING,
    ) == (4, 5, 6, 7)


def test_decision_constants_are_not_defined_here() -> None:
    for name in ("KSHOT", "KSHOT_DRAWS", "BOOTSTRAP", "LEVEL", "NULL_SAMPLES"):
        assert not hasattr(ac, name)
    for name in ("PRIMARY_ALPHA", "ALPHA_GRID"):
        assert name not in vars(ac)
    alpha = inspect.signature(ac.axiscount_nt_scores).parameters["alpha"]
    assert alpha.default == countbench.PRIMARY_ALPHA


@pytest.mark.parametrize(
    ("function", "parameter"),
    [
        ("kshot_draws", "n_draws"),
        ("kshot_draws", "seed"),
        ("paired_bootstrap", "n_resamples"),
        ("paired_bootstrap", "level"),
        ("paired_bootstrap", "seed"),
        ("permuted_projection_null", "n_samples"),
        ("permuted_projection_null", "seed"),
        ("thinning_masks", "seed"),
    ],
)
def test_run_constants_are_required_keywords(
    function: str, parameter: str
) -> None:
    signature = inspect.signature(getattr(ac, function))
    param = signature.parameters[parameter]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty


def test_rungs_are_the_memo_ladder_and_pool_has_no_sigma() -> None:
    assert ac.RUNGS == _RUNGS
    setup = _Setup()
    assert {
        rung
        for rung, cal in setup.calibrations.items()
        if cal.sigma is not None
    } == set(_SIGMA_RUNGS)


def test_method_names_flag_the_transductive_tier() -> None:
    assert (
        frozenset({"axiscount_transductive", "zs_prior_matched", "zs_column_z"})
        == ac.TRANSDUCTIVE_METHODS
    )
    assert not ac.TRANSDUCTIVE_METHODS & ac.NON_TRANSDUCTIVE_METHODS
    assert {
        "zs_single",
        "zs_ensemble",
        "zs_pool_debiased",
        "axis_only",
        "axiscount_nt",
        "kshot_probe",
        "logistic_probe",
        "zs_prior",
        "axis_prior",
        "poe_prior",
    } == ac.NON_TRANSDUCTIVE_METHODS


def test_projections_use_unit_rows_and_unit_direction() -> None:
    x = np.array([[3.0, 4.0], [0.0, 2.0]])
    np.testing.assert_allclose(
        ac.projections(x, np.array([0.0, 5.0])), [0.8, 1.0]
    )


@pytest.mark.parametrize("rung", ["text", "synthetic"])
def test_labeled_calibrations_recover_a_planted_slope(rung: str) -> None:
    n = np.tile(_COUNTS, 12)
    fit = getattr(ac, f"{rung}_calibration")
    cal = fit(_planted_projections(n), n)
    assert cal.rung == rung
    assert cal.slope == pytest.approx(_SLOPE)
    assert cal.intercept == pytest.approx(_INTERCEPT)
    assert cal.sigma == pytest.approx(0.0, abs=1e-9)


def test_labeled_calibration_sigma_is_the_residual_spread() -> None:
    rng = np.random.default_rng(3)
    n = np.tile(_COUNTS, 50)
    p = _planted_projections(n) + 0.2 * rng.normal(size=len(n))
    cal = ac.synthetic_calibration(p, n)
    design = np.column_stack([p, np.ones_like(p)])
    coef, *_ = np.linalg.lstsq(design, np.log2(n), rcond=None)
    residuals = np.log2(n) - design @ coef
    assert (cal.slope, cal.intercept) == pytest.approx(tuple(coef))
    assert cal.sigma == pytest.approx(float(np.std(residuals)))
    assert cal.sigma > 0.0


def test_pool_calibration_recovers_a_planted_slope_from_moments() -> None:
    n = np.repeat(_COUNTS, 6)
    cal = ac.pool_calibration(_planted_projections(n))
    assert cal.rung == "pool"
    assert cal.slope == pytest.approx(_SLOPE)
    assert cal.intercept == pytest.approx(_INTERCEPT)
    assert cal.sigma is None
    np.testing.assert_allclose(
        cal.log2_counts(_planted_projections(_COUNTS)), np.log2(_COUNTS)
    )


def test_kshot_calibration_recovers_a_planted_slope() -> None:
    pool_n = np.repeat(_COUNTS, 30)
    draws = ac.kshot_draws(pool_n, 4, counts=_COUNTS, n_draws=3, seed=0)
    for draw in draws:
        cal = ac.kshot_calibration(_planted_projections(pool_n), pool_n, draw)
        assert cal.rung == "kshot"
        assert cal.slope == pytest.approx(_SLOPE)
        assert cal.intercept == pytest.approx(_INTERCEPT)


def test_calibrations_reject_degenerate_projections() -> None:
    n = np.tile(_COUNTS, 2)
    with pytest.raises(ValueError, match="projections"):
        ac.text_calibration(np.ones(len(n)), n)
    with pytest.raises(ValueError, match="projections"):
        ac.pool_calibration(np.ones(5))
    with pytest.raises(ValueError, match="length"):
        ac.synthetic_calibration(np.arange(3.0), n)


def test_kshot_draws_take_k_per_count_without_replacement() -> None:
    pool_n = np.repeat(_COUNTS, [5, 6, 7, 8, 9, 10, 11, 12, 13])
    draws = ac.kshot_draws(pool_n, 4, counts=_COUNTS, n_draws=50, seed=7)
    assert draws.shape == (50, 4 * len(_COUNTS))
    for draw in draws:
        assert len(np.unique(draw)) == len(draw)
        values, sizes = np.unique(pool_n[draw], return_counts=True)
        np.testing.assert_array_equal(values, _COUNTS)
        assert np.all(sizes == 4)
    assert len({tuple(d) for d in draws}) > 1


def test_kshot_draws_are_reproducible_from_the_seed() -> None:
    pool_n = np.repeat(_COUNTS, 10)
    first = ac.kshot_draws(pool_n, 2, counts=_COUNTS, n_draws=5, seed=1)
    again = ac.kshot_draws(pool_n, 2, counts=_COUNTS, n_draws=5, seed=1)
    other = ac.kshot_draws(pool_n, 2, counts=_COUNTS, n_draws=5, seed=2)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_kshot_draws_need_k_items_for_every_count() -> None:
    pool_n = np.repeat(_COUNTS, 3)
    with pytest.raises(ValueError, match="fewer than"):
        ac.kshot_draws(pool_n, 4, counts=_COUNTS, n_draws=1, seed=0)


def test_ensemble_class_embedding_is_the_renormalized_unit_mean() -> None:
    texts = np.array([[[2.0, 0.0], [0.0, 3.0]]])
    np.testing.assert_allclose(
        ac.ensemble_class_embeddings(texts), [[math.sqrt(0.5)] * 2]
    )


def test_zero_shot_scores_are_cosines_per_item_and_count() -> None:
    image_x = np.array([[2.0, 0.0], [0.0, 1.0]])
    class_x = np.array([[[1.0, 1.0], [3.0, 0.0]], [[1.0, 0.0], [0.0, 4.0]]])
    np.testing.assert_allclose(
        ac.zero_shot_scores(image_x, class_x),
        [[math.sqrt(0.5), 1.0], [0.0, 1.0]],
    )


def test_axis_only_scores_are_negative_squared_log2_distance() -> None:
    scores = ac.axis_only_scores(np.array([1.0, 2.0]), np.array([2, 4]))
    np.testing.assert_allclose(scores, [[0.0, -1.0], [-1.0, 0.0]])


def test_axiscount_nt_fuses_row_zscores_with_alpha() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5, len(_COUNTS)))
    log2_counts = rng.uniform(1.0, 3.3, size=5)
    axis = ac.axis_only_scores(log2_counts, _COUNTS)
    expected = 0.25 * countbench._row_zscore(
        base
    ) + 0.75 * countbench._row_zscore(axis)
    np.testing.assert_allclose(
        ac.axiscount_nt_scores(base, log2_counts, _COUNTS, alpha=0.75),
        expected,
    )


def test_pool_column_means_use_the_mean_rule_for_count_one() -> None:
    pool_base = np.tile(np.arange(9.0), (4, 1))
    pool_base[0] += 4.0
    means = ac.pool_column_means(pool_base, _COUNTS, np.arange(1, 11))
    np.testing.assert_allclose(means[1:], np.arange(9.0) + 1.0)
    assert means[0] == pytest.approx(5.0)
    np.testing.assert_allclose(
        ac.pool_column_means(pool_base, _COUNTS, _COUNTS),
        np.arange(9.0) + 1.0,
    )
    with pytest.raises(ValueError, match="pool"):
        ac.pool_column_means(pool_base, _COUNTS, np.arange(2, 12))


def test_pool_debiased_scores_subtract_the_pool_means() -> None:
    base = np.array([[1.0, 2.0], [3.0, 5.0]])
    np.testing.assert_allclose(
        ac.pool_debiased_scores(base, np.array([1.0, 3.0])),
        [[0.0, -1.0], [2.0, 2.0]],
    )


def test_ridge_probe_predicts_the_nearest_count_in_log2() -> None:
    train_x, train_n = _pool(4)
    rng = np.random.default_rng(5)
    test_n = rng.choice(_COUNTS, size=90)
    test_x = _images(rng, test_n, noise=0.02)
    train_x = _images(np.random.default_rng(6), train_n, noise=0.02)
    pred = ac.predict(
        ac.ridge_probe_scores(train_x, train_n, test_x, _COUNTS), _COUNTS
    )
    assert np.mean(pred == test_n) >= 0.9


def test_logistic_probe_cannot_predict_classes_absent_from_the_pool() -> None:
    rng = np.random.default_rng(8)
    train_n = np.repeat(np.arange(2, 6), 20)
    train_x = _images(rng, train_n)
    test_x = _images(rng, np.repeat(_COUNTS, 3))
    scores = ac.logistic_probe_scores(train_x, train_n, test_x, _COUNTS)
    assert np.all(np.isneginf(scores[:, 4:]))
    assert np.all(np.isfinite(scores[:, :4]))
    assert set(ac.predict(scores, _COUNTS)) <= {2, 3, 4, 5}


def test_prior_matching_uses_the_given_logit_scale_and_balances() -> None:
    rng = np.random.default_rng(9)
    base = 0.02 * rng.normal(size=(400, len(_COUNTS)))
    base[:, 0] += 0.03
    scores = ac.prior_matched_scores(base, _LOGIT_SCALE)
    bias = scores - _LOGIT_SCALE * base
    np.testing.assert_allclose(bias, np.tile(bias[0], (len(base), 1)))
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        probs.mean(axis=0), 1.0 / len(_COUNTS), atol=1e-3
    )


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf])
def test_logit_scale_must_be_positive_and_finite(scale: float) -> None:
    base = np.zeros((2, 3))
    prior = np.ones(3)
    with pytest.raises(ValueError, match="logit_scale"):
        ac.prior_matched_scores(base, scale)
    with pytest.raises(ValueError, match="logit_scale"):
        ac.zs_prior_scores(base, scale, prior)


def test_column_z_scores_standardize_each_column_over_items() -> None:
    base = np.array([[1.0, 5.0], [3.0, 5.0]])
    np.testing.assert_allclose(
        ac.column_z_scores(base), [[-1.0, 0.0], [1.0, 0.0]]
    )


def test_prior_aware_scores_add_log_prior_once() -> None:
    base = np.array([[0.1, 0.3]])
    counts = np.array([2, 4])
    prior = np.array([3.0, 1.0])
    log_pi = np.log([0.75, 0.25])
    np.testing.assert_allclose(
        ac.zs_prior_scores(base, 10.0, prior), 10.0 * base + log_pi
    )
    axis = -((1.5 - np.log2(counts)[None, :]) ** 2) / (2 * 0.5**2)
    np.testing.assert_allclose(
        ac.axis_prior_scores(np.array([1.5]), 0.5, counts, prior),
        axis + log_pi,
    )
    np.testing.assert_allclose(
        ac.poe_prior_scores(base, np.array([1.5]), 0.5, counts, 10.0, prior),
        10.0 * base + axis + log_pi,
    )


def test_zero_prior_mass_gives_negative_infinity_without_warning() -> None:
    scores = ac.zs_prior_scores(np.zeros((1, 2)), 1.0, np.array([1.0, 0.0]))
    assert np.isneginf(scores[0, 1])


def test_argmax_ties_go_to_the_first_index() -> None:
    scores = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0]])
    np.testing.assert_array_equal(
        ac.predict(scores, np.array([2, 3, 4])), [2, 3]
    )


def test_counting_metrics_on_known_predictions() -> None:
    pred = np.array([2, 3, 5, 5])
    n = np.array([2, 2, 5, 4])
    metrics = ac.counting_metrics(pred, n)
    assert metrics.top1 == pytest.approx(0.5)
    assert metrics.mae == pytest.approx(0.5)
    assert metrics.per_count_mae == {2: 0.5, 4: 1.0, 5: 0.0}
    assert metrics.macro_mae == pytest.approx(0.5)
    assert metrics.spearman is not None
    assert metrics.spearman > 0.0


def test_counting_metrics_spearman_is_none_for_constant_predictions() -> None:
    metrics = ac.counting_metrics(np.array([3, 3]), np.array([2, 4]))
    assert metrics.spearman is None


def test_prior_weighted_mae_weights_per_count_errors() -> None:
    pred = np.array([2, 3, 5, 5])
    n = np.array([2, 2, 5, 4])
    counts = np.array([2, 4, 5])
    value = ac.prior_weighted_mae(pred, n, np.array([2.0, 1.0, 1.0]), counts)
    assert value == pytest.approx(0.5 * 0.5 + 0.25 * 1.0)
    missing = ac.prior_weighted_mae(
        pred, n, np.array([1.0, 1.0, 1.0, 1.0]), np.array([2, 3, 4, 5])
    )
    assert math.isnan(missing)


def test_per_count_and_prior_weighted_mae_accept_kshot_draws() -> None:
    n = np.array([2, 2, 4, 5])
    preds = np.array([[2, 3, 5, 5], [3, 3, 4, 2]])
    assert ac.per_count_mae(preds, n) == pytest.approx(
        {2: 0.75, 4: 0.5, 5: 1.5}
    )
    value = ac.prior_weighted_mae(
        preds, n, np.array([2.0, 1.0, 1.0]), np.array([2, 4, 5])
    )
    assert value == pytest.approx(0.5 * 0.75 + 0.25 * 0.5 + 0.25 * 1.5)


def test_shift_priors_follow_the_memo() -> None:
    priors = ac.shift_priors()
    assert set(priors) == {"uniform", "small_heavy", "large_heavy", "tally"}
    np.testing.assert_array_equal(ac.PRIOR_SHIFT_COUNTS, _COUNTS)
    np.testing.assert_allclose(priors["uniform"], np.full(9, 1.0 / 9))
    small = _COUNTS.astype(float) ** -2
    np.testing.assert_allclose(priors["small_heavy"], small / small.sum())
    large = _COUNTS.astype(float) ** 2
    np.testing.assert_allclose(priors["large_heavy"], large / large.sum())
    tally = np.array([5636, 2034, 1101, 435, 319, 152, 145, 84, 48.0])
    np.testing.assert_allclose(priors["tally"], tally / tally.sum())


def test_thinning_keeps_items_with_the_prescribed_probability() -> None:
    n = np.repeat(_COUNTS, [10, 20, 30, 40, 50, 60, 70, 80, 90])
    uniform = np.full(9, 1.0 / 9)
    masks = ac.thinning_masks(
        n, uniform, _COUNTS, n_subsamples=ac.THINNING_SUBSAMPLES, seed=0
    )
    assert masks.shape == (ac.THINNING_SUBSAMPLES, len(n))
    assert np.all(masks[:, n == 2])
    rate = masks[:, n == 10].mean()
    assert rate == pytest.approx(10 / 90, abs=0.01)
    again = ac.thinning_masks(n, uniform, _COUNTS, n_subsamples=200, seed=0)
    np.testing.assert_array_equal(masks, again)


def test_thinned_metrics_average_over_subsamples() -> None:
    n = np.repeat(_COUNTS, 5)
    masks = ac.thinning_masks(
        n, ac.shift_priors()["small_heavy"], _COUNTS, n_subsamples=20, seed=1
    )
    perfect = ac.thinned_metrics(lambda idx: n[idx], n, masks)
    assert (perfect.top1, perfect.mae, perfect.n_subsamples) == (1.0, 0.0, 20)
    constant = ac.thinned_metrics(lambda idx: np.full(len(idx), 2), n, masks)
    expected = np.mean([np.mean(np.abs(2 - n[m])) for m in masks])
    assert constant.mae == pytest.approx(float(expected))


def test_a_fixed_method_is_scored_on_the_masks_through_a_slice() -> None:
    rng = np.random.default_rng(6)
    n = np.repeat(_COUNTS, 6)
    pred = rng.choice(_COUNTS, size=len(n))
    masks = ac.thinning_masks(
        n, ac.shift_priors()["tally"], _COUNTS, n_subsamples=15, seed=2
    )
    metrics = ac.thinned_metrics(lambda idx: pred[idx], n, masks)
    expected = np.mean([np.mean(np.abs(pred[m] - n[m])) for m in masks])
    assert metrics.mae == pytest.approx(float(expected))


def _thinned_case() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(7)
    n = np.repeat(_COUNTS, 6)
    ids = np.arange(len(n)) // 3
    base = rng.normal(size=(len(n), len(_COUNTS)))
    masks = ac.thinning_masks(
        n, ac.shift_priors()["small_heavy"], _COUNTS, n_subsamples=12, seed=3
    )
    return n, ids, base, masks


@pytest.mark.parametrize("metric", ["mae", "top1"])
def test_thinned_paired_bootstrap_pools_item_differences(metric: str) -> None:
    n, ids, base, masks = _thinned_case()
    pred_b = ac.predict(base, _COUNTS)

    def predict_a(idx: np.ndarray) -> np.ndarray:
        return ac.predict(ac.column_z_scores(base[idx]), _COUNTS)

    interval = ac.thinned_paired_bootstrap(
        predict_a,
        lambda idx: pred_b[idx],
        n,
        ids,
        masks,
        metric=metric,
        n_resamples=300,
        level=0.95,
        seed=1,
    )
    per_item = ac.absolute_errors if metric == "mae" else ac.hits
    kept = [np.flatnonzero(m) for m in masks]
    pooled_a = np.concatenate([per_item(predict_a(k), n[k]) for k in kept])
    pooled_b = np.concatenate([per_item(pred_b[k], n[k]) for k in kept])
    pooled_ids = np.concatenate([ids[k] for k in kept])
    expected = ac.paired_bootstrap(
        pooled_a,
        pooled_b,
        pooled_ids,
        n_resamples=300,
        level=0.95,
        seed=1,
    )
    assert interval == expected
    assert interval.difference == pytest.approx(
        float(np.mean(pooled_a - pooled_b))
    )


def test_thinned_paired_bootstrap_rejects_an_unknown_metric() -> None:
    n, ids, base, masks = _thinned_case()
    pred = ac.predict(base, _COUNTS)
    with pytest.raises(ValueError, match="metric"):
        ac.thinned_paired_bootstrap(
            lambda idx: pred[idx],
            lambda idx: pred[idx],
            n,
            ids,
            masks,
            metric="rmse",
            n_resamples=10,
            level=0.95,
            seed=0,
        )


def test_permuted_projection_null_is_reproducible_and_keeps_images() -> None:
    rng = np.random.default_rng(2)
    n = rng.choice(_COUNTS, size=40)
    base = rng.normal(size=(40, len(_COUNTS)))
    log2_counts = np.log2(n).astype(float)
    ids = np.arange(40)
    first = ac.permuted_projection_null(
        base, log2_counts, n, _COUNTS, ids, n_samples=200, seed=0
    )
    again = ac.permuted_projection_null(
        base, log2_counts, n, _COUNTS, ids, n_samples=200, seed=0
    )
    assert first == again
    assert len(first.maes) == 200
    assert first.mae_q05 == pytest.approx(float(np.percentile(first.maes, 5)))
    observed = ac.counting_metrics(
        ac.predict(ac.axiscount_nt_scores(base, log2_counts, _COUNTS), _COUNTS),
        n,
    ).mae
    assert observed < first.mae_q05


def test_permuted_projection_null_permutes_images_not_items() -> None:
    rng = np.random.default_rng(3)
    ids = np.repeat(np.array(["a", "b", "c"]), 4)
    n = rng.choice(_COUNTS, size=12)
    base = rng.normal(size=(12, len(_COUNTS)))
    per_image = np.array([1.0, 2.0, 3.2])
    null = ac.permuted_projection_null(
        base,
        np.repeat(per_image, 4),
        n,
        _COUNTS,
        ids,
        n_samples=200,
        seed=0,
    )
    allowed = set()
    for order in itertools.permutations(range(3)):
        shuffled = np.repeat(per_image[list(order)], 4)
        scores = ac.axiscount_nt_scores(base, shuffled, _COUNTS)
        pred = ac.predict(scores, _COUNTS)
        allowed.add(round(float(np.mean(np.abs(pred - n))), 12))
    assert {round(mae, 12) for mae in null.maes} <= allowed


def test_permuted_projection_null_averages_kshot_draws() -> None:
    rng = np.random.default_rng(5)
    ids = np.repeat(np.arange(20), 2)
    n = rng.choice(_COUNTS, size=40)
    base = rng.normal(size=(40, len(_COUNTS)))
    rows = np.repeat(rng.uniform(1.0, 3.3, size=(2, 20)), 2, axis=1)

    def null(log2_counts: np.ndarray) -> ac.PermutationNull:
        return ac.permuted_projection_null(
            base, log2_counts, n, _COUNTS, ids, n_samples=100, seed=4
        )

    assert null(rows[:1]) == null(rows[0])
    both = null(rows)
    np.testing.assert_allclose(
        both.maes,
        (np.array(null(rows[0]).maes) + np.array(null(rows[1]).maes)) / 2,
    )
    assert both.mae_q05 == pytest.approx(float(np.percentile(both.maes, 5)))


def test_item_errors_average_over_kshot_draws() -> None:
    n = np.array([2, 4])
    preds = np.array([[2, 5], [4, 4]])
    np.testing.assert_allclose(ac.absolute_errors(preds, n), [1.0, 0.5])
    np.testing.assert_allclose(ac.hits(preds, n), [0.5, 0.5])
    np.testing.assert_allclose(ac.absolute_errors(preds[0], n), [0.0, 1.0])


def test_paired_bootstrap_of_a_constant_difference_is_degenerate() -> None:
    a = np.array([1.0, 2.0, 3.0])
    interval = ac.paired_bootstrap(
        a, a - 0.5, np.arange(3), n_resamples=100, level=0.95, seed=0
    )
    assert interval.difference == pytest.approx(0.5)
    assert interval.lower == pytest.approx(0.5)
    assert interval.upper == pytest.approx(0.5)


def test_paired_bootstrap_resamples_images_not_items() -> None:
    a = np.array([0.0, 1.0, 5.0, 2.0])
    b = np.zeros(4)
    shared = ac.paired_bootstrap(
        a, b, np.array(["x"] * 4), n_resamples=200, level=0.95, seed=0
    )
    assert (shared.lower, shared.upper) == pytest.approx((2.0, 2.0))
    separate = ac.paired_bootstrap(
        a,
        b,
        np.array(["w", "x", "y", "z"]),
        n_resamples=200,
        level=0.95,
        seed=0,
    )
    assert separate.lower < 2.0 < separate.upper


def test_paired_bootstrap_is_reproducible_and_uses_the_level() -> None:
    rng = np.random.default_rng(4)
    a = rng.normal(size=60)
    b = rng.normal(size=60)
    ids = np.repeat(np.arange(30), 2)
    narrow = ac.paired_bootstrap(a, b, ids, n_resamples=500, level=0.5, seed=3)
    wide = ac.paired_bootstrap(a, b, ids, n_resamples=500, level=0.99, seed=3)
    again = ac.paired_bootstrap(a, b, ids, n_resamples=500, level=0.5, seed=3)
    assert narrow == again
    assert wide.lower < narrow.lower < narrow.upper < wide.upper
    assert narrow.difference == pytest.approx(float(np.mean(a - b)))


def test_r2_equals_the_committed_transductive_form_on_the_test_pool() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(size=(50, len(_COUNTS)))
    p = rng.normal(size=50)
    log2_counts = ac.pool_calibration(p).log2_counts(p)
    np.testing.assert_allclose(
        ac.axiscount_nt_scores(base, log2_counts, _COUNTS),
        ac.axiscount_transductive_scores(base, p, _COUNTS),
        atol=1e-8,
    )


def test_transductive_scores_reproduce_axis_counting_eval() -> None:
    setup = _Setup(seed=12)
    evaluation = ac.axiscount_transductive_eval(
        setup.image_x,
        setup.ensemble_x,
        setup.n,
        setup.direction,
        _LOGIT_SCALE,
        counts=_COUNTS,
    )
    idx = np.arange(len(setup.n))
    pred = ac.predict(
        _transductive(setup)["axiscount_transductive"](idx), _COUNTS
    )
    metrics = ac.counting_metrics(pred, setup.n)
    assert evaluation.rerank_log.top1 == pytest.approx(metrics.top1)
    assert evaluation.rerank_log.mae == pytest.approx(metrics.mae)


@pytest.mark.parametrize("name", _NON_TRANSDUCTIVE_KEYS)
def test_non_transductive_predictions_are_subset_invariant(name: str) -> None:
    setup = _Setup()
    method = _non_transductive(setup)[name]
    full = method(np.arange(len(setup.n)))
    subset = np.flatnonzero(setup.n <= 4)
    np.testing.assert_allclose(method(subset), full[subset])
    np.testing.assert_array_equal(
        ac.predict(method(subset), _COUNTS), ac.predict(full, _COUNTS)[subset]
    )


@pytest.mark.parametrize("name", _TRANSDUCTIVE_KEYS)
def test_transductive_predictions_depend_on_the_subset(name: str) -> None:
    setup = _Setup()
    method = _transductive(setup)[name]
    full = ac.predict(method(np.arange(len(setup.n))), _COUNTS)
    subset = np.flatnonzero(setup.n <= 4)
    assert not np.array_equal(ac.predict(method(subset), _COUNTS), full[subset])


def _interval(upper: float) -> ac.PairedInterval:
    return ac.PairedInterval(
        difference=upper - 0.1, lower=upper - 0.2, upper=upper
    )


def _maes(upper: float = -0.1) -> dict[str, ac.PairedInterval]:
    return {
        "zs_single": _interval(upper),
        "zs_ensemble": _interval(upper),
        "zs_pool_debiased": _interval(upper),
    }


def test_p2_flags_pass_on_a_constructed_good_case() -> None:
    flags = ac.p2_flags(
        "text",
        mae=1.0,
        mae_differences=_maes(),
        top1_difference=_interval(0.05),
        perm_mae_q05=1.5,
    )
    assert (flags.c1, flags.c2, flags.c3, flags.passed) == (
        True,
        True,
        True,
        True,
    )


def test_p2_c1_fails_when_any_required_interval_reaches_zero() -> None:
    maes = _maes()
    maes["zs_single"] = _interval(0.0)
    flags = ac.p2_flags(
        "kshot",
        mae=1.0,
        mae_differences=maes,
        top1_difference=_interval(0.05),
        perm_mae_q05=1.5,
    )
    assert not flags.c1
    assert not flags.passed


def test_p2_c1_requires_b4_only_for_the_pool_rung() -> None:
    maes = _maes()
    maes["zs_pool_debiased"] = _interval(0.3)
    kwargs = {
        "mae": 1.0,
        "top1_difference": _interval(0.05),
        "perm_mae_q05": 1.5,
    }
    assert ac.p2_flags("synthetic", mae_differences=maes, **kwargs).c1
    assert not ac.p2_flags("pool", mae_differences=maes, **kwargs).c1
    del maes["zs_pool_debiased"]
    with pytest.raises(ValueError, match="zs_pool_debiased"):
        ac.p2_flags("pool", mae_differences=maes, **kwargs)
    with pytest.raises(ValueError, match="rung"):
        ac.p2_flags("other", mae_differences=_maes(), **kwargs)


@pytest.mark.parametrize(
    ("mae", "q05", "expected"),
    [(1.0, 1.5, True), (1.5, 1.5, False), (1.0, math.nan, False)],
)
def test_p2_c2_compares_mae_with_the_permutation_quantile(
    mae: float, q05: float, expected: bool
) -> None:
    flags = ac.p2_flags(
        "text",
        mae=mae,
        mae_differences=_maes(),
        top1_difference=_interval(0.05),
        perm_mae_q05=q05,
    )
    assert flags.c2 is expected


@pytest.mark.parametrize(
    ("upper", "expected"),
    [(0.0, True), (0.01, True), (-0.01, False), (math.nan, False)],
)
def test_p2_c3_needs_top1_not_significantly_worse(
    upper: float, expected: bool
) -> None:
    flags = ac.p2_flags(
        "text",
        mae=1.0,
        mae_differences=_maes(),
        top1_difference=_interval(upper),
        perm_mae_q05=1.5,
    )
    assert flags.c3 is expected


def test_p2_c1_fails_on_an_undefined_interval() -> None:
    flags = ac.p2_flags(
        "text",
        mae=1.0,
        mae_differences=_maes(math.nan),
        top1_difference=_interval(0.05),
        perm_mae_q05=1.5,
    )
    assert not flags.c1


def test_sample_efficiency_label_needs_k_one_two_and_four() -> None:
    good = {k: _interval(-0.1) for k in (1, 2, 4, 8)}
    assert ac.label_efficient(good)
    assert not ac.label_efficient({**good, 2: _interval(0.0)})
    assert not ac.label_efficient({**good, 4: _interval(math.nan)})
    assert not ac.label_efficient({1: good[1], 2: good[2]})


def _thinned(mae: float) -> ac.ThinnedMetrics:
    return ac.ThinnedMetrics(top1=0.5, mae=mae, n_subsamples=200)


def test_transductive_comparison_flags() -> None:
    b2 = {name: _thinned(1.0) for name in ("small_heavy", "tally", "uniform")}
    t1 = {
        "small_heavy": _thinned(1.2),
        "tally": _thinned(0.9),
        "uniform": _thinned(1.5),
    }
    flags = ac.transductive_comparison(_interval(-0.1), t1, b2)
    assert flags.survives_matched
    assert flags.prior_dependent
    calm_t1 = {"small_heavy": _thinned(0.8), "tally": _thinned(math.nan)}
    calm = ac.transductive_comparison(_interval(0.0), calm_t1, b2)
    assert not calm.survives_matched
    assert not calm.prior_dependent


def test_transductive_comparison_needs_matched_subsample_counts() -> None:
    t1 = {"tally": _thinned(1.2)}
    b2 = {"tally": ac.ThinnedMetrics(top1=0.5, mae=1.0, n_subsamples=100)}
    with pytest.raises(ValueError, match="masks"):
        ac.transductive_comparison(_interval(-0.1), t1, b2)
