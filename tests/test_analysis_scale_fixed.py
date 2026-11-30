"""Synthetic checks of the fixed-direction scale analysis (R5)."""

import numpy as np
import pytest
import wordfreq

from clipfam import captions
from clipfam import captions_wide
from clipfam import dotarrays
from clipfam.analysis import number
from clipfam.analysis import scale_fixed
from clipfam.analysis import sensitivity

_N = np.arange(1, 101)
_RESAMPLES = 200


def _covariates(seed=0):
    return np.random.default_rng(seed).normal(size=(len(_N), 4))


def _fit(response, covariates, *, n=_N, seed=0):
    return scale_fixed.score_models(
        response,
        n,
        covariates,
        n_resamples=_RESAMPLES,
        level=0.95,
        seed=seed,
    )


def _brute_loo_r2(response, n, design):
    predictions = np.empty_like(response)
    for value in np.unique(n):
        out = n == value
        coef = np.linalg.lstsq(design[~out], response[~out], rcond=None)[0]
        predictions[out] = design[out] @ coef
    total = np.sum((response - response.mean()) ** 2)
    return 1 - np.sum((response - predictions) ** 2) / total


def test_models_are_scored_by_leave_one_n_out_r2():
    rng = np.random.default_rng(1)
    covariates = _covariates()
    response = 0.02 * _N + covariates[:, 0] + rng.normal(size=len(_N))

    fit = _fit(response, covariates)

    ones = np.ones((len(_N), 1))
    designs = {
        "cov": np.hstack((ones, covariates)),
        "lin": np.hstack((ones, covariates, _N[:, None])),
        "log": np.hstack((ones, covariates, np.log2(_N)[:, None])),
        "both": np.hstack(
            (ones, covariates, _N[:, None], np.log2(_N)[:, None])
        ),
    }
    for name, design in designs.items():
        assert fit.r2[name] == pytest.approx(
            _brute_loo_r2(response, _N, design)
        )
    assert fit.log_minus_lin.estimate == pytest.approx(
        fit.r2["log"] - fit.r2["lin"]
    )
    assert fit.log_minus_cov.estimate == pytest.approx(
        fit.r2["log"] - fit.r2["cov"]
    )
    assert fit.lin_minus_cov.estimate == pytest.approx(
        fit.r2["lin"] - fit.r2["cov"]
    )


def test_leave_one_n_out_drops_every_row_of_the_held_out_count():
    rng = np.random.default_rng(2)
    n = np.repeat(np.arange(1, 21), 5)
    covariates = rng.normal(size=(len(n), 2))
    response = np.log2(n) + covariates[:, 1] + rng.normal(size=len(n))

    fit = _fit(response, covariates, n=n)

    design = np.column_stack((np.ones(len(n)), covariates, np.log2(n)))
    assert fit.r2["log"] == pytest.approx(_brute_loo_r2(response, n, design))


def test_rank_deficient_folds_match_minimum_norm_least_squares():
    rng = np.random.default_rng(10)
    n = np.arange(1, 11)
    numerals = [str(value) for value in n]
    covariates = scale_fixed.numeral_covariates(n, numerals, np.ones(10))
    response = np.log2(n) + rng.normal(scale=0.1, size=10)

    fit = _fit(response, covariates, n=n)

    for name, extra in (("cov", ()), ("log", (np.log2(n),))):
        design = np.column_stack((np.ones(10), covariates, *extra))
        assert fit.r2[name] == pytest.approx(_brute_loo_r2(response, n, design))


def test_planted_linear_data_is_labeled_linear():
    rng = np.random.default_rng(3)
    covariates = _covariates()
    response = 0.05 * _N + rng.normal(scale=0.05, size=len(_N))

    fit = _fit(response, covariates)

    assert fit.form == scale_fixed.LINEAR
    assert fit.magnitude_beyond_covariates is True
    assert fit.labels == (scale_fixed.LINEAR, scale_fixed.MAGNITUDE)
    _, high = fit.log_minus_lin.interval
    assert high < 0


def test_planted_log_data_is_labeled_log():
    rng = np.random.default_rng(4)
    covariates = _covariates()
    response = np.log2(_N) + rng.normal(scale=0.05, size=len(_N))

    fit = _fit(response, covariates)

    assert fit.form == scale_fixed.LOG
    assert fit.magnitude_beyond_covariates is True
    low, _ = fit.log_minus_lin.interval
    assert low > 0


def test_planted_token_count_only_data_gets_no_magnitude_label():
    rng = np.random.default_rng(5)
    tokens = np.where(_N < 10, 1.0, np.where(_N < 100, 2.0, 3.0))
    covariates = np.column_stack((tokens, _covariates()[:, 1:]))
    response = 0.5 * tokens + rng.normal(scale=0.05, size=len(_N))

    fit = _fit(response, covariates)

    assert fit.magnitude_beyond_covariates is False
    assert scale_fixed.MAGNITUDE not in fit.labels


def test_indeterminate_when_the_interval_straddles_zero():
    rng = np.random.default_rng(6)
    covariates = _covariates()
    response = rng.normal(size=len(_N))

    fit = _fit(response, covariates)

    assert fit.form == scale_fixed.INDETERMINATE
    low, high = fit.log_minus_lin.interval
    assert low <= 0 <= high


def test_intervals_are_reproducible_from_the_seed():
    rng = np.random.default_rng(7)
    covariates = _covariates()
    response = np.log2(_N) + rng.normal(size=len(_N))

    first = _fit(response, covariates, seed=3)
    again = _fit(response, covariates, seed=3)
    other = _fit(response, covariates, seed=4)

    assert first == again
    assert first.log_minus_lin.interval != other.log_minus_lin.interval
    assert first.n_resamples == _RESAMPLES


def test_power_exponent_is_fit_after_covariates_are_regressed_out():
    rng = np.random.default_rng(8)
    covariates = _covariates()
    response = (
        np.sqrt(_N)
        + 3 * covariates[:, 2]
        + rng.normal(scale=0.01, size=len(_N))
    )

    fit = _fit(response, covariates)

    assert fit.exponent == pytest.approx(0.5, abs=0.1)
    assert number.POWER_EXPONENT_BOUNDS[0] <= fit.exponent
    assert fit.exponent <= number.POWER_EXPONENT_BOUNDS[1]


def test_numeral_covariates_are_tokens_zipf_and_roundness():
    numerals = ["7", "twenty", "25", "one hundred"]
    table = scale_fixed.numeral_covariates(
        [7, 20, 25, 100], numerals, [1, 1, 2, 2]
    )

    assert table.shape == (4, 4)
    assert scale_fixed.COVARIATES == ("tokens", "zipf", "round10", "round5")
    np.testing.assert_array_equal(table[:, 0], [1, 1, 2, 2])
    np.testing.assert_allclose(
        table[:, 1], [wordfreq.zipf_frequency(s, "en") for s in numerals]
    )
    np.testing.assert_array_equal(table[:, 2], [0, 1, 0, 1])
    np.testing.assert_array_equal(table[:, 3], [0, 1, 1, 1])


def _wide_embeddings(signal, seed=0, dim=12, *, signal_b=None, mirror=False):
    records = captions_wide.wide_count_captions()
    n = np.array([r.n for r in records])
    nouns = np.array([r.noun for r in records])
    in_b = np.isin(nouns, sensitivity.NOUNS_B)
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.05, size=(len(records), dim))
    if mirror:
        # Each noun of half B gets the rows of its partner in half A.
        partner = {b: a for a, b in zip(*_halves(), strict=True)}
        index = {
            (r.n, r.format, r.noun, r.template_index): i
            for i, r in enumerate(records)
        }
        for i, r in enumerate(records):
            if r.noun in partner:
                key = (r.n, r.format, partner[r.noun], r.template_index)
                x[i] = x[index[key]]
    x[:, 0] += signal(n)
    if signal_b is not None:
        x[in_b, 0] += signal_b(n[in_b]) - signal(n[in_b])
    return (
        x,
        n,
        nouns,
        np.array([r.format for r in records]),
        [r.numeral for r in records],
        np.array([len(r.numeral.split("-")) for r in records]),
    )


def _halves():
    return sensitivity.NOUNS_A, sensitivity.NOUNS_B


def _fixed(signal, **kwargs):
    embedding_kwargs = {
        key: kwargs.pop(key) for key in ("signal_b", "mirror") if key in kwargs
    }
    x, n, nouns, formats, numerals, tokens = _wide_embeddings(
        signal, **embedding_kwargs
    )
    return scale_fixed.fixed_direction_scale(
        x,
        n,
        nouns,
        formats,
        numerals,
        tokens,
        n_resamples=_RESAMPLES,
        level=0.95,
        seed=0,
        **kwargs,
    )


def test_fixed_direction_is_fit_on_one_noun_half_and_read_on_the_other():
    result = _fixed(lambda n: np.log2(n))

    assert result.fit_max_n == 10
    assert result.direction_a[0] > 0.99
    assert result.direction_b[0] > 0.99
    assert set(result.half_cell_means) == set(scale_fixed.HALVES)
    assert set(result.half_fits) == set(scale_fixed.HALVES)
    for half in scale_fixed.HALVES:
        assert set(result.half_cell_means[half]) == set(captions.FORMATS)
        assert result.half_cell_means[half]["digit"].shape == (100,)
    assert set(result.fits) == set(captions.FORMATS)
    for number_format in captions.FORMATS:
        assert set(result.fits[number_format]) == set(scale_fixed.RANGES)
        assert result.fits[number_format]["1..100"].form == scale_fixed.LOG
        assert result.fits[number_format]["1..10"].n_values == tuple(
            range(1, 11)
        )
        assert result.fits[number_format]["11..100"].n_values == tuple(
            range(11, 101)
        )


def test_each_half_reads_its_own_held_out_nouns():
    x, n, nouns, formats, numerals, tokens = _wide_embeddings(np.log2)

    result = scale_fixed.fixed_direction_scale(
        x,
        n,
        nouns,
        formats,
        numerals,
        tokens,
        n_resamples=10,
        level=0.95,
        seed=0,
    )

    in_a = np.isin(nouns, sensitivity.NOUNS_A)
    rows = (n == 37) & (formats == "word")
    assert result.half_cell_means["b_on_a"]["word"][36] == pytest.approx(
        np.mean(x[rows & ~in_a] @ result.direction_a)
    )
    assert result.half_cell_means["a_on_b"]["word"][36] == pytest.approx(
        np.mean(x[rows & in_a] @ result.direction_b)
    )
    fit_rows = in_a & (n <= 10)
    groups = np.array([f"{a}|{b}" for a, b in zip(nouns, formats, strict=True)])
    direction = number.count_direction(
        number.Captions(
            x[fit_rows], n[fit_rows], groups[fit_rows], nouns[fit_rows]
        )
    )
    np.testing.assert_allclose(result.direction_a, direction)


def test_averaged_fit_is_the_mean_of_the_two_half_fits():
    result = _fixed(lambda n: np.log2(n) + 0.002 * n)

    for number_format in captions.FORMATS:
        for name in scale_fixed.RANGES:
            fit = result.fits[number_format][name]
            halves = [
                result.half_fits[half][number_format][name]
                for half in scale_fixed.HALVES
            ]
            for model in scale_fixed.MODELS:
                assert fit.r2[model] == pytest.approx(
                    np.mean([half.r2[model] for half in halves])
                )
            for difference in (
                "log_minus_lin",
                "log_minus_cov",
                "lin_minus_cov",
            ):
                assert getattr(fit, difference).estimate == pytest.approx(
                    np.mean([getattr(h, difference).estimate for h in halves])
                )
            assert fit.exponent == pytest.approx(
                np.mean([half.exponent for half in halves])
            )


def test_identical_halves_share_resamples_and_intervals():
    result = _fixed(lambda n: np.log2(n), mirror=True)

    for number_format in captions.FORMATS:
        for name in scale_fixed.RANGES:
            fit = result.fits[number_format][name]
            for half in scale_fixed.HALVES:
                assert result.half_fits[half][number_format][name] == fit


def test_a_log_half_and_a_linear_half_are_visible_per_half():
    result = _fixed(lambda n: np.log2(n), signal_b=lambda n: 0.03 * n)

    for number_format in captions.FORMATS:
        a_on_b = result.half_fits["a_on_b"][number_format]["1..100"]
        b_on_a = result.half_fits["b_on_a"][number_format]["1..100"]
        assert a_on_b.form == scale_fixed.LOG
        assert b_on_a.form == scale_fixed.LINEAR


def test_control_a_fits_the_direction_over_the_full_range():
    result = scale_fixed.full_range_control(
        *_wide_embeddings(lambda n: 0.03 * n),
        n_resamples=_RESAMPLES,
        level=0.95,
        seed=0,
    )

    assert result.fit_max_n == 100
    assert result.fits["digit"]["1..100"].form == scale_fixed.LINEAR


def test_control_b_reads_the_dot_arrays_with_size_and_spacing():
    rng = np.random.default_rng(9)
    n = np.repeat(np.array(dotarrays.N_VALUES), 12)
    shapes = np.tile(np.repeat(np.array(["dot", "ring", "star"]), 4), 20)
    log_size = rng.normal(size=len(n))
    log_spacing = rng.normal(size=len(n))
    x = rng.normal(scale=0.05, size=(len(n), 10))
    x[:, 0] += np.log2(n)
    x[:, 1] += log_size

    result = scale_fixed.image_control(
        x,
        n,
        shapes,
        log_size,
        log_spacing,
        np.eye(10)[0],
        n_resamples=_RESAMPLES,
        level=0.95,
        seed=0,
    )

    assert set(result.fits) == {"text", "image"}
    for fits in result.fits.values():
        assert set(fits) == set(scale_fixed.RANGES)
        assert fits["1..100"].form == scale_fixed.LOG
        assert fits["1..100"].magnitude_beyond_covariates is True
        assert fits["1..100"].n_values == dotarrays.N_VALUES
