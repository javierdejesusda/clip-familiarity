from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from clipfam.analysis import seen


def _planted():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(240, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = x[:, 0] + rng.normal(scale=0.01, size=len(x))
    groups = np.repeat(["a", "b", "c", "d"], 60)
    return x, y, groups, rng.normal(size=(len(x), 1))


@pytest.mark.parametrize("method", ["ridge", "difference_of_means"])
def test_recovers_planted_direction_and_oof_rank(method):
    x, y, groups, _ = _planted()
    direction = seen.fit_direction(x, y, method)
    assert np.linalg.norm(direction) == pytest.approx(1)
    assert direction[0] > 0.95
    for scheme in ("kfold", "logo"):
        scores = seen.out_of_fold_scores(x, y, groups, method, scheme, 5, 42)
        assert scores.shape == y.shape
        assert seen.within_group_spearman(scores, y, groups).mean > 0.95


@pytest.mark.parametrize("method", ["ridge", "difference_of_means"])
def test_logo_never_uses_held_out_group_labels(method):
    x, y, groups, _ = _planted()
    args = (groups, method, "logo", 5, 42)
    original = seen.out_of_fold_scores(x, y, *args)
    modified = y.copy()
    modified[groups == "a"] *= -1_000
    rerun = seen.out_of_fold_scores(x, modified, *args)
    np.testing.assert_array_equal(original[groups == "a"], rerun[groups == "a"])
    assert not np.allclose(original[groups != "a"], rerun[groups != "a"])


def test_within_group_correlations_ignore_small_groups_and_average_equally():
    y = np.arange(52)
    groups = np.repeat(["a", "b", "small"], [20, 30, 2])
    scores = np.r_[y[:20], -y[20:50], y[50:]]
    result = seen.within_group_spearman(scores, y, groups)
    assert result.per_group == pytest.approx({"a": 1, "b": -1})
    assert result.mean == pytest.approx(0)
    assert seen.within_group_spearman(scores, y, groups, 55).mean is None


def test_noise_scores_are_inside_random_band():
    rng = np.random.default_rng(52)
    x = rng.normal(size=(400, 12))
    y = rng.normal(size=400)
    groups = np.repeat(list("abcd"), 100)
    noise = x[:, 0]
    band = seen.random_direction_band(x, y, groups, 100, 40)
    assert band.within_group.per_group.keys() == set(groups)
    assert abs(seen.within_group_spearman(noise, y, groups).mean) < (
        band.within_group.mean
    )
    assert 0 < band.overall < 0.25
    assert band == seen.random_direction_band(x, y, groups, 100, 40)


@pytest.mark.parametrize("method", ["ridge", "difference_of_means"])
def test_permutation_matches_explicit_within_group_refits(method):
    x, y, groups, _ = _planted()
    rng = np.random.default_rng(7)
    expected = []
    for _ in range(4):
        target = y.copy()
        for group in np.unique(groups):
            mask = groups == group
            target[mask] = rng.permutation(y[mask])
        scores = seen.out_of_fold_scores(
            x, target, groups, method, "logo", 5, 7
        )
        expected.append(seen.within_group_spearman(scores, target, groups).mean)
    band = seen.permutation_null(x, y, groups, method, 4, 7, scheme="logo")
    assert band.within_group_mean_samples == pytest.approx(expected)
    assert band.within_group.mean == pytest.approx(
        np.quantile(np.abs(expected), 0.95)
    )


def test_partial_spearman_does_not_measure_roundoff_when_control_explains_y():
    rng = np.random.default_rng(8)
    y = rng.normal(size=200)
    scores = y + rng.normal(size=200)
    assert seen.partial_spearman(scores, y, y[:, None]) is None
    np.testing.assert_allclose(
        seen.partial_spearman(scores, y, np.empty((200, 0))),
        seen.spearman(scores, y),
    )


def test_seen_result_serializes_both_methods_schemes_and_controls():
    x, y, groups, _ = _planted()
    result = seen.run_seen(
        x, y, groups, y[:, None], ["norm"], n_directions=5, n_permutations=4
    )
    data = result.to_dict()
    assert data["control_spearman"] == pytest.approx({"norm": 1})
    assert data["control_within_group"]["norm"]["mean"] == pytest.approx(1)
    assert set(data["methods"]) == {"ridge", "difference_of_means"}
    for method in data["methods"].values():
        assert len(method["direction"]) == x.shape[1]
        assert set(method["schemes"]) == {"kfold", "logo"}
        for scheme in method["schemes"].values():
            assert scheme["overall"] > 0.95
            assert scheme["partial_spearman"] is None
            assert scheme["partial_spearman_n"] == len(y)
            assert len(scheme["permutation_null"]["overall_samples"]) == 4
    assert len(data["random_band"]["overall_samples"]) == 5
    with pytest.raises(FrozenInstanceError):
        result.random_band = None


def test_single_control_correlation_uses_complete_pairs():
    scores = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    y = np.arange(6)
    groups = np.repeat(["a", "b"], 3)
    assert seen.spearman(scores, y) == pytest.approx(1)
    result = seen.within_group_spearman(scores, y, groups, min_size=2)
    assert result.per_group == pytest.approx({"a": 1, "b": 1})
    result = seen.within_group_spearman(scores, y, groups, min_size=3)
    assert result.per_group == pytest.approx({"b": 1})


def test_difference_of_means_uses_all_ties_at_tercile_boundaries():
    x = np.array([[1, 0], [0, 1], [1, 1], [2, 2], [3, 4], [5, 6]])
    y = np.array([0, 0, 0, 1, 2, 3])
    order = [2, 1, 0, 3, 5, 4]
    expected = x[4:].mean(axis=0) - x[:3].mean(axis=0)
    expected /= np.linalg.norm(expected)
    for index in (np.arange(len(x)), order):
        np.testing.assert_allclose(
            seen.fit_direction(x[index], y[index], "difference_of_means"),
            expected,
        )


def test_seen_partial_reports_complete_case_count():
    x, y, groups, _ = _planted()
    covariate = x[:, 2].copy()
    covariate[:11] = np.nan
    result = seen.run_seen(
        x,
        y,
        groups,
        covariate[:, None],
        ["test"],
        n_directions=2,
        n_permutations=2,
    )
    logo = result.to_dict()["methods"]["ridge"]["schemes"]["logo"]
    assert logo["partial_spearman_n"] == len(y) - 11
    assert logo["partial_spearman"] is not None


def test_constant_partial_rank_is_undefined_with_multiple_controls():
    rng = np.random.default_rng(10)
    y = rng.normal(size=20)
    covariates = rng.normal(size=(20, 3))
    assert seen.partial_spearman(np.ones(20), y, covariates) is None
