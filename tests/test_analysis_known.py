import numpy as np
import pytest

from clipfam.analysis import known


def test_zero_shot_normalizes_vectors_and_matches_mcm_equation():
    images = np.array([[5, 0], [0, 6], [1, 1]])
    texts = np.array([[3, 0], [0, 2]])
    result = known.zero_shot(images, texts, 2.0, np.array([0, 0, 1]))
    data = result.to_dict()
    assert data["pred"] == [0, 1, 0]
    assert data["correct"] == [True, False, False]
    assert data["mcm"] == pytest.approx([0.880797078, 0.880797078, 0.5])
    assert known.zero_shot(images, texts, 1_000).correct is None


def _planted():
    rng = np.random.default_rng(98)
    x = rng.normal(size=(300, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    groups = np.repeat(np.arange(6), 50)
    correct = x[:, 0] > 0
    return x, correct, groups, np.repeat(np.arange(6.0), 50)


def test_known_direction_recovers_signal_and_excludes_test_labels():
    x, correct, groups, _ = _planted()
    result = known.fit_known_direction(x, correct, groups, n_splits=3)
    assert np.linalg.norm(result.direction) == pytest.approx(1)
    assert result.direction[0] > 0.98
    assert np.mean((result.scores > 0) == correct) > 0.95
    changed = correct.copy()
    changed[groups == 5] = ~changed[groups == 5]
    other = known.fit_known_direction(x, changed, groups, n_splits=3)
    np.testing.assert_array_equal(
        result.scores[groups == 5], other.scores[groups == 5]
    )
    assert len(result.to_dict()["scores"]) == len(correct)


def test_image_seen_ridge_excludes_held_out_class_counts():
    x, _, groups, y = _planted()
    first = known.fit_image_seen_direction(x, y, groups, n_splits=3)
    y[groups == 5] = 10_000
    second = known.fit_image_seen_direction(x, y, groups, n_splits=3)
    assert np.linalg.norm(first.direction) == pytest.approx(1)
    np.testing.assert_array_equal(
        first.scores[groups == 5], second.scores[groups == 5]
    )
    assert not np.allclose(
        first.scores[groups != 5], second.scores[groups != 5]
    )


def test_auroc_table_gives_no_credit_to_a_duplicate_known_score():
    x, correct, groups, _ = _planted()
    features = {
        "mcm": x[:, 0],
        "norm": np.ones(len(x)),
        "seen_image": x[:, 1],
        "seen_text": x[:, 2],
        "known": x[:, 0].copy(),
    }
    result = known.auroc_table(correct, features, groups)
    assert set(result) == {
        "mcm",
        "norm",
        "mcm+norm",
        "mcm+norm+seen_image",
        "mcm+norm+seen_text",
        "mcm+norm+known",
    }
    assert result["norm"] == pytest.approx(0.5)
    assert result["mcm+norm"] > 0.99
    assert result["mcm+norm+known"] == result["mcm+norm"]
    assert all(0 <= value <= 1 for value in result.values())


def test_cosine_band_is_seeded_and_reports_absolute_permutation_threshold():
    unit = np.eye(32)[0]
    other = np.eye(32)[1]
    result = known.cosine_band(
        -3 * unit,
        unit,
        32,
        2_000,
        4,
        permuted_pairs=[(unit, other), (unit, -unit)],
    )
    assert result.cosine == pytest.approx(-1)
    assert 0.28 < result.random_abs_q95 < 0.42
    assert result.permutation_samples == pytest.approx([0, -1])
    assert result.permutation_abs_q95 == pytest.approx(0.95)
    rerun = known.cosine_band(other, other, 32, 2_000, 4)
    assert result.random_abs_q95 == rerun.random_abs_q95


def test_known_runner_refits_nulls_and_serializes_all_comparisons():
    x, correct, groups, y = _planted()
    result = known.run_known(
        x,
        correct,
        groups,
        y,
        np.eye(6)[0],
        x[:, 2],
        np.ones(len(x)),
        n_splits=3,
        n_random=50,
        n_permutations=4,
        seed=8,
    )
    data = result.to_dict()
    assert data["auroc"]["mcm+norm+known"] > 0.95
    assert set(data["cosines"]) == {
        "known_vs_seen_image",
        "known_vs_seen_text",
        "seen_image_vs_seen_text",
    }
    assert data["cosines"]["known_vs_seen_text"]["cosine"] > 0.98
    for result in data["cosines"].values():
        assert len(result["permutation_samples"]) == 4
        assert result["permutation_abs_q95"] is not None


def test_single_outcome_produces_no_auroc_or_known_cosine():
    x, _, groups, y = _planted()
    result = known.run_known(
        x,
        np.ones(len(x), dtype=bool),
        groups,
        y,
        np.eye(6)[0],
        x[:, 2],
        np.ones(len(x)),
        n_random=5,
        n_permutations=2,
    )
    assert all(value is None for value in result.auroc.values())
    assert result.cosines["known_vs_seen_text"].cosine is None


def test_text_permutation_refits_are_used_when_text_data_are_available():
    x, correct, groups, y = _planted()
    args = (x, correct, groups, y, np.eye(6)[0], x[:, 2], np.ones(len(x)))
    options = dict(n_splits=3, n_random=10, n_permutations=4, seed=9)
    fixed = known.run_known(*args, **options).cosines["known_vs_seen_text"]
    refit = known.run_known(
        *args, **options, seen_text_data=(x, x[:, 0], groups)
    ).cosines["known_vs_seen_text"]
    assert refit.cosine == fixed.cosine
    assert refit.random_abs_q95 == fixed.random_abs_q95
    assert refit.permutation_samples != fixed.permutation_samples
