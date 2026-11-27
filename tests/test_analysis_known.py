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
    assert data["mcm"] == pytest.approx([0.731058579, 0.731058579, 0.5])
    assert data["msp"] == pytest.approx([0.880797078, 0.880797078, 0.5])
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
        "msp": x[:, 1],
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
        "msp",
        "msp+norm",
        "msp+norm+seen_image",
        "msp+norm+seen_text",
        "msp+norm+known",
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
        msp=x[:, 3],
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
        msp=x[:, 3],
        n_random=5,
        n_permutations=2,
    )
    assert all(value is None for value in result.auroc.values())
    assert result.cosines["known_vs_seen_text"].cosine is None


def test_text_permutation_refits_are_used_when_text_data_are_available():
    x, correct, groups, y = _planted()
    args = (x, correct, groups, y, np.eye(6)[0], x[:, 2], np.ones(len(x)))
    options = dict(
        msp=x[:, 3], n_splits=3, n_random=10, n_permutations=4, seed=9
    )
    fixed = known.run_known(*args, **options).cosines["known_vs_seen_text"]
    refit = known.run_known(
        *args,
        **options,
        seen_text_data=(x, x[:, 0], groups),
        seen_text_concepts=groups,
    ).cosines["known_vs_seen_text"]
    assert refit.cosine == fixed.cosine
    assert refit.random_abs_q95 == fixed.random_abs_q95
    assert refit.permutation_samples != fixed.permutation_samples


def test_text_scores_do_not_use_held_out_class_concept_counts():
    x, correct, groups, y = _planted()
    ids = np.array([f"class-{i}" for i in np.unique(groups)])
    concepts = np.eye(x.shape[1])
    targets = np.arange(len(ids), dtype=float)
    args = (x, correct, groups, y, concepts[0], x[:, 2], np.ones(len(x)))
    options = dict(
        msp=x[:, 3], n_splits=3, n_random=10, n_permutations=3, seed=9
    )
    first = known.run_known(
        *args,
        **options,
        seen_text_data=(concepts, targets, ids),
        seen_text_concepts=ids,
        image_concepts=ids[groups],
    ).to_dict()["seen_text_scores"]
    targets[0] += 10_000
    second = known.run_known(
        *args,
        **options,
        seen_text_data=(concepts, targets, ids),
        seen_text_concepts=ids,
        image_concepts=ids[groups],
    ).to_dict()["seen_text_scores"]
    first, second = np.asarray(first), np.asarray(second)
    np.testing.assert_allclose(first[groups == 0], second[groups == 0])
    assert not np.allclose(first[groups != 0], second[groups != 0])


def test_known_rejects_image_concepts_missing_from_text_refit():
    x, correct, groups, y = _planted()
    ids = np.array([f"class-{i}" for i in np.unique(groups)])
    with pytest.raises(
        ValueError, match=r"Image concepts missing from text refit: class-0"
    ):
        known.run_known(
            x,
            correct,
            groups,
            y,
            np.eye(6)[0],
            x[:, 2],
            np.ones(len(x)),
            msp=x[:, 3],
            seen_text_data=(np.eye(6)[1:], np.arange(1, 6), ids[1:]),
            seen_text_concepts=ids[1:],
            image_concepts=ids[groups],
            n_splits=3,
            n_random=5,
            n_permutations=2,
        )


def test_clustered_class_null_has_near_nominal_false_alignment_rate():
    rng = np.random.default_rng(213)
    classes, per_class, dim, trials = 24, 12, 24, 80
    groups = np.repeat(np.arange(classes), per_class)
    centers = rng.normal(size=(classes, dim))
    centers[:, 3:] *= 0.05
    x = centers[groups] + rng.normal(scale=0.03, size=(len(groups), dim))
    x /= np.linalg.norm(x, axis=1)[:, None]
    class_rates = np.repeat([0.1, 0.9], classes // 2)
    hits = 0
    isotropic_hits = 0
    for trial in range(trials):
        correct = rng.random(len(x)) < rng.permutation(class_rates)[groups]
        y = rng.normal(size=classes)[groups]
        comparison = known.run_known(
            x,
            correct,
            groups,
            y,
            np.eye(dim)[0],
            x[:, 0],
            x[:, 1],
            msp=x[:, 2],
            n_splits=2,
            n_random=50,
            n_permutations=23,
            seed=trial,
        ).cosines["known_vs_seen_image"]
        observed = abs(comparison.cosine)
        isotropic_hits += observed > comparison.random_abs_q95
        threshold = max(
            comparison.covariance_abs_q95, comparison.permutation_abs_q95
        )
        hits += observed > threshold
    print(
        f"Clustered null: {hits}/{trials}; isotropic: {isotropic_hits}/{trials}"
    )
    assert 0 < hits / trials <= 0.10
    assert isotropic_hits / trials > 0.15


def test_known_permutation_shuffles_class_accuracy_and_resamples_images():
    x, _, groups, y = _planted()
    correct = np.tile(np.arange(50), 6) < np.repeat([2, 13, 25, 33, 41, 48], 50)
    seed = 53
    text = np.eye(6)[0]
    actual = known.run_known(
        x,
        correct,
        groups,
        y,
        text,
        x[:, 0],
        x[:, 1],
        msp=x[:, 2],
        n_splits=2,
        n_random=10,
        n_permutations=3,
        seed=seed,
    ).cosines["known_vs_seen_text"]
    rates = correct.reshape(6, 50).mean(axis=1)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    expected = []
    for _ in range(3):
        shuffled = rng.permutation(rates)
        rng.permutation(np.unique(y))
        outcomes = rng.random(len(x)) < shuffled[groups]
        fitted = known.fit_known_direction(x, outcomes, groups, n_splits=2)
        expected.append(float(fitted.direction @ text))
    np.testing.assert_allclose(actual.permutation_samples, expected)
