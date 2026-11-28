"""Synthetic checks of the two exposure gates and their decision."""

import numpy as np
import pytest

from clipfam.analysis import gates

_MODELS = ("m-a", "m-b", "m-c")
_CORPORA = ("c-a", "c-b", "c-c")


def _groups(n_groups: int, size: int) -> np.ndarray:
    return np.repeat([f"g{i}" for i in range(n_groups)], size)


def _word_gate(scores, y, controls, word_frequency):
    return gates.word_frequency_gate(
        scores,
        y,
        _groups(3, 100),
        controls,
        ("first", "second"),
        word_frequency,
        word_frequency > 0,
    )


def _conditions(result) -> dict[str, bool]:
    return {item.name: item.passed for item in result.conditions}


def test_word_frequency_gate_passes_when_direction_beats_frequency():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    result = _word_gate(
        y + 0.5 * rng.normal(size=300),
        y,
        rng.normal(size=(300, 2)),
        rng.normal(size=300),
    )
    assert result.passed
    assert _conditions(result) == {
        "partial_spearman": True,
        "beats_word_frequency": True,
    }
    assert result.partial_spearman >= gates.MIN_PARTIAL_SPEARMAN
    assert result.direction_within_group.mean > abs(
        result.word_frequency_within_group.mean
    )
    body = result.to_dict()
    assert body["control_names"] == (
        "first",
        "second",
        "word_frequency",
        "has_word_frequency",
    )
    assert body["passed"] is True
    assert set(body["direction_within_group"]["per_group"]) == {
        "g0",
        "g1",
        "g2",
    }


def test_word_frequency_gate_fails_on_small_partial_spearman():
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    controls = np.column_stack(
        (y + 0.05 * rng.normal(size=300), rng.normal(size=300))
    )
    result = _word_gate(
        y + rng.normal(size=300), y, controls, rng.normal(size=300)
    )
    assert not result.passed
    assert _conditions(result) == {
        "partial_spearman": False,
        "beats_word_frequency": True,
    }
    assert result.partial_spearman < gates.MIN_PARTIAL_SPEARMAN
    failed = next(item for item in result.conditions if not item.passed)
    assert "below 0.15" in failed.detail


def test_word_frequency_gate_fails_when_frequency_tracks_counts_better():
    rng = np.random.default_rng(2)
    y = rng.normal(size=300)
    result = _word_gate(
        y + 1.5 * rng.normal(size=300),
        y,
        rng.normal(size=(300, 2)),
        y + 0.7 * rng.normal(size=300),
    )
    assert not result.passed
    assert _conditions(result) == {
        "partial_spearman": True,
        "beats_word_frequency": False,
    }
    assert result.word_frequency_within_group.mean > (
        result.direction_within_group.mean
    )
    failed = next(item for item in result.conditions if not item.passed)
    assert "does not exceed" in failed.detail


def _frequency_confounder(rng):
    word_frequency = rng.uniform(1, 7, size=300)
    return word_frequency, word_frequency


def _indicator_confounder(rng):
    present = rng.random(300) < 0.5
    word_frequency = np.where(present, rng.uniform(1, 7, size=300), 0.0)
    return word_frequency, 4.0 * present


@pytest.mark.parametrize(
    "confounder", [_frequency_confounder, _indicator_confounder]
)
def test_word_frequency_gate_partial_controls_for_both_new_controls(
    confounder,
):
    rng = np.random.default_rng(8)
    word_frequency, shared = confounder(rng)
    result = _word_gate(
        shared + 0.5 * rng.normal(size=300),
        shared + 0.5 * rng.normal(size=300),
        rng.normal(size=(300, 2)),
        word_frequency,
    )
    assert result.partial_spearman_existing_controls >= 0.5
    assert result.partial_spearman < gates.MIN_PARTIAL_SPEARMAN
    assert not _conditions(result)["partial_spearman"]
    assert not result.passed


def test_word_frequency_gate_compares_against_absolute_frequency_rho():
    rng = np.random.default_rng(9)
    y = rng.normal(size=300)
    result = _word_gate(
        y + 1.5 * rng.normal(size=300),
        y,
        rng.normal(size=(300, 2)),
        -(y + 0.7 * rng.normal(size=300)),
    )
    word = result.word_frequency_within_group.mean
    assert word < 0 < result.direction_within_group.mean < abs(word)
    assert _conditions(result) == {
        "partial_spearman": True,
        "beats_word_frequency": False,
    }
    failed = next(item for item in result.conditions if not item.passed)
    assert "does not exceed the absolute word frequency" in failed.detail
    assert f"{abs(word):.3f}" in failed.detail


def _corpus_targets(rng, n, specific):
    common = rng.normal(size=n)
    return np.stack([common + specific * rng.normal(size=n) for _ in _CORPORA])


def _specificity(scores, targets, n_resamples=200):
    return gates.specificity_from_scores(
        scores,
        targets,
        _groups(3, 60),
        models=_MODELS,
        corpora=_CORPORA,
        n_resamples=n_resamples,
        seed=0,
    )


def test_specificity_passes_with_diagonal_dominance():
    rng = np.random.default_rng(3)
    targets = _corpus_targets(rng, 180, 1.0)
    scores = np.stack(
        [
            np.stack([targets[m] + 0.3 * rng.normal(size=180)] * 3)
            for m in range(3)
        ]
    )
    result = _specificity(scores, targets)
    matrix = np.asarray(result.matrix)
    assert matrix.shape == (3, 3)
    assert np.all(np.argmax(matrix, axis=1) == np.arange(3))
    assert np.all(np.argmax(matrix, axis=0) == np.arange(3))
    diagonal = np.diag(matrix).mean()
    off = matrix[~np.eye(3, dtype=bool)].mean()
    assert result.statistic == pytest.approx(diagonal - off)
    low, high = result.interval
    assert 0 < low < result.statistic < high
    assert len(result.bootstrap_samples) == 200
    assert result.passed
    assert _conditions(result) == {
        "interval_above_zero": True,
        "diagonal_maxima": True,
    }
    body = result.to_dict()
    assert body["models"] == _MODELS
    assert body["corpora"] == _CORPORA
    assert body["n_resamples"] == 200
    assert "fit variance is not resampled" in body["note"]


def test_specificity_fails_when_interval_crosses_zero():
    rng = np.random.default_rng(4)
    targets = _corpus_targets(rng, 180, 0.2)
    shared = targets.mean(axis=0)
    scores = np.stack(
        [np.stack([shared + rng.normal(size=180)] * 3) for _ in range(3)]
    )
    result = _specificity(scores, targets)
    low, high = result.interval
    assert low <= 0 <= high
    assert not result.passed
    assert not _conditions(result)["interval_above_zero"]


def test_specificity_fails_when_an_off_diagonal_cell_is_a_maximum():
    rng = np.random.default_rng(5)
    targets = _corpus_targets(rng, 180, 1.0)
    own = [targets[0], targets[2], targets[2]]
    scores = np.stack(
        [np.stack([own[m] + 0.3 * rng.normal(size=180)] * 3) for m in range(3)]
    )
    result = _specificity(scores, targets)
    conditions = _conditions(result)
    assert not conditions["diagonal_maxima"]
    assert not result.passed
    failed = next(
        item for item in result.conditions if item.name == "diagonal_maxima"
    )
    assert "Row m-b" in failed.detail
    assert "c-c" in failed.detail


def test_specificity_fails_on_a_column_only_off_diagonal_maximum():
    rng = np.random.default_rng(8)
    targets = _corpus_targets(rng, 180, 1.0)
    noise = [[2.0, None, None], [0.8, 0.3, None], [None, None, 0.5]]
    scores = np.stack(
        [
            np.stack(
                [
                    rng.normal(size=180)
                    if scale is None
                    else targets[c] + scale * rng.normal(size=180)
                    for c, scale in enumerate(row)
                ]
            )
            for row in noise
        ]
    )
    result = _specificity(scores, targets)
    matrix = np.asarray(result.matrix)
    assert np.all(np.argmax(matrix, axis=1) == np.arange(3))
    assert np.argmax(matrix[:, 0]) == 1
    assert _conditions(result) == {
        "interval_above_zero": True,
        "diagonal_maxima": False,
    }
    failed = next(
        item for item in result.conditions if item.name == "diagonal_maxima"
    )
    assert failed.detail.startswith("Column c-a: maximum")
    assert "is at m-b" in failed.detail
    assert "Row" not in failed.detail


def test_specificity_gate_fits_held_out_directions_per_pair():
    rng = np.random.default_rng(6)
    targets = _corpus_targets(rng, 180, 1.0)
    common = targets.mean(axis=0)
    xs = [
        np.column_stack(
            (
                targets[m],
                common,
                0.2 * rng.normal(size=(180, 4 + 2 * m)),
            )
        )
        + 3.0
        for m in range(3)
    ]
    result = gates.specificity_gate(
        xs,
        targets,
        _groups(3, 60),
        models=_MODELS,
        corpora=_CORPORA,
        n_resamples=100,
        seed=0,
    )
    matrix = np.asarray(result.matrix)
    assert np.all(np.argmax(matrix, axis=1) == np.arange(3))
    assert result.passed


def test_specificity_requires_matching_models_and_corpora():
    with pytest.raises(ValueError, match="diagonal"):
        gates.specificity_from_scores(
            np.zeros((2, 3, 10)),
            np.zeros((3, 10)),
            _groups(1, 10),
            models=_MODELS[:2],
            corpora=_CORPORA,
        )


def _gate_pair(a_pass: bool, b_pass: bool):
    rng = np.random.default_rng(7)
    y = rng.normal(size=300)
    controls = rng.normal(size=(300, 2))
    if not a_pass:
        controls[:, 0] = y + 0.05 * rng.normal(size=300)
    word = _word_gate(
        y + (1.0 if not a_pass else 0.5) * rng.normal(size=300),
        y,
        controls,
        y + 0.1 * rng.normal(size=300) if not a_pass else rng.normal(size=300),
    )
    targets = _corpus_targets(rng, 180, 1.0)
    own = [0, 1, 2] if b_pass else [0, 2, 2]
    scores = np.stack(
        [
            np.stack([targets[own[m]] + 0.3 * rng.normal(size=180)] * 3)
            for m in range(3)
        ]
    )
    return word, _specificity(scores, targets, n_resamples=100)


def test_gates_continue_only_when_both_pass():
    decision = gates.decide_gates(*_gate_pair(True, True))
    assert decision.decision == gates.CONTINUE == "continue with P2 prime"
    assert decision.reasons
    body = decision.to_dict()
    assert body["decision"] == "continue with P2 prime"
    assert all(item["passed"] for item in body["conditions"])


@pytest.mark.parametrize(
    ("a_pass", "b_pass", "failed"),
    [
        (False, True, {"A: partial_spearman", "A: beats_word_frequency"}),
        (True, False, {"B: diagonal_maxima"}),
        (
            False,
            False,
            {
                "A: partial_spearman",
                "A: beats_word_frequency",
                "B: diagonal_maxima",
            },
        ),
    ],
)
def test_gates_move_to_p3_listing_every_failed_condition(
    a_pass, b_pass, failed
):
    word, specificity = _gate_pair(a_pass, b_pass)
    decision = gates.decide_gates(word, specificity)
    assert decision.decision == gates.MOVE == "move to P3"
    body = decision.to_dict()
    assert {
        f"{item['gate']}: {item['name']}"
        for item in body["conditions"]
        if not item["passed"]
    } == failed
    assert len(decision.reasons) == len(failed)
    assert all(reason.startswith("Gate ") for reason in decision.reasons)
