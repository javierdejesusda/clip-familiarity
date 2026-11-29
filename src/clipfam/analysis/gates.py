"""Pre-registered gates that choose between P2 prime and P3.

Gate A asks whether the held-out text direction tracks exposure beyond general
word frequency. Gate B asks whether each model's direction is specific to its
own training corpus. All thresholds live in this module.
"""

from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import seen

MIN_PARTIAL_SPEARMAN = 0.15
BOOTSTRAP_RESAMPLES = 1_000
INTERVAL_LEVEL = 0.95
MIN_GROUP_SIZE = 20
CONTINUE = "continue with P2 prime"
MOVE = "move to P3"
WORD_FREQUENCY_CONTROLS = ("word_frequency", "has_word_frequency")
BOOTSTRAP_NOTE = (
    "Concepts are resampled within groups with the out-of-fold scores held "
    "fixed, so fit variance is not resampled."
)


@dataclasses.dataclass(frozen=True)
class Condition:
    """One pass rule of a gate and its outcome.

    Attributes:
        gate: Gate label: A or B for the exposure gates, kill or continue
            for the number pilot.
        name: Stable condition identifier.
        passed: Whether the rule holds.
        detail: One sentence with the observed value and the threshold.
    """

    gate: str
    name: str
    passed: bool
    detail: str


def _format(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


@dataclasses.dataclass(frozen=True)
class WordFrequencyGate:
    """Gate A: the direction against general word frequency.

    Attributes:
        direction_within_group: Held-out direction scores against log counts.
        direction_spearman: Held-out direction scores, all concepts pooled.
        word_frequency_within_group: Zipf frequency alone against log counts.
        word_frequency_spearman: Zipf frequency alone, all concepts pooled.
        has_word_frequency_within_group: The nonzero Zipf indicator alone.
        partial_spearman: Direction scores after all controls, including the
            two word frequency controls.
        partial_spearman_existing_controls: The same without the two new
            controls, for comparison with the pilot.
        control_names: Names of every control used for the partial Spearman.
        conditions: Outcomes of the two pass rules.
    """

    direction_within_group: seen.WithinGroup
    direction_spearman: float | None
    word_frequency_within_group: seen.WithinGroup
    word_frequency_spearman: float | None
    has_word_frequency_within_group: seen.WithinGroup
    partial_spearman: float | None
    partial_spearman_existing_controls: float | None
    control_names: tuple[str, ...]
    conditions: tuple[Condition, ...]

    @property
    def passed(self) -> bool:
        """Whether every condition holds."""
        return all(item.passed for item in self.conditions)

    def to_dict(self) -> dict[str, object]:
        """Returns the statistics and conditions as a JSON-ready dict."""
        return {**dataclasses.asdict(self), "passed": self.passed}


def word_frequency_gate(
    scores: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    controls: npt.ArrayLike,
    control_names: Sequence[str],
    word_frequency: npt.ArrayLike,
    has_word_frequency: npt.ArrayLike,
    *,
    min_size: int = MIN_GROUP_SIZE,
) -> WordFrequencyGate:
    """Evaluate gate A from fixed held-out direction scores.

    Args:
        scores: Held-out direction score per concept.
        y: One log count per concept.
        groups: Group label per concept.
        controls: Existing controls, one column per name.
        control_names: Names of the existing control columns.
        word_frequency: Zipf frequency per concept.
        has_word_frequency: Whether the Zipf frequency is above zero.
        min_size: Minimum group size for within-group means.

    Returns:
        Statistics and the outcome of both pass rules: the partial Spearman
        after all controls is at least MIN_PARTIAL_SPEARMAN, and the
        direction's within-group mean exceeds the absolute within-group mean
        of word frequency alone.

    Raises:
        ValueError: Control columns do not match the names.
    """
    existing = np.asarray(controls, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if existing.shape != (len(target), len(control_names)):
        raise ValueError("Control columns must match control names")
    frequency = np.asarray(word_frequency, dtype=np.float64)
    indicator = np.asarray(has_word_frequency, dtype=np.float64)
    direction = seen.within_group_spearman(scores, target, groups, min_size)
    word = seen.within_group_spearman(frequency, target, groups, min_size)
    partial = seen.partial_spearman(
        scores, target, np.column_stack((existing, frequency, indicator))
    )

    if partial is not None and partial >= MIN_PARTIAL_SPEARMAN:
        partial_detail = (
            f"Partial Spearman after all controls {_format(partial)} is at "
            f"least {MIN_PARTIAL_SPEARMAN:.2f}."
        )
    else:
        partial_detail = (
            f"Partial Spearman after all controls {_format(partial)} is "
            f"below {MIN_PARTIAL_SPEARMAN:.2f}."
        )
    beats = (
        direction.mean is not None
        and word.mean is not None
        and direction.mean > abs(word.mean)
    )
    relation = "exceeds" if beats else "does not exceed"
    word_size = None if word.mean is None else abs(word.mean)
    beats_detail = (
        f"Direction within-group rho {_format(direction.mean)} {relation} "
        f"the absolute word frequency within-group rho {_format(word_size)}."
    )
    return WordFrequencyGate(
        direction_within_group=direction,
        direction_spearman=seen.spearman(scores, target),
        word_frequency_within_group=word,
        word_frequency_spearman=seen.spearman(frequency, target),
        has_word_frequency_within_group=seen.within_group_spearman(
            indicator, target, groups, min_size
        ),
        partial_spearman=partial,
        partial_spearman_existing_controls=seen.partial_spearman(
            scores, target, existing
        ),
        control_names=(*control_names, *WORD_FREQUENCY_CONTROLS),
        conditions=(
            Condition(
                "A",
                "partial_spearman",
                partial is not None and partial >= MIN_PARTIAL_SPEARMAN,
                partial_detail,
            ),
            Condition("A", "beats_word_frequency", beats, beats_detail),
        ),
    )


@dataclasses.dataclass(frozen=True)
class SpecificityGate:
    """Gate B: whether each direction is specific to its own corpus.

    Attributes:
        models: Row labels of the matrix.
        corpora: Column labels; corpus i is model i's training corpus.
        matrix: Held-out within-group Spearman for each model and corpus.
        per_group: Per-group Spearman by model, corpus and group.
        statistic: Diagonal mean minus off-diagonal mean (D).
        interval: Percentile bootstrap interval of D.
        interval_level: Coverage of the interval.
        bootstrap_samples: D for each resample.
        n_resamples: Number of stratified resamples.
        seed: Resampling seed.
        note: What the bootstrap does and does not resample.
        conditions: Outcomes of the two pass rules.
    """

    models: tuple[str, ...]
    corpora: tuple[str, ...]
    matrix: tuple[tuple[float | None, ...], ...]
    per_group: dict[str, dict[str, dict[str, float | None]]]
    statistic: float | None
    interval: tuple[float | None, float | None]
    interval_level: float
    bootstrap_samples: tuple[float | None, ...]
    n_resamples: int
    seed: int
    note: str
    conditions: tuple[Condition, ...]

    @property
    def passed(self) -> bool:
        """Whether every condition holds."""
        return all(item.passed for item in self.conditions)

    def to_dict(self) -> dict[str, object]:
        """Returns the matrix, statistic and conditions as a JSON-ready dict."""
        return {**dataclasses.asdict(self), "passed": self.passed}


def _difference(matrix: _arrays.FloatArray) -> float | None:
    if not np.isfinite(matrix).all():
        return None
    diagonal = np.eye(len(matrix), dtype=bool)
    return float(matrix[diagonal].mean() - matrix[~diagonal].mean())


def _cell_means(
    scores: _arrays.FloatArray,
    targets: _arrays.FloatArray,
    groups: npt.NDArray[np.generic],
    min_size: int,
) -> tuple[_arrays.FloatArray, list[list[seen.WithinGroup]]]:
    cells = [
        [
            seen.within_group_spearman(
                scores[m, c], targets[c], groups, min_size
            )
            for c in range(scores.shape[1])
        ]
        for m in range(scores.shape[0])
    ]
    matrix = np.array(
        [
            [np.nan if cell.mean is None else cell.mean for cell in row]
            for row in cells
        ],
        dtype=np.float64,
    )
    return matrix, cells


def _off_diagonal_maxima(
    matrix: _arrays.FloatArray, models: Sequence[str], corpora: Sequence[str]
) -> list[str]:
    problems = []
    for axis, labels, others in ((1, models, corpora), (0, corpora, models)):
        kind = "Row" if axis == 1 else "Column"
        for i, label in enumerate(labels):
            line = matrix[i] if axis == 1 else matrix[:, i]
            if not np.isfinite(line).all():
                problems.append(f"{kind} {label} has an undefined cell.")
                continue
            off = np.delete(line, i)
            if line[i] > off.max():
                continue
            j = int(np.argmax(np.where(np.arange(len(line)) == i, -2, line)))
            problems.append(
                f"{kind} {label}: maximum {line[j]:.3f} is at {others[j]}, "
                f"not on the diagonal ({line[i]:.3f})."
            )
    return problems


def specificity_from_scores(
    scores: npt.ArrayLike,
    targets: npt.ArrayLike,
    groups: npt.ArrayLike,
    *,
    models: Sequence[str],
    corpora: Sequence[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    min_size: int = MIN_GROUP_SIZE,
) -> SpecificityGate:
    """Evaluate gate B from fixed held-out scores.

    Args:
        scores: Array (models, corpora, concepts) of held-out scores, where
            scores[m, c] comes from a direction fit to corpus c on model m.
        targets: Array (corpora, concepts) of log counts.
        groups: Group label per concept.
        models: Model names; model i was trained on corpus i.
        corpora: Corpus names in the same order.
        n_resamples: Number of stratified bootstrap resamples.
        seed: Resampling seed.
        min_size: Minimum group size for within-group means.

    Returns:
        The matrix R, D with its percentile interval, and both pass rules:
        the interval's lower bound is above zero, and every row and column
        maximum of R is on the diagonal (strictly).

    Raises:
        ValueError: Shapes or labels do not form a square model-corpus design.
    """
    values = np.asarray(scores, dtype=np.float64)
    counts = np.asarray(targets, dtype=np.float64)
    labels = np.asarray(groups)
    n_models, n_corpora = len(models), len(corpora)
    if (
        n_models != n_corpora
        or n_models < 2
        or values.shape != (n_models, n_corpora, len(labels))
        or counts.shape != (n_corpora, len(labels))
    ):
        raise ValueError(
            "Scores must pair each model with its corpus on the diagonal"
        )
    matrix, cells = _cell_means(values, counts, labels, min_size)
    statistic = _difference(matrix)

    rng = np.random.default_rng(seed)
    rows = list(_arrays.group_indices(labels).values())
    samples: list[float | None] = []
    for _ in range(n_resamples):
        index = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in rows]
        )
        resampled, _ = _cell_means(
            values[:, :, index], counts[:, index], labels[index], min_size
        )
        samples.append(_difference(resampled))
    finite = [value for value in samples if value is not None]
    tail = 100 * (1 - INTERVAL_LEVEL) / 2
    low, high = (
        (
            float(np.percentile(finite, tail)),
            float(np.percentile(finite, 100 - tail)),
        )
        if finite
        else (None, None)
    )

    above = low is not None and low > 0
    interval_detail = (
        f"D = {_format(statistic)}; the lower bound of its "
        f"{INTERVAL_LEVEL:.0%} interval {_format(low)} is "
        f"{'above' if above else 'not above'} 0 "
        f"(upper {_format(high)})."
    )
    problems = _off_diagonal_maxima(matrix, models, corpora)
    diagonal_detail = (
        " ".join(problems)
        if problems
        else "Every row and column maximum of R is on the diagonal."
    )
    return SpecificityGate(
        models=tuple(models),
        corpora=tuple(corpora),
        matrix=tuple(
            tuple(None if np.isnan(value) else float(value) for value in row)
            for row in matrix
        ),
        per_group={
            model: {
                corpus: cells[m][c].per_group
                for c, corpus in enumerate(corpora)
            }
            for m, model in enumerate(models)
        },
        statistic=statistic,
        interval=(low, high),
        interval_level=INTERVAL_LEVEL,
        bootstrap_samples=tuple(samples),
        n_resamples=n_resamples,
        seed=seed,
        note=BOOTSTRAP_NOTE,
        conditions=(
            Condition("B", "interval_above_zero", above, interval_detail),
            Condition("B", "diagonal_maxima", not problems, diagonal_detail),
        ),
    )


def specificity_gate(
    xs: Sequence[npt.ArrayLike],
    targets: npt.ArrayLike,
    groups: npt.ArrayLike,
    *,
    models: Sequence[str],
    corpora: Sequence[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    min_size: int = MIN_GROUP_SIZE,
) -> SpecificityGate:
    """Fit every model-corpus direction held out by group, then gate B.

    Args:
        xs: Normalized concept embeddings per model, rows aligned with targets.
        targets: Array (corpora, concepts) of log counts.
        groups: Group label per concept.
        models: Model names; model i was trained on corpus i.
        corpora: Corpus names in the same order.
        n_resamples: Number of stratified bootstrap resamples.
        seed: Seed for folds and resampling.
        min_size: Minimum group size for within-group means.

    Returns:
        The gate B result from ridge directions with leave-one-group-out
        scores.
    """
    counts = np.asarray(targets, dtype=np.float64)
    scores = np.stack(
        [
            np.stack(
                [
                    seen.out_of_fold_scores(
                        x, target, groups, "ridge", "logo", seed=seed
                    )
                    for target in counts
                ]
            )
            for x in xs
        ]
    )
    return specificity_from_scores(
        scores,
        counts,
        groups,
        models=models,
        corpora=corpora,
        n_resamples=n_resamples,
        seed=seed,
        min_size=min_size,
    )


@dataclasses.dataclass(frozen=True)
class GatesDecision:
    """The P2 prime or P3 choice and the conditions behind it.

    Attributes:
        decision: CONTINUE or MOVE.
        reasons: Every failed condition, or every passed one on CONTINUE.
        conditions: All conditions of both gates.
    """

    decision: str
    reasons: tuple[str, ...]
    conditions: tuple[Condition, ...]

    def to_dict(self) -> dict[str, object]:
        """Returns the decision, reasons and conditions as a JSON-ready dict."""
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "conditions": [
                dataclasses.asdict(item) for item in self.conditions
            ],
        }


def decide_gates(
    word: WordFrequencyGate, specificity: SpecificityGate
) -> GatesDecision:
    """Continue with P2 prime only if gates A and B both pass.

    Args:
        word: Gate A result.
        specificity: Gate B result.

    Returns:
        CONTINUE with the passed conditions, or MOVE with every failed one.
    """
    conditions = (*word.conditions, *specificity.conditions)
    failed = [item for item in conditions if not item.passed]
    shown = failed or list(conditions)
    return GatesDecision(
        MOVE if failed else CONTINUE,
        tuple(f"Gate {item.gate}: {item.detail}" for item in shown),
        conditions,
    )
