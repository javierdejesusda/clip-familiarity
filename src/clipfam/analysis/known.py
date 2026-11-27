"""Held-out image analysis for zero-shot correctness."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
import dataclasses

import numpy as np
from numpy import typing as npt
from scipy import special
from sklearn import linear_model
from sklearn import metrics

from clipfam.analysis import _arrays
from clipfam.analysis import seen

_BASELINE = ("mcm", "norm")
_ADDITIONS = ("seen_image", "seen_text", "known")
_STACKS = (
    ("mcm",),
    ("norm",),
    _BASELINE,
    *((*_BASELINE, addition) for addition in _ADDITIONS),
)

type _FoldFeatures = Callable[
    [_arrays.Indices, _arrays.Indices],
    tuple[dict[str, _arrays.FloatArray], dict[str, _arrays.FloatArray]],
]


@dataclasses.dataclass(frozen=True)
class ZeroShot:
    """Zero-shot predictions and confidence in image row order."""

    pred: _arrays.Indices
    correct: npt.NDArray[np.bool_] | None
    mcm: _arrays.FloatArray

    def to_dict(self) -> dict[str, object]:
        """Export predictions, confidence and optional outcomes for JSON."""
        return {
            "pred": self.pred.tolist(),
            "correct": None if self.correct is None else self.correct.tolist(),
            "mcm": self.mcm.tolist(),
        }


@dataclasses.dataclass(frozen=True)
class DirectionResult:
    """Full-data direction for cosine comparisons and held-out projections."""

    direction: _arrays.FloatArray
    scores: _arrays.FloatArray

    def to_dict(self) -> dict[str, object]:
        """Export the unit direction and held-out projections for JSON."""
        return {
            "direction": self.direction.tolist(),
            "scores": self.scores.tolist(),
        }


@dataclasses.dataclass(frozen=True)
class CosineBand:
    """Observed cosine and two absolute 95th-percentile null thresholds."""

    cosine: float | None
    random_abs_q95: float
    permutation_abs_q95: float | None
    permutation_samples: tuple[float | None, ...]

    def to_dict(self) -> dict[str, object]:
        """Export the cosine and its null comparisons for JSON."""
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class KnownResult:
    """Image-side fits, held-out discrimination and direction cosines."""

    known: DirectionResult
    seen_image: DirectionResult
    auroc: dict[str, float | None]
    cosines: dict[str, CosineBand]

    def to_dict(self) -> dict[str, object]:
        """Export fits, AUROCs and cosine comparisons for JSON."""
        return {
            "known": self.known.to_dict(),
            "seen_image": self.seen_image.to_dict(),
            "auroc": dict(self.auroc),
            "cosines": {
                name: value.to_dict() for name, value in self.cosines.items()
            },
        }


def zero_shot(
    image_x: npt.ArrayLike,
    class_text_x: npt.ArrayLike,
    logit_scale: float,
    labels: npt.ArrayLike | None = None,
) -> ZeroShot:
    """Classify images with cosine logits and maximum softmax confidence.

    Args:
        image_x: Matrix with one embedding row per image.
        class_text_x: Matrix with one template-ensemble row per class.
        logit_scale: Positive multiplier of cosine logits in arXiv:2211.13445,
            equation 1 (the inverse temperature, not its logarithm).
        labels: Optional true class indices in class_text_x row order.

    Returns:
        Predicted class indices, optional correctness, and MCM values.

    Raises:
        ValueError: If the scale is not positive and finite, or labels do
            not index one class per image.
    """
    if not np.isfinite(logit_scale) or logit_scale <= 0:
        raise ValueError("Logit scale must be positive and finite")
    images = _arrays.unit_rows(np.asarray(image_x, dtype=np.float64))
    texts = _arrays.unit_rows(np.asarray(class_text_x, dtype=np.float64))
    pred = np.empty(len(images), dtype=np.intp)
    mcm = np.empty(len(images))
    batch_size = 4096
    for start in range(0, len(images), batch_size):
        rows = slice(start, start + batch_size)
        cosine = images[rows] @ texts.T
        pred[rows] = cosine.argmax(axis=1)
        # Center before scaling so large scales cannot overflow the maximum.
        centered = cosine - cosine.max(axis=1, keepdims=True)
        mcm[rows] = np.exp(-special.logsumexp(logit_scale * centered, axis=1))
    correct = None
    if labels is not None:
        targets = np.asarray(labels)
        if (
            targets.shape != pred.shape
            or not np.issubdtype(targets.dtype, np.integer)
            or np.any((targets < 0) | (targets >= len(texts)))
        ):
            raise ValueError("Labels must index one valid class per image")
        correct = pred == targets
    return ZeroShot(pred, correct, mcm)


def _logistic(seed: int) -> linear_model.LogisticRegression:
    return linear_model.LogisticRegression(max_iter=1000, random_state=seed)


def _known_direction(
    x: _arrays.FloatArray, correct: npt.NDArray[np.bool_], seed: int
) -> _arrays.FloatArray:
    if len(np.unique(correct)) < 2:
        return np.zeros(x.shape[1])
    coefficients = _logistic(seed).fit(x, correct).coef_
    return np.asarray(
        _arrays.unit_rows(np.asarray(coefficients))[0], dtype=np.float64
    )


def _image_seen_direction(
    x: _arrays.FloatArray, y: _arrays.FloatArray, alpha: float
) -> _arrays.FloatArray:
    if np.ptp(y) == 0:
        return np.zeros(x.shape[1])
    coefficients = linear_model.Ridge(alpha=alpha).fit(x, y).coef_
    return np.asarray(
        _arrays.unit_rows(np.asarray(coefficients)[None])[0], dtype=np.float64
    )


def _class_counts(
    groups: npt.NDArray[np.generic], y: _arrays.FloatArray
) -> tuple[_arrays.FloatArray, _arrays.Indices]:
    _, first, inverse = np.unique(
        groups, return_index=True, return_inverse=True
    )
    counts = y[first]
    if np.any(y != counts[inverse]):
        raise ValueError("Every image in a class must have the same log count")
    return counts, inverse


def _direction_result(
    x: _arrays.FloatArray,
    groups: npt.NDArray[np.generic],
    fit: Callable[[_arrays.Indices], _arrays.FloatArray],
    n_splits: int,
    seed: int,
) -> DirectionResult:
    scores = np.empty(len(x))
    for train, test in _arrays.class_folds(groups, n_splits, seed):
        scores[test] = x[test] @ fit(train)
    return DirectionResult(fit(np.arange(len(x))), scores)


def fit_known_direction(
    x: npt.ArrayLike,
    correct: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_splits: int = 5,
    seed: int = 0,
) -> DirectionResult:
    """Fit logistic directions for correctness with held-out image classes.

    Args:
        x: Matrix of normalized image embeddings.
        correct: One binary zero-shot outcome per image.
        groups: True class label per image.
        n_splits: Maximum number of class folds.
        seed: Random seed for class splits and fitting.

    Returns:
        Full-data direction and out-of-fold projections in input row order.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    targets = np.asarray(correct, dtype=bool)
    return _direction_result(
        embeddings,
        np.asarray(groups),
        lambda rows: _known_direction(embeddings[rows], targets[rows], seed),
        n_splits,
        seed,
    )


def fit_image_seen_direction(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_splits: int = 5,
    seed: int = 0,
    *,
    alpha: float = 1.0,
) -> DirectionResult:
    """Fit ridge exposure directions with held-out image classes.

    Args:
        x: Matrix of normalized image embeddings.
        y: Class log count repeated for each image of that class.
        groups: True class label per image.
        n_splits: Maximum number of class folds.
        seed: Random seed for class splits.
        alpha: Fixed ridge regularization strength.

    Returns:
        Full-data direction and out-of-fold projections in input row order.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    counts = np.asarray(y, dtype=np.float64)
    labels = np.asarray(groups)
    _class_counts(labels, counts)
    return _direction_result(
        embeddings,
        labels,
        lambda rows: _image_seen_direction(
            embeddings[rows], counts[rows], alpha
        ),
        n_splits,
        seed,
    )


def _stack_predict(
    train: _arrays.FloatArray,
    test: _arrays.FloatArray,
    correct: npt.NDArray[np.bool_],
    seed: int,
) -> _arrays.FloatArray:
    keep: list[int] = []
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    for i, column in enumerate(train.T):
        if (
            scale[i] > 0
            and np.ptp(column) > 0
            and not any(
                np.array_equal(column, train[:, previously_kept])
                for previously_kept in keep
            )
        ):
            keep.append(i)
    if not keep:
        return np.full(len(test), 0.5)
    if len(np.unique(correct)) < 2:
        return np.full(len(test), float(correct[0]))
    model = _logistic(seed).fit(
        (train[:, keep] - center[keep]) / scale[keep], correct
    )
    prediction: _arrays.FloatArray = model.predict_proba(
        (test[:, keep] - center[keep]) / scale[keep]
    )[:, 1]
    return prediction


def _auroc_table(
    correct: npt.NDArray[np.bool_],
    groups: npt.NDArray[np.generic],
    features_for_fold: _FoldFeatures,
    n_splits: int,
    seed: int,
) -> dict[str, float | None]:
    if len(np.unique(correct)) < 2:
        return {"+".join(stack): None for stack in _STACKS}

    scores = {stack: np.empty(len(correct)) for stack in _STACKS}
    for train, test in _arrays.class_folds(groups, n_splits, seed):
        fit_features, test_features = features_for_fold(train, test)
        for stack in _STACKS:
            scores[stack][test] = _stack_predict(
                np.column_stack([fit_features[name] for name in stack]),
                np.column_stack([test_features[name] for name in stack]),
                correct[train],
                seed,
            )
    return {
        "+".join(stack): float(metrics.roc_auc_score(correct, values))
        for stack, values in scores.items()
    }


def auroc_table(
    correct: npt.ArrayLike,
    features: dict[str, npt.ArrayLike],
    groups: npt.ArrayLike,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, float | None]:
    """Evaluate fixed feature sets with class-held-out logistic stackers.

    Use run_known instead if any features were fit on these data. A globally
    precomputed OOF feature vector can leak outer test labels into the
    stacker's training data.

    Args:
        correct: One binary zero-shot outcome per image.
        features: Fixed per-image arrays keyed by mcm, norm, seen_image,
            seen_text, and known.
        groups: True class label per image.
        n_splits: Maximum number of class folds.
        seed: Random seed for class splits and fitting.

    Returns:
        AUROC per feature stack, or None for an undefined AUROC.
    """
    columns = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in features.items()
    }

    def features_for_fold(
        train: _arrays.Indices, test: _arrays.Indices
    ) -> tuple[dict[str, _arrays.FloatArray], dict[str, _arrays.FloatArray]]:
        return (
            {name: values[train] for name, values in columns.items()},
            {name: values[test] for name, values in columns.items()},
        )

    return _auroc_table(
        np.asarray(correct, dtype=bool),
        np.asarray(groups),
        features_for_fold,
        n_splits,
        seed,
    )


def _cosine(u: npt.ArrayLike, v: npt.ArrayLike, dim: int) -> float | None:
    pair = np.asarray([u, v], dtype=np.float64)
    if pair.shape != (2, dim):
        raise ValueError("Both directions must match the declared dimension")
    if np.any(np.linalg.norm(pair, axis=1) == 0):
        return None
    left, right = _arrays.unit_rows(pair)
    return float(np.clip(left @ right, -1, 1))


def _random_cosine_threshold(dim: int, n_random: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    dots = np.empty(n_random)
    batch_size = 2048
    for start in range(0, n_random, batch_size):
        count = min(batch_size, n_random - start)
        left = _arrays.unit_rows(rng.normal(size=(count, dim)))
        right = _arrays.unit_rows(rng.normal(size=(count, dim)))
        dots[start : start + count] = np.einsum("ij,ij->i", left, right)
    return float(np.quantile(np.abs(dots), 0.95))


def _cosine_comparison(
    u: npt.ArrayLike,
    v: npt.ArrayLike,
    dim: int,
    random_threshold: float,
    permuted_pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]],
) -> CosineBand:
    samples = tuple(_cosine(left, right, dim) for left, right in permuted_pairs)
    valid = [abs(value) for value in samples if value is not None]
    return CosineBand(
        _cosine(u, v, dim),
        random_threshold,
        float(np.quantile(valid, 0.95)) if valid else None,
        samples,
    )


def cosine_band(
    u: npt.ArrayLike,
    v: npt.ArrayLike,
    dim: int,
    n_random: int = 10_000,
    seed: int = 0,
    *,
    permuted_pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]] = (),
) -> CosineBand:
    """Compare two directions against isotropic and optional refit nulls.

    Args:
        u: First direction.
        v: Second direction.
        dim: Embedding dimension.
        n_random: Number of independent uniform unit-vector pairs.
        seed: Random seed for the pairs.
        permuted_pairs: Directions fitted on shuffled training targets.

    Returns:
        Observed cosine and absolute 95th percentiles for the two nulls.
    """
    return _cosine_comparison(
        u,
        v,
        dim,
        _random_cosine_threshold(dim, n_random, seed),
        permuted_pairs,
    )


def _nested_directions(
    x: _arrays.FloatArray,
    correct: npt.NDArray[np.bool_],
    labels: npt.NDArray[np.generic],
    counts: _arrays.FloatArray,
    train: _arrays.Indices,
    test: _arrays.Indices,
    n_splits: int,
    seed: int,
    alpha: float,
) -> tuple[dict[str, _arrays.FloatArray], dict[str, _arrays.FloatArray]]:
    def projections(
        fit: _arrays.Indices, project: _arrays.Indices
    ) -> tuple[_arrays.FloatArray, _arrays.FloatArray]:
        return (
            x[project] @ _known_direction(x[fit], correct[fit], seed),
            x[project] @ _image_seen_direction(x[fit], counts[fit], alpha),
        )

    known_train = np.zeros(len(train))
    seen_train = np.zeros(len(train))
    if len(np.unique(labels[train])) > 1:
        for fit, held in _arrays.class_folds(labels[train], n_splits, seed):
            known_train[held], seen_train[held] = projections(
                train[fit], train[held]
            )
    known_test, seen_test = projections(train, test)
    return (
        {"known": known_train, "seen_image": seen_train},
        {"known": known_test, "seen_image": seen_test},
    )


def _direction_cosines(
    embeddings: _arrays.FloatArray,
    targets: npt.NDArray[np.bool_],
    labels: npt.NDArray[np.generic],
    image_counts: _arrays.FloatArray,
    directions: dict[str, _arrays.FloatArray],
    shuffled_seen_text: SequenceOfDirections,
    n_random: int,
    n_permutations: int,
    seed: int,
    alpha: float,
) -> dict[str, CosineBand]:
    pairs = (
        ("known", "seen_image"),
        ("known", "seen_text"),
        ("seen_image", "seen_text"),
    )
    rng = np.random.default_rng(seed)
    class_counts, inverse = _class_counts(labels, image_counts)
    shuffled: dict[str, list[_arrays.FloatArray]] = {
        "known": [],
        "seen_image": [],
        "seen_text": [],
    }
    for i in range(n_permutations):
        shuffled["known"].append(
            _known_direction(embeddings, rng.permutation(targets), seed)
        )
        shuffled["seen_image"].append(
            _image_seen_direction(
                embeddings, rng.permutation(class_counts)[inverse], alpha
            )
        )
        shuffled["seen_text"].append(
            np.asarray(shuffled_seen_text[i], dtype=np.float64)
            if shuffled_seen_text
            else directions["seen_text"]
        )

    dim = embeddings.shape[1]
    random_threshold = _random_cosine_threshold(dim, n_random, seed)
    return {
        f"{left}_vs_{right}": _cosine_comparison(
            directions[left],
            directions[right],
            dim,
            random_threshold,
            zip(shuffled[left], shuffled[right], strict=True),
        )
        for left, right in pairs
    }


type SequenceOfDirections = tuple[npt.ArrayLike, ...]


def run_known(
    x: npt.ArrayLike,
    correct: npt.ArrayLike,
    groups: npt.ArrayLike,
    y: npt.ArrayLike,
    seen_text_direction: npt.ArrayLike,
    mcm: npt.ArrayLike,
    norm: npt.ArrayLike,
    *,
    seen_text_data: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]
    | None = None,
    n_splits: int = 5,
    n_random: int = 10_000,
    n_permutations: int = 100,
    seed: int = 0,
    alpha: float = 1.0,
) -> KnownResult:
    """Evaluate image exposure, correctness and cross-modal direction overlap.

    Args:
        x: Matrix of normalized image embeddings.
        correct: One binary zero-shot outcome per image.
        groups: True class label per image.
        y: Class log count repeated for each image of that class.
        seen_text_direction: Fixed text exposure direction from the text run.
        mcm: Maximum softmax confidence per image.
        norm: Pre-normalization embedding norm per image.
        seen_text_data: Optional text embeddings, counts, and groups for
            within-group permutation refits. When omitted the text direction
            stays fixed and the image-side directions are refit.
        n_splits: Maximum number of class folds.
        n_random: Number of random pairs for the isotropic cosine band.
        n_permutations: Number of permutation direction refits.
        seed: Random seed for splits, fitting and null comparisons.
        alpha: Fixed image exposure ridge regularization strength.

    Returns:
        Direction fits, nested held-out AUROCs and cosine comparisons.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    targets = np.asarray(correct, dtype=bool)
    labels = np.asarray(groups)
    counts = np.asarray(y, dtype=np.float64)
    text_direction = np.asarray(seen_text_direction, dtype=np.float64)
    known = fit_known_direction(embeddings, targets, labels, n_splits, seed)
    seen_image = fit_image_seen_direction(
        embeddings, counts, labels, n_splits, seed, alpha=alpha
    )
    fixed_features = {
        "mcm": np.asarray(mcm, dtype=np.float64),
        "norm": np.asarray(norm, dtype=np.float64),
        "seen_text": embeddings @ text_direction,
    }

    def features_for_fold(
        train: _arrays.Indices, test: _arrays.Indices
    ) -> tuple[dict[str, _arrays.FloatArray], dict[str, _arrays.FloatArray]]:
        fit, held = _nested_directions(
            embeddings,
            targets,
            labels,
            counts,
            train,
            test,
            n_splits,
            seed,
            alpha,
        )
        fit.update(
            {name: values[train] for name, values in fixed_features.items()}
        )
        held.update(
            {name: values[test] for name, values in fixed_features.items()}
        )
        return fit, held

    shuffled_text: SequenceOfDirections = ()
    if seen_text_data is not None:
        shuffled_text = tuple(
            seen.permuted_directions(
                *seen_text_data,
                method="ridge",
                n_permutations=n_permutations,
                seed=seed,
            )
        )
    return KnownResult(
        known,
        seen_image,
        _auroc_table(targets, labels, features_for_fold, n_splits, seed),
        _direction_cosines(
            embeddings,
            targets,
            labels,
            counts,
            {
                "known": known.direction,
                "seen_image": seen_image.direction,
                "seen_text": text_direction,
            },
            shuffled_text,
            n_random,
            n_permutations,
            seed,
            alpha,
        ),
    )
