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

_CONFIDENCES = ("mcm", "msp")
_ADDITIONS = ("seen_image", "seen_text", "known")
_STACKS = (
    ("mcm",),
    ("msp",),
    ("norm",),
    *((name, "norm") for name in _CONFIDENCES),
    *((name, "norm", extra) for name in _CONFIDENCES for extra in _ADDITIONS),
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
    msp: _arrays.FloatArray

    def to_dict(self) -> dict[str, object]:
        """Export predictions, confidence and optional outcomes for JSON."""
        return {
            "pred": self.pred.tolist(),
            "correct": None if self.correct is None else self.correct.tolist(),
            "mcm": self.mcm.tolist(),
            "msp": self.msp.tolist(),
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
    """Observed cosine and absolute 95th percentiles of the nulls."""

    cosine: float | None
    random_abs_q95: float
    permutation_abs_q95: float | None
    permutation_samples: tuple[float | None, ...]
    covariance_abs_q95: float | None = None
    covariance_samples: tuple[float | None, ...] = ()

    @property
    def decision_abs_q95(self) -> float | None:
        """Require the observed cosine to clear both fitted null bands."""
        if self.covariance_abs_q95 is None or self.permutation_abs_q95 is None:
            return None
        return max(self.covariance_abs_q95, self.permutation_abs_q95)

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
    seen_text_scores: _arrays.FloatArray | None = None

    def to_dict(self) -> dict[str, object]:
        """Export fits, AUROCs and cosine comparisons for JSON."""
        return {
            "known": self.known.to_dict(),
            "seen_image": self.seen_image.to_dict(),
            "auroc": dict(self.auroc),
            "seen_text_scores": (
                None
                if self.seen_text_scores is None
                else self.seen_text_scores.tolist()
            ),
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
        logit_scale: Positive CLIP logit multiplier for MSP, not its logarithm.
            MCM uses the default temperature of 1 from arXiv:2211.13445.
        labels: Optional true class indices in class_text_x row order.

    Returns:
        Predicted indices, optional correctness, MCM and MSP values.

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
    msp = np.empty(len(images))
    batch_size = 4096
    for start in range(0, len(images), batch_size):
        rows = slice(start, start + batch_size)
        cosine = images[rows] @ texts.T
        pred[rows] = cosine.argmax(axis=1)
        # Center before scaling so large scales cannot overflow the maximum.
        centered = cosine - cosine.max(axis=1, keepdims=True)
        mcm[rows] = np.exp(-special.logsumexp(centered, axis=1))
        msp[rows] = np.exp(-special.logsumexp(logit_scale * centered, axis=1))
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
    return ZeroShot(pred, correct, mcm, msp)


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
        features: Fixed per-image arrays keyed by mcm, msp, norm, seen_image,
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
    gaussian_pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]] = (),
) -> CosineBand:
    def get_band(
        pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]],
    ) -> tuple[float | None, tuple[float | None, ...]]:
        samples = tuple(_cosine(left, right, dim) for left, right in pairs)
        valid = [abs(value) for value in samples if value is not None]
        return (float(np.quantile(valid, 0.95)) if valid else None), samples

    permutation_threshold, permutation_samples = get_band(permuted_pairs)
    covariance_threshold, covariance_samples = get_band(gaussian_pairs)
    return CosineBand(
        _cosine(u, v, dim),
        random_threshold,
        permutation_threshold,
        permutation_samples,
        covariance_threshold,
        covariance_samples,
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


type _TextData = tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]
type _TextNulls = tuple[_arrays.FloatArray, _arrays.FloatArray]


def _direction_cosines(
    embeddings: _arrays.FloatArray,
    targets: npt.NDArray[np.bool_],
    labels: npt.NDArray[np.generic],
    image_counts: _arrays.FloatArray,
    directions: dict[str, _arrays.FloatArray],
    text_nulls: _TextNulls,
    n_random: int,
    seed: int,
    alpha: float,
) -> dict[str, CosineBand]:
    pairs = (
        ("known", "seen_image"),
        ("known", "seen_text"),
        ("seen_image", "seen_text"),
    )
    class_counts, inverse = _class_counts(labels, image_counts)
    sizes = np.bincount(inverse)
    successes = np.bincount(inverse, weights=targets)
    class_accuracy = successes / sizes
    # Half-count smoothing keeps the empirical class log-odds finite.
    logits = special.logit((successes + 0.5) / (sizes + 1))
    rng_perm, rng_gaussian = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(seed).spawn(2)
    )

    def refit_null(
        text: _arrays.FloatArray, rng: np.random.Generator, *, gaussian: bool
    ) -> dict[str, _arrays.FloatArray]:
        known_samples = []
        image_samples = []
        for _ in text:
            if gaussian:
                rates = special.expit(
                    rng.normal(logits.mean(), logits.std(), len(class_counts))
                )
                counts = rng.normal(size=len(class_counts))
            else:
                rates = rng.permutation(class_accuracy)
                counts = rng.permutation(class_counts)
            correct = rng.random(len(targets)) < rates[inverse]
            known_samples.append(_known_direction(embeddings, correct, seed))
            image_samples.append(
                _image_seen_direction(embeddings, counts[inverse], alpha)
            )
        return {
            "known": np.asarray(known_samples, dtype=np.float64),
            "seen_image": np.asarray(image_samples, dtype=np.float64),
            "seen_text": text,
        }

    permutation = refit_null(text_nulls[0], rng_perm, gaussian=False)
    covariance = refit_null(text_nulls[1], rng_gaussian, gaussian=True)
    dim = embeddings.shape[1]
    isotropic = _random_cosine_threshold(dim, n_random, seed)
    return {
        f"{left}_vs_{right}": _cosine_comparison(
            directions[left],
            directions[right],
            dim,
            isotropic,
            zip(permutation[left], permutation[right], strict=True),
            zip(covariance[left], covariance[right], strict=True),
        )
        for left, right in pairs
    }


def run_known(
    x: npt.ArrayLike,
    correct: npt.ArrayLike,
    groups: npt.ArrayLike,
    y: npt.ArrayLike,
    seen_text_direction: npt.ArrayLike,
    mcm: npt.ArrayLike,
    norm: npt.ArrayLike,
    *,
    msp: npt.ArrayLike,
    seen_text_data: _TextData | None = None,
    seen_text_concepts: npt.ArrayLike | None = None,
    image_concepts: npt.ArrayLike | None = None,
    n_splits: int = 5,
    n_random: int = 10_000,
    n_permutations: int = 100,
    n_covariance: int | None = None,
    seed: int = 0,
    alpha: float = 1.0,
) -> KnownResult:
    """Evaluate image exposure, correctness and cross-modal direction overlap.

    Args:
        x: Matrix of normalized image embeddings.
        correct: One binary zero-shot outcome per image.
        groups: True class label per image.
        y: Class log count repeated for each image of that class.
        seen_text_direction: Full-data text direction for cosine comparisons.
        mcm: Maximum softmax over unscaled cosine similarities per image.
        norm: Pre-normalization embedding norm per image.
        msp: Maximum softmax over CLIP-scaled logits per image.
        seen_text_data: Text embeddings, counts and permutation strata. When
            omitted, the supplied text direction must be independent of these
            image classes and is used as-is.
        seen_text_concepts: Concept identifier per text row. Required when
            supplying seen_text_data.
        image_concepts: Matching concept name per image row. Defaults to
            the true class labels if they already use the concept IDs. Every
            image concept must be present when refitting from text data.
        n_splits: Maximum number of class folds.
        n_random: Number of random pairs for the isotropic cosine band.
        n_permutations: Number of permutation direction refits.
        n_covariance: Number of Gaussian-target refits (same as permutations
            by default).
        seed: Random seed for splits, fitting and null comparisons.
        alpha: Fixed image exposure ridge regularization strength.

    Returns:
        Direction fits, nested held-out AUROCs and cosine comparisons.

    Raises:
        ValueError: Text refit data and matching concept IDs are inconsistent.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    targets = np.asarray(correct, dtype=bool)
    labels = np.asarray(groups)
    counts = np.asarray(y, dtype=np.float64)
    text_direction = np.asarray(seen_text_direction, dtype=np.float64)
    text_concepts = np.asarray(seen_text_concepts)
    image_ids = labels if image_concepts is None else np.asarray(image_concepts)
    if image_ids.shape != labels.shape:
        raise ValueError("Image concept IDs must match image rows")
    if (seen_text_data is None) != (seen_text_concepts is None) or (
        seen_text_data is not None
        and text_concepts.shape != (len(np.asarray(seen_text_data[0])),)
    ):
        raise ValueError("Text refits require one matching concept ID per row")
    if seen_text_data is not None:
        missing = np.setdiff1d(image_ids, text_concepts)
        if missing.size:
            names = ", ".join(map(str, missing))
            raise ValueError(f"Image concepts missing from text refit: {names}")

    known = fit_known_direction(embeddings, targets, labels, n_splits, seed)
    seen_image = fit_image_seen_direction(
        embeddings, counts, labels, n_splits, seed, alpha=alpha
    )
    fixed_features = {
        "mcm": np.asarray(mcm, dtype=np.float64),
        "msp": np.asarray(msp, dtype=np.float64),
        "norm": np.asarray(norm, dtype=np.float64),
    }
    n_covariance = n_permutations if n_covariance is None else n_covariance
    text_scores = np.full(len(embeddings), np.nan)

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
        fold_direction = text_direction
        if seen_text_data is not None:
            keep = ~np.isin(text_concepts, image_ids[test])
            fold_direction = seen.fit_direction(
                np.asarray(seen_text_data[0])[keep],
                np.asarray(seen_text_data[1])[keep],
                method="ridge",
            )
        fit["seen_text"] = embeddings[train] @ fold_direction
        held["seen_text"] = embeddings[test] @ fold_direction
        text_scores[test] = held["seen_text"]
        fit.update(
            {name: values[train] for name, values in fixed_features.items()}
        )
        held.update(
            {name: values[test] for name, values in fixed_features.items()}
        )
        return fit, held

    if seen_text_data is None:
        text_nulls = (
            np.tile(text_direction, (n_permutations, 1)),
            np.tile(text_direction, (n_covariance, 1)),
        )
    else:
        text_nulls = (
            seen.permuted_directions(
                *seen_text_data,
                method="ridge",
                n_permutations=n_permutations,
                seed=seed,
            ),
            seen.gaussian_directions(seen_text_data[0], n_covariance, seed),
        )
    auroc = _auroc_table(targets, labels, features_for_fold, n_splits, seed)
    return KnownResult(
        known,
        seen_image,
        auroc,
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
            text_nulls,
            n_random,
            seed,
            alpha,
        ),
        None if np.isnan(text_scores).all() else text_scores,
    )
