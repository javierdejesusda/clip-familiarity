"""Phase 4 statistics, reference scores and the shared image bootstrap.

Every statistic, probe, zero-shot score and calibration follows the frozen
Phase 4 design memo, sections 3.4 to 6.
Category means are item-weighted with weights fixed by the manifest quotas
and never recomputed on a bootstrap replicate.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import hashlib
import math
import re
from typing import Any

import numpy as np
from numpy import typing as npt
from scipy import special
from sklearn import linear_model

from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import seen

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

RANKING_COUNTS = tuple(range(2, 11))
RANKING_ITEMS = 9
BOUNDARY_ITEMS = 6
ONE_MANY_ITEMS = 12
BOOTSTRAP_SEED = (0, 4)
BOOTSTRAP = 2000
MAX_UNDEFINED_REPLICATES = 20
INTERVAL_PERCENTILES = (2.5, 97.5)
PROBE_FOLDS = 5
PROBE_ALPHAS = tuple(float(a) for a in np.logspace(-4, 4, 9))
PERMUTATION_SEED = (0, 6)
PERMUTATIONS = 1000
NULL_PERCENTILE = 5
CONSTANT_PREDICTION = 6
_PIXMO_ID = re.compile("[0-9a-f]{64}")


@dataclasses.dataclass(frozen=True)
class Items:
    """Items of one set that enter a statistic, one row per item.

    Attributes:
        score: Score of each item.
        count: Ground-truth count N of each item.
        category: Category of each item.
        image: Manifest image identifier of each item.
        controls: Optional control columns, shape (items, columns).

    Raises:
        ValueError: A field has the wrong shape or length, or a score or
            control is not finite.
    """

    score: FloatArray
    count: IntArray
    category: npt.NDArray[np.str_]
    image: npt.NDArray[np.generic]
    controls: FloatArray | None = None

    def __post_init__(self) -> None:
        """Converts the fields to arrays and checks them."""
        arrays = {
            "score": np.asarray(self.score, dtype=np.float64),
            "count": np.asarray(self.count, dtype=np.int64),
            "category": np.asarray(self.category, dtype=np.str_),
            "image": np.asarray(self.image),
        }
        if any(v.ndim != 1 for v in arrays.values()):
            raise ValueError("Item vectors must have shape (items,)")
        if self.controls is not None:
            arrays["controls"] = np.asarray(self.controls, dtype=np.float64)
            if arrays["controls"].ndim != 2:
                raise ValueError("Controls must have shape (items, columns)")
        n = len(arrays["score"])
        if any(len(v) != n for v in arrays.values()):
            raise ValueError("Item arrays must share their first length")
        _check_finite(arrays["score"], "Scores")
        if self.controls is not None:
            _check_finite(arrays["controls"], "Controls")
        for name, value in arrays.items():
            object.__setattr__(self, name, value)

    def of(self, category: str, *fields: str) -> tuple[npt.NDArray[Any], ...]:
        """Returns the named fields of the items of one category."""
        rows = self.category == category
        return tuple(getattr(self, field)[rows] for field in fields)

    def take(self, rows: npt.ArrayLike) -> "Items":
        """Returns the items at `rows`, repeated rows included."""
        index = np.asarray(rows, dtype=np.intp)
        return Items(
            score=self.score[index],
            count=self.count[index],
            category=self.category[index],
            image=self.image[index],
            controls=None if self.controls is None else self.controls[index],
        )


def _check_finite(values: npt.NDArray[Any], what: str) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{what} must be finite")


def _check_positive_counts(count: IntArray) -> None:
    if np.any(count <= 0):
        raise ValueError("Every count N must be positive")


def category_weights(
    quotas: Mapping[str, int], items_per_quota: int
) -> dict[str, float]:
    """Returns the fixed item weight of each category of a manifest.

    Args:
        quotas: The quota m_c of each category of the manifest.
        items_per_quota: Items per unit of quota that enter the statistic:
            RANKING_ITEMS, BOUNDARY_ITEMS or ONE_MANY_ITEMS.

    Returns:
        items_per_quota * m_c for each category.

    Raises:
        ValueError: `quotas` is empty or holds a quota below 1.
    """
    if not quotas or any(m < 1 for m in quotas.values()):
        raise ValueError("The quotas must be non-empty and positive")
    return {name: float(items_per_quota * m) for name, m in quotas.items()}


def auc(above: npt.ArrayLike, below: npt.ArrayLike) -> float | None:
    """Computes AUC(above over below) with half credit for ties.

    Args:
        above: Scores expected to be higher.
        below: Scores expected to be lower.

    Returns:
        The share of pairs (i, j) with above_i > below_j plus half the share
        of tied pairs, or None when either side is empty.

    Raises:
        ValueError: A score is not finite.
    """
    a = np.asarray(above, dtype=np.float64)
    b = np.sort(np.asarray(below, dtype=np.float64))
    _check_finite(a, "Scores")
    _check_finite(b, "Scores")
    if a.size == 0 or b.size == 0:
        return None
    lower = np.searchsorted(b, a, side="left")
    upper = np.searchsorted(b, a, side="right")
    wins = int(lower.sum())
    ties = int((upper - lower).sum())
    return (wins + 0.5 * ties) / (a.size * b.size)


def _check_categories(quotas: Mapping[str, int], *samples: Items) -> None:
    for items in samples:
        unknown = set(np.unique(items.category).tolist()) - set(quotas)
        if unknown:
            raise ValueError(
                f"Categories outside the quotas: {sorted(unknown)}"
            )


def _weighted(
    quotas: Mapping[str, int],
    items_per_quota: int,
    value: Callable[[str], float | None],
) -> float | None:
    weights = category_weights(quotas, items_per_quota)
    total = 0.0
    for name, weight in weights.items():
        category_value = value(name)
        if category_value is None:
            return None
        total += weight * category_value
    return total / sum(weights.values())


def rho_wc(items: Items, quotas: Mapping[str, int]) -> float | None:
    """Computes the item-weighted within-category Spearman correlation.

    Args:
        items: Ranking items of one set, possibly a bootstrap expansion.
        quotas: The manifest quota m_c of each category.

    Returns:
        The mean of seen.spearman(score, N) per category with weights
        9 * m_c, or None when a category value is undefined.

    Raises:
        ValueError: An item category is not in `quotas`.
    """
    _check_categories(quotas, items)
    return _weighted(
        quotas,
        RANKING_ITEMS,
        lambda name: seen.spearman(*items.of(name, "score", "count")),
    )


def _adjacent_mean(scores: FloatArray, counts: IntArray) -> float | None:
    values = [
        auc(scores[counts == k + 1], scores[counts == k])
        for k in RANKING_COUNTS[:-1]
    ]
    defined = [v for v in values if v is not None]
    return float(np.mean(defined)) if defined else None


def a_adj(items: Items, quotas: Mapping[str, int]) -> float | None:
    """Computes the range-robust adjacent-count AUC.

    Args:
        items: Ranking items of one set, possibly a bootstrap expansion.
        quotas: The manifest quota m_c of each category.

    Returns:
        The mean over categories, with weights 9 * m_c, of the mean over k
        in 2..9 of AUC(N = k + 1 over N = k). A pair with an empty side is
        left out; a category without any pair makes the value None.

    Raises:
        ValueError: An item category is not in `quotas`.
    """
    _check_categories(quotas, items)
    return _weighted(
        quotas,
        RANKING_ITEMS,
        lambda name: _adjacent_mean(*items.of(name, "score", "count")),
    )


def a12(items: Items, quotas: Mapping[str, int]) -> float | None:
    """Computes the one-versus-two boundary AUC.

    Args:
        items: Boundary items of one set, possibly a bootstrap expansion.
        quotas: The manifest quota m_c of each category.

    Returns:
        The mean over categories, with weights 6 * m_c, of
        AUC(N = 2 over N = 1), or None when a side is empty in a category.

    Raises:
        ValueError: An item category is not in `quotas`.
    """
    _check_categories(quotas, items)
    return _weighted(
        quotas,
        BOUNDARY_ITEMS,
        lambda name: auc(
            items.score[(items.category == name) & (items.count == 2)],
            items.score[(items.category == name) & (items.count == 1)],
        ),
    )


def a1m(
    ranking: Items, boundary: Items, quotas: Mapping[str, int]
) -> float | None:
    """Computes the one-versus-many AUC, a reported-only statistic.

    Args:
        ranking: Ranking items of one set.
        boundary: Boundary items of the same set; only N = 1 items enter.
        quotas: The manifest quota m_c of each category.

    Returns:
        The mean over categories, with weights 12 * m_c, of AUC(the ranking
        items over the N = 1 boundary items), or None when a side is empty.

    Raises:
        ValueError: An item category is not in `quotas`.
    """
    _check_categories(quotas, ranking, boundary)
    one = boundary.take(np.flatnonzero(boundary.count == 1))
    return _weighted(
        quotas,
        ONE_MANY_ITEMS,
        lambda name: auc(
            ranking.of(name, "score")[0], one.of(name, "score")[0]
        ),
    )


def partial_wc(items: Items, quotas: Mapping[str, int]) -> float | None:
    """Computes the item-weighted within-category partial rank correlation.

    Per category, seen.partial_spearman(score, N, controls) is the Pearson
    correlation of the rank residuals of the score and of N, each after a
    least-squares regression of its ranks on an intercept and the ranked
    controls.

    Args:
        items: Ranking items with their control columns, in the memo order.
        quotas: The manifest quota m_c of each category.

    Returns:
        The mean of the per-category values with weights 9 * m_c, or None
        when a category value is undefined.

    Raises:
        ValueError: The items carry no controls, or an item category is not
            in `quotas`.
    """
    if items.controls is None:
        raise ValueError("partial_wc needs control columns (controls)")
    _check_categories(quotas, items)
    return _weighted(
        quotas,
        RANKING_ITEMS,
        lambda name: seen.partial_spearman(
            *items.of(name, "score", "count", "controls")
        ),
    )


@dataclasses.dataclass(frozen=True)
class Snr:
    """Signal-to-noise ratio of a projection on log2 N, reported only.

    Attributes:
        snr: slope / sd, or None when undefined.
        slope: Least-squares slope of the centered projection on the
            centered log2 N, or None when log2 N has no within-category
            variation.
        sd: Residual standard deviation sqrt(SSE / (n - C - 1)), or None
            when it has no degrees of freedom.
    """

    snr: float | None
    slope: float | None
    sd: float | None


def _centered(values: FloatArray, category: npt.NDArray[np.str_]) -> FloatArray:
    out = values.copy()
    for name in np.unique(category):
        rows = category == name
        out[rows] -= values[rows].mean()
    return out


def snr(items: Items) -> Snr:
    """Computes the within-category signal-to-noise ratio of a projection.

    Args:
        items: Ranking items; the score is the projection p.

    Returns:
        The slope of p on log2 N with both centered inside each category,
        over all items, divided by sqrt(SSE / (n - C - 1)) for n items and
        C categories, with the slope and the standard deviation. A zero
        standard deviation leaves the ratio undefined.

    Raises:
        ValueError: A count N is not positive.
    """
    _check_positive_counts(items.count)
    p = _centered(items.score, items.category)
    x = _centered(np.log2(items.count.astype(np.float64)), items.category)
    sxx = float(x @ x)
    if sxx == 0.0:
        return Snr(snr=None, slope=None, sd=None)
    slope = float(x @ p) / sxx
    dof = len(p) - len(np.unique(items.category)) - 1
    if dof <= 0:
        return Snr(snr=None, slope=slope, sd=None)
    residual = p - slope * x
    sd = float(np.sqrt(residual @ residual / dof))
    if sd == 0.0:
        return Snr(snr=None, slope=slope, sd=0.0)
    return Snr(snr=slope / sd, slope=slope, sd=sd)


@dataclasses.dataclass(frozen=True)
class ImageDraws:
    """The bootstrap draws of one set, shared by every statistic on it.

    Attributes:
        ids: The distinct image identifiers of the manifest, ascending.
        multiplicities: Times each image was drawn, shape (replicates, n).
    """

    ids: npt.NDArray[np.generic]
    multiplicities: npt.NDArray[np.int32]


def image_draws(
    image_ids: npt.ArrayLike,
    replicates: int = BOOTSTRAP,
    *,
    seed: tuple[int, ...] = BOOTSTRAP_SEED,
) -> ImageDraws:
    """Draws the image bootstrap replicates of one set.

    Args:
        image_ids: The image identifiers of the set's manifest, COCO ids as
            integers and PixMo hashes as lowercase hex strings; duplicates
            are allowed.
        replicates: Number of replicates.
        seed: Seed sequence of the fresh generator, BOOTSTRAP_SEED (0, 4)
            for Phase 4.

    Returns:
        For r = 0..replicates - 1, in order, the multiplicities of
        rng.integers(0, n, size=n) with rng = default_rng(list(seed)) over
        the n ascending distinct identifiers.
    """
    ids = np.unique(np.asarray(image_ids))
    n = len(ids)
    rng = np.random.default_rng(list(seed))
    multiplicities = np.empty((replicates, n), dtype=np.int32)
    for r in range(replicates):
        multiplicities[r] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return ImageDraws(ids=ids, multiplicities=multiplicities)


def _image_index(draws: ImageDraws, items: Items) -> npt.NDArray[np.intp]:
    index = np.searchsorted(draws.ids, items.image).clip(0, len(draws.ids) - 1)
    if len(draws.ids) == 0 or np.any(draws.ids[index] != items.image):
        raise ValueError("An item image is not in the manifest image ids")
    return index


def replicate_values(
    statistic: Callable[..., float | None],
    draws: ImageDraws,
    *samples: Items,
) -> list[float | None]:
    """Evaluates a statistic on every bootstrap replicate of one set.

    In a replicate each item enters as many times as its image was drawn;
    all samples are expanded with the same draw.

    Args:
        statistic: Function of the expanded samples, in the given order.
        draws: The draws of the set the samples belong to.
        *samples: Item samples of the set, for example ranking and boundary.

    Returns:
        One value per replicate, None where the statistic is undefined.

    Raises:
        ValueError: An item image is not in the draws.
    """
    indices = [_image_index(draws, items) for items in samples]
    values = []
    for multiplicity in draws.multiplicities:
        expanded = [
            items.take(np.repeat(np.arange(len(index)), multiplicity[index]))
            for items, index in zip(samples, indices, strict=True)
        ]
        values.append(statistic(*expanded))
    return values


def paired_difference(
    first: list[float | None], second: list[float | None]
) -> list[float | None]:
    """Returns first - second inside each draw, None if either is None."""
    return [
        None if a is None or b is None else a - b
        for a, b in zip(first, second, strict=True)
    ]


@dataclasses.dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval.

    Attributes:
        low: Lower percentile of the defined replicates (2.5th in Phase 4),
            or None.
        high: Upper percentile of the defined replicates (97.5th in Phase
            4), or None.
        undefined: Number of undefined replicates.
    """

    low: float | None
    high: float | None
    undefined: int


def percentile_interval(
    values: list[float | None],
    max_undefined: int = MAX_UNDEFINED_REPLICATES,
    *,
    percentiles: tuple[float, float] = INTERVAL_PERCENTILES,
) -> Interval:
    """Summarizes replicate values as a percentile interval.

    Args:
        values: One value per replicate, None where undefined.
        max_undefined: Most undefined replicates that still give an
            interval.
        percentiles: Lower and upper percentiles, INTERVAL_PERCENTILES
            (2.5, 97.5) for Phase 4.

    Returns:
        The interval of the defined replicates (numpy.percentile, default
        interpolation), undefined when more than `max_undefined` replicates
        are undefined or none is defined. A non-finite value counts as
        undefined.
    """
    defined = [v for v in values if v is not None and math.isfinite(v)]
    undefined = len(values) - len(defined)
    if undefined > max_undefined or not defined:
        return Interval(low=None, high=None, undefined=undefined)
    low, high = np.percentile(defined, percentiles)
    return Interval(low=float(low), high=float(high), undefined=undefined)


def probe_fold(image_id: str | int) -> int:
    """Returns int(sha256('phase4:fold:<image id>'), 16) % PROBE_FOLDS.

    Args:
        image_id: The manifest image identifier, a decimal COCO id or an
            image_sha256.
    """
    digest = hashlib.sha256(f"phase4:fold:{image_id}".encode()).hexdigest()
    return int(digest, 16) % PROBE_FOLDS


def probe_folds(image_ids: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Returns the probe fold of each row from its image identifier."""
    return np.array(
        [probe_fold(i) for i in np.asarray(image_ids).tolist()], dtype=np.int64
    )


def _log2_counts(count: npt.ArrayLike) -> FloatArray:
    n = np.asarray(count, dtype=np.int64)
    _check_positive_counts(n)
    return np.log2(n.astype(np.float64))


def _probe() -> linear_model.RidgeCV:
    return linear_model.RidgeCV(alphas=np.array(PROBE_ALPHAS))


def _unit(x: npt.ArrayLike) -> FloatArray:
    return _arrays.unit_rows(np.asarray(x, dtype=np.float64))


def probe_scores(
    image_x: npt.ArrayLike, count: npt.ArrayLike, image_ids: npt.ArrayLike
) -> FloatArray:
    """Computes the out-of-fold ridge probe score of each ranking item.

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        count: Ground-truth count N of each item.
        image_ids: Manifest image identifier of each item.

    Returns:
        For each fold, a RidgeCV fitted on the unit-normalized embeddings
        and log2 N of the other folds predicts the held-out fold.

    Raises:
        ValueError: A count N is not positive, or every item falls in one
            fold.
    """
    x = _unit(image_x)
    target = _log2_counts(count)
    folds = probe_folds(image_ids)
    scores = np.empty(len(target))
    for fold in np.unique(folds):
        held = folds == fold
        if held.all():
            raise ValueError("The probe needs at least two folds")
        model = _probe().fit(x[~held], target[~held])
        scores[held] = model.predict(x[held])
    return scores


def cross_probe_scores(
    train_x: npt.ArrayLike, train_count: npt.ArrayLike, test_x: npt.ArrayLike
) -> FloatArray:
    """Fits the probe on one benchmark and scores another (exploratory).

    Args:
        train_x: Image embeddings of the training ranking items.
        train_count: Their ground-truth counts N.
        test_x: Image embeddings of the scored ranking items.

    Returns:
        The predicted log2 N of each scored item.

    Raises:
        ValueError: A training count N is not positive.
    """
    target = _log2_counts(train_count)
    model = _probe().fit(_unit(train_x), target)
    return np.asarray(model.predict(_unit(test_x)), dtype=np.float64)


def zero_shot_expectation(
    image_x: npt.ArrayLike, class_text_x: npt.ArrayLike, logit_scale: float
) -> FloatArray:
    """Computes the noun-conditioned zero-shot expected count.

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        class_text_x: Prompt embeddings of the item's phrase for the counts
            2..10, shape (items, 9, dim).
        logit_scale: The checkpoint's exponentiated logit scale.

    Returns:
        The sum over k in 2..10 of k * softmax(zs_prior scores)_k.
    """
    probabilities = _zero_shot_probabilities(
        image_x, class_text_x, logit_scale, len(RANKING_COUNTS)
    )
    return np.asarray(
        probabilities @ np.array(RANKING_COUNTS, dtype=np.float64)
    )


def _zero_shot_probabilities(
    image_x: npt.ArrayLike,
    class_text_x: npt.ArrayLike,
    logit_scale: float,
    candidates: int,
) -> FloatArray:
    base = axiscount.zero_shot_scores(image_x, class_text_x)
    scores = axiscount.zs_prior_scores(base, logit_scale, np.ones(candidates))
    return np.asarray(special.softmax(scores, axis=1), dtype=np.float64)


def zero_shot_log2_expectation(
    image_x: npt.ArrayLike,
    class_text_x: npt.ArrayLike,
    logit_scale: float,
    *,
    counts: tuple[int, ...] = RANKING_COUNTS,
) -> FloatArray:
    """Computes the zero-shot expected log2 N (Phase 5 readout s).

    Uses the softmax of zero_shot_expectation with log2 N in place of N.

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        class_text_x: Caption embeddings of the item's phrase, one per entry
            of `counts`, shape (items, len(counts), dim).
        logit_scale: The checkpoint's exponentiated logit scale.
        counts: The candidate counts, in the caption order.

    Returns:
        The sum over the candidates k of log2 k * softmax(logit_scale *
        cos)_k.

    Raises:
        ValueError: The caption axis does not match `counts`, a count is not
            positive, or the shapes or logit scale are invalid.
    """
    if np.asarray(class_text_x).shape[1:2] != (len(counts),):
        raise ValueError("class_text_x needs one caption per entry of counts")
    probabilities = _zero_shot_probabilities(
        image_x, class_text_x, logit_scale, len(counts)
    )
    return np.asarray(probabilities @ _log2_counts(counts))


@dataclasses.dataclass(frozen=True)
class ToldSupport:
    """R0 with a told support: calibration MAE and its references.

    Attributes:
        mae: Mean absolute error of the calibrated prediction.
        constant_mae: Mean absolute error of always predicting 6.
        null_p5: 5th percentile of the MAE over the image permutations.
    """

    mae: float
    constant_mae: float
    null_p5: float


def _told_mae(l_hat: FloatArray, count: IntArray, sigma: float) -> float:
    ones = np.ones(len(RANKING_COUNTS))
    scores = axiscount.axis_prior_scores(l_hat, sigma, RANKING_COUNTS, ones)
    prediction = axiscount.predict(scores, RANKING_COUNTS)
    return float(np.mean(np.abs(prediction - count)))


def _image_ids(image_ids: npt.ArrayLike) -> npt.NDArray[np.generic]:
    image = np.asarray(image_ids)
    if image.ndim != 1:
        raise ValueError("image_ids must be 1D")
    if image.dtype.kind in "iu":
        return image
    if image.dtype.kind == "U" and all(
        _PIXMO_ID.fullmatch(i) for i in image.tolist()
    ):
        return image
    raise ValueError(
        "An image identifier must be an int COCO id or a lowercase hex "
        "PixMo image_sha256, all of one kind"
    )


def told_support(
    projection: npt.ArrayLike,
    count: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    slope: float,
    intercept: float,
    sigma: float,
) -> ToldSupport:
    """Evaluates the committed R0 calibration with the support 2..10.

    Args:
        projection: Projection p of each ranking item on w.
        count: Ground-truth count N of each item.
        image_ids: Manifest image identifier of each item (section 6): COCO
            ids as integers or PixMo image_sha256 values as 64-character
            lowercase hex strings, never a mix, so that the ascending order
            behind the permutation null is the memo's.
        slope: Committed R0 slope.
        intercept: Committed R0 intercept.
        sigma: Committed R0 residual standard deviation.

    Returns:
        The MAE, the constant-predictor MAE and the image permutation null:
        with rng = default_rng([0, 6]), each of the PERMUTATIONS replicates
        draws one rng.permutation(n) over the sorted distinct images, and
        image i takes the l_hat of image perm[i].

    Raises:
        ValueError: The arrays are not 1D, empty or of unequal length; the
            projection, slope or intercept is not finite; an image
            identifier breaks the contract above; or items of one image
            carry different projections.
    """
    p = np.asarray(projection, dtype=np.float64)
    n_true = np.asarray(count, dtype=np.int64)
    if p.ndim != 1 or n_true.ndim != 1:
        raise ValueError("projection and count must be 1D")
    if len(p) == 0:
        raise ValueError("told_support needs at least one item, not empty")
    image = _image_ids(image_ids)
    if not len(p) == len(n_true) == len(image):
        raise ValueError("projection, count and image_ids differ in length")
    _check_finite(p, "Projections")
    _check_finite(np.array([slope, intercept]), "Slope and intercept")
    ids, index = np.unique(image, return_inverse=True)
    per_image_p = np.empty(len(ids))
    per_image_p[index] = p
    if not np.array_equal(per_image_p[index], p):
        raise ValueError("Items of one image must share their projection")
    per_image = slope * per_image_p + intercept
    rng = np.random.default_rng(list(PERMUTATION_SEED))
    null = [
        _told_mae(per_image[rng.permutation(len(ids))][index], n_true, sigma)
        for _ in range(PERMUTATIONS)
    ]
    return ToldSupport(
        mae=_told_mae(per_image[index], n_true, sigma),
        constant_mae=float(np.mean(np.abs(CONSTANT_PREDICTION - n_true))),
        null_p5=float(np.percentile(null, NULL_PERCENTILE)),
    )
