"""Within-category confound analyses of the number axis on real images.

Every statistic is computed per item, where an item is an (image, noun
phrase, count) triple, and grouped by category. Items that share an image
share its projection, so every bootstrap resamples images, never items.
Thresholds, bootstrap sizes and levels are always passed in by the caller.
"""

from collections.abc import Iterator
import dataclasses
from typing import Literal

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import seen

BOOTSTRAP_STREAM = 4
"""Random stream of every image-level bootstrap."""
REGRESSORS = (
    "log_n",
    "log_item_area",
    "n_objects",
    "mean_gradient",
    "jpeg_bpp",
)
"""Named OLS regressors, in coefficient order; category indicators follow."""

type T4Status = Literal["pass", "fail", "not_assessable"]
type _Interval = tuple[float | None, float | None]


@dataclasses.dataclass(frozen=True)
class WithinCategory:
    """Item-weighted within-category Spearman of a score with the count.

    Attributes:
        rho: Item-weighted mean of the per-category Spearman over eligible
            categories; None when no category is eligible or any eligible
            category's Spearman is undefined.
        pooled: Spearman over all items, None when undefined.
        categories: Eligible categories in sorted order.
        sizes: Items per eligible category.
        rhos: Spearman per eligible category, None when undefined.
        n_items: Items in eligible categories.
    """

    rho: float | None
    pooled: float | None
    categories: tuple[str, ...]
    sizes: tuple[int, ...]
    rhos: tuple[float | None, ...]
    n_items: int


@dataclasses.dataclass(frozen=True)
class PartialSpearman:
    """Within-category partial Spearman with its image-level interval.

    Attributes:
        estimate: Item-weighted mean over eligible categories of the partial
            Spearman of score and count given the covariates; None when
            undefined.
        interval: Percentile bootstrap interval; (None, None) when any
            resample is undefined.
        n_items: Items that enter the analysis.
        n_images: Distinct images among them.
        n_resamples: Bootstrap resamples drawn.
        n_undefined: Resamples whose statistic is undefined.
        categories: Eligible categories of the full sample.
    """

    estimate: float | None
    interval: _Interval
    n_items: int
    n_images: int
    n_resamples: int
    n_undefined: int
    categories: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Instrument:
    """How well the detector count tracks the true count on a benchmark.

    Attributes:
        spearman: Spearman(det_count, N), None when undefined.
        exact_match: Share of items with det_count equal to N.
        detected_share: Share of items with det_count at least 1.
        valid: Whether spearman is defined and at least the threshold.
        n_items: Items checked.
    """

    spearman: float | None
    exact_match: float
    detected_share: float
    valid: bool
    n_items: int


@dataclasses.dataclass(frozen=True)
class T4Result:
    """Outcome of condition T4 on one benchmark.

    Attributes:
        status: 'pass', 'fail' or 'not_assessable'; only 'pass' passes.
        cause: Why, with the deciding number; an invalid instrument reads
            "instrument invalid, Spearman(det_count, N) = x".
        instrument: The instrument check.
        partial: The within-category partial Spearman.
    """

    status: T4Status
    cause: str
    instrument: Instrument
    partial: PartialSpearman


@dataclasses.dataclass(frozen=True)
class DominanceOls:
    """OLS of z(score) on the standardized regressors and categories.

    Attributes:
        regressors: Names of the reported coefficients, REGRESSORS.
        coefficients: Standardized coefficient per regressor, None when the
            fit is undefined.
        intervals: Percentile bootstrap interval per regressor; (None, None)
            when any resample is undefined.
        dominant_fraction: Share of resamples in which |beta_log_n| is
            strictly the largest of the named coefficients; undefined
            resamples count as not dominant.
        n_dominant: Whether dominant_fraction reaches the passed threshold.
        categories: Eligible categories of the full sample.
        n_items: Items that enter the fit.
        n_resamples: Bootstrap resamples drawn.
        n_undefined: Resamples whose fit is undefined.
    """

    regressors: tuple[str, ...]
    coefficients: tuple[float | None, ...]
    intervals: tuple[_Interval, ...]
    dominant_fraction: float
    n_dominant: bool
    categories: tuple[str, ...]
    n_items: int
    n_resamples: int
    n_undefined: int


@dataclasses.dataclass(frozen=True)
class Stratum:
    """Within-category Spearman inside one tercile of a covariate.

    Attributes:
        index: Tercile, 0 (lowest) to 2.
        low: Lower edge (the minimum for tercile 0); exclusive above 0.
        high: Upper edge (the maximum for tercile 2), inclusive.
        n_items: Items in the tercile.
        result: within_category_rho on those items.
    """

    index: int
    low: float
    high: float
    n_items: int
    result: WithinCategory


@dataclasses.dataclass(frozen=True)
class DifferingCounts:
    """Images whose items carry different counts.

    Attributes:
        n_images: Distinct images.
        n_multi_item: Images with two or more items.
        n_differing: Images whose items have at least two distinct counts.
        share: n_differing over n_images.
    """

    n_images: int
    n_multi_item: int
    n_differing: int
    share: float


def _float(values: npt.ArrayLike, name: str) -> _arrays.FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def _check_lengths(*arrays: npt.NDArray[np.generic]) -> None:
    if len({len(array) for array in arrays}) > 1:
        raise ValueError("Inputs differ in length")


def _eligible(
    count: _arrays.FloatArray,
    category: npt.NDArray[np.generic],
    min_category: int,
    min_distinct: int,
) -> dict[str, _arrays.Indices]:
    return {
        name: rows
        for name, rows in _arrays.group_indices(category).items()
        if len(rows) >= min_category
        and len(np.unique(count[rows])) >= min_distinct
    }


def _weighted(values: list[float | None], sizes: list[int]) -> float | None:
    if not values or any(value is None for value in values):
        return None
    return float(
        np.average(np.asarray(values, dtype=np.float64), weights=sizes)
    )


def within_category_rho(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    *,
    min_category: int,
    min_distinct: int,
) -> WithinCategory:
    """Computes the item-weighted within-category Spearman (memo 3.4).

    A category is eligible when it holds at least `min_category` items and
    at least `min_distinct` distinct counts; items in other categories do
    not enter the mean. Unlike `seen.within_group_spearman`, categories are
    weighted by their number of items.

    Args:
        score: Finite score per item, shape (n,).
        count: True count per item, shape (n,).
        category: Category label per item, shape (n,).
        min_category: Minimum items of an eligible category.
        min_distinct: Minimum distinct counts of an eligible category.

    Returns:
        The weighted mean, the pooled Spearman and the per-category values.

    Raises:
        ValueError: Inputs differ in length or a score or count is not
            finite.
    """
    values = _float(score, "score")
    counts = _float(count, "count")
    labels = np.asarray(category)
    _check_lengths(values, counts, labels)
    if not (np.isfinite(values).all() and np.isfinite(counts).all()):
        raise ValueError("Scores and counts must be finite")
    groups = _eligible(counts, labels, min_category, min_distinct)
    rhos = [
        seen.spearman(values[rows], counts[rows]) for rows in groups.values()
    ]
    sizes = [len(rows) for rows in groups.values()]
    return WithinCategory(
        rho=_weighted(rhos, sizes),
        pooled=seen.spearman(values, counts),
        categories=tuple(groups),
        sizes=tuple(sizes),
        rhos=tuple(rhos),
        n_items=sum(sizes),
    )


def _image_resamples(
    image_ids: npt.NDArray[np.generic], n_resamples: int, seed: int
) -> Iterator[_arrays.Indices]:
    members = list(_arrays.group_indices(image_ids).values())
    rng = np.random.default_rng([seed, BOOTSTRAP_STREAM])
    for _ in range(n_resamples):
        drawn = rng.integers(0, len(members), size=len(members))
        yield np.concatenate([members[index] for index in drawn])


def _interval(values: list[float | None], level: float) -> _Interval:
    defined = [value for value in values if value is not None]
    if not values or len(defined) < len(values):
        return (None, None)
    tail = 100.0 * (1.0 - level) / 2.0
    return (
        float(np.percentile(defined, tail)),
        float(np.percentile(defined, 100.0 - tail)),
    )


@dataclasses.dataclass(frozen=True, eq=False)
class _Items:
    score: _arrays.FloatArray
    count: _arrays.FloatArray
    category: npt.NDArray[np.generic]
    image_ids: npt.NDArray[np.generic]
    regressors: _arrays.FloatArray


def _detected_items(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    det_count: npt.ArrayLike,
    item_area: npt.ArrayLike,
    n_objects: npt.ArrayLike,
    mean_gradient: npt.ArrayLike,
    jpeg_bpp: npt.ArrayLike,
    exact_only: bool,
) -> _Items:
    values = _float(score, "score")
    counts = _float(count, "count")
    labels = np.asarray(category)
    ids = np.asarray(image_ids)
    detected = _float(det_count, "det_count")
    covariates = [
        _float(item_area, "item_area"),
        _float(n_objects, "n_objects"),
        _float(mean_gradient, "mean_gradient"),
        _float(jpeg_bpp, "jpeg_bpp"),
    ]
    _check_lengths(values, counts, labels, ids, detected, *covariates)
    keep = detected >= 1
    if exact_only:
        keep &= detected == counts
    area = covariates[0][keep]
    if np.any(~np.isfinite(area) | (area <= 0)):
        raise ValueError("item_area must be positive where det_count >= 1")
    regressors = np.column_stack(
        (np.log(counts[keep]), np.log(area), *(c[keep] for c in covariates[1:]))
    )
    if not (np.isfinite(values[keep]).all() and np.isfinite(regressors).all()):
        raise ValueError("Scores, counts and covariates must be finite")
    return _Items(
        values[keep], counts[keep], labels[keep], ids[keep], regressors
    )


def _eligible_names(
    items: _Items, min_category: int, min_distinct: int
) -> tuple[str, ...]:
    return tuple(
        _eligible(items.count, items.category, min_category, min_distinct)
    )


def _members(
    items: _Items, rows: _arrays.Indices, categories: tuple[str, ...]
) -> list[_arrays.Indices]:
    labels = items.category[rows].astype(str)
    return [rows[labels == name] for name in categories]


def _partial_statistic(
    items: _Items, rows: _arrays.Indices, categories: tuple[str, ...]
) -> float | None:
    groups = _members(items, rows, categories)
    values = [
        seen.partial_spearman(
            items.score[group], items.count[group], items.regressors[group, 1:]
        )
        for group in groups
    ]
    return _weighted(values, [len(group) for group in groups])


def partial_within_category(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    det_count: npt.ArrayLike,
    item_area: npt.ArrayLike,
    n_objects: npt.ArrayLike,
    mean_gradient: npt.ArrayLike,
    jpeg_bpp: npt.ArrayLike,
    *,
    min_category: int,
    min_distinct: int,
    n_resamples: int,
    level: float,
    seed: int,
    exact_only: bool = False,
) -> PartialSpearman:
    """Within-category partial Spearman beyond size and clutter (R3 item 2).

    On items with det_count at least 1, the item-weighted mean over eligible
    categories of `seen.partial_spearman(score, N, [log item_area,
    n_objects, mean_gradient, jpeg_bpp])`, with a percentile interval from
    image-level bootstrap resamples (stream BOOTSTRAP_STREAM). The eligible
    categories are fixed on the full sample and kept in every resample; a
    resample in which one of them has an undefined statistic is undefined.
    For the threshold sensitivity, pass covariates computed at another
    detector threshold.

    Args:
        score: Projection p per item, shape (n,).
        count: True count N per item, shape (n,).
        category: Category per item, shape (n,).
        image_ids: Image identity per item, shape (n,).
        det_count: Detector count per item, shape (n,).
        item_area: Median relative box area per item, shape (n,); NaN where
            det_count is 0.
        n_objects: Objectness count per item, shape (n,).
        mean_gradient: Mean gradient per item, shape (n,).
        jpeg_bpp: JPEG bits per pixel per item, shape (n,).
        min_category: Minimum items of an eligible category.
        min_distinct: Minimum distinct counts of an eligible category.
        n_resamples: Bootstrap resamples of images.
        level: Central coverage of the interval, for example 0.95.
        seed: Run seed.
        exact_only: Keep only items whose det_count equals N.

    Returns:
        The estimate, its interval and the item and image counts.

    Raises:
        ValueError: Inputs differ in length, or a kept item has a
            non-finite value or a non-positive item_area.
    """
    items = _detected_items(
        score,
        count,
        category,
        image_ids,
        det_count,
        item_area,
        n_objects,
        mean_gradient,
        jpeg_bpp,
        exact_only,
    )
    categories = _eligible_names(items, min_category, min_distinct)
    estimate = _partial_statistic(
        items, np.arange(len(items.score)), categories
    )
    replicates = [
        _partial_statistic(items, rows, categories)
        for rows in _image_resamples(items.image_ids, n_resamples, seed)
    ]
    return PartialSpearman(
        estimate=estimate,
        interval=_interval(replicates, level),
        n_items=len(items.score),
        n_images=len(np.unique(items.image_ids)),
        n_resamples=n_resamples,
        n_undefined=sum(value is None for value in replicates),
        categories=categories,
    )


def instrument_check(
    det_count: npt.ArrayLike, count: npt.ArrayLike, *, min_rho: float
) -> Instrument:
    """Checks the detector as an instrument for N on one benchmark.

    Args:
        det_count: Detector count per item, shape (n,).
        count: True count N per item, shape (n,).
        min_rho: Minimum Spearman(det_count, N) of a valid instrument.

    Returns:
        Spearman, exact-match rate, detected share and validity.

    Raises:
        ValueError: Inputs differ in length or are empty.
    """
    detected = _float(det_count, "det_count")
    counts = _float(count, "count")
    _check_lengths(detected, counts)
    if len(counts) == 0:
        raise ValueError("No items")
    rho = seen.spearman(detected, counts)
    return Instrument(
        spearman=rho,
        exact_match=float(np.mean(detected == counts)),
        detected_share=float(np.mean(detected >= 1)),
        valid=rho is not None and rho >= min_rho,
        n_items=len(counts),
    )


def evaluate_t4(partial: PartialSpearman, instrument: Instrument) -> T4Result:
    """Decides T4 from its two ingredients (memo 7, amendment A2 item 5).

    An invalid instrument makes T4 not assessable, whatever the partial
    Spearman says; otherwise T4 passes when the interval's lower bound is
    above 0, and an undefined bound fails.

    Args:
        partial: The within-category partial Spearman.
        instrument: The instrument check of the same benchmark.

    Returns:
        The tri-state outcome and its cause.
    """
    if not instrument.valid:
        rho = instrument.spearman
        shown = "undefined" if rho is None else f"{rho:.3f}"
        return T4Result(
            "not_assessable",
            f"instrument invalid, Spearman(det_count, N) = {shown}",
            instrument,
            partial,
        )
    low = partial.interval[0]
    if low is None:
        return T4Result(
            "fail",
            "partial Spearman interval undefined",
            instrument,
            partial,
        )
    if low > 0:
        return T4Result(
            "pass",
            f"partial Spearman lower bound {low:.3f} > 0",
            instrument,
            partial,
        )
    return T4Result(
        "fail",
        f"partial Spearman lower bound {low:.3f} <= 0",
        instrument,
        partial,
    )


def assess_t4(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    det_count: npt.ArrayLike,
    item_area: npt.ArrayLike,
    n_objects: npt.ArrayLike,
    mean_gradient: npt.ArrayLike,
    jpeg_bpp: npt.ArrayLike,
    *,
    min_category: int,
    min_distinct: int,
    instrument_min_rho: float,
    n_resamples: int,
    level: float,
    seed: int,
) -> T4Result:
    """Runs the instrument check and the partial Spearman, then decides T4.

    The instrument is checked on every item; the partial Spearman uses the
    items with det_count at least 1. Arguments are as in
    `partial_within_category`.

    Args:
        score: Projection p per item, shape (n,).
        count: True count N per item, shape (n,).
        category: Category per item, shape (n,).
        image_ids: Image identity per item, shape (n,).
        det_count: Detector count per item, shape (n,).
        item_area: Median relative box area per item, shape (n,).
        n_objects: Objectness count per item, shape (n,).
        mean_gradient: Mean gradient per item, shape (n,).
        jpeg_bpp: JPEG bits per pixel per item, shape (n,).
        min_category: Minimum items of an eligible category.
        min_distinct: Minimum distinct counts of an eligible category.
        instrument_min_rho: Minimum Spearman(det_count, N) of a valid
            instrument.
        n_resamples: Bootstrap resamples of images.
        level: Central coverage of the interval.
        seed: Run seed.

    Returns:
        The T4 outcome with both ingredients.
    """
    instrument = instrument_check(det_count, count, min_rho=instrument_min_rho)
    partial = partial_within_category(
        score,
        count,
        category,
        image_ids,
        det_count,
        item_area,
        n_objects,
        mean_gradient,
        jpeg_bpp,
        min_category=min_category,
        min_distinct=min_distinct,
        n_resamples=n_resamples,
        level=level,
        seed=seed,
    )
    return evaluate_t4(partial, instrument)


def _zscores(x: _arrays.FloatArray) -> _arrays.FloatArray | None:
    spread = x.std(axis=0)
    if np.any(spread == 0):
        return None
    return np.asarray((x - x.mean(axis=0)) / spread, dtype=np.float64)


def _ols_statistic(
    items: _Items, rows: _arrays.Indices, categories: tuple[str, ...]
) -> _arrays.FloatArray | None:
    groups = _members(items, rows, categories)
    if not groups:
        return None
    kept = np.concatenate(groups)
    target = _zscores(items.score[kept, None])
    regressors = _zscores(items.regressors[kept])
    if target is None or regressors is None:
        return None
    indicators = np.repeat(
        np.eye(len(groups)), [len(group) for group in groups], axis=0
    )
    design = np.column_stack((regressors, indicators))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    beta = np.linalg.lstsq(design, target[:, 0], rcond=None)[0]
    return np.asarray(beta[: len(REGRESSORS)], dtype=np.float64)


def _dominant(beta: _arrays.FloatArray | None) -> bool:
    if beta is None:
        return False
    magnitude = np.abs(beta)
    return bool(magnitude[0] > magnitude[1:].max())


def dominance_ols(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    det_count: npt.ArrayLike,
    item_area: npt.ArrayLike,
    n_objects: npt.ArrayLike,
    mean_gradient: npt.ArrayLike,
    jpeg_bpp: npt.ArrayLike,
    *,
    min_category: int,
    min_distinct: int,
    n_resamples: int,
    level: float,
    seed: int,
    dominant_fraction: float,
) -> DominanceOls:
    """Which variable the projection follows (R3 item 3).

    On items with det_count at least 1 in eligible categories, fits OLS of
    z(score) on z(log N), z(log item_area), z(n_objects), z(mean_gradient),
    z(jpeg_bpp) and one indicator per eligible category (no intercept).
    The eligible categories are fixed on the full sample and kept in every
    image-level resample (stream BOOTSTRAP_STREAM); standardization is
    recomputed inside each resample, and a resample that leaves the design
    rank-deficient is undefined.

    Args:
        score: Projection p per item, shape (n,).
        count: True count N per item, shape (n,).
        category: Category per item, shape (n,).
        image_ids: Image identity per item, shape (n,).
        det_count: Detector count per item, shape (n,).
        item_area: Median relative box area per item, shape (n,).
        n_objects: Objectness count per item, shape (n,).
        mean_gradient: Mean gradient per item, shape (n,).
        jpeg_bpp: JPEG bits per pixel per item, shape (n,).
        min_category: Minimum items of an eligible category.
        min_distinct: Minimum distinct counts of an eligible category.
        n_resamples: Bootstrap resamples of images.
        level: Central coverage of the coefficient intervals.
        seed: Run seed.
        dominant_fraction: Fraction of resamples at or above which the
            result is labeled N-dominant.

    Returns:
        Coefficients, intervals, the dominance fraction and the label.

    Raises:
        ValueError: As in `partial_within_category`.
    """
    items = _detected_items(
        score,
        count,
        category,
        image_ids,
        det_count,
        item_area,
        n_objects,
        mean_gradient,
        jpeg_bpp,
        False,
    )
    categories = _eligible_names(items, min_category, min_distinct)
    beta = _ols_statistic(items, np.arange(len(items.score)), categories)
    replicates = [
        _ols_statistic(items, rows, categories)
        for rows in _image_resamples(items.image_ids, n_resamples, seed)
    ]
    fraction = (
        sum(_dominant(b) for b in replicates) / n_resamples
        if n_resamples
        else 0.0
    )
    intervals = tuple(
        _interval(
            [None if b is None else float(b[index]) for b in replicates], level
        )
        for index in range(len(REGRESSORS))
    )
    return DominanceOls(
        regressors=REGRESSORS,
        coefficients=(
            (None,) * len(REGRESSORS)
            if beta is None
            else tuple(float(value) for value in beta)
        ),
        intervals=intervals,
        dominant_fraction=fraction,
        n_dominant=fraction >= dominant_fraction,
        categories=categories,
        n_items=len(items.score),
        n_resamples=n_resamples,
        n_undefined=sum(b is None for b in replicates),
    )


def tercile_strata(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    covariate: npt.ArrayLike,
    *,
    min_category: int,
    min_distinct: int,
) -> tuple[Stratum, ...]:
    """Computes within_category_rho inside terciles of a covariate (R3 item 4).

    Tercile edges are the 1/3 and 2/3 quantiles of the finite covariate
    values, and an item falls in the lowest tercile whose upper edge it
    does not exceed; items with a non-finite covariate are left out. Ties
    in an integer covariate such as n_objects can make the strata unequal
    or leave one empty; each stratum reports its own item count.

    Args:
        score: Score per item, shape (n,).
        count: True count per item, shape (n,).
        category: Category per item, shape (n,).
        covariate: Stratifying covariate per item, shape (n,), for example
            item_area or n_objects.
        min_category: Minimum items of an eligible category.
        min_distinct: Minimum distinct counts of an eligible category.

    Returns:
        Three strata, lowest first.

    Raises:
        ValueError: Inputs differ in length or no covariate is finite.
    """
    values = _float(score, "score")
    counts = _float(count, "count")
    labels = np.asarray(category)
    strata_by = _float(covariate, "covariate")
    _check_lengths(values, counts, labels, strata_by)
    finite = np.isfinite(strata_by)
    if not finite.any():
        raise ValueError("No finite covariate value")
    low, first, second, high = np.quantile(
        strata_by[finite], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    )
    edges = [float(low), float(first), float(second), float(high)]
    masks = [
        finite & (strata_by <= first),
        finite & (strata_by > first) & (strata_by <= second),
        finite & (strata_by > second),
    ]
    return tuple(
        Stratum(
            index=index,
            low=edges[index],
            high=edges[index + 1],
            n_items=int(mask.sum()),
            result=within_category_rho(
                values[mask],
                counts[mask],
                labels[mask],
                min_category=min_category,
                min_distinct=min_distinct,
            ),
        )
        for index, mask in enumerate(masks)
    )


def _count_ranges(
    image_ids: npt.ArrayLike, counts: npt.ArrayLike
) -> tuple[_arrays.Indices, _arrays.FloatArray, _arrays.FloatArray]:
    ids = np.asarray(image_ids)
    values = _float(counts, "counts")
    _check_lengths(ids, values)
    if len(values) == 0:
        raise ValueError("No items")
    _, inverse = np.unique(ids, return_inverse=True)
    n_images = int(inverse.max()) + 1
    lowest = np.full(n_images, np.inf)
    highest = np.full(n_images, -np.inf)
    np.minimum.at(lowest, inverse, values)
    np.maximum.at(highest, inverse, values)
    return inverse, lowest, highest


def differing_count_mask(
    image_ids: npt.ArrayLike, counts: npt.ArrayLike
) -> npt.NDArray[np.bool_]:
    """Marks the items whose image holds items with different counts.

    Args:
        image_ids: Image identity per item, shape (n,).
        counts: True count per item, shape (n,).

    Returns:
        Boolean mask, shape (n,).

    Raises:
        ValueError: Inputs differ in length or are empty.
    """
    inverse, lowest, highest = _count_ranges(image_ids, counts)
    return np.asarray((lowest != highest)[inverse], dtype=np.bool_)


def differing_counts(
    image_ids: npt.ArrayLike, counts: npt.ArrayLike
) -> DifferingCounts:
    """Counts the images one projection cannot serve (R3 item 5).

    The axis gives one value per image, so it cannot separate items of the
    same image whose counts differ.

    Args:
        image_ids: Image identity per item, shape (n,).
        counts: True count per item, shape (n,).

    Returns:
        Image totals and the share of images whose counts differ.

    Raises:
        ValueError: Inputs differ in length or are empty.
    """
    inverse, lowest, highest = _count_ranges(image_ids, counts)
    n_images = len(lowest)
    n_differing = int(np.count_nonzero(lowest != highest))
    return DifferingCounts(
        n_images=n_images,
        n_multi_item=int(np.count_nonzero(np.bincount(inverse) >= 2)),
        n_differing=n_differing,
        share=n_differing / n_images,
    )
