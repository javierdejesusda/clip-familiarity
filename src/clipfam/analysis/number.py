"""Number-axis measurements in both CLIP towers and the pre-registered rule.

The image reader (M1), the text reader (M2), the shared axis (M3), the
transfer of the caption-built direction to images (M4), the form of the count
scale (M5) and zero-shot counting (M6), then the S6 kill, continue or hold
rule over M1 to M4. Every direction is fit to log2 N and points toward larger
N; every rank statistic is a Spearman against N, and within-group values are
equally weighted group means. M5 and M6 carry no threshold.
"""

import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import itertools
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy import typing as npt
from scipy import optimize
from scipy import special

from clipfam.analysis import _arrays
from clipfam.analysis import gates
from clipfam.analysis import known
from clipfam.analysis import seen

METHODS = ("ridge", "difference_of_means")
MIN_GROUP_SIZE = 20
NULL_SAMPLES = 100
ISOTROPIC_PAIRS = 10_000
AXIS_RESAMPLES = 1_000
AXIS_MIN_FRACTION = 0.95
GAP_ARMS = ("none", "centered", "centered_zscored")
SCALE_RESAMPLES = 1_000
INTERVAL_LEVEL = 0.95
POWER_EXPONENT_BOUNDS = (0.01, 4.0)
ZERO_SHOT_COUNTS = tuple(range(1, 11))
# S6, fixed before any run and never changed after one.
KILL_RHO = 0.30
CONTINUE_RHO = 0.50
CONTINUE_TAU = 0.50
KILL = "kill"
CONTINUE = "continue"
HOLD = "hold"
# Pre-registered replication aggregation thresholds, fixed before any run.
REPLICATION_MIN_PASSING_MODELS = 3
REPLICATION_MIN_PASSING_FAMILIES = 2
# Axes of the (log N, log Sz, log Sp) stimulus space, up to scale and sign.
FEATURE_AXES: dict[str, tuple[float, float, float]] = {
    "number": (1.0, 0.0, 0.0),
    "total_area": (1.0, 1.0, 0.0),
    "item_area": (-1.0, 1.0, 0.0),
    "field": (1.0, 0.0, 1.0),
    "density": (1.0, 0.0, -1.0),
    "coverage": (0.0, 1.0, -1.0),
}

type _Labels = npt.NDArray[np.generic]


def _log2_n(n: npt.NDArray[np.integer]) -> _arrays.FloatArray:
    return np.log2(n.astype(np.float64))


def _check_rows(
    kind: str, x: _arrays.FloatArray, columns: Sequence[npt.NDArray[Any]]
) -> None:
    if x.ndim != 2 or any(len(column) != len(x) for column in columns):
        raise ValueError(
            f"{kind.capitalize()} arrays must hold one row per {kind}"
        )


@dataclasses.dataclass(frozen=True)
class Images:
    """Image embeddings with their counts and stimulus covariates.

    Attributes:
        x: Normalized embeddings, one row per image.
        n: Item count per image.
        shapes: Shape label per image: the groups and the primary folds.
        cells: Confound cell label per image, for the secondary folds.
        log_size: log2 Sz per image, in the base of the log2 N target.
        log_spacing: log2 Sp per image, in the same base.
    """

    x: _arrays.FloatArray
    n: npt.NDArray[np.integer]
    shapes: _Labels
    cells: _Labels
    log_size: _arrays.FloatArray
    log_spacing: _arrays.FloatArray

    def __post_init__(self) -> None:
        """Rejects arrays that do not hold one row per image."""
        _check_rows(
            "image",
            self.x,
            (self.n, self.shapes, self.cells, self.log_size, self.log_spacing),
        )

    @property
    def log_n(self) -> _arrays.FloatArray:
        """The fit target, log2 N."""
        return _log2_n(self.n)

    def subset(self, rows: npt.NDArray[np.bool_]) -> "Images":
        """Returns the images selected by a boolean row mask."""
        return Images(
            *(
                getattr(self, field.name)[rows]
                for field in dataclasses.fields(self)
            )
        )


@dataclasses.dataclass(frozen=True)
class Captions:
    """Caption embeddings with their counts and labels.

    Attributes:
        x: Normalized embeddings, one row per caption.
        n: Count named in each caption.
        groups: Noun and format label per caption: the evaluation groups and
            the permutation strata.
        nouns: Noun per caption, for the secondary folds.
    """

    x: _arrays.FloatArray
    n: npt.NDArray[np.integer]
    groups: _Labels
    nouns: _Labels

    def __post_init__(self) -> None:
        """Rejects arrays that do not hold one row per caption."""
        _check_rows("caption", self.x, (self.n, self.groups, self.nouns))

    @property
    def log_n(self) -> _arrays.FloatArray:
        """The fit target, log2 N."""
        return _log2_n(self.n)

    def subset(self, rows: npt.NDArray[np.bool_]) -> "Captions":
        """Returns the captions selected by a boolean row mask."""
        return Captions(
            *(
                getattr(self, field.name)[rows]
                for field in dataclasses.fields(self)
            )
        )


@dataclasses.dataclass(frozen=True)
class ReaderFit:
    """Held-out rank correlations of one direction method.

    Attributes:
        within_group: Within-group Spearman under the primary folds.
        spearman: Pooled Spearman under the primary folds.
        secondary: Within-group Spearman under the secondary folds.
    """

    within_group: seen.WithinGroup
    spearman: float | None
    secondary: seen.WithinGroup

    @property
    def rho(self) -> float | None:
        """The within-group mean under the primary folds."""
        return self.within_group.mean


@dataclasses.dataclass(frozen=True)
class AxisTest:
    """Which stimulus feature axis a projection follows.

    Attributes:
        coefficients: OLS slopes of the projection on log N, log Sz and
            log Sp, in that order.
        angles: Unsigned angle in degrees from the slopes to each axis in
            FEATURE_AXES, or None when the slopes are all zero.
        nearest: The axis with the strictly smallest angle, or None.
        fraction: Share of bootstrap resamples in which number is nearest.
        nearest_counts: Resamples won by each axis, ties and zero slopes
            under "none".
        n_resamples: Number of resamples, stratified by N.
        seed: Resampling seed.
    """

    coefficients: tuple[float, float, float]
    angles: dict[str, float | None]
    nearest: str | None
    fraction: float
    nearest_counts: dict[str, int]
    n_resamples: int
    seed: int

    @property
    def passed(self) -> bool:
        """Whether number is nearest in at least AXIS_MIN_FRACTION."""
        return self.fraction >= AXIS_MIN_FRACTION

    def to_dict(self) -> dict[str, object]:
        """Returns the slopes, angles and bootstrap outcome for JSON."""
        return {**dataclasses.asdict(self), "passed": self.passed}


@dataclasses.dataclass(frozen=True)
class ImageReader:
    """M1: the image reader, its two nulls and its axis test.

    Attributes:
        fits: Leave-one-shape-out fits per method in METHODS; the secondary
            folds leave one confound cell out.
        random_band: Random unit directions, within-shape.
        permutation_band: Ridge refits with N permuted within shape.
        axis: Axis test on the held-out ridge projection.
    """

    fits: dict[str, ReaderFit]
    random_band: seen.SpearmanBand
    permutation_band: seen.SpearmanBand
    axis: AxisTest

    @property
    def rho(self) -> float | None:
        """rho_I: the ridge within-shape mean."""
        return self.fits["ridge"].rho

    def to_dict(self) -> dict[str, object]:
        """Returns the reader statistics as a JSON-ready dict."""
        data = dataclasses.asdict(self)
        data["axis"] = self.axis.to_dict()
        return {**data, "rho": self.rho}


def _angles(coefficients: _arrays.FloatArray) -> dict[str, float | None]:
    norm = np.linalg.norm(coefficients)
    if norm == 0:
        return dict.fromkeys(FEATURE_AXES)
    axes = _arrays.unit_rows(np.asarray(list(FEATURE_AXES.values())))
    cosines = np.clip(np.abs(axes @ coefficients) / norm, 0, 1)
    return {
        name: float(np.degrees(np.arccos(value)))
        for name, value in zip(FEATURE_AXES, cosines, strict=True)
    }


def _nearest(angles: Mapping[str, float | None]) -> str | None:
    finite = {
        name: value for name, value in angles.items() if value is not None
    }
    if not finite:
        return None
    ordered = sorted(finite.values())
    if len(ordered) > 1 and np.isclose(ordered[0], ordered[1]):
        return None
    return min(finite, key=lambda name: finite[name])


def _slopes(
    scores: _arrays.FloatArray, design: _arrays.FloatArray
) -> _arrays.FloatArray:
    # A constant projection leaves rounding-level slopes with arbitrary angles.
    if np.ptp(scores) == 0:
        return np.zeros(design.shape[1] - 1)
    solution = np.linalg.lstsq(design, scores, rcond=None)[0]
    return np.asarray(solution[1:], dtype=np.float64)


def axis_test(
    scores: npt.ArrayLike,
    images: Images,
    *,
    n_resamples: int = AXIS_RESAMPLES,
    seed: int = 0,
) -> AxisTest:
    """Find the stimulus axis nearest to a projection's OLS slopes.

    Args:
        scores: One projection per image, held fixed across resamples.
        images: The images the scores belong to.
        n_resamples: Number of bootstrap resamples within each N.
        seed: Resampling seed.

    Returns:
        The slopes, their angle to every axis in FEATURE_AXES, and the
        share of resamples in which number is strictly nearest.
    """
    values = np.asarray(scores, dtype=np.float64)
    design = np.column_stack(
        (
            np.ones(len(values)),
            images.log_n,
            images.log_size,
            images.log_spacing,
        )
    )
    coefficients = _slopes(values, design)
    angles = _angles(coefficients)
    rng = np.random.default_rng(seed)
    strata = list(_arrays.group_indices(images.n).values())
    counts: collections.Counter[str] = collections.Counter()
    for _ in range(n_resamples):
        index = np.concatenate(
            [rng.choice(rows, size=len(rows), replace=True) for rows in strata]
        )
        winner = _nearest(_angles(_slopes(values[index], design[index])))
        counts[winner or "none"] += 1
    return AxisTest(
        coefficients=(
            float(coefficients[0]),
            float(coefficients[1]),
            float(coefficients[2]),
        ),
        angles=angles,
        nearest=_nearest(angles),
        fraction=counts["number"] / n_resamples if n_resamples else 0.0,
        nearest_counts=dict(sorted(counts.items())),
        n_resamples=n_resamples,
        seed=seed,
    )


def _reader_fit(
    data: Captions | Images,
    groups: _Labels,
    folds: tuple[_Labels, _Labels],
    method: str,
    min_size: int,
    seed: int,
) -> tuple[ReaderFit, _arrays.FloatArray]:
    primary, secondary = (
        seen.out_of_fold_scores(
            data.x, data.log_n, labels, method, "logo", seed=seed
        )
        for labels in folds
    )
    fit = ReaderFit(
        seen.within_group_spearman(primary, data.n, groups, min_size),
        seen.spearman(primary, data.n),
        seen.within_group_spearman(secondary, data.n, groups, min_size),
    )
    return fit, primary


def image_reader(
    images: Images,
    *,
    n_directions: int = NULL_SAMPLES,
    n_permutations: int = NULL_SAMPLES,
    n_resamples: int = AXIS_RESAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
) -> ImageReader:
    """Measure M1, the number read-out of the image tower.

    Args:
        images: Image embeddings and labels.
        n_directions: Number of random directions.
        n_permutations: Number of ridge refits on N permuted within shape.
        n_resamples: Number of axis-test bootstrap resamples.
        min_size: Minimum shape size for within-shape means.
        seed: Seed for the nulls and the bootstrap.

    Returns:
        Both fits, both nulls and the axis test of the ridge projection.
    """
    fits = {}
    projections = {}
    for method in METHODS:
        fits[method], projections[method] = _reader_fit(
            images,
            images.shapes,
            (images.shapes, images.cells),
            method,
            min_size,
            seed,
        )
    return ImageReader(
        fits=fits,
        random_band=seen.random_direction_band(
            images.x,
            images.n,
            images.shapes,
            n_directions,
            seed,
            min_size=min_size,
        ),
        permutation_band=seen.permutation_null(
            images.x,
            images.log_n,
            images.shapes,
            "ridge",
            n_permutations,
            seed,
            scheme="logo",
            min_size=min_size,
        ),
        axis=axis_test(
            projections["ridge"], images, n_resamples=n_resamples, seed=seed
        ),
    )


@dataclasses.dataclass(frozen=True)
class TextReader:
    """M2: the text reader, its two nulls and its controls.

    Attributes:
        fit: Leave-one-number-out ridge fit; the secondary folds leave one
            noun out.
        random_band: Random unit directions, within noun and format.
        permutation_band: Leave-one-number-out ridge refits with N permuted
            within noun and format.
        partial_spearman: Pooled Spearman of the held-out projection after
            the ranked controls.
        partial_spearman_without_one: The same without captions at N = 1.
        within_group_without_one: The within-group Spearman without N = 1.
        control_names: Control names in column order.
    """

    fit: ReaderFit
    random_band: seen.SpearmanBand
    permutation_band: seen.SpearmanBand
    partial_spearman: float | None
    partial_spearman_without_one: float | None
    within_group_without_one: seen.WithinGroup
    control_names: tuple[str, ...]

    @property
    def rho(self) -> float | None:
        """rho_X: the ridge within-group mean."""
        return self.fit.rho

    def to_dict(self) -> dict[str, object]:
        """Returns the reader statistics as a JSON-ready dict."""
        data = dataclasses.asdict(self)
        data["control_names"] = list(self.control_names)
        return {**data, "rho": self.rho}


def _stratum_centered_scores(
    x: _arrays.FloatArray,
    targets: _arrays.FloatArray,
    strata: _Labels,
    folds: _Labels,
    seed: int,
) -> _arrays.FloatArray:
    # A permutation within a stratum fixes the stratum's target sum, so with
    # one count held out each stratum's training mean falls as its test mean
    # rises. Ridge learns the stratum centroids and the null turns negative.
    # Centering within each stratum of the training fold removes that link.
    scores = np.empty_like(targets)
    for train, test in seen._folds(folds, "logo", 0, seed):
        fold = targets[train].copy()
        for rows in _arrays.group_indices(strata[train]).values():
            fold[rows] -= fold[rows].mean(axis=0)
        scores[test] = x[test] @ seen._directions(x[train], fold, "ridge").T
    return scores


def _permutation_band(
    x: _arrays.FloatArray,
    log_n: _arrays.FloatArray,
    strata: _Labels,
    folds: _Labels,
    n_permutations: int,
    min_size: int,
    seed: int,
) -> seen.SpearmanBand:
    # seen.permutation_null ties its folds to its strata; the text null
    # folds by number but permutes within noun and format.
    if n_permutations == 0:
        return seen.SpearmanBand(None, seen.WithinGroup({}, None), (), ())
    permuted = seen._permuted_targets(log_n, strata, n_permutations, seed)
    scores = _stratum_centered_scores(x, permuted, strata, folds, seed)
    return seen._band(scores, permuted, strata, min_size)


def text_reader(
    captions: Captions,
    controls: npt.ArrayLike,
    control_names: Sequence[str],
    *,
    n_directions: int = NULL_SAMPLES,
    n_permutations: int = NULL_SAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
) -> TextReader:
    """Measure M2, the number read-out of the text tower.

    Args:
        captions: Count caption embeddings and labels.
        controls: Token count, numeral Zipf frequency and pre-normalization
            norm, or any covariates, one column per name.
        control_names: Unique names in control column order.
        n_directions: Number of random directions.
        n_permutations: Number of permuted refits.
        min_size: Minimum group size for within-group means.
        seed: Seed for the nulls.

    Returns:
        The ridge fit, both nulls and the partial Spearman controls, also
        without N = 1 (rows dropped from scoring, not from the fit).

    Raises:
        ValueError: Control columns do not match the names.
    """
    covariates = np.asarray(controls, dtype=np.float64)
    if covariates.shape != (len(captions.n), len(control_names)) or len(
        set(control_names)
    ) != len(control_names):
        raise ValueError("Control columns must match unique control names")
    log_n = captions.log_n
    folds = captions.n.astype(str)
    # The real fit needs no stratum centering: every stratum holds the same
    # counts in every training fold, so centering would subtract one
    # constant that the ridge intercept absorbs.
    fit, scores = _reader_fit(
        captions,
        captions.groups,
        (folds, captions.nouns),
        "ridge",
        min_size,
        seed,
    )
    many = captions.n != 1
    return TextReader(
        fit=fit,
        random_band=seen.random_direction_band(
            captions.x,
            captions.n,
            captions.groups,
            n_directions,
            seed,
            min_size=min_size,
        ),
        permutation_band=_permutation_band(
            captions.x,
            log_n,
            captions.groups,
            folds,
            n_permutations,
            min_size,
            seed,
        ),
        partial_spearman=seen.partial_spearman(scores, captions.n, covariates),
        partial_spearman_without_one=seen.partial_spearman(
            scores[many], captions.n[many], covariates[many]
        ),
        within_group_without_one=seen.within_group_spearman(
            scores[many], captions.n[many], captions.groups[many], min_size
        ),
        control_names=tuple(control_names),
    )


def count_direction(
    data: Captions | Images, method: str = "difference_of_means"
) -> _arrays.FloatArray:
    """Fit a unit direction to log2 N, pointing toward larger N."""
    return seen.fit_direction(data.x, data.log_n, method)


def plural_direction(
    singular_x: npt.ArrayLike, plural_x: npt.ArrayLike
) -> _arrays.FloatArray:
    """Point from the mean bare singular noun to the mean plural noun."""
    difference = np.asarray(plural_x, dtype=np.float64).mean(axis=0) - (
        np.asarray(singular_x, dtype=np.float64).mean(axis=0)
    )
    return np.asarray(
        _arrays.unit_rows(difference[None, :])[0], dtype=np.float64
    )


@dataclasses.dataclass(frozen=True)
class SharedAxis:
    """M3: the cosine of the text and image count directions.

    Attributes:
        method: Direction method of both towers.
        text_direction: Direction fit on the object-noun captions.
        image_direction: Direction fit on all images.
        band: The cosine c and its isotropic, permuted-refit and
            covariance-matched null bands.
        comparisons: Signed cosine of the image direction with each named
            control direction, such as plural and label contexts.
    """

    method: str
    text_direction: _arrays.FloatArray
    image_direction: _arrays.FloatArray
    band: known.CosineBand
    comparisons: dict[str, float | None]

    @property
    def cosine(self) -> float | None:
        """c, the observed cosine."""
        return self.band.cosine

    @property
    def exceeds_comparisons(self) -> bool:
        """Whether c is above the absolute cosine of every comparison."""
        c = self.cosine
        return c is not None and all(
            value is not None and c > abs(value)
            for value in self.comparisons.values()
        )

    def to_dict(self) -> dict[str, object]:
        """Returns the cosines, bands and directions as a JSON-ready dict."""
        return {
            "method": self.method,
            "text_direction": self.text_direction.tolist(),
            "image_direction": self.image_direction.tolist(),
            "band": self.band.to_dict(),
            "comparisons": dict(self.comparisons),
            "cosine": self.cosine,
            "exceeds_comparisons": self.exceeds_comparisons,
        }


type RefitNulls = tuple[_arrays.FloatArray, _arrays.FloatArray]


def refit_nulls(
    data: Captions | Images,
    groups: _Labels,
    method: str,
    *,
    n_permutations: int = NULL_SAMPLES,
    n_covariance: int = NULL_SAMPLES,
    seed: int = 0,
) -> RefitNulls:
    """Refit the count direction on null targets.

    Args:
        data: Captions or images to refit.
        groups: Strata within which N is permuted.
        method: Direction method of the permuted refits.
        n_permutations: Number of refits with N permuted within groups.
        n_covariance: Number of ridge refits on Gaussian targets.
        seed: Seed of both refit sets.

    Returns:
        The permuted and the covariance-matched unit directions, one row
        per refit.
    """
    return (
        seen.permuted_directions(
            data.x, data.log_n, groups, method, n_permutations, seed
        ),
        seen.gaussian_directions(data.x, n_covariance, seed),
    )


def shared_axis(
    captions: Captions,
    images: Images,
    comparisons: Mapping[str, npt.ArrayLike],
    *,
    method: str = "difference_of_means",
    n_random: int = ISOTROPIC_PAIRS,
    n_permutations: int = NULL_SAMPLES,
    n_covariance: int = NULL_SAMPLES,
    seed: int = 0,
    text_nulls: RefitNulls | None = None,
) -> SharedAxis:
    """Measure M3, the overlap of the two towers' count directions.

    Args:
        captions: Count captions with object nouns only.
        images: All images.
        comparisons: Named control directions, such as the plural and label
            context directions, compared with the image direction.
        method: Direction method of both towers.
        n_random: Number of isotropic unit-vector pairs.
        n_permutations: Number of permuted-refit pairs, with N permuted
            within noun and format for text and within shape for images.
        n_covariance: Number of covariance-matched pairs, ridge on Gaussian
            targets in each tower.
        seed: Seed of the text nulls and the isotropic pairs; the image
            nulls use seed + 1 so the towers never share draws.
        text_nulls: refit_nulls on the captions with the same method,
            counts and seed, to share them with transfer; computed when
            omitted.

    Returns:
        The directions, c with its three bands, and the comparisons.
    """
    text = count_direction(captions, method)
    image = count_direction(images, method)
    dim = images.x.shape[1]
    text_perm, text_cov = text_nulls or refit_nulls(
        captions,
        captions.groups,
        method,
        n_permutations=n_permutations,
        n_covariance=n_covariance,
        seed=seed,
    )
    image_perm, image_cov = refit_nulls(
        images,
        images.shapes,
        method,
        n_permutations=n_permutations,
        n_covariance=n_covariance,
        seed=seed + 1,
    )
    band = known._cosine_comparison(
        text,
        image,
        dim,
        known._random_cosine_threshold(dim, n_random, seed),
        zip(text_perm, image_perm, strict=True),
        zip(text_cov, image_cov, strict=True),
    )
    return SharedAxis(
        method=method,
        text_direction=text,
        image_direction=image,
        band=band,
        comparisons={
            name: known._cosine(image, direction, dim)
            for name, direction in comparisons.items()
        },
    )


@dataclasses.dataclass(frozen=True)
class PluralComparison:
    """Transfer on N >= 2 against the plural direction's transfer.

    Attributes:
        rho: Within-shape Spearman of the transferred projection, N >= 2.
        plural_rho: The same for the plural direction.
    """

    rho: float | None
    plural_rho: float | None

    @property
    def exceeds(self) -> bool:
        """Whether rho is strictly above plural_rho."""
        return (
            self.rho is not None
            and self.plural_rho is not None
            and self.rho > self.plural_rho
        )

    def to_dict(self) -> dict[str, object]:
        """Returns both correlations and the comparison for JSON."""
        return {**dataclasses.asdict(self), "exceeds": self.exceeds}


@dataclasses.dataclass(frozen=True)
class Calibration:
    """A projection-to-log2-N line fit on text and applied to images.

    Attributes:
        slope: Octaves per unit of projection.
        intercept: Octaves at zero projection.
        mae: Mean absolute image error, in octaves.
        r2: Coefficient of determination on the images.
    """

    slope: float
    intercept: float
    mae: float
    r2: float | None


@dataclasses.dataclass(frozen=True)
class Transfer:
    """M4: images ranked by the caption-built direction.

    Attributes:
        method: Direction method of the caption fit.
        within_group: Within-shape Spearman of the images on the text
            direction; the images never enter the fit.
        tau: rho_T over the image reader's rho for the same method.
        random_band: Random unit directions on the images, the image
            reader's band.
        permuted_text_band: Text refits with N permuted within noun and
            format, applied to the images.
        covariance_band: Text ridge refits on Gaussian targets, applied to
            the images.
        axis: Axis test of the transferred projection.
        plural: The N >= 2 comparison with the plural direction.
        calibration: Calibrated transfer per arm in GAP_ARMS.
    """

    method: str
    within_group: seen.WithinGroup
    tau: float | None
    random_band: seen.SpearmanBand
    permuted_text_band: seen.SpearmanBand
    covariance_band: seen.SpearmanBand
    axis: AxisTest
    plural: PluralComparison
    calibration: dict[str, Calibration]

    @property
    def rho(self) -> float | None:
        """rho_T: the within-shape mean."""
        return self.within_group.mean

    def to_dict(self) -> dict[str, object]:
        """Returns the transfer statistics as a JSON-ready dict."""
        data = dataclasses.asdict(self)
        data["axis"] = self.axis.to_dict()
        data["plural"] = self.plural.to_dict()
        return {**data, "rho": self.rho}


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _zscore(
    values: _arrays.FloatArray, reference: _arrays.FloatArray | None = None
) -> _arrays.FloatArray:
    # Zero spread gives zeros rather than a division by zero.
    basis = values if reference is None else reference
    spread = basis.std()
    if spread == 0:
        return np.zeros_like(values)
    return np.asarray((values - basis.mean()) / spread, dtype=np.float64)


def _gap_projections(
    text_x: _arrays.FloatArray,
    image_x: _arrays.FloatArray,
    direction: _arrays.FloatArray,
    arm: str,
    reference: _arrays.FloatArray | None = None,
) -> tuple[_arrays.FloatArray, _arrays.FloatArray]:
    # The texts take the mean and spread of the reference text embeddings,
    # their own by default, so read-out phrases never shift the statistics
    # of the captions the direction was fit on.
    if arm == "none":
        return text_x @ direction, image_x @ direction
    fit_x = text_x if reference is None else reference
    text_mean = fit_x.mean(axis=0)
    text = _arrays.unit_rows(text_x - text_mean) @ direction
    image = _arrays.unit_rows(image_x - image_x.mean(axis=0)) @ direction
    if arm == "centered":
        return text, image
    if arm == "centered_zscored":
        fit = (
            text
            if reference is None
            else _arrays.unit_rows(reference - text_mean) @ direction
        )
        return _zscore(text, fit), _zscore(image)
    raise ValueError(f"Unknown gap arm: {arm}")


def _calibrate(
    text: _arrays.FloatArray,
    text_log_n: _arrays.FloatArray,
    image: _arrays.FloatArray,
    image_log_n: _arrays.FloatArray,
) -> Calibration:
    line = _line(text, text_log_n)
    errors = line.intercept + line.slope * image - image_log_n
    total = float(np.sum((image_log_n - image_log_n.mean()) ** 2))
    return Calibration(
        slope=line.slope,
        intercept=line.intercept,
        mae=float(np.mean(np.abs(errors))),
        r2=1 - float(np.sum(errors**2)) / total if total else None,
    )


def _image_band(
    images: Images, directions: _arrays.FloatArray, min_size: int
) -> seen.SpearmanBand:
    return seen._band(
        images.x @ directions.T,
        images.n.astype(np.float64)[:, None],
        images.shapes,
        min_size,
    )


def transfer(
    captions: Captions,
    images: Images,
    reader: ImageReader,
    plural: npt.ArrayLike,
    *,
    method: str = "difference_of_means",
    n_permutations: int = NULL_SAMPLES,
    n_covariance: int = NULL_SAMPLES,
    n_resamples: int = AXIS_RESAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
    text_nulls: RefitNulls | None = None,
) -> Transfer:
    """Measure M4, the caption-built direction applied to the images.

    Args:
        captions: Count captions with object nouns only, the fit set.
        images: The images to rank, never fit.
        reader: M1 result on the same images, for tau and the random band.
        plural: The plural direction, for the N >= 2 comparison.
        method: Direction method of the caption fit.
        n_permutations: Number of permuted text refits.
        n_covariance: Number of covariance-matched text refits.
        n_resamples: Number of axis-test bootstrap resamples.
        min_size: Minimum shape size for within-shape means.
        seed: Seed for the nulls and the bootstrap.
        text_nulls: refit_nulls on the captions with the same method,
            counts and seed, shared with shared_axis; computed when omitted.

    Returns:
        rho_T, tau, three bands, the axis test, the plural comparison and
        the calibrated transfer under every gap arm. The text direction is
        the same in every arm; the arms change only the projections.
    """
    direction = count_direction(captions, method)
    scores = images.x @ direction
    within_group = seen.within_group_spearman(
        scores, images.n, images.shapes, min_size
    )
    permuted, gaussian = text_nulls or refit_nulls(
        captions,
        captions.groups,
        method,
        n_permutations=n_permutations,
        n_covariance=n_covariance,
        seed=seed,
    )
    many = images.n >= 2

    def many_rho(values: _arrays.FloatArray) -> float | None:
        return seen.within_group_spearman(
            values[many], images.n[many], images.shapes[many], min_size
        ).mean

    calibration = {}
    for arm in GAP_ARMS:
        text, image = _gap_projections(captions.x, images.x, direction, arm)
        calibration[arm] = _calibrate(text, captions.log_n, image, images.log_n)
    return Transfer(
        method=method,
        within_group=within_group,
        tau=_ratio(within_group.mean, reader.fits[method].rho),
        random_band=reader.random_band,
        permuted_text_band=_image_band(images, permuted, min_size),
        covariance_band=_image_band(images, gaussian, min_size),
        axis=axis_test(scores, images, n_resamples=n_resamples, seed=seed),
        plural=PluralComparison(
            many_rho(scores),
            many_rho(images.x @ np.asarray(plural, dtype=np.float64)),
        ),
        calibration=calibration,
    )


@dataclasses.dataclass(frozen=True)
class LineFit:
    """An OLS line and its coefficient of determination.

    Attributes:
        slope: Change in the response per unit of the predictor.
        intercept: Response at a zero predictor.
        r2: Coefficient of determination, or None for a constant response.
    """

    slope: float
    intercept: float
    r2: float | None


@dataclasses.dataclass(frozen=True)
class PowerFit:
    """The fit position = intercept + slope * N ** exponent.

    Attributes:
        exponent: The exponent k, searched within POWER_EXPONENT_BOUNDS.
        slope: Multiplier of N ** k.
        intercept: Position at N ** k = 0.
        r2: Coefficient of determination over the centroids.
        interval: Percentile bootstrap interval of k at INTERVAL_LEVEL.
        n_resamples: Number of resamples, stratified by N.
        seed: Resampling seed.
    """

    exponent: float
    slope: float
    intercept: float
    r2: float | None
    interval: tuple[float | None, float | None]
    n_resamples: int
    seed: int


@dataclasses.dataclass(frozen=True)
class Scale:
    """M5: the form of the count scale along one tower's direction.

    Attributes:
        n_values: Distinct counts, ascending.
        positions: Mean held-out projection per count, in n_values order.
        linear: Positions against N.
        log: Positions against log2 N.
        power: Positions against N ** k.
        d_prime: (smaller N, larger N, d') for every pair of counts, where
            d' is the difference of means over the root mean variance.
        d_prime_ratio: d' against log2 of the count ratio, or None with
            fewer than two defined d'.
        d_prime_difference: d' against the count difference, or None.
    """

    n_values: tuple[int, ...]
    positions: tuple[float, ...]
    linear: LineFit
    log: LineFit
    power: PowerFit
    d_prime: tuple[tuple[int, int, float | None], ...]
    d_prime_ratio: LineFit | None
    d_prime_difference: LineFit | None

    def to_dict(self) -> dict[str, object]:
        """Returns the positions, fits and pairwise d' for JSON."""
        return dataclasses.asdict(self)


def _least_squares(
    predictor: _arrays.FloatArray, response: _arrays.FloatArray
) -> tuple[float, float, float]:
    """Returns the OLS intercept, slope and residual sum of squares."""
    design = np.column_stack((np.ones(len(predictor)), predictor))
    intercept, slope = np.linalg.lstsq(design, response, rcond=None)[0]
    residual = float(np.sum((response - design @ (intercept, slope)) ** 2))
    return intercept, slope, residual


def _line(
    predictor: _arrays.FloatArray, response: _arrays.FloatArray
) -> LineFit:
    intercept, slope, residual = _least_squares(predictor, response)
    total = float(np.sum((response - response.mean()) ** 2))
    r2 = 1 - residual / total if total else None
    return LineFit(float(slope), float(intercept), r2)


def _exponent(
    values: _arrays.FloatArray, positions: _arrays.FloatArray
) -> float:
    search = optimize.minimize_scalar(
        lambda k: _least_squares(values**k, positions)[2],
        bounds=POWER_EXPONENT_BOUNDS,
        method="bounded",
    )
    return float(search.x)


def _centroids(
    scores: _arrays.FloatArray, strata: Sequence[_arrays.Indices]
) -> _arrays.FloatArray:
    return np.array([scores[rows].mean() for rows in strata])


def _d_prime(
    values: _arrays.FloatArray,
    means: _arrays.FloatArray,
    scores: _arrays.FloatArray,
    strata: Sequence[_arrays.Indices],
) -> tuple[tuple[int, int, float | None], ...]:
    variances = np.array([scores[rows].var(ddof=1) for rows in strata])
    pairs = []
    for i, j in itertools.combinations(range(len(values)), 2):
        spread = np.sqrt((variances[i] + variances[j]) / 2)
        d = float((means[j] - means[i]) / spread) if spread > 0 else None
        pairs.append((int(values[i]), int(values[j]), d))
    return tuple(pairs)


def _d_prime_fit(
    pairs: Sequence[tuple[int, int, float | None]], *, ratio: bool
) -> LineFit | None:
    defined = [(i, j, d) for i, j, d in pairs if d is not None]
    if len(defined) < 2:
        return None
    small, large, d = (
        np.array(column, dtype=np.float64)
        for column in zip(*defined, strict=True)
    )
    predictor = np.log2(large / small) if ratio else large - small
    return _line(predictor, d)


def scale_from_scores(
    scores: npt.ArrayLike,
    n: npt.ArrayLike,
    *,
    n_resamples: int = SCALE_RESAMPLES,
    seed: int = 0,
) -> Scale:
    """Fit the count scale to fixed projections.

    Args:
        scores: One held-out projection per row.
        n: Count per row; at least three distinct counts, each on at least
            two rows.
        n_resamples: Number of bootstrap resamples of rows within each N,
            with the scores held fixed, for the interval of k.
        seed: Resampling seed.

    Returns:
        The centroids, the linear, log and power fits, and pairwise d'
        against the count ratio and the count difference.

    Raises:
        ValueError: Fewer than three counts, or a count on a single row.
    """
    values = np.asarray(scores, dtype=np.float64)
    counts = np.asarray(n)
    groups = _arrays.group_indices(counts)
    keys = sorted(groups, key=int)
    strata = [groups[key] for key in keys]
    n_values = np.array([int(key) for key in keys], dtype=float)
    if len(strata) < 3 or min(len(rows) for rows in strata) < 2:
        raise ValueError("Scale fits need three counts with two rows each")
    positions = _centroids(values, strata)
    exponent = _exponent(n_values, positions)
    power = _line(n_values**exponent, positions)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_resamples):
        resampled = [
            rng.choice(rows, size=len(rows), replace=True) for rows in strata
        ]
        samples.append(_exponent(n_values, _centroids(values, resampled)))
    tail = 100 * (1 - INTERVAL_LEVEL) / 2
    interval = (
        (
            float(np.percentile(samples, tail)),
            float(np.percentile(samples, 100 - tail)),
        )
        if samples
        else (None, None)
    )
    pairs = _d_prime(n_values, positions, values, strata)
    return Scale(
        n_values=tuple(int(value) for value in n_values),
        positions=tuple(float(value) for value in positions),
        linear=_line(n_values, positions),
        log=_line(np.log2(n_values), positions),
        power=PowerFit(
            exponent=exponent,
            slope=power.slope,
            intercept=power.intercept,
            r2=power.r2,
            interval=interval,
            n_resamples=n_resamples,
            seed=seed,
        ),
        d_prime=pairs,
        d_prime_ratio=_d_prime_fit(pairs, ratio=True),
        d_prime_difference=_d_prime_fit(pairs, ratio=False),
    )


def scale(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    folds: npt.ArrayLike,
    *,
    n_resamples: int = SCALE_RESAMPLES,
    seed: int = 0,
) -> Scale:
    """Measure M5 on one tower, over whatever counts the rows hold.

    Args:
        x: Normalized embeddings of either tower.
        n: Count per row.
        folds: Leave-one-group-out labels for the held-out projections.
            Folds must not split a count across directions, so use shapes
            for images and nouns for captions, never the count itself.
        n_resamples: Number of bootstrap resamples for the interval of k.
        seed: Seed for the folds and the bootstrap.

    Returns:
        The scale fits of the difference-of-means projections.
    """
    counts = np.asarray(n)
    scores = seen.out_of_fold_scores(
        x,
        _log2_n(counts),
        folds,
        "difference_of_means",
        "logo",
        seed=seed,
    )
    return scale_from_scores(scores, counts, n_resamples=n_resamples, seed=seed)


@dataclasses.dataclass(frozen=True)
class ZeroShotCounting:
    """M6: counting by the closest count caption.

    Attributes:
        class_n: The count of each class text, in row order.
        chance: Top-1 accuracy of a uniform guess.
        top1: Share of images whose top class is their count.
        mean_deviation: Mean absolute difference between the top class
            count and the true count.
        spearman: Pooled Spearman of the softmax-expected count with N.
        within_group: Within-shape Spearman of the expected count with N.
        axis: Axis test of the expected count.
    """

    class_n: tuple[int, ...]
    chance: float
    top1: float
    mean_deviation: float
    spearman: float | None
    within_group: seen.WithinGroup
    axis: AxisTest

    def to_dict(self) -> dict[str, object]:
        """Returns the counting statistics as a JSON-ready dict."""
        return {**dataclasses.asdict(self), "axis": self.axis.to_dict()}


def zero_shot_counting(
    images: Images,
    class_text_x: npt.ArrayLike,
    logit_scale: float,
    *,
    class_n: Sequence[int] = ZERO_SHOT_COUNTS,
    n_resamples: int = AXIS_RESAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
) -> ZeroShotCounting:
    """Measure M6, zero-shot counting with one class text per count.

    Args:
        images: Images whose counts are all among class_n.
        class_text_x: One class text embedding per count, in class_n order.
        logit_scale: Positive CLIP logit multiplier, not its logarithm.
        class_n: The count of each class text.
        n_resamples: Number of axis-test bootstrap resamples.
        min_size: Minimum shape size for within-shape means.
        seed: Axis-test resampling seed.

    Returns:
        Top-1 accuracy, mean deviation, the rank correlations of the
        softmax-expected count and its axis test. No threshold applies.

    Raises:
        ValueError: An image count has no class text, the class texts and
            counts differ in length, a count repeats, or the scale is not
            positive and finite.
    """
    counts = np.asarray(class_n)
    if len(np.asarray(class_text_x)) != len(counts):
        raise ValueError("class_text_x must hold one class text per count")
    if len(set(counts.tolist())) != len(counts):
        raise ValueError("class_n must hold distinct counts")
    index = {int(value): i for i, value in enumerate(counts)}
    if any(int(value) not in index for value in images.n):
        raise ValueError("Every image count needs a class text")
    labels = np.array([index[int(value)] for value in images.n])
    result = known.zero_shot(images.x, class_text_x, logit_scale, labels)
    texts = _arrays.unit_rows(np.asarray(class_text_x, dtype=np.float64))
    logits = logit_scale * (_arrays.unit_rows(images.x) @ texts.T)
    expected = special.softmax(logits, axis=1) @ counts.astype(np.float64)
    return ZeroShotCounting(
        class_n=tuple(int(value) for value in counts),
        chance=1 / len(counts),
        top1=float(np.mean(result.pred == labels)),
        mean_deviation=float(np.mean(np.abs(counts[result.pred] - images.n))),
        spearman=seen.spearman(expected, images.n),
        within_group=seen.within_group_spearman(
            expected, images.n, images.shapes, min_size
        ),
        axis=axis_test(expected, images, n_resamples=n_resamples, seed=seed),
    )


def pooled_zero_shot(
    images: Images,
    captions: Captions,
    logit_scale: float,
    *,
    class_n: Sequence[int] = ZERO_SHOT_COUNTS,
    n_resamples: int = AXIS_RESAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
) -> dict[str, object]:
    """Measure M6 on every image shape that a caption noun names, and pool.

    Each class text is the unit mean of the normalized count captions with
    that shape noun and count, over every template and format.

    Args:
        images: Images whose counts are all among class_n.
        captions: Normalized count captions; a shape is counted when some
            caption noun equals it.
        logit_scale: Positive CLIP logit multiplier, not its logarithm.
        class_n: The counts of the class texts.
        n_resamples: Number of axis-test bootstrap resamples per shape.
        min_size: Minimum shape size for within-shape means.
        seed: Axis-test resampling seed.

    Returns:
        "shapes", the zero_shot_counting dict per shape in caption noun
        order, and "pooled": top-1 and mean deviation weighted by image
        count, the mean of the defined per-shape Spearman, the image and
        shape totals, and chance.
    """
    counting = {}
    for shape in dict.fromkeys(captions.nouns.tolist()):
        rows = images.shapes == shape
        if not rows.any():
            continue
        class_x = np.stack(
            [
                captions.x[(captions.nouns == shape) & (captions.n == n)].mean(
                    axis=0
                )
                for n in class_n
            ]
        )
        counting[shape] = zero_shot_counting(
            images.subset(rows),
            _arrays.unit_rows(class_x),
            logit_scale,
            class_n=class_n,
            n_resamples=n_resamples,
            min_size=min_size,
            seed=seed,
        )
    sizes = np.array(
        [np.sum(images.shapes == shape) for shape in counting],
        dtype=np.float64,
    )
    within = [
        result.spearman
        for result in counting.values()
        if result.spearman is not None
    ]
    return {
        "shapes": {name: item.to_dict() for name, item in counting.items()},
        "pooled": {
            "images": int(sizes.sum()),
            "chance": 1 / len(class_n),
            "top1": float(
                np.average([r.top1 for r in counting.values()], weights=sizes)
            ),
            "mean_deviation": float(
                np.average(
                    [r.mean_deviation for r in counting.values()],
                    weights=sizes,
                )
            ),
            "within_shape_spearman": float(np.mean(within)) if within else None,
            "shapes": len(within),
        },
    }


def _interpolated_n(position: float, calibration: Scale) -> float | None:
    positions = np.asarray(calibration.positions)
    if np.any(np.diff(positions) <= 0) or not (
        positions[0] <= position <= positions[-1]
    ):
        return None
    log_n = np.log2(np.asarray(calibration.n_values, dtype=np.float64))
    return float(2.0 ** np.interp(position, positions, log_n))


def _log_fit_n(position: float, line: LineFit) -> float | None:
    if line.slope == 0:
        return None
    exponent = (position - line.intercept) / line.slope
    return float(2.0**exponent) if abs(exponent) < 1000 else None


def readout(
    fit_x: _arrays.FloatArray,
    phrase_x: _arrays.FloatArray,
    phrase_labels: _Labels,
    images: Images,
    direction: _arrays.FloatArray,
    *,
    n_resamples: int = SCALE_RESAMPLES,
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Place approximate-quantity phrases on the image-calibrated count axis.

    Under every gap arm, the image projections give a count scale and each
    phrase's mean projection is read off it. The phrases take the text
    statistics of the fit captions, as in the calibrated transfer.

    Args:
        fit_x: Normalized captions the direction was fit on.
        phrase_x: Normalized read-out phrase captions.
        phrase_labels: Phrase per phrase caption.
        images: The images that calibrate the axis.
        direction: Unit text count direction.
        n_resamples: Bootstrap resamples of the image scale fit.
        seed: Seed of the image scale fit.

    Returns:
        Per arm in GAP_ARMS, the image "calibration" scale as a dict and
        "phrases": per phrase in first-seen order, its mean "position", the
        count interpolated between the image centroids in log2 N, or None
        outside them or when they do not rise, and the count from the
        inverted log fit, or None.
    """
    result: dict[str, dict[str, object]] = {}
    for arm in GAP_ARMS:
        phrase_scores, image_scores = _gap_projections(
            phrase_x, images.x, direction, arm, reference=fit_x
        )
        calibration = scale_from_scores(
            image_scores, images.n, n_resamples=n_resamples, seed=seed
        )
        phrases = {}
        for phrase in dict.fromkeys(phrase_labels.tolist()):
            position = float(np.mean(phrase_scores[phrase_labels == phrase]))
            phrases[phrase] = {
                "position": position,
                "interpolated_n": _interpolated_n(position, calibration),
                "log_fit_n": _log_fit_n(position, calibration.log),
            }
        result[arm] = {
            "calibration": calibration.to_dict(),
            "phrases": phrases,
        }
    return result


@dataclasses.dataclass(frozen=True)
class NumberDecision:
    """The S6 outcome and the conditions behind it.

    Attributes:
        decision: KILL, CONTINUE or HOLD.
        reasons: "name: detail" for every failed condition, or for every
            condition on CONTINUE.
        conditions: All kill and continue conditions, kill first.
    """

    decision: str
    reasons: tuple[str, ...]
    conditions: tuple[gates.Condition, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of every failed condition, in condition order."""
        return tuple(item.name for item in self.conditions if not item.passed)

    def to_dict(self) -> dict[str, object]:
        """Returns the decision, reasons and conditions as a JSON-ready dict."""
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "failed": list(self.failed),
            "conditions": [
                dataclasses.asdict(item) for item in self.conditions
            ],
        }


def _failures(
    label: str,
    value: float | None,
    *,
    floor: float | None = None,
    positive: bool = False,
    bands: Mapping[str, float | None] | None = None,
) -> list[str]:
    if value is None:
        return [f"{label} is undefined."]
    failures = []
    if floor is not None and value < floor:
        failures.append(f"{label} = {value:.3f} is below {floor:.2f}.")
    if positive and value <= 0:
        failures.append(f"{label} = {value:.3f} is not above 0.")
    for name, band in (bands or {}).items():
        # A pass must be strictly above the band; an undefined band fails.
        if band is None or abs(value) <= band:
            failures.append(
                f"|{label}| = {abs(value):.3f} is at or below the {name} "
                f"q95 {gates._format(band)}."
            )
    return failures


def _sign_failures(
    label: str, value: float | None, reference: float | None
) -> list[str]:
    if value is None or reference is None:
        return [f"{label} has no sign to compare."]
    if np.sign(value) != np.sign(reference):
        return [
            f"{label} = {value:.3f} does not share the sign of the decision "
            f"model ({reference:.3f})."
        ]
    return []


def _reader_bands(
    reader: ImageReader | TextReader,
) -> dict[str, float | None]:
    return {
        "random": reader.random_band.within_group.mean,
        "permutation": reader.permutation_band.within_group.mean,
    }


def _transfer_bands(result: Transfer) -> dict[str, float | None]:
    return {
        "random": result.random_band.within_group.mean,
        "permuted text": result.permuted_text_band.within_group.mean,
        "covariance-matched": result.covariance_band.within_group.mean,
    }


def _cosine_bands(result: SharedAxis) -> dict[str, float | None]:
    return {
        "isotropic": result.band.random_abs_q95,
        "permuted refit": result.band.permutation_abs_q95,
        "covariance-matched": result.band.covariance_abs_q95,
    }


def _axis_failures(label: str, axis: AxisTest) -> list[str]:
    if axis.passed:
        return []
    return [
        f"number is nearest for the {label} in {axis.fraction:.1%} of "
        f"{axis.n_resamples} resamples, under {AXIS_MIN_FRACTION:.0%} "
        f"(point estimate: {axis.nearest})."
    ]


def _condition(
    gate: str, name: str, failures: Sequence[str], holds: str
) -> gates.Condition:
    return gates.Condition(
        gate, name, not failures, " ".join(failures) or holds
    )


def _model_conditions(
    reader: ImageReader,
    text: TextReader,
    shared: SharedAxis,
    transfer: Transfer,
) -> tuple[tuple[gates.Condition, ...], tuple[gates.Condition, ...]]:
    kill = (
        _condition(
            "kill",
            "K1",
            _failures(
                "rho_I", reader.rho, floor=KILL_RHO, bands=_reader_bands(reader)
            )
            + _failures(
                "rho_X", text.rho, floor=KILL_RHO, bands=_reader_bands(text)
            ),
            f"rho_I and rho_X are at least {KILL_RHO:.2f} and above their "
            "random and permutation q95.",
        ),
        _condition(
            "kill",
            "K2",
            _axis_failures("image reader", reader.axis),
            f"number is nearest for the image reader in "
            f"{reader.axis.fraction:.1%} of resamples.",
        ),
        _condition(
            "kill",
            "K3",
            _failures(
                "rho_T",
                transfer.rho,
                floor=KILL_RHO,
                bands=_transfer_bands(transfer),
            ),
            f"rho_T is at least {KILL_RHO:.2f} and above its three bands.",
        ),
        _condition(
            "kill",
            "K4",
            _axis_failures("transferred projection", transfer.axis),
            f"number is nearest for the transferred projection in "
            f"{transfer.axis.fraction:.1%} of resamples.",
        ),
        _condition(
            "kill",
            "K5",
            []
            if transfer.plural.exceeds
            else [
                f"rho_T on N >= 2 ({gates._format(transfer.plural.rho)}) does "
                "not exceed the plural direction's transfer "
                f"({gates._format(transfer.plural.plural_rho)})."
            ],
            "rho_T on N >= 2 exceeds the plural direction's transfer.",
        ),
    )
    keep = (
        _condition(
            "continue",
            "C1_readers",
            _failures("rho_I", reader.rho, floor=CONTINUE_RHO)
            + _failures("rho_X", text.rho, floor=CONTINUE_RHO),
            f"rho_I and rho_X are at least {CONTINUE_RHO:.2f}.",
        ),
        _condition(
            "continue",
            "C2_transfer",
            _failures("rho_T", transfer.rho, floor=CONTINUE_RHO)
            + _failures("tau", transfer.tau, floor=CONTINUE_TAU),
            f"rho_T is at least {CONTINUE_RHO:.2f} and tau at least "
            f"{CONTINUE_TAU:.2f}.",
        ),
        _condition(
            "continue",
            "C3_shared_axis",
            _failures(
                "c", shared.cosine, positive=True, bands=_cosine_bands(shared)
            ),
            "c is above 0 and above its three cosine bands.",
        ),
    )
    return kill, keep


def _verdict(
    kill: Sequence[gates.Condition], keep: Sequence[gates.Condition]
) -> NumberDecision:
    conditions = (*kill, *keep)
    if not all(item.passed for item in kill):
        decision = KILL
    elif all(item.passed for item in keep):
        decision = CONTINUE
    else:
        decision = HOLD
    failed = [item for item in conditions if not item.passed]
    shown = failed if decision != CONTINUE else list(conditions)
    return NumberDecision(
        decision,
        tuple(f"{item.name}: {item.detail}" for item in shown),
        conditions,
    )


def decide_number(
    reader: ImageReader,
    text: TextReader,
    shared: SharedAxis,
    transfer: Transfer,
    openai_shared: SharedAxis,
    openai_transfer: Transfer,
) -> NumberDecision:
    """Apply the pre-registered S6 rule.

    The scope is the caller's: every input comes from the decision model
    b32-laion400m-e32 at seed 0 with N restricted to 1..10, except the two
    openai inputs, from the openai B/32 checkpoint on the same arrays.
    Bands are the 95th percentiles of the absolute null samples; a pass is
    strictly above a band, and an undefined statistic or band fails.

    Args:
        reader: M1 on the decision model.
        text: M2 on the decision model.
        shared: M3 on the decision model, difference of means.
        transfer: M4 on the decision model, difference of means.
        openai_shared: M3 on the openai checkpoint, difference of means.
        openai_transfer: M4 on the openai checkpoint, difference of means.

    Returns:
        KILL if any of K1 to K5 holds; CONTINUE if none does and C1 to C4
        all pass; HOLD otherwise. Kill conditions pass when they do not
        hold. M5 and M6 carry no threshold and do not enter.

    Raises:
        ValueError: A shared axis or transfer was not fit by difference of
            means, the primary method.
    """
    if any(
        item.method != "difference_of_means"
        for item in (shared, transfer, openai_shared, openai_transfer)
    ):
        raise ValueError("S6 uses the difference_of_means results")
    kill, base_keep = _model_conditions(reader, text, shared, transfer)
    keep = (
        *base_keep,
        _condition(
            "continue",
            "C4_openai",
            _sign_failures("openai rho_T", openai_transfer.rho, transfer.rho)
            + _sign_failures("openai c", openai_shared.cosine, shared.cosine)
            + _failures(
                "openai rho_T",
                openai_transfer.rho,
                bands=_transfer_bands(openai_transfer),
            )
            + _failures(
                "openai c",
                openai_shared.cosine,
                bands=_cosine_bands(openai_shared),
            ),
            "The openai checkpoint reproduces the sign and the band "
            "exceedance of rho_T and c.",
        ),
    )
    return _verdict(kill, keep)


def decide_number_model(
    reader: ImageReader,
    text: TextReader,
    shared: SharedAxis,
    transfer: Transfer,
) -> NumberDecision:
    """Apply the per-model K1 to K5 and C1 to C3 number-axis rules.

    Args:
        reader: M1 on the evaluated checkpoint.
        text: M2 on the evaluated checkpoint.
        shared: M3 on the evaluated checkpoint, difference of means.
        transfer: M4 on the evaluated checkpoint, difference of means.

    Returns:
        KILL if any of K1 to K5 fails; CONTINUE if K1 to K5 and C1 to C3
        all pass; HOLD otherwise.

    Raises:
        ValueError: Shared axis or transfer was not fit by difference of
            means.
    """
    if any(item.method != "difference_of_means" for item in (shared, transfer)):
        raise ValueError("Replication uses the difference_of_means results")
    kill, keep = _model_conditions(reader, text, shared, transfer)
    return _verdict(kill, keep)


@dataclasses.dataclass(frozen=True)
class ReplicationDecision:
    """The pre-registered replication outcome across unseen models.

    Attributes:
        decision: KILL, CONTINUE or HOLD.
        reasons: "name: detail" for every failed condition, or for every
            condition on CONTINUE.
        conditions: Replication-level kill and continue conditions.
        models: Per-model verdicts keyed by checkpoint name.
        families: Family label per checkpoint name.
        surviving_models: Checkpoints not killed by K1 to K5.
        continuing_models: Checkpoints passing all K1 to K5 and C1 to C3.
        continuing_families: Distinct families of continuing checkpoints.
    """

    decision: str
    reasons: tuple[str, ...]
    conditions: tuple[gates.Condition, ...]
    models: Mapping[str, NumberDecision]
    families: Mapping[str, str]
    surviving_models: tuple[str, ...]
    continuing_models: tuple[str, ...]
    continuing_families: tuple[str, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of every failed condition, in condition order."""
        return tuple(item.name for item in self.conditions if not item.passed)

    def to_dict(self) -> dict[str, object]:
        """Returns the replication verdict and per-model results as JSON."""
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "failed": list(self.failed),
            "conditions": [
                dataclasses.asdict(item) for item in self.conditions
            ],
            "models": {
                name: verdict.to_dict() for name, verdict in self.models.items()
            },
            "families": dict(self.families),
            "surviving_models": list(self.surviving_models),
            "continuing_models": list(self.continuing_models),
            "continuing_families": list(self.continuing_families),
        }


def decide_number_replication(
    model_decisions: Mapping[str, NumberDecision],
    families: Mapping[str, str],
) -> ReplicationDecision:
    """Aggregate per-model verdicts across unseen replication families.

    Args:
        model_decisions: Per-model verdicts from decide_number_model.
        families: Family identifier for each checkpoint in model_decisions.

    Returns:
        KILL if fewer than REPLICATION_MIN_PASSING_MODELS survive K1 to K5;
        CONTINUE if RK1, RC1_models and RC2_families all pass; HOLD
        otherwise.

    Raises:
        ValueError: No model decisions, mismatched keys against families, or
            an unrecognized per-model decision value.
    """
    if not model_decisions:
        raise ValueError("At least one model decision is required")
    if set(model_decisions) != set(families):
        raise ValueError(
            "Model decisions and families must share the same keys"
        )
    for name, verdict in model_decisions.items():
        if verdict.decision not in {KILL, HOLD, CONTINUE}:
            raise ValueError(
                f"Unknown model decision for {name}: {verdict.decision!r}"
            )
    surviving = tuple(
        name
        for name, verdict in model_decisions.items()
        if verdict.decision != KILL
    )
    killed = tuple(
        name
        for name, verdict in model_decisions.items()
        if verdict.decision == KILL
    )
    continuing = tuple(
        name
        for name, verdict in model_decisions.items()
        if verdict.decision == CONTINUE
    )
    continuing_families = tuple(
        dict.fromkeys(families[name] for name in continuing)
    )
    total = len(model_decisions)
    total_families = len(set(families.values()))
    rk1 = _condition(
        "kill",
        "RK1",
        []
        if len(surviving) >= REPLICATION_MIN_PASSING_MODELS
        else [
            f"{len(surviving)} of {total} models survive K1 to K5 "
            f"(minimum {REPLICATION_MIN_PASSING_MODELS}; "
            f"killed: {', '.join(killed)})."
        ],
        f"{len(surviving)} of {total} models survive K1 to K5 "
        f"(minimum {REPLICATION_MIN_PASSING_MODELS}).",
    )
    rc1 = _condition(
        "continue",
        "RC1_models",
        []
        if len(continuing) >= REPLICATION_MIN_PASSING_MODELS
        else [
            f"{len(continuing)} of {total} models pass all K1 to K5 and "
            f"C1 to C3 (minimum {REPLICATION_MIN_PASSING_MODELS})."
        ],
        f"{len(continuing)} of {total} models pass all K1 to K5 and "
        f"C1 to C3 (minimum {REPLICATION_MIN_PASSING_MODELS}).",
    )
    rc2 = _condition(
        "continue",
        "RC2_families",
        []
        if len(continuing_families) >= REPLICATION_MIN_PASSING_FAMILIES
        else [
            f"Continuing models span {len(continuing_families)} of "
            f"{total_families} families "
            f"(minimum {REPLICATION_MIN_PASSING_FAMILIES})."
        ],
        f"Continuing models span {len(continuing_families)} of "
        f"{total_families} families ({', '.join(continuing_families)}; "
        f"minimum {REPLICATION_MIN_PASSING_FAMILIES}).",
    )
    conditions = (rk1, rc1, rc2)
    if not rk1.passed:
        decision = KILL
    elif rc1.passed and rc2.passed:
        decision = CONTINUE
    else:
        decision = HOLD
    failed = [item for item in conditions if not item.passed]
    shown = failed if decision != CONTINUE else list(conditions)
    return ReplicationDecision(
        decision=decision,
        reasons=tuple(f"{item.name}: {item.detail}" for item in shown),
        conditions=conditions,
        models=MappingProxyType(dict(model_decisions)),
        families=MappingProxyType(dict(families)),
        surviving_models=surviving,
        continuing_models=continuing,
        continuing_families=continuing_families,
    )
