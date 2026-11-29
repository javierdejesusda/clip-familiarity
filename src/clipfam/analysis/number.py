"""Number-axis measurements in both CLIP towers.

The image reader (M1), the text reader (M2), the shared axis (M3) and the
transfer of the caption-built direction to images (M4). Every direction is
fit to log2 N and points toward larger N; every rank statistic is a Spearman
against N, and within-group values are equally weighted group means.
"""

import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import known
from clipfam.analysis import seen

METHODS = ("ridge", "difference_of_means")
MIN_GROUP_SIZE = 20
NULL_SAMPLES = 100
ISOTROPIC_PAIRS = 10_000
AXIS_RESAMPLES = 1_000
AXIS_MIN_FRACTION = 0.95
GAP_ARMS = ("none", "centered", "centered_zscored")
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
        rows = len(self.x)
        columns = (self.n, self.shapes, self.cells)
        covariates = (self.log_size, self.log_spacing)
        if self.x.ndim != 2 or any(
            len(column) != rows for column in (*columns, *covariates)
        ):
            raise ValueError("Image arrays must hold one row per image")

    @property
    def log_n(self) -> _arrays.FloatArray:
        """The fit target, log2 N."""
        return np.log2(self.n.astype(np.float64))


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
        rows = len(self.x)
        if self.x.ndim != 2 or any(
            len(column) != rows for column in (self.n, self.groups, self.nouns)
        ):
            raise ValueError("Caption arrays must hold one row per caption")

    @property
    def log_n(self) -> _arrays.FloatArray:
        """The fit target, log2 N."""
        return np.log2(self.n.astype(np.float64))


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
    x: _arrays.FloatArray,
    log_n: _arrays.FloatArray,
    n: npt.NDArray[np.integer],
    groups: _Labels,
    folds: tuple[_Labels, _Labels],
    method: str,
    min_size: int,
    seed: int,
) -> tuple[ReaderFit, _arrays.FloatArray]:
    primary, secondary = (
        seen.out_of_fold_scores(x, log_n, labels, method, "logo", seed=seed)
        for labels in folds
    )
    fit = ReaderFit(
        seen.within_group_spearman(primary, n, groups, min_size),
        seen.spearman(primary, n),
        seen.within_group_spearman(secondary, n, groups, min_size),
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
    log_n = images.log_n
    fits = {}
    projections = {}
    for method in METHODS:
        fits[method], projections[method] = _reader_fit(
            images.x,
            log_n,
            images.n,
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
            log_n,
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
    permuted = seen._permuted_targets(log_n, strata, n_permutations, seed)
    scores = seen._oof_matrix(x, permuted, folds, "ridge", "logo", 0, seed)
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
    fit, scores = _reader_fit(
        captions.x,
        log_n,
        captions.n,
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


def _refit_nulls(
    data: Captions | Images,
    groups: _Labels,
    method: str,
    n_permutations: int,
    n_covariance: int,
    seed: int,
) -> tuple[_arrays.FloatArray, _arrays.FloatArray]:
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

    Returns:
        The directions, c with its three bands, and the comparisons.
    """
    text = count_direction(captions, method)
    image = count_direction(images, method)
    dim = images.x.shape[1]
    text_perm, text_cov = _refit_nulls(
        captions, captions.groups, method, n_permutations, n_covariance, seed
    )
    image_perm, image_cov = _refit_nulls(
        images, images.shapes, method, n_permutations, n_covariance, seed + 1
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
        random_band: Random unit directions on the images.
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


def _zscore(values: _arrays.FloatArray) -> _arrays.FloatArray:
    spread = values.std()
    if spread == 0:
        return np.zeros_like(values)
    return np.asarray((values - values.mean()) / spread, dtype=np.float64)


def _gap_projections(
    text_x: _arrays.FloatArray,
    image_x: _arrays.FloatArray,
    direction: _arrays.FloatArray,
    arm: str,
) -> tuple[_arrays.FloatArray, _arrays.FloatArray]:
    if arm == "none":
        return text_x @ direction, image_x @ direction
    text, image = (
        _arrays.unit_rows(x - x.mean(axis=0)) @ direction
        for x in (text_x, image_x)
    )
    if arm == "centered":
        return text, image
    if arm == "centered_zscored":
        return _zscore(text), _zscore(image)
    raise ValueError(f"Unknown gap arm: {arm}")


def _calibrate(
    text: _arrays.FloatArray,
    text_log_n: _arrays.FloatArray,
    image: _arrays.FloatArray,
    image_log_n: _arrays.FloatArray,
) -> Calibration:
    design = np.column_stack((np.ones(len(text)), text))
    intercept, slope = np.linalg.lstsq(design, text_log_n, rcond=None)[0]
    errors = intercept + slope * image - image_log_n
    total = float(np.sum((image_log_n - image_log_n.mean()) ** 2))
    return Calibration(
        slope=float(slope),
        intercept=float(intercept),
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
    n_directions: int = NULL_SAMPLES,
    n_permutations: int = NULL_SAMPLES,
    n_covariance: int = NULL_SAMPLES,
    n_resamples: int = AXIS_RESAMPLES,
    min_size: int = MIN_GROUP_SIZE,
    seed: int = 0,
) -> Transfer:
    """Measure M4, the caption-built direction applied to the images.

    Args:
        captions: Count captions with object nouns only, the fit set.
        images: The images to rank, never fit.
        reader: M1 result on the same images, for tau.
        plural: The plural direction, for the N >= 2 comparison.
        method: Direction method of the caption fit.
        n_directions: Number of random directions.
        n_permutations: Number of permuted text refits.
        n_covariance: Number of covariance-matched text refits.
        n_resamples: Number of axis-test bootstrap resamples.
        min_size: Minimum shape size for within-shape means.
        seed: Seed for the nulls and the bootstrap.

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
    permuted, gaussian = _refit_nulls(
        captions, captions.groups, method, n_permutations, n_covariance, seed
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
        random_band=seen.random_direction_band(
            images.x,
            images.n,
            images.shapes,
            n_directions,
            seed,
            min_size=min_size,
        ),
        permuted_text_band=_image_band(images, permuted, min_size),
        covariance_band=_image_band(images, gaussian, min_size),
        axis=axis_test(scores, images, n_resamples=n_resamples, seed=seed),
        plural=PluralComparison(
            many_rho(scores),
            many_rho(images.x @ np.asarray(plural, dtype=np.float64)),
        ),
        calibration=calibration,
    )
