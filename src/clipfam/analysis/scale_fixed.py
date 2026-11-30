"""The count scale along one fixed caption direction (Phase 3, R5).

A difference-of-means direction is fit on one noun half over N in 1..10 and
read on the other half over N in 1..100, and the reverse; the two scores
are averaged. Per number format, OLS models of the cell
means on numeral covariates (`cov`), plus N (`lin`), plus log2 N (`log`) or
plus both (`both`) are scored by leave-one-N-out cross-validated R squared,
with percentile intervals from a bootstrap over N values. The bootstrap
count and the interval level belong to the Phase 3 decision module and are
passed in by the caller.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt
import wordfreq

from clipfam.analysis import _arrays
from clipfam.analysis import number
from clipfam.analysis import seen
from clipfam.analysis import sensitivity

RANGES: Mapping[str, tuple[int, int]] = {
    "1..10": (1, 10),
    "1..100": (1, 100),
    "11..100": (11, 100),
}
"""Inclusive N ranges of every scale fit."""

MODELS: tuple[str, ...] = ("cov", "lin", "log", "both")
COVARIATES: tuple[str, ...] = ("tokens", "zipf", "round10", "round5")

LOG = "log"
LINEAR = "linear"
INDETERMINATE = "indeterminate"
MAGNITUDE = "magnitude beyond covariates"

HALVES: tuple[str, ...] = ("b_on_a", "a_on_b")
"""Nouns half B read on the half A direction, and the reverse."""

STREAM_BOOTSTRAP = 4
FIT_MAX_N = 10
CONTROL_FIT_MAX_N = 100

_DIRECTION_METHOD = "difference_of_means"
_PINV_RTOL = 1e-10
_CHUNK = 128


@dataclasses.dataclass(frozen=True)
class Difference:
    """A difference of cross-validated R squared and its interval.

    Attributes:
        estimate: The difference on the observed N values, or None.
        interval: Percentile bootstrap interval, (None, None) without a
            defined resample.
    """

    estimate: float | None
    interval: tuple[float | None, float | None]

    @property
    def above_zero(self) -> bool:
        """Whether the whole interval is strictly above 0."""
        low = self.interval[0]
        return low is not None and low > 0

    @property
    def below_zero(self) -> bool:
        """Whether the whole interval is strictly below 0."""
        high = self.interval[1]
        return high is not None and high < 0


@dataclasses.dataclass(frozen=True)
class ScaleFit:
    """The covariate models of one response over one N range.

    Attributes:
        n_values: Distinct N values, ascending.
        r2: Leave-one-N-out R squared per model in MODELS, None when the
            response is constant.
        log_minus_lin: R squared of `log` minus `lin`.
        log_minus_cov: R squared of `log` minus `cov`.
        lin_minus_cov: R squared of `lin` minus `cov`.
        exponent: Power exponent of the per-N mean of the response after
            the covariates are regressed out, within
            `number.POWER_EXPONENT_BOUNDS`.
        n_resamples: Number of bootstrap resamples of N values.
        level: Interval level.
        seed: Run seed of the bootstrap stream.
    """

    n_values: tuple[int, ...]
    r2: dict[str, float | None]
    log_minus_lin: Difference
    log_minus_cov: Difference
    lin_minus_cov: Difference
    exponent: float
    n_resamples: int
    level: float
    seed: int

    @property
    def form(self) -> str:
        """LOG or LINEAR when the log - lin interval excludes 0."""
        if self.log_minus_lin.above_zero:
            return LOG
        if self.log_minus_lin.below_zero:
            return LINEAR
        return INDETERMINATE

    @property
    def magnitude_beyond_covariates(self) -> bool:
        """Whether the better of log and lin beats cov by its interval."""
        log, lin = self.r2["log"], self.r2["lin"]
        if log is None or lin is None:
            return False
        better = self.log_minus_cov if log >= lin else self.lin_minus_cov
        return better.above_zero

    @property
    def labels(self) -> tuple[str, ...]:
        """The form label, then MAGNITUDE when it applies."""
        return (self.form,) + (
            (MAGNITUDE,) if self.magnitude_beyond_covariates else ()
        )

    def to_dict(self) -> dict[str, object]:
        """Returns the scores, differences and labels for JSON."""
        return {
            **dataclasses.asdict(self),
            "form": self.form,
            "magnitude_beyond_covariates": self.magnitude_beyond_covariates,
            "labels": list(self.labels),
        }


def numeral_covariates(
    n_values: Sequence[int], numerals: Sequence[str], tokens: npt.ArrayLike
) -> _arrays.FloatArray:
    """Builds the cell covariates of COVARIATES.

    Args:
        n_values: N per cell, shape (cells,).
        numerals: The numeral as written in the captions of each cell.
        tokens: Token count of each numeral under the model's tokenizer
            (`embed.token_counts`), shape (cells,).

    Returns:
        Columns tokens, zipf (`wordfreq.zipf_frequency(numeral, "en")`),
        round10 and round5 (1 when N is divisible by 10 or 5), shape
        (cells, 4).
    """
    n = np.asarray(n_values)
    return np.column_stack(
        (
            np.asarray(tokens, dtype=np.float64),
            [float(wordfreq.zipf_frequency(text, "en")) for text in numerals],
            (n % 10 == 0).astype(np.float64),
            (n % 5 == 0).astype(np.float64),
        )
    )


def _designs(
    n: npt.NDArray[np.integer], covariates: _arrays.FloatArray
) -> dict[str, _arrays.FloatArray]:
    values = n.astype(np.float64)[:, None]
    base = np.column_stack((np.ones(len(n)), covariates))
    return {
        "cov": base,
        "lin": np.hstack((base, values)),
        "log": np.hstack((base, np.log2(values))),
        "both": np.hstack((base, values, np.log2(values))),
    }


@dataclasses.dataclass(frozen=True)
class _GroupSums:
    """Per-N sufficient statistics of one design and response."""

    gram: _arrays.FloatArray
    cross: _arrays.FloatArray
    squares: _arrays.FloatArray
    sums: _arrays.FloatArray
    counts: _arrays.FloatArray


def _group_sums(
    design: _arrays.FloatArray,
    response: _arrays.FloatArray,
    inverse: _arrays.Indices,
    n_groups: int,
) -> _GroupSums:
    gram = np.zeros((n_groups, design.shape[1], design.shape[1]))
    cross = np.zeros((n_groups, design.shape[1]))
    np.add.at(gram, inverse, design[:, :, None] * design[:, None, :])
    np.add.at(cross, inverse, design * response[:, None])
    return _GroupSums(
        gram=gram,
        cross=cross,
        squares=np.bincount(inverse, response**2, n_groups),
        sums=np.bincount(inverse, response, n_groups),
        counts=np.bincount(inverse, minlength=n_groups).astype(np.float64),
    )


def _loo_r2(
    sums: _GroupSums, weights: _arrays.FloatArray
) -> _arrays.FloatArray:
    """Leave-one-N-out R squared with each N repeated `weights` times.

    Args:
        sums: Per-N sums of one design and response.
        weights: Multiplicity of each N per resample, shape (resamples, N).

    Returns:
        R squared per resample, NaN when the response is constant.
    """
    gram = np.einsum("rg,gij->rij", weights, sums.gram)
    cross = weights @ sums.cross
    train = gram[:, None] - weights[:, :, None, None] * sums.gram[None]
    beta = np.einsum(
        "rgij,rgj->rgi",
        np.linalg.pinv(train, rtol=_PINV_RTOL, hermitian=True),
        cross[:, None] - weights[:, :, None] * sums.cross[None],
    )
    press = (
        sums.squares[None]
        - 2 * np.einsum("rgi,gi->rg", beta, sums.cross)
        + np.einsum("rgi,gij,rgj->rg", beta, sums.gram, beta)
    )
    total = weights @ sums.squares - (weights @ sums.sums) ** 2 / (
        weights @ sums.counts
    )
    unexplained = np.divide(
        np.sum(weights * press, axis=1),
        total,
        out=np.full(len(total), np.nan),
        where=total > 0,
    )
    return np.asarray(1 - unexplained, dtype=np.float64)


def _interval(
    samples: _arrays.FloatArray, level: float
) -> tuple[float | None, float | None]:
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return (None, None)
    tail = 100 * (1 - level) / 2
    return (
        float(np.percentile(finite, tail)),
        float(np.percentile(finite, 100 - tail)),
    )


def _defined(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _exponent(
    response: _arrays.FloatArray,
    covariates: _arrays.FloatArray,
    n_values: _arrays.FloatArray,
    inverse: _arrays.Indices,
) -> float:
    base = np.column_stack((np.ones(len(response)), covariates))
    coef = np.linalg.lstsq(base, response, rcond=None)[0]
    residual = response - base @ coef
    means = np.bincount(inverse, residual) / np.bincount(inverse)
    return number._exponent(n_values, means)


@dataclasses.dataclass(frozen=True)
class _Scores:
    """Observed and resampled R squared of one response, before labels."""

    n_values: tuple[int, ...]
    observed: dict[str, float]
    draws: dict[str, _arrays.FloatArray]
    exponent: float


def _scores(
    response: npt.ArrayLike,
    n: npt.ArrayLike,
    covariates: npt.ArrayLike,
    *,
    n_resamples: int,
    seed: int,
) -> _Scores:
    y = np.asarray(response, dtype=np.float64)
    counts = np.asarray(n)
    table = np.asarray(covariates, dtype=np.float64).reshape(len(y), -1)
    keys, inverse = np.unique(counts, return_inverse=True)
    sums = {
        name: _group_sums(design, y, inverse, len(keys))
        for name, design in _designs(counts, table).items()
    }
    rng = np.random.default_rng([seed, STREAM_BOOTSTRAP])
    picks = rng.integers(len(keys), size=(n_resamples, len(keys)))
    weights = np.zeros((n_resamples, len(keys)))
    np.add.at(weights, (np.arange(n_resamples)[:, None], picks), 1.0)
    return _Scores(
        n_values=tuple(int(key) for key in keys),
        observed={
            name: float(_loo_r2(group, np.ones((1, len(keys))))[0])
            for name, group in sums.items()
        },
        draws={
            name: np.concatenate(
                [
                    _loo_r2(sums[name], weights[start : start + _CHUNK])
                    for start in range(0, n_resamples, _CHUNK)
                ]
                or [np.empty(0)]
            )
            for name in MODELS
        },
        exponent=_exponent(y, table, keys.astype(np.float64), inverse),
    )


def _fit(
    parts: Sequence[_Scores], *, n_resamples: int, level: float, seed: int
) -> ScaleFit:
    """Averages R squared, resampled R squared and exponents of parts.

    Every part must hold the same N values and come from the same seed, so
    resample i of each part draws the same N values.
    """
    observed = {
        name: float(np.mean([part.observed[name] for part in parts]))
        for name in MODELS
    }
    draws = {
        name: np.mean([part.draws[name] for part in parts], axis=0)
        for name in MODELS
    }

    def difference(first: str, second: str) -> Difference:
        return Difference(
            estimate=_defined(observed[first] - observed[second]),
            interval=_interval(draws[first] - draws[second], level),
        )

    return ScaleFit(
        n_values=parts[0].n_values,
        r2={name: _defined(value) for name, value in observed.items()},
        log_minus_lin=difference("log", "lin"),
        log_minus_cov=difference("log", "cov"),
        lin_minus_cov=difference("lin", "cov"),
        exponent=float(np.mean([part.exponent for part in parts])),
        n_resamples=n_resamples,
        level=level,
        seed=seed,
    )


def score_models(
    response: npt.ArrayLike,
    n: npt.ArrayLike,
    covariates: npt.ArrayLike,
    *,
    n_resamples: int,
    level: float,
    seed: int,
) -> ScaleFit:
    """Scores the cov, lin, log and both models of a response.

    Args:
        response: One value per row, such as a cell mean or an image
            projection, shape (rows,).
        n: N per row, shape (rows,); rows that share N are left out
            together.
        covariates: Covariates per row, without an intercept, shape
            (rows, covariates).
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP), drawn
            from `numpy.random.default_rng([seed, 4])` and shared by the
            three differences.
        level: Interval level (LEVEL).
        seed: Run seed.

    Returns:
        The cross-validated R squared per model, the three differences
        with their intervals, and the power exponent.
    """
    return _fit(
        [_scores(response, n, covariates, n_resamples=n_resamples, seed=seed)],
        n_resamples=n_resamples,
        level=level,
        seed=seed,
    )


def _range_fits(
    response: _arrays.FloatArray,
    n: npt.NDArray[np.integer],
    covariates: _arrays.FloatArray,
    *,
    n_resamples: int,
    level: float,
    seed: int,
) -> dict[str, ScaleFit]:
    fits = {}
    for name, (low, high) in RANGES.items():
        rows = (n >= low) & (n <= high)
        fits[name] = score_models(
            response[rows],
            n[rows],
            covariates[rows],
            n_resamples=n_resamples,
            level=level,
            seed=seed,
        )
    return fits


@dataclasses.dataclass(frozen=True)
class FixedScale:
    """The scale of the 1..100 captions on the fixed split-half directions.

    Attributes:
        fit_max_n: Largest N of the fit captions.
        direction_a: Direction fit on nouns half A, shape (dim,).
        direction_b: Direction fit on nouns half B, shape (dim,).
        n_values: N per cell, ascending, shape (cells,).
        covariates: Per format, the COVARIATES columns, shape (cells, 4).
        half_cell_means: Per half in HALVES and per format, m(N, format),
            the mean projection of the 48 held-out captions of each cell,
            shape (cells,).
        half_fits: Per half, format and range in RANGES, the model scores
            of that half's cell means.
        fits: Per format and range, the two halves averaged: R squared,
            each resample's differences (so the interval is of the averaged
            difference) and the exponent; the labels come from it.
    """

    fit_max_n: int
    direction_a: _arrays.FloatArray
    direction_b: _arrays.FloatArray
    n_values: tuple[int, ...]
    covariates: dict[str, _arrays.FloatArray]
    half_cell_means: dict[str, dict[str, _arrays.FloatArray]]
    half_fits: dict[str, dict[str, dict[str, ScaleFit]]]
    fits: dict[str, dict[str, ScaleFit]]

    def to_dict(self) -> dict[str, object]:
        """Returns the directions, cell means and fits for JSON."""

        def fit_dicts(
            fits: Mapping[str, Mapping[str, ScaleFit]],
        ) -> dict[str, dict[str, dict[str, object]]]:
            return {
                fmt: {name: fit.to_dict() for name, fit in by_range.items()}
                for fmt, by_range in fits.items()
            }

        return {
            "fit_max_n": self.fit_max_n,
            "direction_a": self.direction_a.tolist(),
            "direction_b": self.direction_b.tolist(),
            "n_values": list(self.n_values),
            "covariate_names": list(COVARIATES),
            "covariates": {k: v.tolist() for k, v in self.covariates.items()},
            "half_cell_means": {
                half: {k: v.tolist() for k, v in means.items()}
                for half, means in self.half_cell_means.items()
            },
            "half_fits": {
                half: fit_dicts(fits) for half, fits in self.half_fits.items()
            },
            "fits": fit_dicts(self.fits),
        }


def fixed_direction_scale(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    nouns: npt.ArrayLike,
    formats: npt.ArrayLike,
    numerals: Sequence[str],
    tokens: npt.ArrayLike,
    *,
    n_resamples: int,
    level: float,
    seed: int,
    fit_max_n: int = FIT_MAX_N,
) -> FixedScale:
    """Measures the scale of N in 1..100 along one fixed direction.

    Nouns half B are read on the direction fit on half A, and the reverse.
    Each half's cell means are scored with the same seed, so both draw the
    same resamples of N values, and the two scores are averaged.

    Args:
        x: Normalized embeddings of the 19,200 captions of
            `captions_wide.wide_count_captions`, shape (rows, dim).
        n: N per caption, shape (rows,).
        nouns: Noun per caption, shape (rows,).
        formats: Number format per caption, shape (rows,).
        numerals: The numeral written in each caption, shape (rows,).
        tokens: Token count of each caption's numeral, shape (rows,).
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP).
        level: Interval level (LEVEL).
        seed: Run seed.
        fit_max_n: Largest N of the fit captions; FIT_MAX_N for the main
            analysis, CONTROL_FIT_MAX_N for control (a).

    Returns:
        The two directions, the covariates, and the per-half and averaged
        model scores per format and range.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    counts = np.asarray(n)
    noun_array = np.asarray(nouns)
    format_array = np.asarray(formats)
    numeral_array = np.asarray(numerals)
    token_array = np.asarray(tokens, dtype=np.float64)
    data = number.Captions(
        embeddings,
        counts,
        np.array(
            [
                f"{noun}|{fmt}"
                for noun, fmt in zip(noun_array, format_array, strict=True)
            ]
        ),
        noun_array,
    )
    in_a = np.isin(noun_array, sensitivity.NOUNS_A)
    in_b = np.isin(noun_array, sensitivity.NOUNS_B)
    fit = counts <= fit_max_n
    direction_a = number.count_direction(
        data.subset(in_a & fit), _DIRECTION_METHOD
    )
    direction_b = number.count_direction(
        data.subset(in_b & fit), _DIRECTION_METHOD
    )
    readings = {
        "b_on_a": (embeddings @ direction_a, in_b),
        "a_on_b": (embeddings @ direction_b, in_a),
    }
    n_values = np.unique(counts)
    covariates = {}
    half_cell_means: dict[str, dict[str, _arrays.FloatArray]] = {
        half: {} for half in HALVES
    }
    half_fits: dict[str, dict[str, dict[str, ScaleFit]]] = {
        half: {} for half in HALVES
    }
    fits: dict[str, dict[str, ScaleFit]] = {}
    for fmt in (str(value) for value in dict.fromkeys(format_array)):
        cells = [
            (counts == value) & (format_array == fmt) for value in n_values
        ]
        covariates[fmt] = numeral_covariates(
            [int(value) for value in n_values],
            [str(numeral_array[rows][0]) for rows in cells],
            [token_array[rows].mean() for rows in cells],
        )
        for half, (scores, held_out) in readings.items():
            half_cell_means[half][fmt] = np.array(
                [scores[rows & held_out].mean() for rows in cells]
            )
            half_fits[half][fmt] = {}
        fits[fmt] = {}
        for name, (low, high) in RANGES.items():
            rows = (n_values >= low) & (n_values <= high)
            parts = {
                half: _scores(
                    half_cell_means[half][fmt][rows],
                    n_values[rows],
                    covariates[fmt][rows],
                    n_resamples=n_resamples,
                    seed=seed,
                )
                for half in HALVES
            }
            for half, part in parts.items():
                half_fits[half][fmt][name] = _fit(
                    [part], n_resamples=n_resamples, level=level, seed=seed
                )
            fits[fmt][name] = _fit(
                list(parts.values()),
                n_resamples=n_resamples,
                level=level,
                seed=seed,
            )
    return FixedScale(
        fit_max_n=fit_max_n,
        direction_a=direction_a,
        direction_b=direction_b,
        n_values=tuple(int(value) for value in n_values),
        covariates=covariates,
        half_cell_means=half_cell_means,
        half_fits=half_fits,
        fits=fits,
    )


def full_range_control(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    nouns: npt.ArrayLike,
    formats: npt.ArrayLike,
    numerals: Sequence[str],
    tokens: npt.ArrayLike,
    *,
    n_resamples: int,
    level: float,
    seed: int,
) -> FixedScale:
    """Control (a): the same analysis with directions fit on 1..100.

    It separates compression of the scale from extrapolating a 1..10 fit.
    The arguments are those of `fixed_direction_scale`.

    Args:
        x: Normalized caption embeddings, shape (rows, dim).
        n: N per caption, shape (rows,).
        nouns: Noun per caption, shape (rows,).
        formats: Number format per caption, shape (rows,).
        numerals: The numeral written in each caption, shape (rows,).
        tokens: Token count of each caption's numeral, shape (rows,).
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP).
        level: Interval level (LEVEL).
        seed: Run seed.

    Returns:
        The fixed-direction scale with fit_max_n = CONTROL_FIT_MAX_N.
    """
    return fixed_direction_scale(
        x,
        n,
        nouns,
        formats,
        numerals,
        tokens,
        n_resamples=n_resamples,
        level=level,
        seed=seed,
        fit_max_n=CONTROL_FIT_MAX_N,
    )


@dataclasses.dataclass(frozen=True)
class ImageControl:
    """Control (b): the scale of the dot arrays on two directions.

    Attributes:
        fits: Per direction ("text", the fixed caption direction, and
            "image", held-out by shape) and per range in RANGES, the model
            scores with log Sz and log Sp as covariates.
    """

    fits: dict[str, dict[str, ScaleFit]]

    def to_dict(self) -> dict[str, object]:
        """Returns the fits for JSON."""
        return {
            "fits": {
                kind: {name: fit.to_dict() for name, fit in fits.items()}
                for kind, fits in self.fits.items()
            }
        }


def image_control(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    shapes: npt.ArrayLike,
    log_size: npt.ArrayLike,
    log_spacing: npt.ArrayLike,
    text_direction: npt.ArrayLike,
    *,
    n_resamples: int,
    level: float,
    seed: int,
) -> ImageControl:
    """Control (b): scores the dot-array projections of one stimulus seed.

    Args:
        x: Normalized image embeddings of the dot arrays, shape
            (images, dim).
        n: N per image, shape (images,).
        shapes: Shape label per image, the folds of the image direction.
        log_size: log Sz per image, shape (images,).
        log_spacing: log Sp per image, shape (images,).
        text_direction: The fixed caption direction, shape (dim,).
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP).
        level: Interval level (LEVEL).
        seed: Run seed, also the seed of the held-out image projections.

    Returns:
        The model scores per direction and range, one row per image.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    counts = np.asarray(n)
    scores = {
        "text": embeddings @ np.asarray(text_direction, dtype=np.float64),
        "image": seen.out_of_fold_scores(
            embeddings,
            np.log2(counts.astype(np.float64)),
            shapes,
            _DIRECTION_METHOD,
            "logo",
            seed=seed,
        ),
    }
    covariates = np.column_stack(
        (
            np.asarray(log_size, dtype=np.float64),
            np.asarray(log_spacing, dtype=np.float64),
        )
    )
    return ImageControl(
        fits={
            kind: _range_fits(
                values,
                counts,
                covariates,
                n_resamples=n_resamples,
                level=level,
                seed=seed,
            )
            for kind, values in scores.items()
        }
    )
