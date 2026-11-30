"""Sensitivity of the caption-built number direction (Phase 3, R4).

Split-half directions fit on held-out nouns and templates, their cosines and
held-out text readings; null bands of any projection statistic from random
unit directions, permuted-text refits and covariance-matched refits; the
range of the synthetic transfer over stimulus seeds; and the per-checkpoint
flags of the P3 robustness gate. The decision constants (the sample counts,
the floors and the seed range) belong to the Phase 3 decision module and are
passed in by the caller. An undefined value is None, and every comparison on
an undefined value fails.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam import captions
from clipfam.analysis import _arrays
from clipfam.analysis import number
from clipfam.analysis import seen

NOUNS_A: tuple[str, ...] = (
    "apple",
    "bird",
    "book",
    "chair",
    "cup",
    "flower",
    "leaf",
    "shoe",
)
"""Even positions of `captions.OBJECT_NOUNS`."""

NOUNS_B: tuple[str, ...] = (
    "ball",
    "boat",
    "car",
    "coin",
    "dog",
    "key",
    "pencil",
    "tree",
)
"""Odd positions of `captions.OBJECT_NOUNS`."""

TEMPLATES_A: tuple[int, ...] = (0, 2, 4)
"""Even positions of `captions.COUNT_TEMPLATES`."""

TEMPLATES_B: tuple[int, ...] = (1, 3, 5)
"""Odd positions of `captions.COUNT_TEMPLATES`."""

REFERENCE = "w"
"""Key of the full direction w in the P3 outcomes."""

HALVES: tuple[str, ...] = ("w_aa", "w_bb")
"""Keys of the split-half directions in the P3 outcomes."""

STREAM_RANDOM = 1
STREAM_PERMUTED = 2
STREAM_COVARIANCE = 3

_DIRECTION_METHOD = "difference_of_means"
_BAND_QUANTILE = 0.95

type Statistic = Callable[[_arrays.FloatArray], float]


def _groups(
    nouns: npt.NDArray[np.generic], formats: npt.NDArray[np.generic]
) -> npt.NDArray[np.str_]:
    return np.array(
        [f"{noun}|{fmt}" for noun, fmt in zip(nouns, formats, strict=True)]
    )


def _captions(
    x: _arrays.FloatArray,
    n: npt.NDArray[np.integer],
    nouns: npt.NDArray[np.generic],
    formats: npt.NDArray[np.generic],
) -> number.Captions:
    return number.Captions(x, n, _groups(nouns, formats), nouns)


def _cosine(a: _arrays.FloatArray, b: _arrays.FloatArray) -> float | None:
    norms = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / norms if norms > 0 else None


def held_out_reading(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    nouns: npt.ArrayLike,
    formats: npt.ArrayLike,
    direction: npt.ArrayLike,
) -> float | None:
    """Reads held-out captions along a direction fit without them.

    Args:
        x: Normalized caption embeddings, shape (rows, dim).
        n: Count per caption, shape (rows,).
        nouns: Noun per caption, shape (rows,).
        formats: Number format per caption, shape (rows,).
        direction: Unit direction, shape (dim,).

    Returns:
        The equally weighted mean over noun-and-format groups of the
        Spearman correlation of the projection with N, over groups of at
        least `number.MIN_GROUP_SIZE` captions, or None if undefined.
    """
    counts = np.asarray(n)
    scores = np.asarray(x, dtype=np.float64) @ np.asarray(
        direction, dtype=np.float64
    )
    return seen.within_group_spearman(
        scores,
        np.log2(counts.astype(np.float64)),
        _groups(np.asarray(nouns), np.asarray(formats)),
        number.MIN_GROUP_SIZE,
    ).mean


@dataclasses.dataclass(frozen=True)
class SplitHalf:
    """Directions fit on disjoint halves of nouns and templates.

    Attributes:
        w: Direction fit on all rows, shape (dim,).
        w_aa: Direction fit on nouns A with templates A, shape (dim,).
        w_bb: Direction fit on nouns B with templates B, shape (dim,).
        n_aa: Number of captions behind w_aa.
        n_bb: Number of captions behind w_bb.
        cos_aa_bb: Cosine of w_aa and w_bb.
        cos_aa_w: Cosine of w_aa and w.
        cos_bb_w: Cosine of w_bb and w.
        reading_bb_on_aa: Held-out reading of the BB captions on w_aa.
        reading_aa_on_bb: Held-out reading of the AA captions on w_bb.
    """

    w: _arrays.FloatArray
    w_aa: _arrays.FloatArray
    w_bb: _arrays.FloatArray
    n_aa: int
    n_bb: int
    cos_aa_bb: float | None
    cos_aa_w: float | None
    cos_bb_w: float | None
    reading_bb_on_aa: float | None
    reading_aa_on_bb: float | None

    @property
    def readings(self) -> tuple[float | None, float | None]:
        """Both held-out text readings, BB on w_aa first."""
        return (self.reading_bb_on_aa, self.reading_aa_on_bb)

    def to_dict(self) -> dict[str, object]:
        """Returns the directions, cosines and readings for JSON."""
        data = dataclasses.asdict(self)
        for name in ("w", "w_aa", "w_bb"):
            data[name] = getattr(self, name).tolist()
        return data


def half_rows(
    nouns: npt.ArrayLike,
    templates: npt.ArrayLike,
    noun_half: Sequence[str],
    template_half: Sequence[int],
) -> npt.NDArray[np.bool_]:
    """Selects the captions of one noun half and one template half.

    Args:
        nouns: Noun per caption, shape (rows,).
        templates: Template position per caption, shape (rows,).
        noun_half: NOUNS_A or NOUNS_B.
        template_half: TEMPLATES_A or TEMPLATES_B.

    Returns:
        A boolean mask, shape (rows,).
    """
    return np.isin(np.asarray(nouns), list(noun_half)) & np.isin(
        np.asarray(templates), list(template_half)
    )


def split_half(
    x: npt.ArrayLike,
    n: npt.ArrayLike,
    nouns: npt.ArrayLike,
    formats: npt.ArrayLike,
    templates: npt.ArrayLike,
) -> SplitHalf:
    """Fits w, w_AA and w_BB by difference of means and compares them.

    Args:
        x: Normalized embeddings of the 1,920 object count captions (N in
            1..10, both formats, 16 nouns, 6 templates), shape (rows, dim).
        n: Count per caption, shape (rows,).
        nouns: Noun per caption, shape (rows,).
        formats: Number format per caption, shape (rows,).
        templates: Position of the template in `captions.COUNT_TEMPLATES`,
            shape (rows,).

    Returns:
        The three directions, their cosines and both held-out readings.
    """
    data = _captions(
        np.asarray(x, dtype=np.float64),
        np.asarray(n),
        np.asarray(nouns),
        np.asarray(formats),
    )
    rows_aa = half_rows(nouns, templates, NOUNS_A, TEMPLATES_A)
    rows_bb = half_rows(nouns, templates, NOUNS_B, TEMPLATES_B)
    aa = data.subset(rows_aa)
    bb = data.subset(rows_bb)
    w = number.count_direction(data, _DIRECTION_METHOD)
    w_aa = number.count_direction(aa, _DIRECTION_METHOD)
    w_bb = number.count_direction(bb, _DIRECTION_METHOD)
    formats_array = np.asarray(formats)
    return SplitHalf(
        w=w,
        w_aa=w_aa,
        w_bb=w_bb,
        n_aa=int(rows_aa.sum()),
        n_bb=int(rows_bb.sum()),
        cos_aa_bb=_cosine(w_aa, w_bb),
        cos_aa_w=_cosine(w_aa, w),
        cos_bb_w=_cosine(w_bb, w),
        reading_bb_on_aa=held_out_reading(
            bb.x, bb.n, bb.nouns, formats_array[rows_bb], w_aa
        ),
        reading_aa_on_bb=held_out_reading(
            aa.x, aa.n, aa.nouns, formats_array[rows_aa], w_bb
        ),
    )


@dataclasses.dataclass(frozen=True)
class NullBands:
    """Null bands of one projection statistic.

    Attributes:
        random: 95th percentile of the absolute statistic over random unit
            directions, or None without a defined sample.
        permuted_text: The same over refits with N permuted within noun and
            format.
        covariance_matched: The same over ridge refits on Gaussian targets.
        random_samples: Signed statistic per random direction, NaN where
            undefined, shape (n_samples,).
        permuted_text_samples: Signed statistic per permuted refit.
        covariance_matched_samples: Signed statistic per Gaussian refit.
        n_samples: Number of draws per band.
        seed: Run seed of the three streams.
    """

    random: float | None
    permuted_text: float | None
    covariance_matched: float | None
    random_samples: _arrays.FloatArray
    permuted_text_samples: _arrays.FloatArray
    covariance_matched_samples: _arrays.FloatArray
    n_samples: int
    seed: int

    def as_tuple(self) -> tuple[float | None, float | None, float | None]:
        """The three band values: random, permuted text, covariance."""
        return (self.random, self.permuted_text, self.covariance_matched)

    def to_dict(self) -> dict[str, object]:
        """Returns the bands and the samples (NaN as None) for JSON."""
        data = dataclasses.asdict(self)
        for name in (
            "random_samples",
            "permuted_text_samples",
            "covariance_matched_samples",
        ):
            data[name] = [
                float(v) if np.isfinite(v) else None
                for v in getattr(self, name)
            ]
        return data


def _stream_seed(seed: int, stream: int) -> int:
    """An integer seed drawn from stream `stream` of the run seed."""
    return int(np.random.default_rng([seed, stream]).integers(2**32))


def _samples(
    target: _arrays.FloatArray,
    directions: _arrays.FloatArray,
    stat: Statistic,
) -> _arrays.FloatArray:
    projections = target @ directions.T
    return np.array(
        [float(stat(projections[:, i])) for i in range(len(directions))],
        dtype=np.float64,
    )


def _q95(samples: _arrays.FloatArray) -> float | None:
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return None
    return float(np.quantile(np.abs(finite), _BAND_QUANTILE))


def null_bands(
    target_x: npt.ArrayLike,
    stat: Statistic,
    caption_x: npt.ArrayLike,
    caption_n: npt.ArrayLike,
    caption_groups: npt.ArrayLike,
    *,
    n_samples: int,
    seed: int,
) -> NullBands:
    """Computes the three null bands of a projection statistic.

    Random directions use `numpy.random.default_rng([seed, 1])`; the
    permuted-text refits (`seen.permuted_directions`, difference of means)
    and the covariance-matched refits (`seen.gaussian_directions`) take an
    integer seed drawn from streams 2 and 3.

    Args:
        target_x: Normalized embeddings to project, such as the images of a
            benchmark, shape (items, dim).
        stat: Maps one projection, shape (items,), to the statistic, NaN
            when undefined, such as the within-category Spearman.
        caption_x: Normalized caption embeddings of the refits, shape
            (captions, dim).
        caption_n: Count per caption, shape (captions,).
        caption_groups: Permutation stratum per caption, the noun and
            format label, shape (captions,).
        n_samples: Number of draws per band (NULL_SAMPLES).
        seed: Run seed.

    Returns:
        The three bands and their signed samples.
    """
    target = np.asarray(target_x, dtype=np.float64)
    captions_x = np.asarray(caption_x, dtype=np.float64)
    log_n = np.log2(np.asarray(caption_n).astype(np.float64))
    random_directions = _arrays.unit_rows(
        np.random.default_rng([seed, STREAM_RANDOM]).normal(
            size=(n_samples, target.shape[1])
        )
    )
    permuted = seen.permuted_directions(
        captions_x,
        log_n,
        caption_groups,
        _DIRECTION_METHOD,
        n_samples,
        _stream_seed(seed, STREAM_PERMUTED),
    )
    covariance = seen.gaussian_directions(
        captions_x, n_samples, _stream_seed(seed, STREAM_COVARIANCE)
    )
    random_samples = _samples(target, random_directions, stat)
    permuted_samples = _samples(target, permuted, stat)
    covariance_samples = _samples(target, covariance, stat)
    return NullBands(
        random=_q95(random_samples),
        permuted_text=_q95(permuted_samples),
        covariance_matched=_q95(covariance_samples),
        random_samples=random_samples,
        permuted_text_samples=permuted_samples,
        covariance_matched_samples=covariance_samples,
        n_samples=n_samples,
        seed=seed,
    )


def floor_and_bands(
    value: float | None, bands: Iterable[float | None], *, floor: float
) -> bool | None:
    """Applies a floor and strict null bands, as K3 and as T1 with T2.

    Args:
        value: The statistic, such as rho_T or rho_wc.
        bands: Null band values; an undefined band fails.
        floor: Minimum value (MIN_RHO).

    Returns:
        Whether value is at least floor and its absolute value is strictly
        above every band, or None when value is undefined.
    """
    if value is None:
        return None
    return value >= floor and all(
        band is not None and abs(value) > band for band in bands
    )


@dataclasses.dataclass(frozen=True)
class SeedAggregation:
    """The synthetic transfer over stimulus seeds for one checkpoint.

    Attributes:
        required_seeds: The stimulus seeds the condition needs.
        rho_by_seed: rho_T per required seed, None when missing or
            undefined.
        rho_range: Largest minus smallest rho_T, or None when any required
            seed is missing or undefined.
        k3_by_seed: The K3 comparison per required seed, None when rho_T or
            the bands are missing or rho_T is undefined.
        k3_flips: Whether the K3 answer differs between seeds, or None
            when any is None.
        seed_range_max: The largest allowed range (SEED_RANGE_MAX).
    """

    required_seeds: tuple[int, ...]
    rho_by_seed: dict[int, float | None]
    rho_range: float | None
    k3_by_seed: dict[int, bool | None]
    k3_flips: bool | None
    seed_range_max: float

    @property
    def passes(self) -> bool:
        """P3 (c): the range is at most the maximum and K3 never flips."""
        return (
            self.rho_range is not None
            and self.rho_range <= self.seed_range_max
            and self.k3_flips is False
        )

    def to_dict(self) -> dict[str, object]:
        """Returns the per-seed values, range and flags for JSON."""
        return {**dataclasses.asdict(self), "passes": self.passes}


def aggregate_seeds(
    rho_by_seed: Mapping[int, float | None],
    bands_by_seed: Mapping[int, Sequence[float | None]],
    *,
    required_seeds: Sequence[int],
    min_rho: float,
    seed_range_max: float,
) -> SeedAggregation:
    """Aggregates the M4 transfer rho_T over the required stimulus seeds.

    Args:
        rho_by_seed: rho_T per stimulus seed.
        bands_by_seed: The three 1,000-sample band values per seed.
        required_seeds: The seeds the condition needs, (0, 1, 2); other
            seeds are ignored.
        min_rho: Floor of the K3 comparison (MIN_RHO).
        seed_range_max: Largest allowed range (SEED_RANGE_MAX).

    Returns:
        The range over the required seeds and whether the K3 comparison
        flips; a missing or undefined seed leaves both undefined, so the
        condition fails.
    """
    seeds = tuple(int(seed) for seed in required_seeds)
    rhos = {seed: rho_by_seed.get(seed) for seed in seeds}
    k3 = {
        seed: None
        if seed not in bands_by_seed
        else floor_and_bands(rho, bands_by_seed[seed], floor=min_rho)
        for seed, rho in rhos.items()
    }
    defined = [rho for rho in rhos.values() if rho is not None]
    complete = bool(seeds) and len(defined) == len(seeds)
    answers = set(k3.values())
    return SeedAggregation(
        required_seeds=seeds,
        rho_by_seed=rhos,
        rho_range=max(defined) - min(defined) if complete else None,
        k3_by_seed=k3,
        k3_flips=None if not seeds or None in answers else len(answers) > 1,
        seed_range_max=seed_range_max,
    )


@dataclasses.dataclass(frozen=True)
class P3Flags:
    """The three per-checkpoint conditions of the P3 robustness gate.

    Attributes:
        same_p1_outcome: (a) the T1 and T2 outcome with w_AA and with w_BB
            equals the one with w on every decision benchmark.
        held_out_text: (b) both held-out text readings reach the floor.
        seeds: (c) the seed range is small and K3 never flips.
    """

    same_p1_outcome: bool
    held_out_text: bool
    seeds: bool

    @property
    def passes(self) -> bool:
        """Whether the checkpoint satisfies all three conditions."""
        return self.same_p1_outcome and self.held_out_text and self.seeds

    def to_dict(self) -> dict[str, object]:
        """Returns the three flags and the result for JSON."""
        return {**dataclasses.asdict(self), "passes": self.passes}


def _same_outcome(
    outcomes: Mapping[str, Mapping[str, bool | None]],
    benchmarks: Sequence[str],
    halves: Sequence[str],
) -> bool:
    if not benchmarks or not halves:
        return False
    for benchmark in benchmarks:
        by_direction = outcomes.get(benchmark, {})
        reference = by_direction.get(REFERENCE)
        if reference is None or any(
            by_direction.get(half) is not reference for half in halves
        ):
            return False
    return True


def p3_flags(
    outcomes: Mapping[str, Mapping[str, bool | None]],
    readings: Sequence[float | None],
    seeds: SeedAggregation,
    *,
    benchmarks: Sequence[str],
    halves: Sequence[str],
    held_out_text_rho: float,
) -> P3Flags:
    """Evaluates the P3 conditions (a), (b) and (c) for one checkpoint.

    Args:
        outcomes: Per decision benchmark, the T1 and T2 outcome
            (`floor_and_bands`) per direction: REFERENCE for w and each
            name in `halves`.
        readings: Exactly the two held-out text readings
            (`SplitHalf.readings`).
        seeds: The seed aggregation of the checkpoint.
        benchmarks: The required decision benchmarks, ("pixmo-test",
            "tallyqa-simple").
        halves: The required split-half directions, HALVES.
        held_out_text_rho: Floor of the readings (HELD_OUT_TEXT_RHO).

    Returns:
        The three flags; a missing or undefined input fails its condition.
    """
    held_out = len(readings) == len(HALVES) and all(
        reading is not None and reading >= held_out_text_rho
        for reading in readings
    )
    return P3Flags(
        same_p1_outcome=_same_outcome(outcomes, benchmarks, halves),
        held_out_text=held_out,
        seeds=seeds.passes,
    )


def overlaps_object_noun(categories: Iterable[str]) -> npt.NDArray[np.bool_]:
    """Marks categories named by one of the 16 object nouns of the captions.

    Args:
        categories: Category labels, such as "dogs" or "people".

    Returns:
        True where the lowercased category is an object noun or its plural,
        shape (categories,).
    """
    forms = set(captions.OBJECT_NOUNS) | {
        captions.PLURALS[noun] for noun in captions.OBJECT_NOUNS
    }
    return np.array(
        [category.lower() in forms for category in categories], dtype=bool
    )
