"""Per-benchmark counting methods of Phase 3 that feed no decision.

The `methods` block of each checkpoint holds every method of design memo
sections 4.1 to 4.5 with top-1, MAE, macro MAE, per-count MAE and the
prior-weighted MAE of section 4.6, the few-shot probes over the k grid, and
the S1 sample-efficiency intervals of section 7. The functions here take
plain arrays and return JSON-ready values; the metrics, scores and draws
come from `clipfam.analysis.axiscount` unchanged.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
from typing import Protocol

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import phase3_decision

type _IntArray = npt.NDArray[np.int64]

KSHOT_GRID = (1, 2, 4, 8, 16)
"""Labeled pool images per count for R3 (memo 4.2: "Grid k in 1, 2, 4, 8,
16, plus all 501"); the full pool is reported under FULL_POOL."""
FULL_POOL = "all"
"""Key of the R3 fit and the L1 probe on every pool image."""
PAISS_CONTEXT = {
    "source": "Paiss et al., ICCV 2023, arXiv 2302.12066, Table 1",
    "benchmark": (
        "CountBench, 540 images; countbench holds 491 of them, so these "
        "rows are context, not a like-for-like row (memo 2.3)"
    ),
    "context_only": True,
    "rows": {
        "clip_b32_official": {"top1_percent": 31.67, "mean_deviation": 1.53},
        "clip_b32_count_finetuned": {
            "top1_percent": 75.93,
            "mean_deviation": 0.49,
        },
    },
}
"""Published context rows; never a threshold and never compared."""


def own_prior(n: npt.ArrayLike, counts: Iterable[int]) -> _arrays.FloatArray:
    """The benchmark's own count distribution over its candidate counts.

    Args:
        n: True count of each item, (M,).
        counts: Candidate counts K.

    Returns:
        The share of items at each count of K, zero for absent counts.
    """
    truth = np.asarray(n, dtype=np.int64)
    grid = np.asarray(list(counts), dtype=np.int64)
    return np.asarray(
        (truth[:, None] == grid[None, :]).mean(axis=0), dtype=np.float64
    )


def uniform_prior(counts: Iterable[int]) -> _arrays.FloatArray:
    """A uniform prior over the candidate counts.

    Args:
        counts: Candidate counts K.

    Returns:
        Equal weights summing to one, one per count of K.
    """
    size = len(list(counts))
    return np.full(size, 1.0 / size)


def benchmark_priors(
    n: npt.ArrayLike, counts: Iterable[int]
) -> dict[str, _arrays.FloatArray]:
    """The priors of memo 4.6 under which a benchmark is evaluated.

    Benchmarks on 2..10 get the four shift priors. A benchmark on another
    range (`tallyqa-simple`, 1..10) gets its own distribution under `tally`
    and `uniform` (amendment A9).

    Args:
        n: True count of each item, (M,).
        counts: Candidate counts K.

    Returns:
        Normalized priors over K, keyed by prior name.
    """
    grid = tuple(int(count) for count in counts)
    if _shift_range(grid):
        return axiscount.shift_priors()
    return {"tally": own_prior(n, grid), "uniform": uniform_prior(grid)}


def _shift_range(counts: Iterable[int]) -> bool:
    grid = tuple(int(count) for count in counts)
    return grid == axiscount.PRIOR_SHIFT_COUNTS


def constant_counts(n: npt.ArrayLike) -> dict[str, int]:
    """The constant references of memo 4.1 from the benchmark's counts.

    Args:
        n: True count of each item, (M,).

    Returns:
        `const_mode` (the smallest most frequent count) and `const_median`
        (the lower median, so always an observed count).
    """
    truth = np.sort(np.asarray(n, dtype=np.int64))
    values, frequencies = np.unique(truth, return_counts=True)
    return {
        "const_mode": int(values[np.argmax(frequencies)]),
        "const_median": int(truth[(len(truth) - 1) // 2]),
    }


def metrics(
    predictions: npt.ArrayLike,
    n: npt.ArrayLike,
    counts: Iterable[int],
    priors: Mapping[str, npt.ArrayLike],
) -> dict[str, object]:
    """Top-1, MAE, macro, per-count and prior-weighted MAE (memo 3.4).

    Args:
        predictions: Predictions (M,) or k-shot predictions (draws, M); an
            item's error and hit are first averaged over draws (memo 4.2).
        n: True counts, (M,).
        counts: Candidate counts the priors are defined on.
        priors: Prior weights over counts, keyed by prior name.

    Returns:
        A JSON-ready row; a prior-weighted MAE is NaN when a count with
        prior mass has no item.
    """
    grid = list(counts)
    per_count = axiscount.per_count_mae(predictions, n)
    return {
        "top1": float(axiscount.hits(predictions, n).mean()),
        "mae": float(axiscount.absolute_errors(predictions, n).mean()),
        "macro_mae": float(np.mean(list(per_count.values()))),
        "per_count_mae": per_count,
        "prior_mae": {
            name: axiscount.prior_weighted_mae(predictions, n, prior, grid)
            for name, prior in priors.items()
        },
    }


class Evaluated(Protocol):
    """The arrays of one evaluated benchmark, one row per item."""

    @property
    def n(self) -> _IntArray:
        """True counts, (M,)."""
        ...

    @property
    def counts(self) -> _IntArray:
        """Candidate counts K."""
        ...

    @property
    def image_ids(self) -> _IntArray:
        """Image of each item; bootstraps resample images, (M,)."""
        ...

    @property
    def x(self) -> _arrays.FloatArray:
        """Unit image embeddings, (M, D)."""
        ...

    @property
    def single(self) -> _arrays.FloatArray:
        """s_base with `single` prompts, (M, |K|)."""
        ...

    @property
    def ensemble(self) -> _arrays.FloatArray:
        """s_base with `ensemble` prompts, (M, |K|)."""
        ...

    @property
    def logit_scale(self) -> float:
        """The checkpoint's exponentiated logit scale."""
        ...


class Pool(Protocol):
    """The arrays of the labeled calibration pool, one row per image."""

    @property
    def n(self) -> _IntArray:
        """True counts, (P,)."""
        ...

    @property
    def counts(self) -> _IntArray:
        """Candidate counts of the pool."""
        ...

    @property
    def x(self) -> _arrays.FloatArray:
        """Unit image embeddings, (P, D)."""
        ...

    @property
    def ensemble(self) -> _arrays.FloatArray:
        """s_base with `ensemble` prompts, (P, |pool counts|)."""
        ...


type _Row = Callable[[npt.ArrayLike], dict[str, object]]


@dataclasses.dataclass(frozen=True)
class _Fits:
    """Predictions of the R3 axis methods and L1 for one k.

    Every prediction array has shape (fits, M): one row per draw, or a
    single row for the full pool.
    """

    axis_only: _IntArray
    axiscount_nt: _IntArray
    kshot_probe: _IntArray
    log2_counts: _arrays.FloatArray
    sigmas: tuple[float | None, ...]


def _axis_predictions(
    bench: Evaluated, log2_counts: _arrays.FloatArray
) -> tuple[_IntArray, _IntArray]:
    rows = np.atleast_2d(log2_counts)
    counts = bench.counts
    only = [
        axiscount.predict(axiscount.axis_only_scores(row, counts), counts)
        for row in rows
    ]
    fused = [
        axiscount.predict(
            axiscount.axiscount_nt_scores(
                bench.ensemble, row, counts, alpha=phase3_decision.ALPHA
            ),
            counts,
        )
        for row in rows
    ]
    return np.stack(only), np.stack(fused)


def _fits(
    bench: Evaluated,
    pool: Pool,
    p: _arrays.FloatArray,
    pool_p: _arrays.FloatArray,
    draws: _IntArray,
) -> _Fits:
    calibrations = [
        axiscount.kshot_calibration(pool_p, pool.n, draw) for draw in draws
    ]
    log2_counts = np.stack([item.log2_counts(p) for item in calibrations])
    only, fused = _axis_predictions(bench, log2_counts)
    probe = np.stack(
        [
            axiscount.predict(
                axiscount.ridge_probe_scores(
                    pool.x[draw], pool.n[draw], bench.x, bench.counts
                ),
                bench.counts,
            )
            for draw in draws
        ]
    )
    return _Fits(
        axis_only=only,
        axiscount_nt=fused,
        kshot_probe=probe,
        log2_counts=log2_counts,
        sigmas=tuple(item.sigma for item in calibrations),
    )


def benchmark_methods(
    bench: Evaluated,
    pool: Pool,
    *,
    p: npt.ArrayLike,
    pool_p: npt.ArrayLike,
    calibrations: Mapping[str, axiscount.Calibration],
    n_draws: int,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, _IntArray]]:
    """Every method of memo 4.1 to 4.5 on one benchmark, with S1 and S3.

    R3 is drawn from the k-shot stream of the run seed at every k of
    KSHOT_GRID, so its k = KSHOT draws are the ones of the decision, and is
    fit once on the full pool. A k above the smallest per-count pool size
    is reported as None (never on the 501-image pool, where every count has
    at least 54 images). Every metric row has the prior-weighted MAE under
    benchmark_priors (S3), except the prior-aware tier and the constant
    references: they are built from the benchmark's own count distribution
    (memo 4.1, 4.5) and are scored only under it, so their `prior_mae` is
    empty on 2..10 and holds `tally` (the own distribution, A9) on 1..10.
    The prior-aware tier uses the ensemble scores as s_base.

    Args:
        bench: The evaluated benchmark.
        pool: The labeled pool of R3, L1, L2 and B4.
        p: Projections of the evaluated items on the frozen direction.
        pool_p: Projections of the pool images on the frozen direction.
        calibrations: The R0, R1 and R2 calibrations.
        n_draws: k-shot draws per k.
        n_resamples: Paired bootstrap resamples of the S1 intervals.
        seed: Run seed of the k-shot and bootstrap streams.

    Returns:
        A JSON-ready block (priors, own_prior, references, baselines,
        rungs, kshot, logistic_probe, prior_aware and sample_efficiency),
        and the predicted counts behind it that R3 analysis 5 scores again:
        `axis_only_<rung>` per rung, `kshot_probe_<KSHOT>` and
        `kshot_probe_all` (L1) and `logistic_probe` (L2). The axis and L1
        predictions have shape (fits, M), one row per k-shot draw or a
        single row; `logistic_probe` has shape (M,).

    Raises:
        ValueError: The pool has fewer than KSHOT images of a count.
    """
    n, counts = bench.n, bench.counts
    priors = benchmark_priors(n, counts)
    own = own_prior(n, counts)
    projections = np.asarray(p, dtype=np.float64)
    pool_projections = np.asarray(pool_p, dtype=np.float64)

    own_only = {} if _shift_range(counts) else {"tally": priors["tally"]}

    def row(predictions: npt.ArrayLike) -> dict[str, object]:
        return metrics(predictions, n, counts, priors)

    def own_row(predictions: npt.ArrayLike) -> dict[str, object]:
        return metrics(predictions, n, counts, own_only)

    smallest = min(int(np.sum(pool.n == count)) for count in pool.counts)
    fits: dict[str, _Fits | None] = {}
    for k in KSHOT_GRID:
        if k > smallest and k != phase3_decision.KSHOT:
            fits[str(k)] = None
            continue
        draws = axiscount.kshot_draws(
            pool.n, k, counts=pool.counts, n_draws=n_draws, seed=seed
        )
        fits[str(k)] = _fits(bench, pool, projections, pool_projections, draws)
    fits[FULL_POOL] = _fits(
        bench,
        pool,
        projections,
        pool_projections,
        np.arange(len(pool.n))[None, :],
    )
    primary = fits[str(phase3_decision.KSHOT)]
    assert primary is not None

    full_pool = fits[FULL_POOL]
    assert full_pool is not None
    predictions: dict[str, _IntArray] = {}
    rungs: dict[str, dict[str, object]] = {}
    for rung, calibration in calibrations.items():
        only, fused = _axis_predictions(
            bench, calibration.log2_counts(projections)
        )
        predictions[f"axis_only_{rung}"] = only
        rungs[rung] = {"axis_only": row(only), "axiscount_nt": row(fused)}
    predictions["axis_only_R3"] = primary.axis_only
    predictions[f"kshot_probe_{phase3_decision.KSHOT}"] = primary.kshot_probe
    predictions[f"kshot_probe_{FULL_POOL}"] = full_pool.kshot_probe
    predictions["logistic_probe"] = axiscount.predict(
        axiscount.logistic_probe_scores(pool.x, pool.n, bench.x, counts),
        counts,
    )
    rungs["R3"] = {
        "axis_only": row(primary.axis_only),
        "axiscount_nt": row(primary.axiscount_nt),
    }

    debiased = axiscount.pool_debiased_scores(
        bench.ensemble,
        axiscount.pool_column_means(pool.ensemble, pool.counts, counts),
    )
    block: dict[str, object] = {
        "priors": {name: prior.tolist() for name, prior in priors.items()},
        "own_prior": own.tolist(),
        "references": {
            name: {"count": value, **own_row(np.full(len(n), value))}
            for name, value in constant_counts(n).items()
        },
        "baselines": {
            "zs_single": row(axiscount.predict(bench.single, counts)),
            "zs_ensemble": row(axiscount.predict(bench.ensemble, counts)),
            "zs_pool_debiased": row(axiscount.predict(debiased, counts)),
        },
        "rungs": rungs,
        "kshot": {
            key: None
            if fit is None
            else {
                "axis_only": row(fit.axis_only),
                "axiscount_nt": row(fit.axiscount_nt),
                "kshot_probe": row(fit.kshot_probe),
            }
            for key, fit in fits.items()
        },
        "logistic_probe": row(predictions["logistic_probe"]),
        "prior_aware": _prior_aware(
            bench, own, projections, calibrations, primary, own_row
        ),
        "sample_efficiency": _sample_efficiency(
            bench, fits, n_resamples=n_resamples, seed=seed
        ),
    }
    return block, predictions


def _prior_aware(
    bench: Evaluated,
    own: _arrays.FloatArray,
    projections: _arrays.FloatArray,
    calibrations: Mapping[str, axiscount.Calibration],
    primary: _Fits,
    row: _Row,
) -> dict[str, object]:
    counts = bench.counts
    with_sigma: dict[str, tuple[_arrays.FloatArray, tuple[float | None, ...]]]
    with_sigma = {
        rung: (
            calibration.log2_counts(projections)[None, :],
            (calibration.sigma,),
        )
        for rung, calibration in calibrations.items()
        if calibration.sigma is not None
    }
    with_sigma["R3"] = (primary.log2_counts, primary.sigmas)
    axis_prior: dict[str, object] = {}
    poe_prior: dict[str, object] = {}
    for rung, (log2_counts, sigmas) in with_sigma.items():
        axis_rows = []
        poe_rows = []
        for l_hat, sigma in zip(log2_counts, sigmas, strict=True):
            assert sigma is not None
            axis_rows.append(
                axiscount.predict(
                    axiscount.axis_prior_scores(l_hat, sigma, counts, own),
                    counts,
                )
            )
            poe_rows.append(
                axiscount.predict(
                    axiscount.poe_prior_scores(
                        bench.ensemble,
                        l_hat,
                        sigma,
                        counts,
                        bench.logit_scale,
                        own,
                    ),
                    counts,
                )
            )
        axis_prior[rung] = row(np.stack(axis_rows))
        poe_prior[rung] = row(np.stack(poe_rows))
    zs_prior = axiscount.zs_prior_scores(bench.ensemble, bench.logit_scale, own)
    return {
        "zs_prior": row(axiscount.predict(zs_prior, counts)),
        "axis_prior": axis_prior,
        "poe_prior": poe_prior,
    }


def _sample_efficiency(
    bench: Evaluated,
    fits: Mapping[str, _Fits | None],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    out: dict[str, object] = {}
    for method in ("axiscount_nt", "axis_only"):
        intervals: dict[str, axiscount.PairedInterval | None] = {}
        for key, fit in fits.items():
            if fit is None:
                intervals[key] = None
                continue
            intervals[key] = axiscount.paired_bootstrap(
                axiscount.absolute_errors(getattr(fit, method), bench.n),
                axiscount.absolute_errors(fit.kshot_probe, bench.n),
                bench.image_ids,
                n_resamples=n_resamples,
                level=phase3_decision.LEVEL,
                seed=seed,
            )
        by_k = {
            int(key): value
            for key, value in intervals.items()
            if key != FULL_POOL and value is not None
        }
        out[method] = {
            "intervals": {
                key: None if value is None else dataclasses.asdict(value)
                for key, value in intervals.items()
            },
            "label_efficient": axiscount.label_efficient(by_k),
        }
    return out
