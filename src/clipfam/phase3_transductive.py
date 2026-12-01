"""Transductive tier of Phase 3 and the CountBenchQA re-evaluation.

Every method here reads statistics of the evaluated items (memo 4.4) and is
reported only with the label "transductive": T1 `axiscount_transductive`,
T2 `zs_prior_matched` and T3 `zs_column_z`. None of them is a training-free
counting repair in general; they assume the evaluated count distribution.
Prior shift follows memo 4.6 and amendments A6 and A9. The functions take
plain arrays and return JSON-ready dicts; they compute nothing themselves
beyond calling `clipfam.analysis`.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import countbench
from clipfam.analysis import number
from clipfam.analysis import phase3_decision

LABEL = "transductive"
"""Label of every output of the transductive tier."""
T1 = "axiscount_transductive"
T2 = "zs_prior_matched"
T3 = "zs_column_z"
B2 = "zs_ensemble"
OWN_DISTRIBUTIONS: Mapping[str, str] = {"tallyqa-simple": "tally"}
"""Benchmarks evaluated under their own count distribution (A9), by prior
name; the others get the four shift priors of memo 4.6."""
_Predict = Callable[[_arrays.Indices], npt.NDArray[np.int64]]


def prior_masks(
    n: npt.ArrayLike,
    counts: npt.ArrayLike,
    *,
    own_distribution: str | None,
    n_subsamples: int,
    seed: int,
) -> dict[str, axiscount.BoolArray]:
    """Keep masks per prior of the prior-shift protocol (memo 4.6, A9).

    Without an own distribution, the benchmark has candidate counts 2..10
    and gets the four priors of `axiscount.shift_priors`, each thinned with
    `n_subsamples` masks (stream 7). With one (A9, `tallyqa-simple`), it
    gets `uniform` over its counts, thinned the same way, and its own
    distribution under that name as one mask keeping every item: the sample
    is that distribution, so it needs no thinning, and one full mask gives
    the same metrics and intervals as any number of identical ones.

    Args:
        n: True counts, (M,).
        counts: Candidate counts K of the benchmark.
        own_distribution: Prior name of the sample's own distribution, or
            None for a benchmark evaluated under the four shift priors.
        n_subsamples: Thinned subsamples per thinned prior.
        seed: Run seed.

    Returns:
        Masks of shape (S, M) per prior name, in reporting order.

    Raises:
        ValueError: The four shift priors are asked for counts other than
            2..10.
    """
    counts_arr = np.asarray(counts, dtype=np.int64)
    if own_distribution is None:
        if tuple(counts_arr.tolist()) != axiscount.PRIOR_SHIFT_COUNTS:
            raise ValueError("the shift priors are defined on counts 2..10")
        priors = axiscount.shift_priors()
    else:
        priors = {"uniform": np.ones(len(counts_arr))}

    def thin(prior: npt.ArrayLike) -> axiscount.BoolArray:
        return axiscount.thinning_masks(
            n, prior, counts_arr, n_subsamples=n_subsamples, seed=seed
        )

    masks = {name: thin(prior) for name, prior in priors.items()}
    if own_distribution is not None:
        masks[own_distribution] = np.ones((1, len(np.asarray(n))), dtype=bool)
    return masks


def _memoized(predict: _Predict) -> _Predict:
    # thinned_metrics and both intervals ask for the same masks again.
    found: dict[bytes, npt.NDArray[np.int64]] = {}

    def lookup(idx: _arrays.Indices) -> npt.NDArray[np.int64]:
        key = np.asarray(idx).tobytes()
        if key not in found:
            found[key] = predict(idx)
        return found[key]

    return lookup


def transductive_block(
    base_scores: npt.ArrayLike,
    projections: npt.ArrayLike,
    n: npt.ArrayLike,
    counts: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    logit_scale: float,
    *,
    own_distribution: str | None,
    n_subsamples: int,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, npt.NDArray[np.int64]]]:
    """T1 to T3 on one benchmark, under prior shift, with the S2 flags.

    T1 fuses the ensemble scores with the axis at alpha 0.5 using z-scores
    over the evaluated items; T2 matches a uniform prior with test-set
    softmax means; T3 z-scores the columns over the evaluated items. Under
    each prior of `prior_masks`, T1 to T3 are recomputed on every mask and
    B2 (`zs_ensemble`) is scored on the same masks (A6); the intervals of
    T1 - T2 and T1 - B2 pool per-item MAE differences over masks and
    resample images (stream 4). The S2 flags come from
    `axiscount.transductive_comparison`, so on a benchmark with its own
    distribution "prior-dependent" reads that distribution only (A9).

    Args:
        base_scores: s_base with ensemble prompts, (M, |K|).
        projections: Projections p on the frozen direction, (M,).
        n: True counts, all in counts, (M,).
        counts: Candidate counts K.
        image_ids: Image identifier of each item, (M,).
        logit_scale: The checkpoint's logit scale.
        own_distribution: See `prior_masks`.
        n_subsamples: Thinned subsamples per thinned prior.
        n_resamples: Paired bootstrap resamples.
        seed: Run seed.

    Returns:
        The label, sample sizes, full-sample metrics of T1 to T3, metrics
        and intervals per prior, the S2 flags and the exploratory sweep of
        T1 over `countbench.ALPHA_GRID`; and the full-sample predicted
        counts of T1 to T3, keyed by method name, shape (M,).
    """
    counts_arr = np.asarray(counts, dtype=np.int64)
    base = np.asarray(base_scores, dtype=np.float64)
    p = np.asarray(projections, dtype=np.float64)
    truth = np.asarray(n, dtype=np.int64)

    def t1_at(alpha: float) -> _Predict:
        def predict(idx: _arrays.Indices) -> npt.NDArray[np.int64]:
            scores = axiscount.axiscount_transductive_scores(
                base[idx], p[idx], counts_arr, alpha=alpha
            )
            return axiscount.predict(scores, counts_arr)

        return predict

    def t2(idx: _arrays.Indices) -> npt.NDArray[np.int64]:
        scores = axiscount.prior_matched_scores(base[idx], logit_scale)
        return axiscount.predict(scores, counts_arr)

    def t3(idx: _arrays.Indices) -> npt.NDArray[np.int64]:
        return axiscount.predict(
            axiscount.column_z_scores(base[idx]), counts_arr
        )

    b2_all = axiscount.predict(base, counts_arr)
    every = np.arange(len(truth))
    methods = {T1: t1_at(phase3_decision.ALPHA), T2: t2, T3: t3}

    predictions = {
        method: predict(every) for method, predict in methods.items()
    }

    def full(values: npt.NDArray[np.int64]) -> dict[str, object]:
        return dataclasses.asdict(axiscount.counting_metrics(values, truth))

    def interval(
        a: _Predict, b: _Predict, masks: axiscount.BoolArray
    ) -> dict[str, float]:
        return dataclasses.asdict(
            axiscount.thinned_paired_bootstrap(
                a,
                b,
                truth,
                image_ids,
                masks,
                metric="mae",
                n_resamples=n_resamples,
                level=phase3_decision.LEVEL,
                seed=seed,
            )
        )

    priors: dict[str, dict[str, object]] = {}
    thinned: dict[str, dict[str, axiscount.ThinnedMetrics]] = {}
    t1_minus_t2: dict[str, axiscount.PairedInterval] = {}
    masks = prior_masks(
        truth,
        counts_arr,
        own_distribution=own_distribution,
        n_subsamples=n_subsamples,
        seed=seed,
    )
    for name, prior_mask in masks.items():
        scored: dict[str, _Predict] = {
            method: _memoized(predict) for method, predict in methods.items()
        }
        scored[B2] = lambda idx: b2_all[idx]
        thinned[name] = {
            method: axiscount.thinned_metrics(predict, truth, prior_mask)
            for method, predict in scored.items()
        }
        differences = {
            "t1_minus_t2": interval(scored[T1], scored[T2], prior_mask),
            "t1_minus_b2": interval(scored[T1], scored[B2], prior_mask),
        }
        t1_minus_t2[name] = axiscount.PairedInterval(
            **differences["t1_minus_t2"]
        )
        priors[name] = {
            "thinned": name != own_distribution,
            "kept_fraction": float(prior_mask.mean()),
            "metrics": {
                method: dataclasses.asdict(value)
                for method, value in thinned[name].items()
            },
            "mae_diff": differences,
        }
    s2 = axiscount.transductive_comparison(
        t1_minus_t2["uniform"],
        {name: value[T1] for name, value in thinned.items()},
        {name: value[B2] for name, value in thinned.items()},
    )
    block: dict[str, object] = {
        "label": LABEL,
        "own_distribution": own_distribution,
        "n_subsamples": n_subsamples,
        "n_resamples": n_resamples,
        "methods": {
            method: {"transductive": True, "metrics": full(values)}
            for method, values in predictions.items()
        },
        "priors": priors,
        "s2": dataclasses.asdict(s2),
        "alpha_sweep_label": "exploratory",
        "alpha_sweep": {
            f"{alpha:.2f}": full(t1_at(alpha)(every))
            for alpha in countbench.ALPHA_GRID
        },
    }
    return block, predictions


def countbench_robustness(
    captions: number.Captions,
    plural: npt.ArrayLike,
    image_x: npt.ArrayLike,
    candidate_x: npt.ArrayLike,
    image_n: npt.ArrayLike,
    logit_scale: float,
    *,
    n_samples: int,
    seed: int,
) -> dict[str, object]:
    """Re-evaluates the committed CountBenchQA margins with n_samples draws.

    Exploratory (memo section 7): the same calls as the `countbench`
    command, `countbench.real_image_transfer` with difference of means and
    `countbench.axis_counting_eval` on the Paiss swap captions, with every
    null and the bootstrap at n_samples. The ridge reader keeps its
    committed nulls (memo R4) and is not rerun. The committed decision is
    never rewritten. `baseline` is B0 `zs_swap`, the only method of the
    counting result that reads no statistic of the evaluated rows; every
    other one is transductive: `gap_centered` subtracts the image and
    caption means of the rows, `axis_log` and `axis_linear` z-score the
    projections over the rows, and `rerank_log` (T1 with the swap captions)
    and every `alpha_sweep` entry fuse with those z-scores.

    Args:
        captions: The object count captions the direction is fit on.
        plural: The bare singular-to-plural text direction.
        image_x: Embeddings of every CountBenchQA row, (M, D).
        candidate_x: Paiss swap caption embeddings, (M, |K|, D).
        image_n: True count of every row, (M,).
        logit_scale: The checkpoint's logit scale.
        n_samples: Null draws and bootstrap resamples.
        seed: Run seed.

    Returns:
        The label, sizes, the transfer and counting results as the
        `countbench` command writes them, and the method names with their
        result field and transductive label.
    """
    transfer = countbench.real_image_transfer(
        captions,
        image_x,
        image_n,
        plural,
        method="difference_of_means",
        n_directions=n_samples,
        n_permutations=n_samples,
        n_covariance=n_samples,
        seed=seed,
    )
    counting = countbench.axis_counting_eval(
        image_x,
        candidate_x,
        image_n,
        number.count_direction(captions, "difference_of_means"),
        logit_scale,
        n_random=n_samples,
        n_resamples=n_samples,
        seed=seed,
    )
    return {
        "label": "exploratory",
        "n_rows": len(np.asarray(image_n)),
        "n_samples": n_samples,
        "transfer": transfer.to_dict(),
        "counting": counting.to_dict(),
        "methods": {
            "zs_swap": {"field": "baseline", "transductive": False},
            "zs_gap_centered": {"field": "gap_centered", "transductive": True},
            "axis_log": {"field": "axis_log", "transductive": True},
            "axis_linear": {"field": "axis_linear", "transductive": True},
            "axiscount_transductive_swap": {
                "field": "rerank_log",
                "transductive": True,
            },
            "axiscount_transductive_swap_alpha_sweep": {
                "field": "alpha_sweep",
                "transductive": True,
            },
        },
    }
