"""Phase 5 step A metrics, readouts and the shared image bootstrap.

Pure numeric functions over embeddings, token counts and item scores; they
follow the adopted Phase 5 protocol (T2 on CountBench-491, readout s, the
`rho_wc` quota maps, the D probe and the bootstrap with default_rng([0, 5])).
Every statistic reuses its Phase 4 helper with the Phase 5 parameters.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math

import numpy as np
from numpy import typing as npt
from scipy import stats

from clipfam import captions
from clipfam.analysis import axiscount
from clipfam.analysis import countbench
from clipfam.analysis import phase4_stats as ps

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]

PHASE5_BOOTSTRAP_SEED = (0, 5)
PHASE5_RESAMPLES = 10_000
PHASE5_MAX_UNDEFINED = 100
T2_INTERVAL_LEVEL = 0.95
CONTRAST_LEVEL = 0.95
READOUT_TEMPLATE = "a photo of {n} {plural}."
QUOTA_SETS = ("T1", "T3", "D", "D_a", "D_b")


def wilson_interval(
    successes: int, trials: int, level: float = T2_INTERVAL_LEVEL
) -> tuple[float, float]:
    """Computes the Wilson score interval of a binomial proportion.

    Args:
        successes: Number of successes x.
        trials: Number of trials n.
        level: Two-sided confidence level.

    Returns:
        (center - half, center + half) with z the (1 + level) / 2 normal
        quantile, center = (x / n + z^2 / (2n)) / (1 + z^2 / n) and half =
        z sqrt(p (1 - p) / n + z^2 / (4 n^2)) / (1 + z^2 / n), clipped to
        [0, 1].

    Raises:
        ValueError: `trials` is below 1, `successes` is outside 0..trials, or
            `level` is outside (0, 1).
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie in 0..trials")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    p = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (p + z**2 / (2.0 * trials)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / trials + z**2 / (4.0 * trials**2))
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def truncated_captions(
    token_counts: npt.ArrayLike, context_length: int
) -> BoolArray:
    """Flags each truncated candidate caption.

    A caption is truncated when its token count, special tokens (start, end
    or padding markers the tokenizer adds) included, exceeds the encoder's
    context length; a caption of exactly `context_length` tokens is not.

    Args:
        token_counts: Token count of each candidate caption with special
            tokens included, shape (items, candidates).
        context_length: The text encoder's context length in tokens.

    Returns:
        One flag per caption, shape (items, candidates).

    Raises:
        ValueError: `token_counts` is not 2D or `context_length` is below 1.
    """
    tokens = np.asarray(token_counts, dtype=np.int64)
    if tokens.ndim != 2:
        raise ValueError("token_counts must have shape (items, candidates)")
    if context_length < 1:
        raise ValueError("context_length must be at least 1")
    return np.asarray(tokens > context_length)


def truncated_items(
    token_counts: npt.ArrayLike, context_length: int
) -> BoolArray:
    """Flags the items with at least one truncated candidate caption.

    Args:
        token_counts: Token count of each candidate caption with special
            tokens included, shape (items, candidates); see
            truncated_captions.
        context_length: The text encoder's context length in tokens.

    Returns:
        One flag per item, True when any of its candidates is truncated.

    Raises:
        ValueError: `token_counts` is not 2D or `context_length` is below 1.
    """
    return np.asarray(
        truncated_captions(token_counts, context_length).any(axis=1)
    )


@dataclasses.dataclass(frozen=True)
class T2Metrics:
    """T2 (CountBench-491) caption-swap baseline metrics of one encoder.

    Attributes:
        top1: Share of items whose argmax candidate count is the true count.
        correct: Number of correct items.
        items: Number of items.
        wilson_low: Lower end of the Wilson 95% interval of `top1`.
        wilson_high: Upper end of the Wilson 95% interval of `top1`.
        predictions: Predicted count of each item, in item order, kept for
            the exact McNemar tests.
        truncated_items: Items with at least one truncated candidate.
        truncated_captions: Truncated candidate captions over every item
            and candidate count.
        top1_untruncated: Top-1 without the truncated items, or None when
            every item is truncated.
    """

    top1: float
    correct: int
    items: int
    wilson_low: float
    wilson_high: float
    predictions: IntArray
    truncated_items: int
    truncated_captions: int
    top1_untruncated: float | None


def t2_metrics(
    image_x: npt.ArrayLike,
    candidate_text_x: npt.ArrayLike,
    true_count: npt.ArrayLike,
    token_counts: npt.ArrayLike,
    context_length: int,
    *,
    counts: Sequence[int] = countbench.COUNTBENCH_COUNTS,
) -> T2Metrics:
    """Scores T2 with the Paiss caption swap, `baseline` variant.

    The scores are the cosines of the unit image and candidate embeddings,
    the `baseline` of countbench.axis_counting_eval, and the prediction is
    countbench.count_predictions, the argmax of countbench._count_metrics.

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        candidate_text_x: Embeddings of the candidate captions of each item
            (countbench.candidate_captions), shape (items, len(counts), dim).
        true_count: True count of each item.
        token_counts: Token count of each candidate caption with special
            tokens included, shape (items, len(counts)); see
            truncated_items.
        context_length: The text encoder's context length in tokens.
        counts: Candidate counts in the caption order.

    Returns:
        Top-1, its Wilson 95% interval, the per-item predictions, the
        truncated items and captions, and the top-1 of the untruncated
        items.

    Raises:
        ValueError: The shapes disagree, or a true count is not a candidate.
    """
    counts_arr = np.asarray(counts, dtype=np.int64)
    scores = axiscount.zero_shot_scores(image_x, candidate_text_x)
    truth = np.asarray(true_count, dtype=np.int64)
    if scores.shape[1] != len(counts_arr):
        raise ValueError("candidate_text_x needs one caption per count")
    if truth.shape != (len(scores),) or not np.isin(truth, counts_arr).all():
        raise ValueError("Every true count must be one candidate count")
    if np.shape(token_counts) != scores.shape:
        raise ValueError("token_counts must have shape (items, len(counts))")
    predictions = countbench.count_predictions(scores, counts_arr)
    correct = predictions == truth
    flags = truncated_captions(token_counts, context_length)
    truncated = flags.any(axis=1)
    kept = correct[~truncated]
    low, high = wilson_interval(int(correct.sum()), len(correct))
    return T2Metrics(
        top1=float(correct.mean()),
        correct=int(correct.sum()),
        items=len(correct),
        wilson_low=low,
        wilson_high=high,
        predictions=predictions,
        truncated_items=int(truncated.sum()),
        truncated_captions=int(flags.sum()),
        top1_untruncated=float(kept.mean()) if len(kept) else None,
    )


def readout_captions(plural: str) -> tuple[str, ...]:
    """Returns the 9 readout captions of a category, N = two..ten spelled.

    Args:
        plural: The category's plural noun from the Phase 5 plural table.
    """
    return tuple(
        READOUT_TEMPLATE.format(n=captions.number_word(n), plural=plural)
        for n in ps.RANKING_COUNTS
    )


def readout_s(
    image_x: npt.ArrayLike, caption_text_x: npt.ArrayLike, logit_scale: float
) -> FloatArray:
    """Computes readout s, the T1, T3 and D readout (never used on T2).

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        caption_text_x: Embeddings of the item category's readout_captions,
            shape (items, 9, dim).
        logit_scale: The encoder's exponentiated logit scale exp(t).

    Returns:
        Expected log2 N under the softmax of logit_scale * cos over the 9
        captions, N = 2..10.
    """
    return ps.zero_shot_log2_expectation(image_x, caption_text_x, logit_scale)


def readout_q4(
    image_x: npt.ArrayLike, class_text_x: npt.ArrayLike, logit_scale: float
) -> FloatArray:
    """Computes the Phase 4 Q4 zero-shot readout, kept for continuity.

    Args:
        image_x: Image embedding of each item, shape (items, dim).
        class_text_x: Phase 4 prompt embeddings for N = 2..10, shape
            (items, 9, dim).
        logit_scale: The encoder's exponentiated logit scale.

    Returns:
        phase4_stats.zero_shot_expectation, the expected linear N.
    """
    return ps.zero_shot_expectation(image_x, class_text_x, logit_scale)


def quota_map(named_set: str, quotas: Mapping[str, int]) -> dict[str, int]:
    """Builds the per-count quota map m_c that `rho_wc` takes.

    phase4_stats.rho_wc multiplies each m_c by RANKING_ITEMS (9) itself, so
    the map holds per-count quotas, never the per-category totals 9 x m_c.

    Args:
        named_set: "T1" or "T3" (their manifest quotas), "D" (q_c), "D_a"
            (m_c = ceil(q_c / 2)) or "D_b" (m_c = floor(q_c / 2)).
        quotas: The manifest quotas for T1 and T3, the D quotas q_c for D,
            D_a and D_b.

    Returns:
        The quota m_c of each category, in the order of `quotas`.

    Raises:
        ValueError: `named_set` is not one of QUOTA_SETS, or a quota is not a
            positive integer.
    """
    if named_set not in QUOTA_SETS:
        raise ValueError(f"Unknown named set {named_set!r}; use {QUOTA_SETS}")
    if any(not isinstance(q, int) or q < 1 for q in quotas.values()):
        raise ValueError("Every quota must be a positive integer")
    if named_set == "D_a":
        return {name: math.ceil(q / 2) for name, q in quotas.items()}
    if named_set == "D_b":
        return {name: q // 2 for name, q in quotas.items()}
    return dict(quotas)


@dataclasses.dataclass(frozen=True)
class RhoWc:
    """The quota-weighted `rho_wc` and its unweighted secondary.

    Attributes:
        weighted: phase4_stats.rho_wc with weights 9 x m_c, or None.
        unweighted: Plain mean of the per-category Spearman values, or None.
    """

    weighted: float | None
    unweighted: float | None


def rho_wc_report(items: ps.Items, quotas: Mapping[str, int]) -> RhoWc:
    """Computes `rho_wc` with a fixed quota map and the unweighted mean.

    Args:
        items: Ranking items of one named set, possibly a bootstrap
            expansion.
        quotas: The set's quota_map; the weights never depend on the items.

    Returns:
        The weighted and unweighted within-category Spearman means.

    Raises:
        ValueError: An item category is not in `quotas`.
    """
    return RhoWc(
        weighted=ps.rho_wc(items, quotas),
        unweighted=ps.rho_wc(items, dict.fromkeys(quotas, 1)),
    )


def d_probe_rho_wc(
    image_x: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    q: Mapping[str, int],
) -> RhoWc:
    """Computes the D probe `rho_wc`, the base selection metric.

    Args:
        image_x: Final image embedding of each D item, shape (items, dim).
        count: Ground-truth count N of each item.
        category: Category of each item.
        image_ids: COCO image identifier of each item.
        q: The D quota q_c of each category.

    Returns:
        `rho_wc` with quotas q_c of the out-of-fold phase4_stats.probe_scores
        (5 folds by sha256 of 'phase4:fold:<image id>', RidgeCV over
        PROBE_ALPHAS on unit-normalized embeddings, log2 N target), with its
        unweighted secondary.

    Raises:
        ValueError: A count is not positive, every item falls in one fold,
            or a category is not in `q`.
    """
    scores = ps.probe_scores(image_x, count, image_ids)
    items = ps.Items(
        score=scores,
        count=np.asarray(count),
        category=np.asarray(category),
        image=np.asarray(image_ids),
    )
    return rho_wc_report(items, quota_map("D", q))


def set_draws(
    image_ids: npt.ArrayLike, replicates: int = PHASE5_RESAMPLES
) -> ps.ImageDraws:
    """Draws the bootstrap rows of one named set, once per set.

    Args:
        image_ids: The image identifiers of the named set's own items (T1,
            T3 or D_b); duplicates are allowed.
        replicates: Number of replicates.

    Returns:
        With a fresh rng = default_rng([0, 5]), one rng.integers(0, n,
        size=n) row per replicate over the n ascending distinct images, as
        multiplicities. Every contrast on the set shares these draws.
    """
    return ps.image_draws(image_ids, replicates, seed=PHASE5_BOOTSTRAP_SEED)


def two_sided_percentiles(level: float) -> tuple[float, float]:
    """Returns the percentiles of a two-sided interval at `level`.

    Args:
        level: The level 1 - a of the lower bound.

    Returns:
        (100 a / 2, 100 - 100 a / 2).

    Raises:
        ValueError: `level` is outside (0, 1).
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    tail = (100.0 - 100.0 * level) / 2.0
    return tail, 100.0 - tail


def phase5_interval(
    values: list[float | None], level: float = CONTRAST_LEVEL
) -> ps.Interval:
    """Summarizes replicate values as a Phase 5 percentile interval.

    Args:
        values: One value per replicate, None where undefined.
        level: The level 1 - a of the lower bound.

    Returns:
        The two-sided percentile interval, undefined when more than
        PHASE5_MAX_UNDEFINED replicates are undefined.
    """
    return ps.percentile_interval(
        values,
        PHASE5_MAX_UNDEFINED,
        percentiles=two_sided_percentiles(level),
    )


@dataclasses.dataclass(frozen=True)
class Contrast:
    """A paired bootstrap contrast on one named set.

    Attributes:
        point: The contrast on the original items, or None.
        replicates: The contrast on each replicate, None where undefined.
        interval: The two-sided percentile interval of the replicates.
    """

    point: float | None
    replicates: list[float | None]
    interval: ps.Interval


def paired_contrast(
    contrast: Callable[..., float | None],
    draws: ps.ImageDraws,
    *samples: ps.Items,
    level: float = CONTRAST_LEVEL,
) -> Contrast:
    """Evaluates a contrast on the items and on every shared replicate.

    Every sample is expanded with the same draw, so each quantity in the
    contrast, for example rho_wc(H_nl) - max(rho_wc(H_lin), rho_wc(H_mid)),
    is recomputed on each replicate.

    Args:
        contrast: Function of the samples, in the given order, returning a
            scalar or None.
        draws: The named set's set_draws.
        *samples: Item samples of the set.
        level: The level 1 - a of the interval's lower bound.

    Returns:
        The point estimate, the replicate values and their interval.

    Raises:
        ValueError: An item image is not in the draws.
    """
    replicates = ps.replicate_values(contrast, draws, *samples)
    return Contrast(
        point=contrast(*samples),
        replicates=replicates,
        interval=phase5_interval(replicates, level),
    )
