"""Axis calibrations, counting baselines and counting metrics for Phase 3.

Every counting method returns a score matrix of shape (items, |K|), where K
is an int array of candidate counts, and predicts the count at the row
argmax (the first index on ties). The calibration ladder (R0 text, R1
synthetic, R2 pool, R3 k-shot) maps a projection on the frozen caption
direction to a predicted log2 count without reading the evaluation set.
The methods in TRANSDUCTIVE_METHODS read statistics of the evaluated items
and are reported only with that label.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt
from scipy import special
from sklearn import linear_model

from clipfam.analysis import _arrays
from clipfam.analysis import countbench
from clipfam.analysis import seen

type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]

MEAN_Y = 2.4212290127
SD_Y = 0.7294754880
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-4, 4, 9))
LOGISTIC_CS = tuple(float(c) for c in np.logspace(-2, 2, 5))
LOGISTIC_FOLDS = 5
LOGISTIC_MAX_ITER = 2000
PRIOR_MATCH_ITERATIONS = 50
THINNING_SUBSAMPLES = 200
STREAM_BOOTSTRAP = 4
STREAM_KSHOT = 5
STREAM_PERMUTATION = 6
STREAM_THINNING = 7
RUNGS = ("text", "synthetic", "pool", "kshot")
PRIOR_SHIFT_COUNTS = tuple(range(2, 11))
TALLY_SIMPLE_COUNTS = (5636, 2034, 1101, 435, 319, 152, 145, 84, 48)
NON_TRANSDUCTIVE_METHODS = frozenset(
    {
        "zs_single",
        "zs_ensemble",
        "zs_pool_debiased",
        "axis_only",
        "axiscount_nt",
        "kshot_probe",
        "logistic_probe",
        "zs_prior",
        "axis_prior",
        "poe_prior",
    }
)
TRANSDUCTIVE_METHODS = frozenset(
    {"axiscount_transductive", "zs_prior_matched", "zs_column_z"}
)
_PERMUTATION_QUANTILE = 5.0
_BOOTSTRAP_CHUNK = 64


@dataclasses.dataclass(frozen=True)
class Calibration:
    """An affine map from axis projection to predicted log2 count.

    Attributes:
        rung: One of RUNGS.
        slope: Multiplier a in l_hat = a * p + b.
        intercept: Offset b in l_hat = a * p + b.
        sigma: Residual standard deviation, or None when undefined (R2).
    """

    rung: str
    slope: float
    intercept: float
    sigma: float | None

    def log2_counts(self, projections: npt.ArrayLike) -> _arrays.FloatArray:
        """Maps projections to predicted log2 counts.

        Args:
            projections: Projections on the frozen direction, shape (M,).

        Returns:
            Predicted log2 counts l_hat of shape (M,).
        """
        p = np.asarray(projections, dtype=np.float64)
        return np.asarray(self.slope * p + self.intercept, dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class CountingMetrics:
    """Counting accuracy and error for one set of predictions.

    Attributes:
        top1: Exact count accuracy.
        mae: Mean absolute error over items.
        per_count_mae: MAE per true count present, keyed by count.
        macro_mae: Unweighted mean of per_count_mae.
        spearman: Spearman of prediction with truth, None when undefined.
    """

    top1: float
    mae: float
    per_count_mae: dict[int, float]
    macro_mae: float
    spearman: float | None


@dataclasses.dataclass(frozen=True)
class ThinnedMetrics:
    """Top-1 and MAE averaged over prior-shift thinned subsamples.

    Attributes:
        top1: Mean top-1 over subsamples.
        mae: Mean MAE over subsamples.
        n_subsamples: Number of subsamples.
    """

    top1: float
    mae: float
    n_subsamples: int


@dataclasses.dataclass(frozen=True)
class PermutationNull:
    """Permuted-projection null of the MAE of axiscount_nt.

    Attributes:
        maes: MAE under each permutation of l_hat across images.
        mae_q05: 5th percentile of maes (perm_mae_q05).
    """

    maes: tuple[float, ...]
    mae_q05: float


@dataclasses.dataclass(frozen=True)
class PairedInterval:
    """A paired image-level bootstrap interval of a mean difference.

    Attributes:
        difference: Mean over items of values_a - values_b.
        lower: Lower percentile bound, NaN when undefined.
        upper: Upper percentile bound, NaN when undefined.
    """

    difference: float
    lower: float
    upper: float


@dataclasses.dataclass(frozen=True)
class P2Flags:
    """Per-checkpoint P2 conditions for one rung on one benchmark.

    Attributes:
        c1: Every required MAE interval upper bound is below 0.
        c2: MAE of axiscount_nt is below perm_mae_q05.
        c3: Upper bound of the top-1 interval against B2 is at least 0.
    """

    c1: bool
    c2: bool
    c3: bool

    @property
    def passed(self) -> bool:
        """Whether C1, C2 and C3 all hold."""
        return self.c1 and self.c2 and self.c3


@dataclasses.dataclass(frozen=True)
class TransductiveComparison:
    """Per-checkpoint S2 labels for the transductive AxisCount.

    Attributes:
        survives_matched: T1 beats T2 under uniform (interval below 0).
        prior_dependent: T1 has higher thinned MAE than B2 on the same
            masks under small_heavy or tally.
    """

    survives_matched: bool
    prior_dependent: bool


def _counts(counts: npt.ArrayLike) -> IntArray:
    arr = np.asarray(counts, dtype=np.int64)
    if (
        arr.ndim != 1
        or len(arr) < 2
        or len(np.unique(arr)) != len(arr)
        or not np.all(arr > 0)
    ):
        raise ValueError("counts must hold at least two unique positive ints")
    return arr


def _scores(scores: npt.ArrayLike, counts: IntArray) -> _arrays.FloatArray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(counts):
        raise ValueError("scores must have shape (items, len(counts))")
    return arr


def _logit_scale(logit_scale: float) -> float:
    if not np.isfinite(logit_scale) or logit_scale <= 0.0:
        raise ValueError("logit_scale must be positive and finite")
    return float(logit_scale)


def _log_prior(prior: npt.ArrayLike, size: int) -> _arrays.FloatArray:
    pi = np.asarray(prior, dtype=np.float64)
    if (
        pi.shape != (size,)
        or not np.all(np.isfinite(pi))
        or np.any(pi < 0.0)
        or pi.sum() <= 0.0
    ):
        raise ValueError("prior must be non-negative over counts with mass")
    with np.errstate(divide="ignore"):
        return np.asarray(np.log(pi / pi.sum()), dtype=np.float64)


def _columns(counts: IntArray, values: npt.ArrayLike) -> _arrays.Indices:
    column_of = {count: i for i, count in enumerate(counts.tolist())}
    return np.array(
        [column_of[int(v)] for v in np.asarray(values).tolist()],
        dtype=np.intp,
    )


def _log2_grid(counts: IntArray) -> _arrays.FloatArray:
    return np.log2(counts.astype(np.float64))


def _fuse(
    base: _arrays.FloatArray, axis: _arrays.FloatArray, alpha: float
) -> _arrays.FloatArray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if axis.shape != base.shape:
        raise ValueError("the axis needs one value per scored item")
    z_base = countbench._row_zscore(base)
    return (1.0 - alpha) * z_base + alpha * countbench._row_zscore(axis)


def projections(
    x: npt.ArrayLike, direction: npt.ArrayLike
) -> _arrays.FloatArray:
    """Projects unit-normalized embeddings on the unit direction.

    Args:
        x: Embeddings of shape (M, D).
        direction: Frozen caption direction w of shape (D,).

    Returns:
        Projections p of shape (M,).
    """
    rows = _arrays.unit_rows(np.asarray(x, dtype=np.float64))
    w = _arrays.unit_rows(np.asarray(direction, dtype=np.float64)[None, :])[0]
    return np.asarray(rows @ w, dtype=np.float64)


def _fit_labeled(
    projections: npt.ArrayLike, n: npt.ArrayLike, rung: str
) -> Calibration:
    p = np.asarray(projections, dtype=np.float64)
    counts = np.asarray(n, dtype=np.int64)
    if p.ndim != 1 or p.shape != counts.shape:
        raise ValueError("projections and counts must share one length")
    if np.any(counts <= 0) or len(np.unique(counts)) < 2:
        raise ValueError("counts must be positive with two distinct values")
    if not np.all(np.isfinite(p)) or float(np.ptp(p)) == 0.0:
        raise ValueError("projections must be finite and not constant")
    target = np.log2(counts.astype(np.float64))
    slope, intercept = np.polyfit(p, target, 1)
    residuals = target - (slope * p + intercept)
    return Calibration(
        rung=rung,
        slope=float(slope),
        intercept=float(intercept),
        sigma=float(np.std(residuals)),
    )


def text_calibration(
    caption_projections: npt.ArrayLike, caption_n: npt.ArrayLike
) -> Calibration:
    """R0: fits log2 N on caption projections (uses no image).

    Args:
        caption_projections: Projections t_j . w of the count captions, (C,).
        caption_n: Count of each caption, (C,).

    Returns:
        The text calibration with its residual sigma.

    Raises:
        ValueError: Mismatched lengths, constant projections or counts.
    """
    return _fit_labeled(caption_projections, caption_n, "text")


def synthetic_calibration(
    image_projections: npt.ArrayLike, image_n: npt.ArrayLike
) -> Calibration:
    """R1: fits log2 N on synthetic dot-array projections (no real image).

    Args:
        image_projections: Projections v . w of the stimuli, (S,).
        image_n: Dot count of each stimulus, (S,).

    Returns:
        The synthetic calibration with its residual sigma.

    Raises:
        ValueError: Mismatched lengths, constant projections or counts.
    """
    return _fit_labeled(image_projections, image_n, "synthetic")


def pool_calibration(pool_projections: npt.ArrayLike) -> Calibration:
    """R2: matches the pool's projection moments to MEAN_Y and SD_Y.

    Args:
        pool_projections: Projections of the unlabeled pool images, (P,).

    Returns:
        The pool calibration; sigma is None.

    Raises:
        ValueError: Empty, non-finite or constant projections.
    """
    p = np.asarray(pool_projections, dtype=np.float64)
    if p.ndim != 1 or len(p) < 2 or not np.all(np.isfinite(p)):
        raise ValueError("pool projections must be finite with two items")
    spread = float(np.std(p))
    if spread == 0.0:
        raise ValueError("pool projections must not be constant")
    slope = SD_Y / spread
    return Calibration(
        rung="pool",
        slope=slope,
        intercept=MEAN_Y - slope * float(np.mean(p)),
        sigma=None,
    )


def kshot_draws(
    pool_n: npt.ArrayLike,
    k: int,
    *,
    counts: npt.ArrayLike,
    n_draws: int,
    seed: int,
) -> IntArray:
    """R3 draws: k pool indices per count, without replacement in a count.

    Args:
        pool_n: True count of each labeled pool image, (P,).
        k: Labeled images per count.
        counts: Counts to draw, in order.
        n_draws: Number of draws.
        seed: Run seed; the stream is STREAM_KSHOT.

    Returns:
        Pool indices of shape (n_draws, k * len(counts)), grouped by count.

    Raises:
        ValueError: Non-positive k or n_draws, or a count with fewer than k.
    """
    n = np.asarray(pool_n, dtype=np.int64)
    counts_arr = _counts(counts)
    if k < 1 or n_draws < 1:
        raise ValueError("k and n_draws must be positive")
    members = [np.flatnonzero(n == c) for c in counts_arr]
    if any(len(m) < k for m in members):
        raise ValueError("a count has fewer than k pool images")
    rng = np.random.default_rng([seed, STREAM_KSHOT])
    return np.array(
        [
            np.concatenate(
                [rng.choice(m, size=k, replace=False) for m in members]
            )
            for _ in range(n_draws)
        ],
        dtype=np.int64,
    )


def kshot_calibration(
    pool_projections: npt.ArrayLike,
    pool_n: npt.ArrayLike,
    draw: npt.ArrayLike,
) -> Calibration:
    """R3: fits log2 N on the drawn labeled pool images.

    Args:
        pool_projections: Projections of all pool images, (P,).
        pool_n: True count of each pool image, (P,).
        draw: Pool indices of one draw from kshot_draws.

    Returns:
        The k-shot calibration with its residual sigma.

    Raises:
        ValueError: Mismatched lengths, constant projections or counts.
    """
    idx = np.asarray(draw, dtype=np.intp)
    p = np.asarray(pool_projections, dtype=np.float64)
    n = np.asarray(pool_n, dtype=np.int64)
    if p.shape != n.shape:
        raise ValueError("projections and counts must share one length")
    return _fit_labeled(p[idx], n[idx], "kshot")


def ensemble_class_embeddings(text_x: npt.ArrayLike) -> _arrays.FloatArray:
    """Builds class embeddings as the renormalized mean of unit texts.

    Args:
        text_x: Text embeddings of shape (..., T, D), T texts per class.

    Returns:
        Unit class embeddings of shape (..., D).
    """
    texts = np.asarray(text_x, dtype=np.float64)
    dim = texts.shape[-1]
    unit = _arrays.unit_rows(texts.reshape(-1, dim)).reshape(texts.shape)
    mean = unit.mean(axis=-2)
    return _arrays.unit_rows(mean.reshape(-1, dim)).reshape(mean.shape)


def zero_shot_scores(
    image_x: npt.ArrayLike, class_text_x: npt.ArrayLike
) -> _arrays.FloatArray:
    """B1 and B2: cosine of each image with its per-item class embeddings.

    B1 passes the single-prompt class embeddings, B2 the ensemble ones.

    Args:
        image_x: Image embeddings of shape (M, D).
        class_text_x: Class embeddings of shape (M, K, D).

    Returns:
        s_base of shape (M, K).

    Raises:
        ValueError: Mismatched shapes.
    """
    x = _arrays.unit_rows(np.asarray(image_x, dtype=np.float64))
    cand = np.asarray(class_text_x, dtype=np.float64)
    if x.ndim != 2 or cand.ndim != 3 or cand.shape[::2] != x.shape:
        raise ValueError("class_text_x must have shape (items, K, dim)")
    unit = _arrays.unit_rows(cand.reshape(-1, x.shape[1])).reshape(cand.shape)
    return np.asarray(np.einsum("md,mkd->mk", x, unit), dtype=np.float64)


def axis_only_scores(
    log2_counts: npt.ArrayLike, counts: npt.ArrayLike
) -> _arrays.FloatArray:
    """axis_only: S[i, k] = -(l_hat_i - log2 k)^2.

    Args:
        log2_counts: Predicted log2 counts l_hat, (M,).
        counts: Candidate counts K.

    Returns:
        Scores of shape (M, |K|).
    """
    grid = _log2_grid(_counts(counts))
    l_hat = np.asarray(log2_counts, dtype=np.float64)
    return np.asarray(-((l_hat[:, None] - grid[None, :]) ** 2))


def axiscount_nt_scores(
    base_scores: npt.ArrayLike,
    log2_counts: npt.ArrayLike,
    counts: npt.ArrayLike,
    *,
    alpha: float = countbench.PRIMARY_ALPHA,
) -> _arrays.FloatArray:
    """axiscount_nt: (1 - alpha) Z(s_base) + alpha Z(axis_only).

    Args:
        base_scores: s_base of shape (M, |K|), ensemble prompts.
        log2_counts: Predicted log2 counts l_hat from one rung, (M,).
        counts: Candidate counts K.
        alpha: Fusion weight in [0, 1].

    Returns:
        Fused scores of shape (M, |K|).

    Raises:
        ValueError: alpha outside [0, 1] or mismatched shapes.
    """
    counts_arr = _counts(counts)
    axis = axis_only_scores(log2_counts, counts_arr)
    return _fuse(_scores(base_scores, counts_arr), axis, alpha)


def pool_column_means(
    pool_base_scores: npt.ArrayLike,
    pool_counts: npt.ArrayLike,
    counts: npt.ArrayLike,
) -> _arrays.FloatArray:
    """B4 offsets m_k: pool means of s_base[., k], with the m_1 rule.

    Args:
        pool_base_scores: s_base of the pool items, (P, |pool_counts|).
        pool_counts: Candidate counts of the pool scores.
        counts: Candidate counts of the evaluated benchmark.

    Returns:
        m of shape (|counts|,); m_1 is the mean of the pool means when 1 is
        a candidate count absent from the pool.

    Raises:
        ValueError: A count other than 1 is absent from the pool counts.
    """
    pool_arr = _counts(pool_counts)
    means = _scores(pool_base_scores, pool_arr).mean(axis=0)
    by_count = dict(zip(pool_arr.tolist(), means.tolist(), strict=True))
    out = []
    for count in _counts(counts).tolist():
        if count in by_count:
            out.append(by_count[count])
        elif count == 1:
            out.append(float(np.mean(means)))
        else:
            raise ValueError(f"count {count} is absent from the pool counts")
    return np.asarray(out, dtype=np.float64)


def pool_debiased_scores(
    base_scores: npt.ArrayLike, column_means: npt.ArrayLike
) -> _arrays.FloatArray:
    """B4 zs_pool_debiased: S[i, k] = s_base[i, k] - m_k.

    Args:
        base_scores: s_base of shape (M, |K|), ensemble prompts.
        column_means: m of shape (|K|,) from pool_column_means.

    Returns:
        Scores of shape (M, |K|).
    """
    base = np.asarray(base_scores, dtype=np.float64)
    return np.asarray(base - np.asarray(column_means, dtype=np.float64))


def ridge_probe_scores(
    train_x: npt.ArrayLike,
    train_n: npt.ArrayLike,
    test_x: npt.ArrayLike,
    counts: npt.ArrayLike,
) -> _arrays.FloatArray:
    """L1 kshot_probe: RidgeCV of log2 N on unit image embeddings.

    The argmax of the returned scores is the nearest count in log2.

    Args:
        train_x: Labeled pool embeddings of shape (P, D).
        train_n: True counts of the labeled pool images, (P,).
        test_x: Evaluated image embeddings of shape (M, D).
        counts: Candidate counts K.

    Returns:
        Scores -(predicted log2 N - log2 k)^2 of shape (M, |K|).
    """
    model = linear_model.RidgeCV(alphas=np.asarray(RIDGE_ALPHAS))
    model.fit(
        _arrays.unit_rows(np.asarray(train_x, dtype=np.float64)),
        np.log2(np.asarray(train_n, dtype=np.float64)),
    )
    pred = model.predict(
        _arrays.unit_rows(np.asarray(test_x, dtype=np.float64))
    )
    return axis_only_scores(pred, counts)


def logistic_probe_scores(
    train_x: npt.ArrayLike,
    train_n: npt.ArrayLike,
    test_x: npt.ArrayLike,
    counts: npt.ArrayLike,
) -> _arrays.FloatArray:
    """L2: LogisticRegressionCV on count classes of unit embeddings.

    Args:
        train_x: Labeled pool embeddings of shape (P, D).
        train_n: True counts of the pool images, all in counts, (P,).
        test_x: Evaluated image embeddings of shape (M, D).
        counts: Candidate counts K.

    Returns:
        Log class probabilities of shape (M, |K|); classes absent from the
        pool score -inf and cannot be predicted.

    Raises:
        ValueError: A training count outside counts.
    """
    counts_arr = _counts(counts)
    n = np.asarray(train_n, dtype=np.int64)
    if not np.isin(n, counts_arr).all():
        raise ValueError("every training count must belong to counts")
    model = linear_model.LogisticRegressionCV(
        Cs=np.asarray(LOGISTIC_CS),
        cv=LOGISTIC_FOLDS,
        max_iter=LOGISTIC_MAX_ITER,
        l1_ratios=(0.0,),
        scoring="accuracy",
        use_legacy_attributes=False,
    )
    model.fit(_arrays.unit_rows(np.asarray(train_x, dtype=np.float64)), n)
    test = _arrays.unit_rows(np.asarray(test_x, dtype=np.float64))
    log_proba = model.predict_log_proba(test)
    scores = np.full((len(test), len(counts_arr)), -np.inf)
    scores[:, _columns(counts_arr, model.classes_)] = log_proba
    return scores


def axiscount_transductive_scores(
    base_scores: npt.ArrayLike,
    projections: npt.ArrayLike,
    counts: npt.ArrayLike,
    *,
    alpha: float = countbench.PRIMARY_ALPHA,
) -> _arrays.FloatArray:
    """T1 (transductive): the committed rerank_log scores per item.

    Reproduces the fusion inside countbench.axis_counting_eval, with
    z-scores of the projections and of the log2 grid over the given items.

    Args:
        base_scores: s_base of shape (M, |K|).
        projections: Projections p of the evaluated images, (M,).
        counts: Candidate counts K.
        alpha: Fusion weight in [0, 1].

    Returns:
        Scores of shape (M, |K|).

    Raises:
        ValueError: alpha outside [0, 1] or mismatched shapes.
    """
    counts_arr = _counts(counts)
    axis = countbench._axis_scores(
        np.asarray(projections, dtype=np.float64), _log2_grid(counts_arr)
    )
    return _fuse(_scores(base_scores, counts_arr), axis, alpha)


def axiscount_transductive_eval(
    image_x: npt.ArrayLike,
    class_text_x: npt.ArrayLike,
    image_n: npt.ArrayLike,
    direction: npt.ArrayLike,
    logit_scale: float,
    *,
    counts: npt.ArrayLike,
    alpha: float = countbench.PRIMARY_ALPHA,
) -> countbench.CountingEval:
    """T1 (transductive): calls the committed countbench.axis_counting_eval.

    Its random-direction nulls and bootstrap are skipped; this module's
    permuted-projection null and paired bootstrap replace them.

    Args:
        image_x: Image embeddings of shape (M, D).
        class_text_x: Class embeddings of shape (M, K, D).
        image_n: True counts, all in counts, (M,).
        direction: Frozen caption direction w of shape (D,).
        logit_scale: The checkpoint's exponentiated logit scale.
        counts: Candidate counts K.
        alpha: Fusion weight in [0, 1].

    Returns:
        The committed CountingEval; rerank_log is T1.
    """
    return countbench.axis_counting_eval(
        image_x,
        class_text_x,
        image_n,
        direction,
        logit_scale,
        counts=[int(c) for c in _counts(counts)],
        alpha=alpha,
        n_random=0,
        n_resamples=0,
    )


def prior_matched_scores(
    base_scores: npt.ArrayLike,
    logit_scale: float,
    *,
    iterations: int = PRIOR_MATCH_ITERATIONS,
) -> _arrays.FloatArray:
    """T2 zs_prior_matched (transductive): bias matched to a uniform prior.

    Starting from c = 0, repeats c <- c - log(mean_i softmax_i * |K|).

    Args:
        base_scores: s_base of shape (M, |K|).
        logit_scale: The checkpoint's exponentiated logit scale.
        iterations: Number of bias updates.

    Returns:
        logit_scale * s_base + c, of shape (M, |K|).

    Raises:
        ValueError: A non-positive or non-finite logit_scale.
    """
    logits = _logit_scale(logit_scale) * np.asarray(
        base_scores, dtype=np.float64
    )
    bias = np.zeros(logits.shape[1])
    for _ in range(iterations):
        probs = special.softmax(logits + bias, axis=1)
        bias = bias - np.log(probs.mean(axis=0) * logits.shape[1])
    return np.asarray(logits + bias, dtype=np.float64)


def column_z_scores(base_scores: npt.ArrayLike) -> _arrays.FloatArray:
    """T3 zs_column_z (transductive): column z-scores over evaluated items.

    Args:
        base_scores: s_base of shape (M, |K|).

    Returns:
        Scores of shape (M, |K|); constant columns become zeros.
    """
    base = np.asarray(base_scores, dtype=np.float64)
    return countbench._row_zscore(base.T).T


def zs_prior_scores(
    base_scores: npt.ArrayLike, logit_scale: float, prior: npt.ArrayLike
) -> _arrays.FloatArray:
    """zs_prior: logit_scale * s_base + log pi.

    Args:
        base_scores: s_base of shape (M, |K|).
        logit_scale: The checkpoint's exponentiated logit scale.
        prior: Non-negative prior weights over K, normalized here.

    Returns:
        Scores of shape (M, |K|); zero prior mass gives -inf.

    Raises:
        ValueError: Invalid logit_scale or prior.
    """
    base = np.asarray(base_scores, dtype=np.float64)
    scale = _logit_scale(logit_scale)
    return np.asarray(scale * base + _log_prior(prior, base.shape[1]))


def _axis_likelihood(
    log2_counts: npt.ArrayLike, sigma: float, counts: npt.ArrayLike
) -> _arrays.FloatArray:
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive and finite")
    return axis_only_scores(log2_counts, counts) / (2.0 * sigma**2)


def axis_prior_scores(
    log2_counts: npt.ArrayLike,
    sigma: float,
    counts: npt.ArrayLike,
    prior: npt.ArrayLike,
) -> _arrays.FloatArray:
    """axis_prior: -(l_hat - log2 k)^2 / (2 sigma^2) + log pi.

    Args:
        log2_counts: Predicted log2 counts from a rung with sigma, (M,).
        sigma: The rung's residual standard deviation.
        counts: Candidate counts K.
        prior: Non-negative prior weights over K, normalized here.

    Returns:
        Scores of shape (M, |K|).

    Raises:
        ValueError: Invalid sigma or prior.
    """
    counts_arr = _counts(counts)
    axis = _axis_likelihood(log2_counts, sigma, counts_arr)
    return np.asarray(axis + _log_prior(prior, len(counts_arr)))


def poe_prior_scores(
    base_scores: npt.ArrayLike,
    log2_counts: npt.ArrayLike,
    sigma: float,
    counts: npt.ArrayLike,
    logit_scale: float,
    prior: npt.ArrayLike,
) -> _arrays.FloatArray:
    """poe_prior: zs_prior plus the axis likelihood, log pi counted once.

    Args:
        base_scores: s_base of shape (M, |K|).
        log2_counts: Predicted log2 counts from a rung with sigma, (M,).
        sigma: The rung's residual standard deviation.
        counts: Candidate counts K.
        logit_scale: The checkpoint's exponentiated logit scale.
        prior: Non-negative prior weights over K, normalized here.

    Returns:
        Scores of shape (M, |K|).

    Raises:
        ValueError: Invalid logit_scale, sigma or prior.
    """
    axis = _axis_likelihood(log2_counts, sigma, counts)
    return np.asarray(zs_prior_scores(base_scores, logit_scale, prior) + axis)


def predict(scores: npt.ArrayLike, counts: npt.ArrayLike) -> IntArray:
    """Predicts the count at each row argmax, first index on ties.

    Args:
        scores: Scores of shape (M, |K|).
        counts: Candidate counts K.

    Returns:
        Predicted counts of shape (M,).
    """
    counts_arr = _counts(counts)
    return counts_arr[np.argmax(_scores(scores, counts_arr), axis=1)]


def counting_metrics(
    predictions: npt.ArrayLike, n: npt.ArrayLike
) -> CountingMetrics:
    """Top-1, MAE, per-count and macro MAE, and Spearman of predictions.

    Args:
        predictions: Predicted counts, (M,).
        n: True counts, (M,).

    Returns:
        The metrics; spearman is None when undefined.

    Raises:
        ValueError: Empty or mismatched inputs.
    """
    pred = np.asarray(predictions, dtype=np.int64)
    truth = np.asarray(n, dtype=np.int64)
    if pred.ndim != 1 or pred.shape != truth.shape or len(pred) == 0:
        raise ValueError("predictions and n must share one non-empty length")
    errors = np.abs(pred - truth).astype(np.float64)
    per_count = per_count_mae(pred, truth)
    return CountingMetrics(
        top1=float(np.mean(pred == truth)),
        mae=float(errors.mean()),
        per_count_mae=per_count,
        macro_mae=float(np.mean(list(per_count.values()))),
        spearman=seen.spearman(pred.astype(np.float64), truth),
    )


def per_count_mae(
    predictions: npt.ArrayLike, n: npt.ArrayLike
) -> dict[int, float]:
    """Per-count MAE built from absolute_errors.

    Args:
        predictions: Predictions (M,) or k-shot predictions (draws, M).
        n: True counts, (M,).

    Returns:
        MAE per true count present, keyed by count; for (draws, M) input
        each item's error is first averaged over draws.

    Raises:
        ValueError: Empty or mismatched inputs.
    """
    truth = np.asarray(n, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    if truth.ndim != 1 or len(truth) == 0 or pred.shape[-1:] != truth.shape:
        raise ValueError("predictions and n must share one non-empty length")
    errors = absolute_errors(pred, truth)
    return {int(c): float(errors[truth == c].mean()) for c in np.unique(truth)}


def prior_weighted_mae(
    predictions: npt.ArrayLike,
    n: npt.ArrayLike,
    prior: npt.ArrayLike,
    counts: npt.ArrayLike,
) -> float:
    """Prior-weighted MAE: sum over N of pi(N) times the per-count MAE.

    The metric is linear in per-count MAE, so averaging k-shot errors over
    draws first is exact.

    Args:
        predictions: Predictions (M,) or k-shot predictions (draws, M).
        n: True counts, (M,).
        prior: Non-negative prior weights over counts, normalized here.
        counts: Counts the prior is defined on.

    Returns:
        The weighted MAE, NaN when a count with prior mass has no item.
    """
    counts_arr = _counts(counts)
    pi = np.exp(_log_prior(prior, len(counts_arr)))
    per_count = per_count_mae(predictions, n)
    total = 0.0
    for count, weight in zip(counts_arr.tolist(), pi.tolist(), strict=True):
        if weight == 0.0:
            continue
        if count not in per_count:
            return float("nan")
        total += weight * per_count[count]
    return total


def shift_priors() -> dict[str, _arrays.FloatArray]:
    """The four prior-shift priors over PRIOR_SHIFT_COUNTS (2..10).

    Returns:
        Normalized priors keyed uniform, small_heavy, large_heavy, tally.
    """
    n = np.asarray(PRIOR_SHIFT_COUNTS, dtype=np.float64)
    raw = {
        "uniform": np.ones_like(n),
        "small_heavy": n**-2,
        "large_heavy": n**2,
        "tally": np.asarray(TALLY_SIMPLE_COUNTS, dtype=np.float64),
    }
    return {name: weights / weights.sum() for name, weights in raw.items()}


def thinning_masks(
    n: npt.ArrayLike,
    prior: npt.ArrayLike,
    counts: npt.ArrayLike,
    *,
    n_subsamples: int = THINNING_SUBSAMPLES,
    seed: int,
) -> BoolArray:
    """Bernoulli thinning that reshapes the count distribution to a prior.

    An item with count N is kept with probability
    (pi(N) / n_N) / max_M (pi(M) / n_M), the maximum over counts present.

    Args:
        n: True counts, all in counts, (M,).
        prior: Non-negative prior weights over counts, normalized here.
        counts: Counts the prior is defined on.
        n_subsamples: Number of subsamples.
        seed: Run seed; the stream is STREAM_THINNING.

    Returns:
        Keep masks of shape (n_subsamples, M).

    Raises:
        ValueError: A count outside counts or no prior mass on any item.
    """
    counts_arr = _counts(counts)
    truth = np.asarray(n, dtype=np.int64)
    if not np.isin(truth, counts_arr).all():
        raise ValueError("every count must belong to counts")
    pi = np.exp(_log_prior(prior, len(counts_arr)))
    sizes = np.array([np.count_nonzero(truth == c) for c in counts_arr])
    ratio = np.divide(pi, sizes, out=np.zeros_like(pi), where=sizes > 0)
    if ratio.max() <= 0.0:
        raise ValueError("the prior puts no mass on any present count")
    item_keep = (ratio / ratio.max())[_columns(counts_arr, truth)]
    rng = np.random.default_rng([seed, STREAM_THINNING])
    return np.asarray(rng.random((n_subsamples, len(truth))) < item_keep)


def thinned_paired_bootstrap(
    predict_a: Callable[[_arrays.Indices], npt.ArrayLike],
    predict_b: Callable[[_arrays.Indices], npt.ArrayLike],
    n: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    masks: npt.ArrayLike,
    *,
    metric: str,
    n_resamples: int,
    level: float,
    seed: int,
) -> PairedInterval:
    """Paired interval of A - B under prior-shift thinning (decision A6).

    Both methods are scored on the same masks; a non-transductive method
    passes a slice of its fixed predictions. Per-item values of every
    subsample are pooled over masks and the pooled differences go through
    paired_bootstrap over images (stream STREAM_BOOTSTRAP).

    Args:
        predict_a: Predictions of method A for the given item indices.
        predict_b: Predictions of method B for the given item indices.
        n: True counts, (M,).
        image_ids: Image identifier of each item, (M,).
        masks: Keep masks of shape (S, M) from thinning_masks.
        metric: "mae" (absolute errors) or "top1" (hits).
        n_resamples: Number of bootstrap resamples.
        level: Interval coverage in (0, 1).
        seed: Run seed.

    Returns:
        The pooled mean difference and its paired interval.

    Raises:
        ValueError: Unknown metric or an empty subsample.
    """
    per_item = {"mae": absolute_errors, "top1": hits}.get(metric)
    if per_item is None:
        raise ValueError(f"unknown metric {metric!r}")
    truth = np.asarray(n, dtype=np.int64)
    ids = np.asarray(image_ids)
    pooled_a, pooled_b, pooled_ids = [], [], []
    for mask in np.asarray(masks, dtype=bool):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise ValueError("a thinned subsample is empty")
        pooled_a.append(per_item(predict_a(idx), truth[idx]))
        pooled_b.append(per_item(predict_b(idx), truth[idx]))
        pooled_ids.append(ids[idx])
    return paired_bootstrap(
        np.concatenate(pooled_a),
        np.concatenate(pooled_b),
        np.concatenate(pooled_ids),
        n_resamples=n_resamples,
        level=level,
        seed=seed,
    )


def thinned_metrics(
    predict_subset: Callable[[_arrays.Indices], npt.ArrayLike],
    n: npt.ArrayLike,
    masks: npt.ArrayLike,
) -> ThinnedMetrics:
    """Averages top-1 and MAE over thinned subsamples.

    Args:
        predict_subset: Recomputes a method on the given item indices and
            returns its predictions for them (needed for T1 to T3); a
            non-transductive method passes a slice of its predictions, so
            it is scored on the same masks.
        n: True counts, (M,).
        masks: Keep masks of shape (S, M) from thinning_masks.

    Returns:
        Mean top-1 and MAE over the S subsamples.

    Raises:
        ValueError: An empty subsample.
    """
    truth = np.asarray(n, dtype=np.int64)
    top1s: list[float] = []
    maes: list[float] = []
    for mask in np.asarray(masks, dtype=bool):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise ValueError("a thinned subsample is empty")
        pred = np.asarray(predict_subset(idx), dtype=np.int64)
        top1s.append(float(np.mean(pred == truth[idx])))
        maes.append(float(np.mean(np.abs(pred - truth[idx]))))
    return ThinnedMetrics(
        top1=float(np.mean(top1s)),
        mae=float(np.mean(maes)),
        n_subsamples=len(maes),
    )


def permuted_projection_null(
    base_scores: npt.ArrayLike,
    log2_counts: npt.ArrayLike,
    n: npt.ArrayLike,
    counts: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    *,
    alpha: float = countbench.PRIMARY_ALPHA,
    n_samples: int,
    seed: int,
) -> PermutationNull:
    """Permuted-projection null of the MAE of axiscount_nt.

    l_hat is permuted across images (items of one image keep one value,
    taken from the image's first item), then the fused MAE is recomputed.
    For R3, l_hat has one row per k-shot draw: each permutation is applied
    to every draw and the per-draw MAEs are averaged, as absolute_errors
    averages over draws, so mae_q05 is the 5th percentile of the
    draw-averaged MAEs (the pre-registered reading for R3, decision A5).

    Args:
        base_scores: s_base of shape (M, |K|), ensemble prompts.
        log2_counts: Predicted log2 counts l_hat from one rung, (M,), or
            from each k-shot draw, (draws, M).
        n: True counts, (M,).
        counts: Candidate counts K.
        image_ids: Image identifier of each item, (M,).
        alpha: Fusion weight in [0, 1].
        n_samples: Number of permutations.
        seed: Run seed; the stream is STREAM_PERMUTATION.

    Returns:
        The null MAEs and their 5th percentile.

    Raises:
        ValueError: Non-positive n_samples or mismatched lengths.
    """
    counts_arr = _counts(counts)
    base = _scores(base_scores, counts_arr)
    l_hat = np.atleast_2d(np.asarray(log2_counts, dtype=np.float64))
    truth = np.asarray(n, dtype=np.int64)
    ids = np.asarray(image_ids)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if l_hat.ndim != 2 or not (
        len(base) == l_hat.shape[1] == len(truth) == len(ids)
    ):
        raise ValueError("inputs must share one item length")
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    per_image = l_hat[:, first]
    rng = np.random.default_rng([seed, STREAM_PERMUTATION])
    maes = []
    for _ in range(n_samples):
        order = rng.permutation(per_image.shape[1])
        draw_maes = []
        for row in per_image[:, order][:, inverse]:
            scores = axiscount_nt_scores(base, row, counts_arr, alpha=alpha)
            pred = counts_arr[np.argmax(scores, axis=1)]
            draw_maes.append(float(np.mean(np.abs(pred - truth))))
        maes.append(float(np.mean(draw_maes)))
    return PermutationNull(
        maes=tuple(maes),
        mae_q05=float(np.percentile(maes, _PERMUTATION_QUANTILE)),
    )


def absolute_errors(
    predictions: npt.ArrayLike, n: npt.ArrayLike
) -> _arrays.FloatArray:
    """Per-item absolute error, averaged over draws for 2-D predictions.

    Args:
        predictions: Predictions (M,) or k-shot predictions (draws, M).
        n: True counts, (M,).

    Returns:
        Per-item mean absolute error, (M,).
    """
    pred = np.atleast_2d(np.asarray(predictions, dtype=np.int64))
    truth = np.asarray(n, dtype=np.int64)
    return np.asarray(np.abs(pred - truth).mean(axis=0), dtype=np.float64)


def hits(predictions: npt.ArrayLike, n: npt.ArrayLike) -> _arrays.FloatArray:
    """Per-item exact-count rate, averaged over draws for 2-D predictions.

    Args:
        predictions: Predictions (M,) or k-shot predictions (draws, M).
        n: True counts, (M,).

    Returns:
        Per-item mean of prediction == truth, (M,).
    """
    pred = np.atleast_2d(np.asarray(predictions, dtype=np.int64))
    truth = np.asarray(n, dtype=np.int64)
    return np.asarray((pred == truth).mean(axis=0), dtype=np.float64)


def paired_bootstrap(
    values_a: npt.ArrayLike,
    values_b: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    *,
    n_resamples: int,
    level: float,
    seed: int,
) -> PairedInterval:
    """Paired image-level percentile bootstrap of mean(values_a - values_b).

    Images are resampled with replacement; every item of a drawn image
    enters with the image's multiplicity. Calls with the same seed and
    image_ids draw the same resamples, so MAE and top-1 stay paired.

    Args:
        values_a: Per-item values of method A, (M,).
        values_b: Per-item values of method B, (M,).
        image_ids: Image identifier of each item, (M,).
        n_resamples: Number of bootstrap resamples.
        level: Interval coverage in (0, 1).
        seed: Run seed; the stream is STREAM_BOOTSTRAP.

    Returns:
        The mean difference and its interval; NaN values propagate.

    Raises:
        ValueError: Invalid n_resamples, level, or lengths.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    ids = np.asarray(image_ids)
    if n_resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError("n_resamples must be positive and level in (0, 1)")
    if a.ndim != 1 or len(a) == 0 or not a.shape == b.shape == ids.shape:
        raise ValueError("inputs must share one non-empty item length")
    _, inverse = np.unique(ids, return_inverse=True)
    sums = np.bincount(inverse, weights=a - b)
    sizes = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng([seed, STREAM_BOOTSTRAP])
    means = []
    for start in range(0, n_resamples, _BOOTSTRAP_CHUNK):
        rows = min(_BOOTSTRAP_CHUNK, n_resamples - start)
        draw = rng.integers(0, len(sums), size=(rows, len(sums)))
        means.append(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    resampled = np.concatenate(means)
    tail = 100.0 * (1.0 - level) / 2.0
    return PairedInterval(
        difference=float(np.mean(a - b)),
        lower=float(np.percentile(resampled, tail)),
        upper=float(np.percentile(resampled, 100.0 - tail)),
    )


def p2_flags(
    rung: str,
    *,
    mae: float,
    mae_differences: Mapping[str, PairedInterval],
    top1_difference: PairedInterval,
    perm_mae_q05: float,
) -> P2Flags:
    """P2 conditions C1 to C3 for F = axiscount_nt(rung) on one benchmark.

    Args:
        rung: One of RUNGS.
        mae: MAE(F) under the benchmark's own count distribution.
        mae_differences: Paired intervals of MAE(F) - MAE(baseline), keyed
            zs_single and zs_ensemble, plus zs_pool_debiased for pool.
        top1_difference: Paired interval of top1(F) - top1(zs_ensemble).
        perm_mae_q05: 5th percentile of the permuted-projection null.

    Returns:
        The three flags; an undefined value fails its condition.

    Raises:
        ValueError: Unknown rung or a missing required baseline.
    """
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}")
    required = ["zs_single", "zs_ensemble"]
    if rung == "pool":
        required.append("zs_pool_debiased")
    missing = [name for name in required if name not in mae_differences]
    if missing:
        raise ValueError(f"missing required baselines: {', '.join(missing)}")
    return P2Flags(
        c1=all(mae_differences[name].upper < 0.0 for name in required),
        c2=bool(mae < perm_mae_q05),
        c3=bool(top1_difference.upper >= 0.0),
    )


def label_efficient(
    intervals_by_k: Mapping[int, PairedInterval],
    *,
    ks: Sequence[int] = (1, 2, 4),
) -> bool:
    """S1: whether the axis is more label-efficient than the probe.

    Args:
        intervals_by_k: Paired MAE intervals of an axis method minus
            kshot_probe, keyed by k.
        ks: The k values that must all show an interval below 0.

    Returns:
        True when every k in ks is present with an upper bound below 0.
    """
    return all(
        k in intervals_by_k and intervals_by_k[k].upper < 0.0 for k in ks
    )


def transductive_comparison(
    t1_minus_t2_uniform: PairedInterval,
    t1_thinned: Mapping[str, ThinnedMetrics],
    b2_thinned: Mapping[str, ThinnedMetrics],
) -> TransductiveComparison:
    """S2: per-checkpoint labels of T1 against T2 and B2 (decision A6).

    Args:
        t1_minus_t2_uniform: MAE interval of T1 - T2 under uniform, from
            thinned_paired_bootstrap on the uniform masks.
        t1_thinned: thinned_metrics of T1, by prior name.
        b2_thinned: thinned_metrics of B2 on the same masks, by prior name.

    Returns:
        survives_matched and prior_dependent; NaN or a missing prior never
        sets a label.

    Raises:
        ValueError: T1 and B2 of one prior have different subsample counts.
    """
    worse = False
    for name in ("small_heavy", "tally"):
        if name not in t1_thinned or name not in b2_thinned:
            continue
        t1, b2 = t1_thinned[name], b2_thinned[name]
        if t1.n_subsamples != b2.n_subsamples:
            raise ValueError(f"T1 and B2 under {name} need the same masks")
        worse = worse or bool(t1.mae > b2.mae)
    return TransductiveComparison(
        survives_matched=bool(t1_minus_t2_uniform.upper < 0.0),
        prior_dependent=worse,
    )
