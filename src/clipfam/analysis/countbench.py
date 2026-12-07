"""Real-photograph number transfer and training-free AxisCount evaluation."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from types import MappingProxyType

import numpy as np
from numpy import typing as npt
from scipy import special
from sklearn import model_selection

from clipfam.analysis import _arrays
from clipfam.analysis import gates
from clipfam.analysis import number
from clipfam.analysis import seen

COUNTBENCH_COUNTS = tuple(range(2, 11))
PRIMARY_ALPHA = 0.5
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_TRANSFER_RHO = 0.30
MIN_PASSING_MODELS = 6
MIN_PASSING_FAMILIES = 3
BOOTSTRAP_RESAMPLES = 1_000
INTERVAL_LEVEL = 0.95
CV_FOLDS = 5
CONTINUE = "continue"
TRANSFER_ONLY = "transfer_only"
KILL = "kill"


@dataclasses.dataclass(frozen=True)
class RealTransfer:
    """CB1: synthetic-caption number direction transferred to real photographs.

    Attributes:
        method: Direction fitting method on the synthetic captions.
        rho: Pooled Spearman between image projections on w_txt and count.
        random_q95: 95th percentile of |rho| for random unit directions.
        permuted_text_q95: 95th percentile of |rho| for permuted text refits.
        covariance_q95: 95th percentile of |rho| for Gaussian text refits.
        plural_rho: Pooled Spearman of the bare plural direction on images.
        image_reader_rho: 5-fold stratified CV image reader fit with the
            same method (a reference, not an upper bound).
        tau: Transfer ratio rho / image_reader_rho.
    """

    method: str
    rho: float | None
    random_q95: float | None
    permuted_text_q95: float | None
    covariance_q95: float | None
    plural_rho: float | None
    image_reader_rho: float | None
    tau: float | None

    @property
    def exceeds_plural(self) -> bool:
        """Whether rho strictly exceeds the plural direction's correlation."""
        return (
            self.rho is not None
            and self.plural_rho is not None
            and self.rho > self.plural_rho
        )

    @property
    def passed(self) -> bool:
        """Whether real-image transfer clears floor, bands, and plural."""
        if self.rho is None or self.rho < MIN_TRANSFER_RHO:
            return False
        bands = (self.random_q95, self.permuted_text_q95, self.covariance_q95)
        if any(band is None or abs(self.rho) <= band for band in bands):
            return False
        return self.exceeds_plural

    def to_dict(self) -> dict[str, object]:
        """Returns the real-image transfer metrics as a JSON-ready dict."""
        return {
            **dataclasses.asdict(self),
            "exceeds_plural": self.exceeds_plural,
            "passed": self.passed,
        }


def _abs_q95(
    x: _arrays.FloatArray,
    directions: _arrays.FloatArray,
    n: npt.NDArray[np.int64],
) -> float | None:
    if len(directions) == 0:
        return None
    scores = x @ directions.T
    values = [
        abs(corr)
        for col in range(scores.shape[1])
        if (corr := seen.spearman(scores[:, col], n)) is not None
    ]
    return float(np.percentile(values, 95)) if values else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _stratified_image_reader(
    x: _arrays.FloatArray,
    n: npt.NDArray[np.int64],
    method: str,
    seed: int,
) -> float | None:
    if len(n) == 0:
        return None
    log_n = np.log2(n.astype(np.float64))
    _, class_counts = np.unique(n, return_counts=True)
    if len(class_counts) < 2:
        return None
    splits = min(CV_FOLDS, int(class_counts.min()))
    if splits < 2:
        return None
    splitter = model_selection.StratifiedKFold(
        n_splits=splits, shuffle=True, random_state=seed
    )
    oof = np.empty(len(n), dtype=np.float64)
    for train, test in splitter.split(x, n):
        direction = seen.fit_direction(x[train], log_n[train], method)
        oof[test] = x[test] @ direction
    return seen.spearman(oof, n)


def real_image_transfer(
    captions: number.Captions,
    image_x: npt.ArrayLike,
    image_n: npt.ArrayLike,
    plural: npt.ArrayLike,
    *,
    method: str = "difference_of_means",
    n_directions: int = number.NULL_SAMPLES,
    n_permutations: int = number.NULL_SAMPLES,
    n_covariance: int = number.NULL_SAMPLES,
    seed: int = 0,
    text_nulls: number.RefitNulls | None = None,
) -> RealTransfer:
    """Evaluates zero-image transfer from synthetic captions to real photos.

    Args:
        captions: Synthetic object-noun count captions (N = 1..10).
        image_x: Real-image embeddings, one row per image.
        image_n: Ground-truth integer count per image.
        plural: Bare singular-to-plural text direction.
        method: Direction fitting method on captions.
        n_directions: Number of isotropic random unit vectors.
        n_permutations: Number of permuted text refits.
        n_covariance: Number of Gaussian covariance-matched text refits.
        seed: Random seed for null draws and CV splits.
        text_nulls: Optional precomputed text refit nulls.

    Returns:
        RealTransfer holding rho, null bands, plural control, and tau.
    """
    x = _arrays.unit_rows(np.asarray(image_x, dtype=np.float64))
    n = np.asarray(image_n, dtype=np.int64)
    if len(x) == 0 or len(x) != len(n) or not np.all(n > 0):
        raise ValueError(
            "image_x and image_n must be non-empty with positive counts"
        )
    direction = number.count_direction(captions, method)
    rho = seen.spearman(x @ direction, n)
    rng = np.random.default_rng(seed)
    random_dirs = (
        _arrays.unit_rows(rng.normal(size=(n_directions, x.shape[1])))
        if n_directions > 0
        else np.empty((0, x.shape[1]), dtype=np.float64)
    )
    permuted, gaussian = text_nulls or number.refit_nulls(
        captions,
        captions.groups,
        method,
        n_permutations=n_permutations,
        n_covariance=n_covariance,
        seed=seed,
    )
    plural_vec = _arrays.unit_rows(
        np.asarray(plural, dtype=np.float64)[None, :]
    )[0]
    plural_rho = seen.spearman(x @ plural_vec, n)
    image_reader_rho = _stratified_image_reader(x, n, method, seed)
    return RealTransfer(
        method=method,
        rho=rho,
        random_q95=_abs_q95(x, random_dirs, n),
        permuted_text_q95=_abs_q95(x, permuted, n),
        covariance_q95=_abs_q95(x, gaussian, n),
        plural_rho=plural_rho,
        image_reader_rho=image_reader_rho,
        tau=_ratio(rho, image_reader_rho),
    )


@dataclasses.dataclass(frozen=True)
class CountMetrics:
    """Accuracy, error, and rank correlation for one counting method.

    Attributes:
        top1: Exact count accuracy.
        mae: Mean absolute deviation |predicted_n - true_n|.
        pred_spearman: Spearman correlation of predicted count with true count.
        expected_spearman: Softmax-expected count Spearman, when applicable.
    """

    top1: float
    mae: float
    pred_spearman: float | None
    expected_spearman: float | None


@dataclasses.dataclass(frozen=True)
class CountingEval:
    """CB2: training-free counting baselines, AxisCount repair, and nulls.

    Attributes:
        counts: Evaluated candidate counts.
        chance: Uniform random top-1 accuracy.
        primary_alpha: Pre-registered fusion weight for rerank_log.
        baseline: Standard zero-shot cosine counting.
        gap_centered: Per-modality mean-centered cosine counting.
        axis_log: Pure 1D axis matching against log2(N).
        axis_linear: Pure 1D axis matching ablation against linear N.
        rerank_log: Training-free axis-augmented reranking at primary_alpha.
        delta_top1: rerank_log.top1 - baseline.top1.
        delta_top1_ci: Paired 95% bootstrap interval of delta_top1.
        delta_mae: rerank_log.mae - baseline.mae (negative is better).
        delta_mae_ci: Paired 95% bootstrap interval of delta_mae.
        random_top1_q95: 95th percentile top-1 of random-direction reranking.
        random_mae_q05: 5th percentile MAE of random-direction reranking.
        alpha_sweep: Reranking metrics across ALPHA_GRID.
        n_random: Number of random-direction reranking draws.
        n_resamples: Number of paired bootstrap resamples.
        seed: Random seed.
    """

    counts: tuple[int, ...]
    chance: float
    primary_alpha: float
    baseline: CountMetrics
    gap_centered: CountMetrics
    axis_log: CountMetrics
    axis_linear: CountMetrics
    rerank_log: CountMetrics
    delta_top1: float
    delta_top1_ci: tuple[float | None, float | None]
    delta_mae: float
    delta_mae_ci: tuple[float | None, float | None]
    random_top1_q95: float | None
    random_mae_q05: float | None
    alpha_sweep: dict[str, CountMetrics]
    n_random: int
    n_resamples: int
    seed: int

    @property
    def repair_passed(self) -> bool:
        """Whether rerank_log improves over baseline and random reranking."""
        mae_ok = (
            self.delta_mae_ci[1] is not None
            and self.delta_mae_ci[1] < 0.0
            and self.random_mae_q05 is not None
            and self.rerank_log.mae < self.random_mae_q05
        )
        top1_ok = (
            self.delta_top1_ci[0] is not None
            and self.delta_top1_ci[0] > 0.0
            and self.random_top1_q95 is not None
            and self.rerank_log.top1 > self.random_top1_q95
        )
        return mae_ok or top1_ok

    @property
    def log_beats_linear(self) -> bool:
        """Whether pure log-scale axis matching beats linear on MAE."""
        return self.axis_log.mae < self.axis_linear.mae

    def to_dict(self) -> dict[str, object]:
        """Returns the counting evaluation and null controls as JSON."""
        return {
            **dataclasses.asdict(self),
            "repair_passed": self.repair_passed,
            "log_beats_linear": self.log_beats_linear,
        }


def _zscore_1d(values: _arrays.FloatArray) -> _arrays.FloatArray:
    spread = float(np.std(values))
    if spread == 0.0:
        return np.zeros_like(values)
    return np.asarray(
        (values - float(np.mean(values))) / spread, dtype=np.float64
    )


def _row_zscore(matrix: _arrays.FloatArray) -> _arrays.FloatArray:
    means = matrix.mean(axis=1, keepdims=True)
    stds = matrix.std(axis=1, keepdims=True)
    safe = np.where(stds == 0.0, 1.0, stds)
    return np.where(stds == 0.0, 0.0, (matrix - means) / safe)


def _axis_scores(
    projections: _arrays.FloatArray, target_grid: _arrays.FloatArray
) -> _arrays.FloatArray:
    z_img = _zscore_1d(projections)
    z_grid = _zscore_1d(target_grid)
    return -((z_img[:, None] - z_grid[None, :]) ** 2)


def count_predictions(
    scores: npt.ArrayLike, counts_arr: npt.ArrayLike
) -> npt.NDArray[np.int64]:
    """Returns the count of each item's highest-scoring candidate.

    Args:
        scores: Candidate scores, shape (items, len(counts_arr)); ties go to
            the first candidate.
        counts_arr: Candidate counts in the score column order.

    Returns:
        counts_arr[argmax(scores, axis=1)], one count per item.
    """
    counts = np.asarray(counts_arr, dtype=np.int64)
    return counts[np.argmax(np.asarray(scores), axis=1)]


def _count_metrics(
    scores: _arrays.FloatArray,
    n: npt.NDArray[np.int64],
    counts_arr: npt.NDArray[np.int64],
    *,
    logit_scale: float | None = None,
) -> CountMetrics:
    pred = count_predictions(scores, counts_arr)
    expected_spearman = None
    if logit_scale is not None:
        probs = special.softmax(logit_scale * scores, axis=1)
        expected = probs @ counts_arr.astype(np.float64)
        expected_spearman = seen.spearman(expected, n)
    return CountMetrics(
        top1=float(np.mean(pred == n)),
        mae=float(np.mean(np.abs(pred - n))),
        pred_spearman=seen.spearman(pred.astype(np.float64), n),
        expected_spearman=expected_spearman,
    )


def _paired_ci(
    differences: _arrays.FloatArray,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    if n_resamples < 1 or len(differences) == 0:
        return (None, None)
    idx = rng.integers(
        0, len(differences), size=(n_resamples, len(differences))
    )
    means = differences[idx].mean(axis=1)
    tail = 100.0 * (1.0 - INTERVAL_LEVEL) / 2.0
    return (
        float(np.percentile(means, tail)),
        float(np.percentile(means, 100.0 - tail)),
    )


def axis_counting_eval(
    image_x: npt.ArrayLike,
    candidate_text_x: npt.ArrayLike,
    image_n: npt.ArrayLike,
    direction: npt.ArrayLike,
    logit_scale: float,
    *,
    counts: Sequence[int] = COUNTBENCH_COUNTS,
    alpha: float = PRIMARY_ALPHA,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    n_random: int = number.NULL_SAMPLES,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> CountingEval:
    """Evaluates zero-shot counting, gap centering, and AxisCount reranking.

    Args:
        image_x: Real-image embeddings of shape (M, D).
        candidate_text_x: Candidate caption embeddings of shape (M, K, D).
        image_n: Ground-truth integer count per image, all in counts.
        direction: Caption-built unit number direction of shape (D,).
        logit_scale: Positive exponentiated logit scale.
        counts: Candidate counts matching axis 1 of candidate_text_x.
        alpha: Pre-registered reranking weight in [0, 1].
        alpha_grid: Sensitivity grid for reranking weight.
        n_random: Number of random-direction reranking null draws.
        n_resamples: Paired bootstrap resamples for delta CIs.
        seed: Random seed for nulls and bootstrap.

    Returns:
        CountingEval with all methods, paired bootstrap CIs, and random nulls.

    Raises:
        ValueError: Invalid shapes, counts, alpha, or logit_scale.
    """
    if not np.isfinite(logit_scale) or logit_scale <= 0.0:
        raise ValueError("logit_scale must be positive and finite")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    counts_arr = np.asarray(counts, dtype=np.int64)
    if (
        len(counts_arr) < 2
        or len(np.unique(counts_arr)) != len(counts_arr)
        or not np.all(counts_arr > 0)
    ):
        raise ValueError(
            "counts must contain at least two unique positive ints"
        )
    x = _arrays.unit_rows(np.asarray(image_x, dtype=np.float64))
    cand_raw = np.asarray(candidate_text_x, dtype=np.float64)
    n = np.asarray(image_n, dtype=np.int64)
    if len(x) == 0:
        raise ValueError("image_x must be non-empty")
    if cand_raw.ndim != 3 or cand_raw.shape != (
        len(x),
        len(counts_arr),
        x.shape[1],
    ):
        raise ValueError(
            "candidate_text_x must have shape (images, len(counts), dim)"
        )
    if len(n) != len(x) or not np.isin(n, counts_arr).all():
        raise ValueError("Every image count must belong to counts")
    cand = _arrays.unit_rows(cand_raw.reshape(-1, x.shape[1])).reshape(
        cand_raw.shape
    )
    w = _arrays.unit_rows(np.asarray(direction, dtype=np.float64)[None, :])[0]

    s_base = np.einsum("md,mkd->mk", x, cand)
    x_c = _arrays.unit_rows(x - x.mean(axis=0))
    t_mean = cand.reshape(-1, x.shape[1]).mean(axis=0)
    cand_c = _arrays.unit_rows((cand - t_mean).reshape(-1, x.shape[1])).reshape(
        cand.shape
    )
    s_gap = np.einsum("md,mkd->mk", x_c, cand_c)

    log_grid = np.log2(counts_arr.astype(np.float64))
    lin_grid = counts_arr.astype(np.float64)
    s_axis_log = _axis_scores(x @ w, log_grid)
    s_axis_lin = _axis_scores(x @ w, lin_grid)

    z_base = _row_zscore(s_base)
    z_axis_log = _row_zscore(s_axis_log)
    s_rerank = (1.0 - alpha) * z_base + alpha * z_axis_log

    baseline = _count_metrics(s_base, n, counts_arr, logit_scale=logit_scale)
    gap_centered = _count_metrics(s_gap, n, counts_arr, logit_scale=logit_scale)
    axis_log = _count_metrics(s_axis_log, n, counts_arr)
    axis_linear = _count_metrics(s_axis_lin, n, counts_arr)
    rerank_log = _count_metrics(s_rerank, n, counts_arr)

    base_pred = counts_arr[np.argmax(s_base, axis=1)]
    rr_pred = counts_arr[np.argmax(s_rerank, axis=1)]
    diff_top1 = (rr_pred == n).astype(np.float64) - (base_pred == n).astype(
        np.float64
    )
    diff_mae = np.abs(rr_pred - n).astype(np.float64) - np.abs(
        base_pred - n
    ).astype(np.float64)
    rng = np.random.default_rng(seed)
    delta_top1_ci = _paired_ci(diff_top1, n_resamples, rng)
    delta_mae_ci = _paired_ci(diff_mae, n_resamples, rng)

    rand_top1s: list[float] = []
    rand_maes: list[float] = []
    if n_random > 0:
        rand_dirs = _arrays.unit_rows(rng.normal(size=(n_random, x.shape[1])))
        rand_projs = x @ rand_dirs.T
        for col in range(n_random):
            s_r = (1.0 - alpha) * z_base + alpha * _row_zscore(
                _axis_scores(rand_projs[:, col], log_grid)
            )
            pred_r = counts_arr[np.argmax(s_r, axis=1)]
            rand_top1s.append(float(np.mean(pred_r == n)))
            rand_maes.append(float(np.mean(np.abs(pred_r - n))))
    random_top1_q95 = (
        float(np.percentile(rand_top1s, 95)) if rand_top1s else None
    )
    random_mae_q05 = float(np.percentile(rand_maes, 5)) if rand_maes else None

    sweep = {
        f"{weight:.2f}": _count_metrics(
            (1.0 - weight) * z_base + weight * z_axis_log, n, counts_arr
        )
        for weight in alpha_grid
    }
    return CountingEval(
        counts=tuple(int(c) for c in counts_arr),
        chance=1.0 / len(counts_arr),
        primary_alpha=alpha,
        baseline=baseline,
        gap_centered=gap_centered,
        axis_log=axis_log,
        axis_linear=axis_linear,
        rerank_log=rerank_log,
        delta_top1=rerank_log.top1 - baseline.top1,
        delta_top1_ci=delta_top1_ci,
        delta_mae=rerank_log.mae - baseline.mae,
        delta_mae_ci=delta_mae_ci,
        random_top1_q95=random_top1_q95,
        random_mae_q05=random_mae_q05,
        alpha_sweep=sweep,
        n_random=n_random,
        n_resamples=n_resamples,
        seed=seed,
    )


@dataclasses.dataclass(frozen=True)
class CountBenchDecision:
    """Pre-registered CountBenchQA aggregate verdict across models and families.

    Attributes:
        decision: CONTINUE, TRANSFER_ONLY, or KILL.
        reasons: Summary lines for failed conditions, or all on CONTINUE.
        conditions: CB_transfer, CB_repair, and CB_log_vs_linear.
        models: Per-model boolean pass flags keyed by checkpoint name.
        families: Family label per checkpoint name.
        transfer_models: Checkpoints passing CB1 transfer.
        transfer_families: Distinct families of transfer_models.
        repair_models: Checkpoints passing CB2 AxisCount repair.
        repair_families: Distinct families of repair_models.
        log_models: Checkpoints where axis_log beats axis_linear in MAE.
    """

    decision: str
    reasons: tuple[str, ...]
    conditions: tuple[gates.Condition, ...]
    models: Mapping[str, Mapping[str, bool]]
    families: Mapping[str, str]
    transfer_models: tuple[str, ...]
    transfer_families: tuple[str, ...]
    repair_models: tuple[str, ...]
    repair_families: tuple[str, ...]
    log_models: tuple[str, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of failed conditions in condition order."""
        return tuple(item.name for item in self.conditions if not item.passed)

    def to_dict(self) -> dict[str, object]:
        """Returns the decision and per-model pass flags as JSON."""
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "failed": list(self.failed),
            "conditions": [
                dataclasses.asdict(item) for item in self.conditions
            ],
            "models": {
                name: dict(flags) for name, flags in self.models.items()
            },
            "families": dict(self.families),
            "transfer_models": list(self.transfer_models),
            "transfer_families": list(self.transfer_families),
            "repair_models": list(self.repair_models),
            "repair_families": list(self.repair_families),
            "log_models": list(self.log_models),
        }


def decide_countbench(
    model_results: Mapping[str, tuple[RealTransfer, CountingEval]],
    families: Mapping[str, str],
) -> CountBenchDecision:
    """Applies the pre-registered CountBenchQA transfer and repair rules.

    Args:
        model_results: Mapping from checkpoint name to (RealTransfer,
            CountingEval).
        families: Family label per checkpoint name.

    Returns:
        CountBenchDecision with verdict CONTINUE, TRANSFER_ONLY, or KILL.

    Raises:
        ValueError: Empty results or mismatched keys against families.
    """
    if not model_results:
        raise ValueError("At least one model result is required")
    if set(model_results) != set(families):
        raise ValueError("Model results and families must share the same keys")
    per_model: dict[str, Mapping[str, bool]] = {}
    for name, (tr, ev) in model_results.items():
        if tr.method != "difference_of_means":
            raise ValueError(
                f"Pre-registered CountBench rule requires difference_of_means "
                f"transfer, got {tr.method!r} for {name}"
            )
        if ev.primary_alpha != PRIMARY_ALPHA:
            raise ValueError(
                f"Pre-registered CountBench rule requires PRIMARY_ALPHA "
                f"{PRIMARY_ALPHA}, got {ev.primary_alpha} for {name}"
            )
        per_model[name] = MappingProxyType(
            {
                "transfer_passed": tr.passed,
                "repair_passed": ev.repair_passed,
                "log_beats_linear": ev.log_beats_linear,
            }
        )
    transfer_models = tuple(
        name for name, flags in per_model.items() if flags["transfer_passed"]
    )
    transfer_families = tuple(
        dict.fromkeys(families[name] for name in transfer_models)
    )
    repair_models = tuple(
        name for name, flags in per_model.items() if flags["repair_passed"]
    )
    repair_families = tuple(
        dict.fromkeys(families[name] for name in repair_models)
    )
    log_models = tuple(
        name for name, flags in per_model.items() if flags["log_beats_linear"]
    )
    total = len(model_results)
    total_fams = len(set(families.values()))

    tr_ok = (
        len(transfer_models) >= MIN_PASSING_MODELS
        and len(transfer_families) >= MIN_PASSING_FAMILIES
    )
    rep_ok = (
        len(repair_models) >= MIN_PASSING_MODELS
        and len(repair_families) >= MIN_PASSING_FAMILIES
    )
    log_ok = len(log_models) >= MIN_PASSING_MODELS

    cb_transfer = gates.Condition(
        "transfer",
        "CB_transfer",
        tr_ok,
        f"{len(transfer_models)} of {total} models pass real-image transfer "
        f"across {len(transfer_families)} of {total_fams} families "
        f"(minimum {MIN_PASSING_MODELS} models, {MIN_PASSING_FAMILIES} "
        "families).",
    )
    cb_repair = gates.Condition(
        "repair",
        "CB_repair",
        rep_ok,
        f"{len(repair_models)} of {total} models pass AxisCount repair "
        f"across {len(repair_families)} of {total_fams} families "
        f"(minimum {MIN_PASSING_MODELS} models, {MIN_PASSING_FAMILIES} "
        "families).",
    )
    cb_scale = gates.Condition(
        "scale",
        "CB_log_vs_linear",
        log_ok,
        f"{len(log_models)} of {total} models have lower MAE for axis_log "
        f"than axis_linear (minimum {MIN_PASSING_MODELS}).",
    )
    conditions = (cb_transfer, cb_repair, cb_scale)
    if not cb_transfer.passed:
        decision = KILL
    elif cb_repair.passed:
        decision = CONTINUE
    else:
        decision = TRANSFER_ONLY
    failed = [item for item in conditions if not item.passed]
    shown = list(conditions) if decision == CONTINUE else failed
    return CountBenchDecision(
        decision=decision,
        reasons=tuple(f"{item.name}: {item.detail}" for item in shown),
        conditions=conditions,
        models=MappingProxyType(per_model),
        families=MappingProxyType(dict(families)),
        transfer_models=transfer_models,
        transfer_families=transfer_families,
        repair_models=repair_models,
        repair_families=repair_families,
        log_models=log_models,
    )
