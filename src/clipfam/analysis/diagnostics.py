"""Mechanistic diagnostics for scale dissociation, geometry, and text readers.

Explains three empirical phenomena observed across the 10-checkpoint number
axis study without fitting any new model parameters:
1. Digit vs word decomposition of the text-tower scale flip from 1..10 to
   1..100.
2. Difference-of-means vs ridge transfer geometry (direction cosines,
   projected variance fractions in text and image covariances, and effective
   rank).
3. Leave-one-number-out vs leave-one-noun-out text reader diagnostics across
   methods and numeral formats, including per-held-out-N scores and
   leave-one-N-out sensitivity.
"""

import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays
from clipfam.analysis import number
from clipfam.analysis import seen

FORMATS = ("digit", "word")


@dataclasses.dataclass(frozen=True)
class FormatScaleDiagnostics:
    """Scale fits decomposed by numeral format (digit vs word).

    Attributes:
        primary: Scale fits on N <= primary_max_n keyed by format.
        wide: Scale fits on all available counts keyed by format.
    """

    primary: dict[str, number.Scale]
    wide: dict[str, number.Scale]

    def to_dict(self) -> dict[str, object]:
        """Returns format-decomposed scale fits as a JSON-ready dict."""
        return {
            "primary": {
                fmt: item.to_dict() for fmt, item in self.primary.items()
            },
            "wide": {fmt: item.to_dict() for fmt, item in self.wide.items()},
        }


def format_scale_decomposition(
    captions: number.Captions,
    formats: npt.ArrayLike,
    *,
    primary_max_n: int = 10,
    n_resamples: int = number.SCALE_RESAMPLES,
    seed: int = 0,
) -> FormatScaleDiagnostics:
    """Fits M5 count scales separately for digit and word captions.

    Args:
        captions: Count captions covering both primary and wide count ranges.
        formats: Format label ("digit" or "word") per caption row.
        primary_max_n: Inclusive upper count bound for the primary range.
        n_resamples: Number of bootstrap resamples for power-law exponent CIs.
        seed: Resampling seed.

    Returns:
        Primary and wide Scale fits for each format in FORMATS.

    Raises:
        ValueError: If formats length does not match captions or a required
            format is absent.
    """
    fmt_arr = np.asarray(formats, dtype=np.str_)
    if len(fmt_arr) != len(captions.n):
        raise ValueError("formats length must match captions row count")

    primary_fits: dict[str, number.Scale] = {}
    wide_fits: dict[str, number.Scale] = {}
    primary_mask = captions.n <= primary_max_n
    for fmt in FORMATS:
        fmt_mask = fmt_arr == fmt
        if not np.any(fmt_mask):
            raise ValueError(f"No captions found for format {fmt!r}")
        wide_sub = captions.subset(fmt_mask)
        prim_sub = captions.subset(fmt_mask & primary_mask)
        primary_fits[fmt] = number.scale(
            prim_sub.x,
            prim_sub.n,
            prim_sub.nouns,
            n_resamples=n_resamples,
            seed=seed,
        )
        wide_fits[fmt] = number.scale(
            wide_sub.x,
            wide_sub.n,
            wide_sub.nouns,
            n_resamples=n_resamples,
            seed=seed,
        )
    return FormatScaleDiagnostics(primary=primary_fits, wide=wide_fits)


@dataclasses.dataclass(frozen=True)
class MethodGeometry:
    """Geometric comparison of difference-of-means and ridge directions.

    Attributes:
        text_dom_ridge_cosine: Cosine between text diff-of-means and ridge.
        image_dom_ridge_cosine: Cosine between image diff-of-means and ridge.
        cross_dom_cosine: Cosine between text and image diff-of-means.
        cross_ridge_cosine: Cosine between text and image ridge.
        cross_txt_dom_img_ridge: Cosine between text diff-of-means and image
            ridge.
        cross_txt_ridge_img_dom: Cosine between text ridge and image
            diff-of-means.
        text_dom_in_text_var_frac: Variance fraction w^T Sigma_txt w / tr.
        text_ridge_in_text_var_frac: Variance fraction for text ridge in text.
        text_dom_in_image_var_frac: Variance fraction for text dom in images.
        text_ridge_in_image_var_frac: Variance fraction for text ridge in
            images.
        image_dom_in_image_var_frac: Variance fraction for image dom in images.
        image_ridge_in_image_var_frac: Variance fraction for image ridge in
            images.
        image_dom_in_text_var_frac: Variance fraction for image dom in text.
        image_ridge_in_text_var_frac: Variance fraction for image ridge in text.
        text_effective_rank: Participation ratio tr(Sigma)^2 / tr(Sigma^2) of
            text embeddings.
        image_effective_rank: Participation ratio of image embeddings.
    """

    text_dom_ridge_cosine: float
    image_dom_ridge_cosine: float
    cross_dom_cosine: float
    cross_ridge_cosine: float
    cross_txt_dom_img_ridge: float
    cross_txt_ridge_img_dom: float
    text_dom_in_text_var_frac: float | None
    text_ridge_in_text_var_frac: float | None
    text_dom_in_image_var_frac: float | None
    text_ridge_in_image_var_frac: float | None
    image_dom_in_image_var_frac: float | None
    image_ridge_in_image_var_frac: float | None
    image_dom_in_text_var_frac: float | None
    image_ridge_in_text_var_frac: float | None
    text_effective_rank: float
    image_effective_rank: float

    def to_dict(self) -> dict[str, object]:
        """Returns method geometry statistics as a JSON-ready dict."""
        return dataclasses.asdict(self)


def _variance_fraction(
    x: _arrays.FloatArray, direction: _arrays.FloatArray
) -> float | None:
    """Computes w^T Sigma w / tr(Sigma) for unit vector w and rows x."""
    total_var = float(np.sum(np.var(x, axis=0)))
    if total_var <= 0.0:
        return None
    proj_var = float(np.var(x @ direction))
    return proj_var / total_var


def _effective_rank(x: _arrays.FloatArray) -> float:
    """Computes participation ratio (sum lambda)^2 / sum(lambda^2)."""
    centered = x - x.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    eigenvalues = singular**2
    denom = float(np.sum(eigenvalues**2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(eigenvalues) ** 2) / denom)


def method_geometry(
    captions: number.Captions, images: number.Images
) -> MethodGeometry:
    """Compares difference-of-means and ridge geometry across both towers.

    Args:
        captions: Primary object-noun captions used to fit w_txt.
        images: Primary images used to fit w_img.

    Returns:
        Direction cosines, projected variance fractions, and effective ranks.
    """
    w_txt_dom = number.count_direction(captions, "difference_of_means")
    w_txt_ridge = number.count_direction(captions, "ridge")
    w_img_dom = number.count_direction(images, "difference_of_means")
    w_img_ridge = number.count_direction(images, "ridge")
    return MethodGeometry(
        text_dom_ridge_cosine=float(w_txt_dom @ w_txt_ridge),
        image_dom_ridge_cosine=float(w_img_dom @ w_img_ridge),
        cross_dom_cosine=float(w_txt_dom @ w_img_dom),
        cross_ridge_cosine=float(w_txt_ridge @ w_img_ridge),
        cross_txt_dom_img_ridge=float(w_txt_dom @ w_img_ridge),
        cross_txt_ridge_img_dom=float(w_txt_ridge @ w_img_dom),
        text_dom_in_text_var_frac=_variance_fraction(captions.x, w_txt_dom),
        text_ridge_in_text_var_frac=_variance_fraction(captions.x, w_txt_ridge),
        text_dom_in_image_var_frac=_variance_fraction(images.x, w_txt_dom),
        text_ridge_in_image_var_frac=_variance_fraction(images.x, w_txt_ridge),
        image_dom_in_image_var_frac=_variance_fraction(images.x, w_img_dom),
        image_ridge_in_image_var_frac=_variance_fraction(images.x, w_img_ridge),
        image_dom_in_text_var_frac=_variance_fraction(captions.x, w_img_dom),
        image_ridge_in_text_var_frac=_variance_fraction(
            captions.x, w_img_ridge
        ),
        text_effective_rank=_effective_rank(captions.x),
        image_effective_rank=_effective_rank(images.x),
    )


@dataclasses.dataclass(frozen=True)
class TextReaderDiagnostics:
    """Leave-one-number-out and leave-one-noun-out text reader breakdown.

    Attributes:
        lono_within_group: Leave-one-number-out within-group Spearman keyed by
            split ("all", "digit", "word") and method.
        lono_pooled: Leave-one-number-out pooled Spearman keyed by split and
            method.
        lonoun_within_group: Leave-one-noun-out within-group Spearman keyed by
            split and method.
        per_n_mean_score: Mean held-out projection per integer N on all
            captions, keyed by method and str(N).
        per_n_spearman_without: Within-group Spearman on all captions after
            dropping one held-out N at a time, keyed by method and str(N).
    """

    lono_within_group: dict[str, dict[str, float | None]]
    lono_pooled: dict[str, dict[str, float | None]]
    lonoun_within_group: dict[str, dict[str, float | None]]
    per_n_mean_score: dict[str, dict[str, float]]
    per_n_spearman_without: dict[str, dict[str, float | None]]

    def to_dict(self) -> dict[str, object]:
        """Returns text reader diagnostics as a JSON-ready dict."""
        return dataclasses.asdict(self)


def text_reader_diagnostics(
    captions: number.Captions,
    formats: npt.ArrayLike,
    *,
    min_size: int = number.MIN_GROUP_SIZE,
    seed: int = 0,
) -> TextReaderDiagnostics:
    """Diagnoses leave-one-number-out behavior across methods and formats.

    Args:
        captions: Primary count captions (N = 1..10).
        formats: Format label ("digit" or "word") per caption row.
        min_size: Minimum group size for within-group Spearman.
        seed: Fold seed.

    Returns:
        Leave-one-number-out and leave-one-noun-out correlations across splits
        and methods, plus per-N held-out scores and drop-one-N sensitivity.

    Raises:
        ValueError: If formats length does not match captions.
    """
    fmt_arr = np.asarray(formats, dtype=np.str_)
    if len(fmt_arr) != len(captions.n):
        raise ValueError("formats length must match captions row count")

    splits: dict[str, number.Captions] = {"all": captions}
    for fmt in FORMATS:
        mask = fmt_arr == fmt
        if not np.any(mask):
            raise ValueError(f"No captions found for format {fmt!r}")
        splits[fmt] = captions.subset(mask)

    lono_wg: dict[str, dict[str, float | None]] = {}
    lono_pool: dict[str, dict[str, float | None]] = {}
    lonoun_wg: dict[str, dict[str, float | None]] = {}
    all_lono_scores: dict[str, _arrays.FloatArray] = {}

    for split_name, sub in splits.items():
        lono_wg[split_name] = {}
        lono_pool[split_name] = {}
        lonoun_wg[split_name] = {}
        n_folds = sub.n.astype(str)
        for method in number.METHODS:
            lono_scores = seen.out_of_fold_scores(
                sub.x, sub.log_n, n_folds, method, "logo", seed=seed
            )
            if split_name == "all":
                all_lono_scores[method] = lono_scores
            lono_wg[split_name][method] = seen.within_group_spearman(
                lono_scores, sub.n, sub.groups, min_size
            ).mean
            lono_pool[split_name][method] = seen.spearman(lono_scores, sub.n)

            noun_scores = seen.out_of_fold_scores(
                sub.x, sub.log_n, sub.nouns, method, "logo", seed=seed
            )
            lonoun_wg[split_name][method] = seen.within_group_spearman(
                noun_scores, sub.n, sub.groups, min_size
            ).mean

    unique_ns = sorted({int(val) for val in captions.n.tolist()})
    per_n_mean: dict[str, dict[str, float]] = {}
    per_n_without: dict[str, dict[str, float | None]] = {}
    for method in number.METHODS:
        scores = all_lono_scores[method]
        per_n_mean[method] = {}
        per_n_without[method] = {}
        for n_val in unique_ns:
            key = str(n_val)
            is_n = captions.n == n_val
            per_n_mean[method][key] = float(np.mean(scores[is_n]))
            keep = ~is_n
            per_n_without[method][key] = seen.within_group_spearman(
                scores[keep],
                captions.n[keep],
                captions.groups[keep],
                min_size,
            ).mean

    return TextReaderDiagnostics(
        lono_within_group=lono_wg,
        lono_pooled=lono_pool,
        lonoun_within_group=lonoun_wg,
        per_n_mean_score=per_n_mean,
        per_n_spearman_without=per_n_without,
    )
