"""The R3 confound analyses 3 to 5 and the R5 scale analysis (Phase 3).

Each function takes plain arrays and returns a JSON-ready dict for the
`confounds` and `scale` blocks of `phase3_pipeline.measure_model`. The
statistics are those of `analysis.confounds` and `analysis.scale_fixed`;
this module only feeds them the pre-registered constants and shapes the
output.
"""

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt

from clipfam import captions_wide
from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import confounds
from clipfam.analysis import number
from clipfam.analysis import phase3_decision
from clipfam.analysis import scale_fixed

DOMINANT_FRACTION = number.AXIS_MIN_FRACTION
"""Share of OLS bootstraps at or above which the axis is "N-dominant"."""
STRATA_COVARIATES = ("item_area", "n_objects")
"""Covariates whose terciles stratify `within_category_rho` (R3 item 4)."""


def _mean_or_none(values: _arrays.FloatArray) -> float | None:
    return float(values.mean()) if values.size else None


def differing_count_accuracy(
    image_ids: npt.ArrayLike,
    counts: npt.ArrayLike,
    predictions: Mapping[str, npt.ArrayLike],
    *,
    transductive: Collection[str],
) -> dict[str, object]:
    """Scores each method on images whose items differ in count (R3 item 5).

    Args:
        image_ids: Image identity per item, shape (n,).
        counts: True count per item, shape (n,).
        predictions: Predicted counts per method, shape (n,), or (draws, n)
            for the k-shot fits, whose per-item hits and errors are averaged
            over draws.
        transductive: Names in predictions whose method reads statistics of
            the evaluated items (T1 to T3); their rows carry "transductive":
            True. Required, so no caller drops the label; pass () when no
            transductive method is scored.

    Returns:
        The image totals of `confounds.differing_counts`, the number of
        items on differing-count images, and per method the top-1 rate and
        the MAE on those items (None without such items).

    Raises:
        ValueError: Inputs differ in length or are empty.
    """
    mask = confounds.differing_count_mask(image_ids, counts)
    truth = np.asarray(counts)[mask]
    methods = {}
    for name, values in predictions.items():
        chosen = np.atleast_2d(np.asarray(values))[:, mask]
        row: dict[str, object] = {
            "top1": _mean_or_none(axiscount.hits(chosen, truth)),
            "mae": _mean_or_none(axiscount.absolute_errors(chosen, truth)),
        }
        if name in transductive:
            row["transductive"] = True
        methods[name] = row
    return {
        **dataclasses.asdict(confounds.differing_counts(image_ids, counts)),
        "n_items": int(mask.sum()),
        "methods": methods,
    }


def confound_analyses(
    score: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    image_ids: npt.ArrayLike,
    *,
    columns: Mapping[str, npt.ArrayLike],
    predictions: Mapping[str, npt.ArrayLike],
    transductive: Collection[str],
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Runs R3 analyses 3 to 5 of one benchmark.

    Args:
        score: Projection p on the direction w per item, shape (n,).
        count: True count per item, shape (n,).
        category: Category per item, shape (n,).
        image_ids: Image identity per item, shape (n,).
        columns: The covariates det_count, item_area, n_objects,
            mean_gradient and jpeg_bpp per item at the primary detector
            threshold, each shape (n,).
        predictions: Predicted counts per method, as in
            `differing_count_accuracy`.
        transductive: The transductive names in predictions, as in
            `differing_count_accuracy`.
        n_resamples: Image-level bootstrap resamples of the OLS dominance
            fraction (NULL_SAMPLES).
        seed: Run seed.

    Returns:
        "dominance_ols" (with the "N-dominant" label as n_dominant),
        "strata" per STRATA_COVARIATES (three terciles each) and
        "differing_counts".

    Raises:
        ValueError: As in `confounds.dominance_ols`,
            `confounds.tercile_strata` and `differing_count_accuracy`.
    """
    dominance = confounds.dominance_ols(
        score,
        count,
        category,
        image_ids,
        columns["det_count"],
        columns["item_area"],
        columns["n_objects"],
        columns["mean_gradient"],
        columns["jpeg_bpp"],
        min_category=phase3_decision.MIN_CATEGORY,
        min_distinct=phase3_decision.MIN_DISTINCT,
        n_resamples=n_resamples,
        level=phase3_decision.LEVEL,
        seed=seed,
        dominant_fraction=DOMINANT_FRACTION,
    )
    return {
        "dominance_ols": dataclasses.asdict(dominance),
        "strata": {
            name: [
                dataclasses.asdict(stratum)
                for stratum in confounds.tercile_strata(
                    score,
                    count,
                    category,
                    columns[name],
                    min_category=phase3_decision.MIN_CATEGORY,
                    min_distinct=phase3_decision.MIN_DISTINCT,
                )
            ]
            for name in STRATA_COVARIATES
        },
        "differing_counts": differing_count_accuracy(
            image_ids, count, predictions, transductive=transductive
        ),
    }


def caption_scale(
    raw: npt.ArrayLike,
    wide: Sequence[captions_wide.WideCaption],
    numeral_tokens: Mapping[str, float],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Runs the R5 scale on one fixed direction and its control (a).

    Args:
        raw: Embeddings of `captions_wide.wide_count_captions`, one row per
            caption, normalized here.
        wide: The captions, in the order of raw.
        numeral_tokens: Mean token count of each numeral over its captions
            under the model's tokenizer, keyed by the numeral as written.
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP).
        seed: Run seed.

    Returns:
        "fixed", the directions fit on N in 1..10, and "full_range",
        control (a) with directions fit on 1..100, each as
        `FixedScale.to_dict`.

    Raises:
        KeyError: A numeral of the captions has no token count.
    """
    tokens = np.array([numeral_tokens[caption.numeral] for caption in wide])
    x = _arrays.unit_rows(np.asarray(raw, dtype=np.float64))
    n = np.array([caption.n for caption in wide])
    nouns = np.array([caption.noun for caption in wide])
    formats = np.array([caption.format for caption in wide])
    numerals = [caption.numeral for caption in wide]
    return {
        name: analysis(
            x,
            n,
            nouns,
            formats,
            numerals,
            tokens,
            n_resamples=n_resamples,
            level=phase3_decision.LEVEL,
            seed=seed,
        ).to_dict()
        for name, analysis in (
            ("fixed", scale_fixed.fixed_direction_scale),
            ("full_range", scale_fixed.full_range_control),
        )
    }


def image_controls(
    stimuli: Mapping[int, number.Images],
    direction: npt.ArrayLike,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Runs control (b) of R5 on the dot arrays of each stimulus seed.

    Args:
        stimuli: Every dot array (all values of N) per stimulus seed.
        direction: The fixed caption direction w, shape (dim,).
        n_resamples: Bootstrap resamples of N values (BOOTSTRAP).
        seed: Run seed.

    Returns:
        `ImageControl.to_dict` per stimulus seed, keyed by the seed as text.
    """
    return {
        str(stimulus_seed): scale_fixed.image_control(
            images.x,
            images.n,
            images.shapes,
            images.log_size,
            images.log_spacing,
            direction,
            n_resamples=n_resamples,
            level=phase3_decision.LEVEL,
            seed=seed,
        ).to_dict()
        for stimulus_seed, images in stimuli.items()
    }
