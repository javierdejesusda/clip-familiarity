"""Pure functions behind the Phase 7 Stage 7C controls.

Every counting item is a 9-way caption swap: one image, nine captions that
differ in the number, and a true count from 2 to 10. The functions read
cosines or similarities, never images or models, so the statistics run off
the GPU. `blind_record` returns aggregates only and is the one function that
may see the sealed set T4.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy import special

from clipfam import captions
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm
from clipfam.analysis import phase7c_decision as rules

COUNTS = np.arange(2, 11)
UNSEEN_TEMPLATES: Mapping[str, str] = MappingProxyType(
    {
        "shows": "the photo shows {n} {plural}.",
        "image_of": "this is an image of {n} {plural}.",
        "i_count": "i count {n} {plural} here.",
        "number_is": "the number of {plural} in the image is {n}.",
        "exactly": "exactly {n} {plural}, no more and no less.",
    }
)
"""Caption wordings that no training batch uses."""
PRIMARY_TEMPLATE = "shows"
"""The wording of the primary PixMo-Count result, fixed before any run."""
READOUT = "readout"
"""The registered readout wording, which is also a training wording."""
DIGITS = "digits"
"""The readout wording with digits; training captions spell the number."""
SHUFFLES = 1_000
SHUFFLE_SEED = (7, 3)
_GRADIENT_TOLERANCE = 1e-6

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclasses.dataclass(frozen=True, eq=False)
class SwapSet:
    """The items of one 9-way caption-swap set.

    Attributes:
        texts: The distinct captions.
        index: Position in `texts` of each item's nine captions, in count
            order, shape (items, 9).
        truth: True count of each item, 2 to 10.
        image_row: Row of each item's image in the set's image embeddings.
    """

    texts: tuple[str, ...]
    index: IntArray
    truth: IntArray
    image_row: IntArray


def template_grids(phrases: Sequence[str]) -> dict[str, list[tuple[str, ...]]]:
    """Builds the nine captions of each noun phrase under every wording.

    Args:
        phrases: Plural noun phrase of each item.

    Returns:
        For `READOUT`, each unseen template and `DIGITS`: one row of nine
        captions per item, for the counts 2 to 10 in order.
    """
    wordings = {
        READOUT: (pm.READOUT_TEMPLATE, "word"),
        **{name: (text, "word") for name, text in UNSEEN_TEMPLATES.items()},
        DIGITS: (pm.READOUT_TEMPLATE, "digit"),
    }
    return {
        name: [
            tuple(
                template.format(
                    n=captions.numeral(int(n), style), plural=phrase
                )
                for n in COUNTS
            )
            for phrase in phrases
        ]
        for name, (template, style) in wordings.items()
    }


def swap_set(
    grid: Sequence[Sequence[str]],
    *,
    counts: Sequence[int] | IntArray,
    image_row: Sequence[int] | IntArray,
) -> SwapSet:
    """Builds a set from the nine captions, count and image of each item.

    Args:
        grid: Nine captions per item, for the counts 2 to 10 in order.
        counts: True count of each item.
        image_row: Row of each item's image in the image embeddings.

    Returns:
        The set, with every distinct caption stored once.

    Raises:
        ValueError: An item lacks nine captions, a count or an image, or a
            count is outside 2 to 10.
    """
    if any(len(row) != len(COUNTS) for row in grid):
        raise ValueError("every item needs nine captions")
    if not len(grid) == len(counts) == len(image_row):
        raise ValueError("every item needs one count and one image")
    truth = np.asarray(counts, dtype=np.int64)
    if not np.isin(truth, COUNTS).all():
        raise ValueError("every count must be 2 to 10")
    texts = tuple(dict.fromkeys(text for row in grid for text in row))
    position = {text: i for i, text in enumerate(texts)}
    return SwapSet(
        texts=texts,
        index=np.array(
            [[position[text] for text in row] for row in grid], dtype=np.int64
        ),
        truth=truth,
        image_row=np.asarray(image_row, dtype=np.int64),
    )


def item_cosines(swap: SwapSet, similarity: npt.ArrayLike) -> FloatArray:
    """Returns each item's cosine to its nine captions.

    Args:
        swap: The set.
        similarity: Cosine of each image to each caption of `swap.texts`,
            shape (images, texts).

    Returns:
        An array of shape (items, 9).
    """
    table = np.asarray(similarity, dtype=np.float64)
    picked: FloatArray = table[swap.image_row[:, None], swap.index]
    return picked


def log2_expectation(cosines: npt.ArrayLike, logit_scale: float) -> FloatArray:
    """Returns readout s, the expected log2 N, from cosines.

    Args:
        cosines: Cosine of each item to its nine captions.
        logit_scale: The model's exponentiated logit scale.

    Returns:
        One score per item, as `phase5_metrics.readout_s` gives.
    """
    logits = float(logit_scale) * np.asarray(cosines, dtype=np.float64)
    scores: FloatArray = special.softmax(logits, axis=1) @ np.log2(COUNTS)
    return scores


def predictions(scores: npt.ArrayLike) -> IntArray:
    """Returns the count with the highest score per item, ties to the lower."""
    best: IntArray = COUNTS[np.argmax(np.asarray(scores), axis=1)]
    return best


def correct_count(scores: npt.ArrayLike, truth: npt.ArrayLike) -> int:
    """Returns the number of items whose highest score is the true count."""
    return int((predictions(scores) == np.asarray(truth)).sum())


def fit_offsets(
    cosines: npt.ArrayLike, truth: npt.ArrayLike, logit_scale: float
) -> FloatArray:
    """Fits one additive logit offset per number by minimum cross-entropy.

    The problem is convex and starts at zero, so the result is deterministic.
    The offset of the number two is fixed at 0, since only differences matter.

    Args:
        cosines: Cosine of each item to its nine captions.
        truth: True count of each item.
        logit_scale: The model's exponentiated logit scale.

    Returns:
        Nine offsets, to be added to `logit_scale * cosines`.

    Raises:
        ValueError: A number has no item, so its offset has no finite optimum.
        RuntimeError: The optimizer stopped away from the optimum.
    """
    logits = float(logit_scale) * np.asarray(cosines, dtype=np.float64)
    column = np.asarray(truth, dtype=np.int64) - int(COUNTS[0])
    share = np.bincount(column, minlength=len(COUNTS)) / len(column)
    if not (share > 0).all():
        raise ValueError("fitting items must cover every number")

    def loss(free: FloatArray) -> tuple[float, FloatArray]:
        shifted = logits + np.concatenate([[0.0], free])
        log_total = special.logsumexp(shifted, axis=1)
        picked = shifted[np.arange(len(column)), column]
        gradient = np.exp(shifted - log_total[:, None]).mean(axis=0) - share
        return float((log_total - picked).mean()), gradient[1:]

    result = optimize.minimize(
        loss,
        np.zeros(len(COUNTS) - 1),
        jac=True,
        method="BFGS",
        options={"gtol": _GRADIENT_TOLERANCE / 10, "maxiter": 1_000},
    )
    if np.abs(loss(result.x)[1]).max() > _GRADIENT_TOLERANCE:
        raise RuntimeError(f"offset fit did not converge: {result.message}")
    return np.concatenate([[0.0], result.x])


def blind_record(
    swap: SwapSet, similarity: npt.ArrayLike, *, shuffles: int = SHUFFLES
) -> dict[str, Any]:
    """Scores a set without its images, as aggregates only.

    Args:
        swap: The set.
        similarity: Cosine of each image to each caption, shape
            (images, texts).
        shuffles: Number of random reassignments of images to items.

    Returns:
        The items; the correct items with the real images and with the mean
        image; the count from which an image-blind score shows a text prior
        and whether the mean image reaches it; and the mean and central 95%
        range of the correct items over the shuffles.
    """
    by_item = np.asarray(similarity, dtype=np.float64)[swap.image_row]
    items = len(by_item)
    rows = np.arange(items)[:, None]
    mean_correct = correct_count(by_item.mean(axis=0)[swap.index], swap.truth)
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = [
        correct_count(
            by_item[rng.permutation(items)[:, None], swap.index], swap.truth
        )
        for _ in range(shuffles)
    ]
    return {
        "items": items,
        "seen_correct": correct_count(by_item[rows, swap.index], swap.truth),
        "mean_image_correct": mean_correct,
        "mean_image_text_prior": rules.has_text_prior(mean_correct, items),
        "threshold": rules.blind_threshold(items),
        "shuffles": shuffles,
        "shuffle_mean_correct": float(np.mean(shuffled)),
        "shuffle_ci95": [
            float(v) for v in np.percentile(shuffled, (2.5, 97.5))
        ],
    }


@dataclasses.dataclass(frozen=True)
class RhoReplicates:
    """Within-category Spearman of one readout and its bootstrap values.

    Attributes:
        value: The statistic on the observed items.
        replicates: The statistic on each image draw, None where undefined.
    """

    value: float | None
    replicates: list[float | None]


def rho_replicates(
    items: ps.Items, quotas: Mapping[str, int], draws: ps.ImageDraws
) -> RhoReplicates:
    """Computes the within-category Spearman on the items and on each draw.

    Args:
        items: The readout scores of one set.
        quotas: The manifest quota of each category.
        draws: The image draws of the set, shared by the paired readouts.

    Returns:
        The observed value and one value per draw.
    """
    return RhoReplicates(
        value=ps.rho_wc(items, quotas),
        replicates=ps.replicate_values(
            lambda sample: ps.rho_wc(sample, quotas), draws, items
        ),
    )


def paired_gain(base: RhoReplicates, model: RhoReplicates) -> dict[str, Any]:
    """Returns the gain of a model over the base with its paired interval.

    Args:
        base: Replicates of the frozen base.
        model: Replicates of the adapted model over the same draws.

    Returns:
        The gain, the 95% percentile interval of the paired differences, and
        the number of undefined draws.
    """
    interval = ps.percentile_interval(
        ps.paired_difference(model.replicates, base.replicates)
    )
    return {
        "value": (
            None
            if model.value is None or base.value is None
            else model.value - base.value
        ),
        "low": interval.low,
        "high": interval.high,
        "undefined": interval.undefined,
    }
