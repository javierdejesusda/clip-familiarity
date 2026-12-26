"""Rules of Stage 7F: merge weights under retention checks from outside.

Stage 7E chose the merge weights of each adapter with a retention check on
held-out pairs of the replay corpus, and that check rejected no pair of
weights on DFN-2B while ImageNet and Flickr30k fell. Stage 7F asks whether
the same adapters hold a safe pair of weights, and whether a check on images
outside the replay corpus finds it.

The rules were written after the Stage 7E results were known and before any
Stage 7F run. All counts are images or captions, never percentages, so every
limit is compared exactly.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import fractions
import math

from scipy import stats

IMAGENET_TEST = "imagenet_test"
FLICKR_TEST = "flickr_test"
IMAGENET_DEV = "imagenet_dev"
FLICKR_DEV = "flickr_dev"
PIXMO = "pixmo_count"
COUNTBENCH = "countbench"

TEST_LIMITS: Mapping[str, float] = {IMAGENET_TEST: 1.0, FLICKR_TEST: 2.0}
"""Largest drop from the frozen model on the test sets, in points."""
DEV_LIMITS: Mapping[str, float] = {IMAGENET_DEV: 1.0, FLICKR_DEV: 2.0}
"""The same limits on images that share nothing with the test sets."""
MIN_PIXMO_GAIN = 19
"""Smallest gain that counts as a gain: 19 of 962 images, about 2 points."""
VISMIN_PUBLISHED_TOP1 = 68.2
"""ImageNet top-1 of the tuned CLIP L/14 in Table 6 of the VisMin paper."""
VISMIN_TOLERANCE = 1.5
"""Largest distance from the published value that validates a loader."""


@dataclasses.dataclass(frozen=True)
class WeightPoint:
    """One pair of merge weights with its scores.

    Attributes:
        alpha_vis: Weight of the image adapters.
        alpha_text: Weight of the text adapters.
        correct: Correct items per test or check.
        d_nat_top1: Accuracy on the development captions.
        d_b_top1: Accuracy on the development COCO images.
        d_b_rho: Rank correlation on the development COCO images.
    """

    alpha_vis: float
    alpha_text: float
    correct: Mapping[str, int]
    d_nat_top1: float = 0.0
    d_b_top1: float = 0.0
    d_b_rho: float = 0.0


def within_limits(
    point: WeightPoint,
    frozen: Mapping[str, int],
    items: Mapping[str, int],
    limits: Mapping[str, float],
) -> bool:
    """Returns whether every drop from the frozen model is within its limit.

    Args:
        point: The pair of weights.
        frozen: Correct items of the frozen model per set.
        items: Items per set.
        limits: Largest allowed drop per set, in points.

    Returns:
        True when all limits hold; a drop of exactly the limit holds.
    """
    return all(
        fractions.Fraction(
            100 * (frozen[name] - point.correct[name]), items[name]
        )
        <= fractions.Fraction(str(limit))
        for name, limit in limits.items()
    )


def _objective(point: WeightPoint) -> tuple[float, float, float, float]:
    return (
        point.d_nat_top1,
        point.d_b_top1,
        point.d_b_rho,
        -(point.alpha_vis + point.alpha_text),
    )


def select_guarded(
    points: Sequence[WeightPoint],
    frozen: Mapping[str, int],
    items: Mapping[str, int],
    limits: Mapping[str, float] = DEV_LIMITS,
) -> WeightPoint:
    """Selects weights with the Stage 7E objective under outside checks.

    Among the pairs within every limit, the pair with the best development
    accuracy wins, with the tie-breaks of Stage 7E. Test scores are never
    read. The frozen model, both weights zero, always qualifies.

    Args:
        points: The scored pairs, the frozen pair included.
        frozen: Correct items of the frozen model per check.
        items: Items per check.
        limits: Largest allowed drop per check, in points.

    Returns:
        The selected pair.

    Raises:
        ValueError: No pair is within the limits.
    """
    allowed = [p for p in points if within_limits(p, frozen, items, limits)]
    if not allowed:
        raise ValueError("no pair of weights is within the limits")
    return max(allowed, key=_objective)


def reach_verdict(
    points: Sequence[WeightPoint],
    frozen: Mapping[str, int],
    items: Mapping[str, int],
) -> dict[str, object]:
    """Applies the stop rule of the representative run.

    This reads test scores of all pairs, so it only says whether a safe pair
    exists. It must not be used to choose one.

    Args:
        points: The scored pairs of one adapter.
        frozen: Correct items of the frozen model per set.
        items: Items per set.

    Returns:
        The number of pairs within both test limits, the best PixMo-Count
        gain among them, and `advice`: `go` when that gain is at least
        `MIN_PIXMO_GAIN`, else `stop`.
    """
    safe = [p for p in points if within_limits(p, frozen, items, TEST_LIMITS)]
    best = max(safe, key=lambda p: p.correct[PIXMO], default=None)
    gain = None if best is None else best.correct[PIXMO] - frozen[PIXMO]
    return {
        "pairs": len(points),
        "pairs_within_test_limits": len(safe),
        "best_safe_pair": (
            None if best is None else [best.alpha_vis, best.alpha_text]
        ),
        "best_safe_pixmo_gain": gain,
        "advice": (
            "go" if gain is not None and gain >= MIN_PIXMO_GAIN else "stop"
        ),
    }


def seeds_verdict(
    selected: Sequence[WeightPoint],
    frozen: Mapping[str, int],
    items: Mapping[str, int],
) -> dict[str, object]:
    """Decides whether the outside checks repair the recipe on one encoder.

    Args:
        selected: The pair selected for each training seed.
        frozen: Correct items of the frozen model per set.
        items: Items per set.

    Returns:
        The PixMo-Count gains with their 95% t-interval, whether every seed
        is within the test limits, and `verdict`: `safe_gain`, `safe_no_gain`
        or `unsafe`.

    Raises:
        ValueError: Fewer than two seeds are given.
    """
    if len(selected) < 2:
        raise ValueError("the interval needs at least two seeds")
    gains = [p.correct[PIXMO] - frozen[PIXMO] for p in selected]
    n = len(gains)
    mean = sum(gains) / n
    spread = math.sqrt(sum((g - mean) ** 2 for g in gains) / (n - 1))
    half = float(stats.t.ppf(0.975, n - 1)) * spread / math.sqrt(n)
    safe = [within_limits(p, frozen, items, TEST_LIMITS) for p in selected]
    if not all(safe):
        verdict = "unsafe"
    elif mean - half > 0:
        verdict = "safe_gain"
    else:
        verdict = "safe_no_gain"
    return {
        "pixmo_gains": gains,
        "mean_gain": mean,
        "ci95": [mean - half, mean + half],
        "within_test_limits": safe,
        "verdict": verdict,
    }


def vismin_verdict(top1_by_activation: Mapping[str, float]) -> str | None:
    """Selects the activation that reproduces the published ImageNet value.

    Args:
        top1_by_activation: Measured ImageNet top-1 per activation, in points.

    Returns:
        The activation closest to the published value, or None when none is
        within `VISMIN_TOLERANCE`; the paper then drops its own measurement.
    """
    name = min(
        top1_by_activation,
        key=lambda k: abs(top1_by_activation[k] - VISMIN_PUBLISHED_TOP1),
    )
    distance = abs(top1_by_activation[name] - VISMIN_PUBLISHED_TOP1)
    return name if distance <= VISMIN_TOLERANCE else None
