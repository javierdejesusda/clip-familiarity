"""The pre-launch decision rules of Phase 7 Stage 7C.

Stage 7C is post hoc: it was planned after the Stage 6C verdict and the Stage
7B ablations, and it changes none of them. Its rules are fixed here before its
first run. The training seed is the unit of every claim about a recipe. The
primary claim is one test, the CountBench-491 (T2) gain of the standard-LoRA
recipe over the frozen base. The two comparisons between recipes are
secondary and share a Holm correction. Every result has a JSON-ready form.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from typing import Any

import numpy as np
from scipy import stats

ALPHA = 0.05
SEEDS = (1, 2, 3)
"""New training seeds. Seed 0 suggested the claim, so it is left out."""
BASE_T2_CORRECT = 407
"""T2 items of 491 that frozen `siglip2-gopt-384` gets right."""
BASE_T4_CORRECT = 118
"""T4 items of 450 that frozen `siglip2-gopt-384` gets right."""
CASP_T2_CORRECT = (438, 435, 444)
"""T2 items of the three committed CASP seeds."""
CASP_T4_CORRECT = (152, 150, 157)
BASE_IN10K_PCT = 85.46
BASE_IN50K_PCT = 84.976
BASE_FLICKR_PCT = 84.08
MAX_IMAGENET_DROP = 1.0
MAX_FLICKR_DROP = 2.0
EQUIVALENCE_MARGIN_ITEMS = 10
"""Two recipes tie on T2 when the 90% interval lies within this margin."""
CALIBRATION_MARGIN_ITEMS = 10
"""Base plus number offsets this close to the recipe explains its gain."""
CHANCE = 1.0 / 9.0
TEXT_PRIOR_SHARE = 0.5
"""Share of the T4 gain that an image-blind score may reproduce."""
_TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class SeedResult:
    """Endpoints of one training seed that the gain rule reads.

    Attributes:
        t2_correct: Correct T2 items of 491.
        in10k_pct: ImageNet-1k top-1 on the 10,000-image subset, in percent.
        flickr_pct: Flickr30k 1k text-to-image R@1, in percent.
    """

    t2_correct: int
    in10k_pct: float
    flickr_pct: float


def _check_seeds(values: Sequence[Any]) -> None:
    if len(values) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seeds, got {len(values)}")


def _one_sample_interval(
    values: Sequence[float], reference: float
) -> tuple[float, float, float]:
    """Mean difference to a fixed reference with its two-sided 95% interval."""
    data = np.asarray(values, dtype=float)
    diff = float(data.mean()) - reference
    half = float(
        stats.t.ppf(1 - ALPHA / 2, data.size - 1)
        * data.std(ddof=1)
        / math.sqrt(data.size)
    )
    return diff, diff - half, diff + half


def decide_gain(
    results: Sequence[SeedResult], *, seed1_in50k_pct: float
) -> dict[str, Any]:
    """Decides the primary claim: a T2 gain over the base within the caps.

    Args:
        results: One result per seed in `SEEDS`, in that order.
        seed1_in50k_pct: Full ImageNet-1k top-1 of seed 1, in percent.

    Returns:
        The mean gain in items, its 95% interval, the cap checks, and the
        verdict: `gain_within_caps`, `gain_breaks_cap` or `no_gain_shown`.

    Raises:
        ValueError: The number of results is not the registered one.
    """
    _check_seeds(results)
    mean, low, high = _one_sample_interval(
        [r.t2_correct for r in results], BASE_T2_CORRECT
    )
    imagenet_cap = MAX_IMAGENET_DROP + _TOLERANCE
    caps = {
        "in10k": all(
            BASE_IN10K_PCT - r.in10k_pct <= imagenet_cap for r in results
        ),
        "in50k": BASE_IN50K_PCT - seed1_in50k_pct <= imagenet_cap,
        "flickr": all(
            BASE_FLICKR_PCT - r.flickr_pct <= MAX_FLICKR_DROP + _TOLERANCE
            for r in results
        ),
    }
    if low <= 0:
        verdict = "no_gain_shown"
    elif all(caps.values()):
        verdict = "gain_within_caps"
    else:
        verdict = "gain_breaks_cap"
    return {
        "mean_gain_items": mean,
        "ci95_items": [low, high],
        "caps": caps,
        "verdict": verdict,
    }


def welch_p(first: Sequence[float], second: Sequence[float]) -> float:
    """Two-sided Welch p-value between the seeds of two recipes.

    Args:
        first: Correct T2 items per seed of one recipe.
        second: Correct T2 items per seed of the other recipe.

    Returns:
        The p-value, or 1 or 0 when neither recipe varies across seeds.
    """
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.std() == 0 and b.std() == 0:
        return 1.0 if a.mean() == b.mean() else 0.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def _welch_interval(
    first: Sequence[float], second: Sequence[float], level: float
) -> list[float]:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    diff = float(a.mean() - b.mean())
    if a.std() == 0 and b.std() == 0:
        return [diff, diff]
    interval = stats.ttest_ind(a, b, equal_var=False).confidence_interval(level)
    return [float(interval.low), float(interval.high)]


def holm(p_values: Sequence[float]) -> list[float]:
    """Returns Holm-adjusted p-values in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        scaled = (len(p_values) - rank) * p_values[index]
        running = min(1.0, max(running, scaled))
        adjusted[index] = running
    return adjusted


def compare_recipes(
    first: Sequence[int], second: Sequence[int], *, p_holm: float
) -> dict[str, Any]:
    """Compares two recipes on T2 with the seed as the unit.

    Args:
        first: Correct T2 items per seed of the first recipe.
        second: Correct T2 items per seed of the second recipe.
        p_holm: Welch p-value after the Holm correction over both secondary
            comparisons.

    Returns:
        The mean difference (first minus second), its 95% and 90% intervals,
        both p-values, and the verdict: `first_better`, `second_better`,
        `equivalent` or `unresolved`. A significant difference is reported
        as such even when it is smaller than the equivalence margin.
    """
    diff = float(np.mean(first) - np.mean(second))
    ci90 = _welch_interval(first, second, 0.90)
    if p_holm <= ALPHA and diff != 0:
        verdict = "first_better" if diff > 0 else "second_better"
    elif (
        ci90[0] > -EQUIVALENCE_MARGIN_ITEMS
        and ci90[1] < EQUIVALENCE_MARGIN_ITEMS
    ):
        verdict = "equivalent"
    else:
        verdict = "unresolved"
    return {
        "mean_difference_items": diff,
        "ci95_items": _welch_interval(first, second, 0.95),
        "ci90_items": ci90,
        "p_welch": welch_p(first, second),
        "p_holm": p_holm,
        "verdict": verdict,
    }


def decide_calibration(
    base_offset_t2: int, recipe_t2: Sequence[int]
) -> dict[str, Any]:
    """Decides whether number offsets on the frozen base explain the T2 gain.

    Args:
        base_offset_t2: T2 items the base gets right after nine per-number
            offsets, fitted on the natural Dev items, are added.
        recipe_t2: Correct T2 items per seed of the standard-LoRA recipe.

    Returns:
        The share of the mean gain that the offsets reproduce and the verdict:
        `gain_is_calibration` or `gain_exceeds_calibration`.

    Raises:
        ValueError: The number of seeds is not the registered one.
    """
    _check_seeds(recipe_t2)
    mean = float(np.mean(recipe_t2))
    gain = mean - BASE_T2_CORRECT
    close = base_offset_t2 >= mean - CALIBRATION_MARGIN_ITEMS
    return {
        "base_offset_t2": base_offset_t2,
        "recipe_mean_t2": mean,
        "share_explained": (
            (base_offset_t2 - BASE_T2_CORRECT) / gain if gain > 0 else None
        ),
        "verdict": (
            "gain_is_calibration" if close else "gain_exceeds_calibration"
        ),
    }


def blind_threshold(items: int) -> int:
    """Smallest correct count whose exact one-sided p against chance is < 0.05.

    Args:
        items: Number of 9-way items.

    Returns:
        The correct count from which an image-blind score shows a text prior.
    """
    return int(stats.binom.ppf(1 - ALPHA, items, CHANCE)) + 1


def has_text_prior(blind_correct: int, items: int) -> bool:
    """Returns whether an image-blind score beats chance on `items` items."""
    return blind_correct >= blind_threshold(items)


def decide_t4_headline(
    *, blind_base: int, blind_model: int, seen_base: int, seen_model: int
) -> dict[str, Any]:
    """Decides whether the T4 gain may stay in the abstract.

    Args:
        blind_base: Correct T4 items of the base under the mean image.
        blind_model: Correct T4 items of the adapted model, mean image.
        seen_base: Correct T4 items of the base with the real images.
        seen_model: Correct T4 items of the adapted model, real images.

    Returns:
        Both gains and the verdict: `t4_stays` or `t4_leaves_abstract`, the
        latter when the image-blind gain reaches half of the real one.
    """
    gain = seen_model - seen_base
    blind_gain = blind_model - blind_base
    stays = gain > 0 and blind_gain < TEXT_PRIOR_SHARE * gain
    return {
        "gain_items": gain,
        "blind_gain_items": blind_gain,
        "verdict": "t4_stays" if stays else "t4_leaves_abstract",
    }


def decide_templates(
    gain_intervals: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Decides whether an ordering gain survives unseen caption wordings.

    Args:
        gain_intervals: Paired-bootstrap 95% interval of the within-category
            Spearman gain over the base, per unseen template.

    Returns:
        The failing templates and the verdict: `robust` when every lower end
        is above 0, else `template_dependent`.

    Raises:
        ValueError: There is no template to judge.
    """
    if not gain_intervals:
        raise ValueError("no unseen template to judge")
    failing = [name for name, ci in gain_intervals.items() if ci[0] <= 0]
    return {
        "failing": failing,
        "verdict": "template_dependent" if failing else "robust",
    }


def decide_outside_set(
    base_correct: int, recipe_correct: Sequence[int]
) -> dict[str, Any]:
    """Decides whether the gain transfers to PixMo-Count.

    Args:
        base_correct: Correct items of the frozen base.
        recipe_correct: Correct items per seed of the standard-LoRA recipe.

    Returns:
        The mean gain, its 95% seed interval, and the verdict: `transfers` or
        `transfer_not_shown`.

    Raises:
        ValueError: The number of seeds is not the registered one.
    """
    _check_seeds(recipe_correct)
    mean, low, high = _one_sample_interval(recipe_correct, base_correct)
    return {
        "mean_gain_items": mean,
        "ci95_items": [low, high],
        "verdict": "transfers" if low > 0 else "transfer_not_shown",
    }
