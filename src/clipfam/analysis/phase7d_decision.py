"""The pre-launch decision rules of Phase 7 Stage 7D.

Stage 7D asks whether the exactly balanced counts of the standard-LoRA recipe
cause its counting gain. It trains the same recipe with seeds 1 to 3 on
batches that follow the count frequencies of the training pools. Everything
else is unchanged: the source weights, the captions, the loss, the replay
pairs, the initialization, the steps, and the weight selection.

The stage is post hoc. The three balanced seeds were scored in Stage 7C, so
they are known here; no run with natural counts exists when these rules are
committed. The primary claim is one test, the difference on CountBench-491
(T2) with the seed as the unit. The two secondary comparisons share a Holm
correction. T2 and the development items are balanced over counts, which
favours balanced training; the comparison after number offsets removes the
part that a shift of the number priors explains.

One seed runs first. The other two start only when it lies far enough from
the balanced mean for three seeds to have a fair chance to decide. This check
can only stop the stage. A claim still needs the final test, so the check
cannot raise its error rate above the 5% of that test, but it can bias the
size of a difference that passes it, and the report must say so.
"""

from collections.abc import Sequence
import dataclasses
from typing import Any

import numpy as np

from clipfam.analysis import phase7c_decision as rules_c

SEEDS = (1, 2, 3)
"""Seeds of the natural-count arms, the same as those of the balanced ones."""
BALANCED_T2_CORRECT = (434, 434, 441)
"""T2 items of 491 per balanced seed, from Stage 7C."""
BALANCED_T2_WITH_OFFSETS = (427, 427, 440)
"""The same after number offsets fitted on the natural Dev items."""
BALANCED_PIXMO_CORRECT = (567, 593, 587)
"""PixMo-Count items of 962 per balanced seed, primary wording."""
MIN_T2_GAP_ITEMS = 12
"""Seed 1 must be this far from the balanced mean on T2 to go on.

With a seed SD of 6 items, three seeds then reach p < 0.05 about 6 times in
10; three against three seeds find differences of about 12 to 14 items.
"""
MIN_PIXMO_GAP_ITEMS = 40
"""The same on PixMo-Count, for a seed SD of 20 items."""

_VERDICTS = {
    "first_better": "balance_helps",
    "second_better": "balance_hurts",
    "equivalent": "equivalent",
    "unresolved": "unresolved",
}


@dataclasses.dataclass(frozen=True)
class NaturalSeed:
    """Endpoints of one natural-count seed that the rules read.

    Attributes:
        t2_correct: Correct T2 items of 491.
        t2_with_offsets: The same after number offsets fitted on Dev items.
        pixmo_correct: Correct PixMo-Count items of 962, primary wording.
        in10k_pct: ImageNet-1k top-1 on the 10,000-image subset, in percent.
        flickr_pct: Flickr30k 1k text-to-image R@1, in percent.
    """

    t2_correct: int
    t2_with_offsets: int
    pixmo_correct: int
    in10k_pct: float
    flickr_pct: float


def check_first_seed(*, t2_correct: int, pixmo_correct: int) -> dict[str, Any]:
    """Decides whether seeds 2 and 3 start after seed 1.

    Args:
        t2_correct: Correct T2 items of natural-count seed 1.
        pixmo_correct: Its correct PixMo-Count items, primary wording.

    Returns:
        Both gaps (balanced mean minus seed 1), the limits, and `go_on`, True
        when either gap reaches its limit in either direction.
    """
    t2_gap = float(np.mean(BALANCED_T2_CORRECT)) - t2_correct
    pixmo_gap = float(np.mean(BALANCED_PIXMO_CORRECT)) - pixmo_correct
    return {
        "t2_gap_items": t2_gap,
        "pixmo_gap_items": pixmo_gap,
        "min_t2_gap_items": MIN_T2_GAP_ITEMS,
        "min_pixmo_gap_items": MIN_PIXMO_GAP_ITEMS,
        "go_on": (
            abs(t2_gap) >= MIN_T2_GAP_ITEMS
            or abs(pixmo_gap) >= MIN_PIXMO_GAP_ITEMS
        ),
    }


def _compare(
    balanced: Sequence[int], natural: Sequence[int], *, p_holm: float
) -> dict[str, Any]:
    result = rules_c.compare_recipes(balanced, natural, p_holm=p_holm)
    return {**result, "verdict": _VERDICTS[result["verdict"]]}


def decide_balance(natural: Sequence[NaturalSeed]) -> dict[str, Any]:
    """Compares the balanced recipe with its natural-count twin.

    Args:
        natural: One result per seed in `SEEDS`, in that order.

    Returns:
        The primary T2 comparison, the two secondary ones (T2 with number
        offsets and PixMo-Count), each as balanced minus natural with a
        verdict: `balance_helps`, `balance_hurts`, `equivalent` or
        `unresolved`. The equivalence margin is defined on T2 only, so
        PixMo-Count is never `equivalent`. `share_of_gain` is the part of the
        mean T2 gain over the frozen base that the natural-count recipe
        lacks, None unless balance helps. `natural_caps` says whether every
        natural seed keeps the two retention caps.

    Raises:
        ValueError: The number of seeds is not the registered one.
    """
    if len(natural) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seeds, got {len(natural)}")
    t2 = [seed.t2_correct for seed in natural]
    offsets = [seed.t2_with_offsets for seed in natural]
    pixmo = [seed.pixmo_correct for seed in natural]
    primary = _compare(
        BALANCED_T2_CORRECT, t2, p_holm=rules_c.welch_p(BALANCED_T2_CORRECT, t2)
    )
    p_offsets, p_pixmo = rules_c.holm(
        [
            rules_c.welch_p(BALANCED_T2_WITH_OFFSETS, offsets),
            rules_c.welch_p(BALANCED_PIXMO_CORRECT, pixmo),
        ]
    )
    outside = _compare(BALANCED_PIXMO_CORRECT, pixmo, p_holm=p_pixmo)
    if outside["verdict"] == "equivalent":
        outside["verdict"] = "unresolved"
    gain = float(np.mean(BALANCED_T2_CORRECT)) - rules_c.BASE_T2_CORRECT
    helps = primary["verdict"] == "balance_helps"
    return {
        "primary": primary,
        "with_offsets": _compare(
            BALANCED_T2_WITH_OFFSETS, offsets, p_holm=p_offsets
        ),
        "pixmo_count": outside,
        "share_of_gain": (
            primary["mean_difference_items"] / gain if helps else None
        ),
        "natural_caps": {
            "in10k": all(
                rules_c.BASE_IN10K_PCT - seed.in10k_pct
                <= rules_c.MAX_IMAGENET_DROP + 1e-9
                for seed in natural
            ),
            "flickr": all(
                rules_c.BASE_FLICKR_PCT - seed.flickr_pct
                <= rules_c.MAX_FLICKR_DROP + 1e-9
                for seed in natural
            ),
        },
    }
