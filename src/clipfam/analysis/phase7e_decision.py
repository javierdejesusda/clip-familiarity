"""The pre-launch decision rules of Phase 7 Stage 7E.

Stage 7E is post hoc: it was planned after Stage 7C to test whether the
400-step standard-LoRA core recipe (9-way count cross-entropy, balanced count
batches, CC3M InfoNCE replay, and Dev WiSE-FT selection) transfers from
SigLIP 2 (1.9B) to standard single-vector CLIP ViT-L/14 (428M, native
`open_clip.CLIP`), and to ablate balanced counts and replay where the frozen
base sits well below ceiling (`l14-openai`: 155/491 on CountBench-491).

These rules were first committed at `6b1e709` before any Stage 7E training
or evaluation code existed and amended pre-launch before any GPU run. The
training seed is the unit of every claim about a recipe. One
representative seed (`p7e-l14-core-seed1` on `l14-openai`) runs first inside
the approved 85-unit Colab L4 budget; follow-on arms start only if seed 1
strictly exceeds the public VisMin ViT-L/14 fine-tune (201/491 on T2) and
keeps all three retention caps (ImageNet-1k 10k, ImageNet-1k 50k, and
Flickr30k 1k T2I R@1). Every result has a JSON-ready form.
"""

from collections.abc import Sequence
import dataclasses
import math
from typing import Any

import numpy as np
from scipy import stats

from clipfam.analysis import phase7c_decision as rules_c

ALPHA = rules_c.ALPHA
SEEDS = rules_c.SEEDS
"""Three training seeds per arm."""
L14_OPENAI = "l14-openai"
"""Primary Stage 7E backbone (OpenAI CLIP ViT-L/14, 428M)."""
DFN_L14 = "dfn-l14-dfn2b"
"""Second non-LAION-400M ViT-L/14 lineage (Apple DFN-2B)."""
L14_OPENAI_BASE_T2_CORRECT = 155
"""Committed Phase 5A CountBench-491 count of frozen `l14-openai`."""
DFN_L14_BASE_T2_CORRECT = 309
"""Committed Phase 5A CountBench-491 count of frozen `dfn-l14-dfn2b`."""
VISMIN_L14_T2_CORRECT = 201
"""Committed Phase 5A CountBench-491 count of public `vismin-l14`."""
T2_ITEMS = 491
PIXMO_ITEMS = 962
MAX_IMAGENET_DROP = rules_c.MAX_IMAGENET_DROP
"""Maximum allowed ImageNet-1k top-1 drop (percentage points)."""
MAX_FLICKR_DROP = rules_c.MAX_FLICKR_DROP
"""Maximum allowed Flickr30k 1k T2I R@1 drop (percentage points)."""
EQUIVALENCE_MARGIN_ITEMS = rules_c.EQUIVALENCE_MARGIN_ITEMS
"""Two recipes tie on T2 when the 90% interval lies within this margin."""
CALIBRATION_MARGIN_ITEMS = rules_c.CALIBRATION_MARGIN_ITEMS
"""Base plus number offsets this close to the recipe explains its gain."""
APPROVED_BUDGET_UNITS = 85.0
"""Approved Colab compute-unit cap for all Stage 7E runs combined."""
_TOLERANCE = 1e-9

_BALANCE_VERDICTS = {
    "first_better": "balance_helps",
    "second_better": "balance_hurts",
    "equivalent": "equivalent",
    "unresolved": "unresolved",
}
_REPLAY_COUNT_VERDICTS = {
    "first_better": "replay_helps_counting",
    "second_better": "replay_hurts_counting",
    "equivalent": "equivalent",
    "unresolved": "unresolved",
}


@dataclasses.dataclass(frozen=True)
class BaseAnchors:
    """Measured frozen-base anchors of one ViT-L/14 backbone.

    Attributes:
        base_name: Registry name of the frozen backbone.
        t2_correct: Correct CountBench-491 items of the frozen base.
        in10k_pct: Frozen ImageNet-1k top-1 on the 10,000-image subset (%).
        in50k_pct: Frozen ImageNet-1k top-1 on the full 50,000-image val (%).
        flickr_pct: Frozen Flickr30k 1k text-to-image R@1 (%).
        pixmo_correct: Frozen PixMo-Count primary-wording items of 962.
        t4_correct: Frozen sealed TallyQA-VG items of 450, if recorded.
    """

    base_name: str
    t2_correct: int
    in10k_pct: float
    in50k_pct: float
    flickr_pct: float
    pixmo_correct: int
    t4_correct: int | None = None


@dataclasses.dataclass(frozen=True)
class SeedEndpoints:
    """Endpoints of one Stage 7E training seed used by gain and ablations.

    Attributes:
        t2_correct: Correct CountBench-491 items of 491.
        t2_with_dev_offsets: T2 correct after nine Dev-fitted number offsets.
        t2_with_cv_offsets: T2 correct after 10-fold CV number offsets.
        pixmo_correct: PixMo-Count items of 962, primary wording.
        pixmo_with_cv_offsets: PixMo-Count primary-wording items after 10-fold
            CV number offsets.
        in10k_pct: ImageNet-1k top-1 on the 10,000-image subset (%).
        flickr_pct: Flickr30k 1k text-to-image R@1 (%).
    """

    t2_correct: int
    t2_with_dev_offsets: int
    t2_with_cv_offsets: int
    pixmo_correct: int
    pixmo_with_cv_offsets: int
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
        stats.t.ppf(1.0 - ALPHA / 2.0, data.size - 1)
        * data.std(ddof=1)
        / math.sqrt(data.size)
    )
    return diff, diff - half, diff + half


def _welch_float_interval(
    first: Sequence[float], second: Sequence[float], level: float
) -> list[float]:
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    diff = float(a.mean() - b.mean())
    if a.std() == 0.0 and b.std() == 0.0:
        return [diff, diff]
    interval = stats.ttest_ind(a, b, equal_var=False).confidence_interval(level)
    return [float(interval.low), float(interval.high)]


def _caps_for_seeds(
    results: Sequence[SeedEndpoints],
    *,
    base: BaseAnchors,
    seed1_in50k_pct: float | None = None,
) -> dict[str, bool]:
    in_cap = MAX_IMAGENET_DROP + _TOLERANCE
    fl_cap = MAX_FLICKR_DROP + _TOLERANCE
    caps = {
        "in10k": all(base.in10k_pct - r.in10k_pct <= in_cap for r in results),
        "flickr": all(
            base.flickr_pct - r.flickr_pct <= fl_cap for r in results
        ),
    }
    if seed1_in50k_pct is not None:
        caps["in50k"] = base.in50k_pct - seed1_in50k_pct <= in_cap
    return caps


def check_seed1_gate(
    seed1: SeedEndpoints,
    *,
    base: BaseAnchors,
    seed1_in50k_pct: float,
    min_t2_exclusive: int = VISMIN_L14_T2_CORRECT,
) -> dict[str, Any]:
    """Decides whether follow-on Stage 7E arms launch after seed 1.

    Seed 1 on `l14-openai` must strictly beat the public VisMin ViT-L/14
    fine-tune (201/491 on T2) and satisfy all three retention caps.

    Args:
        seed1: Measured endpoints of `p7e-l14-core-seed1`.
        base: Measured frozen-base anchors of `l14-openai`.
        seed1_in50k_pct: Full 50k ImageNet-1k top-1 of seed 1 (%).
        min_t2_exclusive: T2 correct threshold that seed 1 must strictly
            exceed (default 201, public `vismin-l14`).

    Returns:
        Gate metrics, per-cap booleans, failure reasons, `go_on`, and
        `advice` (`go` or `stop`).
    """
    caps = _caps_for_seeds([seed1], base=base, seed1_in50k_pct=seed1_in50k_pct)
    beats_threshold = seed1.t2_correct > min_t2_exclusive
    reasons: list[str] = []
    if not beats_threshold:
        reasons.append("t2_not_above_threshold")
    for cap_name in ("in10k", "in50k", "flickr"):
        if not caps[cap_name]:
            reasons.append(f"{cap_name}_cap_broken")
    go_on = beats_threshold and all(caps.values())
    return {
        "base_name": base.base_name,
        "seed1_t2_correct": seed1.t2_correct,
        "base_t2_correct": base.t2_correct,
        "min_t2_exclusive": min_t2_exclusive,
        "t2_gain_over_base": seed1.t2_correct - base.t2_correct,
        "t2_margin_over_threshold": seed1.t2_correct - min_t2_exclusive,
        "beats_threshold": beats_threshold,
        "caps": caps,
        "reasons": reasons,
        "go_on": go_on,
        "advice": "go" if go_on else "stop",
    }


def decide_transfer_gain(
    results: Sequence[SeedEndpoints],
    *,
    base: BaseAnchors,
    seed1_in50k_pct: float,
    comparator_t2_correct: int | None = None,
) -> dict[str, Any]:
    """Decides whether the core recipe transfers to a ViT-L/14 backbone.

    Args:
        results: One `SeedEndpoints` per seed in `SEEDS`, in order.
        base: Measured frozen-base anchors of that backbone.
        seed1_in50k_pct: Full 50k ImageNet-1k top-1 of seed 1 (%).
        comparator_t2_correct: Optional fixed T2 comparator (e.g., 201 for
            `vismin-l14` on `l14-openai`) for a descriptive one-sample 95%
            interval.

    Returns:
        Mean T2 gain over `base`, 95% seed interval, cap checks, optional
        comparator interval, and verdict: `gain_within_caps`,
        `gain_breaks_cap`, or `no_gain_shown`.

    Raises:
        ValueError: The number of results is not three.
    """
    _check_seeds(results)
    t2_scores = [r.t2_correct for r in results]
    mean, low, high = _one_sample_interval(t2_scores, base.t2_correct)
    caps = _caps_for_seeds(results, base=base, seed1_in50k_pct=seed1_in50k_pct)
    if low <= 0.0:
        verdict = "no_gain_shown"
    elif all(caps.values()):
        verdict = "gain_within_caps"
    else:
        verdict = "gain_breaks_cap"
    out: dict[str, Any] = {
        "base_name": base.base_name,
        "base_t2_correct": base.t2_correct,
        "mean_t2_correct": float(np.mean(t2_scores)),
        "mean_gain_items": mean,
        "ci95_items": [low, high],
        "caps": caps,
        "verdict": verdict,
    }
    if comparator_t2_correct is not None:
        c_mean, c_low, c_high = _one_sample_interval(
            t2_scores, comparator_t2_correct
        )
        out["vs_comparator"] = {
            "comparator_t2_correct": comparator_t2_correct,
            "mean_margin_items": c_mean,
            "ci95_items": [c_low, c_high],
            "beats_comparator": c_low > 0.0,
        }
    return out


def decide_calibration(
    base_offset_t2: int,
    recipe_t2: Sequence[int],
    *,
    base_t2_correct: int,
) -> dict[str, Any]:
    """Decides whether number offsets on the frozen base explain the T2 gain.

    Offsets explain the gain (`gain_is_calibration`) only when they strictly
    improve T2 above `base_t2_correct` and reach within
    `CALIBRATION_MARGIN_ITEMS` of the recipe mean.

    Args:
        base_offset_t2: T2 items the base gets right after nine per-number
            offsets are added.
        recipe_t2: Correct T2 items per seed of the adapted recipe.
        base_t2_correct: Frozen base T2 correct count without offsets.

    Returns:
        Share of the mean gain reproduced by offsets and verdict:
        `gain_is_calibration`, `gain_exceeds_calibration`, or `no_gain`.

    Raises:
        ValueError: The number of seeds is not three.
    """
    _check_seeds(recipe_t2)
    mean = float(np.mean(recipe_t2))
    gain = mean - base_t2_correct
    if gain <= 0.0:
        verdict = "no_gain"
        share: float | None = None
    else:
        close = (
            base_offset_t2 > base_t2_correct
            and base_offset_t2 >= mean - CALIBRATION_MARGIN_ITEMS
        )
        verdict = "gain_is_calibration" if close else "gain_exceeds_calibration"
        share = (base_offset_t2 - base_t2_correct) / gain
    return {
        "base_t2_correct": base_t2_correct,
        "base_offset_t2": base_offset_t2,
        "recipe_mean_t2": mean,
        "share_explained": share,
        "verdict": verdict,
    }


def _compare_labeled(
    first: Sequence[int],
    second: Sequence[int],
    *,
    p_holm: float,
    labels: dict[str, str],
    allow_equivalence: bool,
) -> dict[str, Any]:
    result = rules_c.compare_recipes(first, second, p_holm=p_holm)
    verdict = labels[result["verdict"]]
    if not allow_equivalence and verdict == "equivalent":
        verdict = "unresolved"
    return {**result, "verdict": verdict}


def decide_balance_ablation(
    core: Sequence[SeedEndpoints],
    natural: Sequence[SeedEndpoints],
    *,
    base: BaseAnchors,
) -> dict[str, Any]:
    """Compares balanced counts (`core`) against natural counts (`nat`).

    Co-primary pair (Holm-2): raw T2 and 10-fold CV offset-corrected T2. A
    claim that balance helps beyond label shift requires both co-primary tests
    to favor `core`. Secondary family (Holm-3): Dev-offset T2, raw
    PixMo-Count, and 10-fold CV offset-corrected PixMo-Count.

    Args:
        core: Three seeds of the balanced core recipe on `base`.
        natural: Three seeds of the natural-count ablation on `base`.
        base: Measured frozen-base anchors.

    Returns:
        Co-primary tests, secondary tests, natural-arm cap checks, share of
        mean T2 gain lost without balance, and overall `verdict`:
        `balance_helps_beyond_prior`, `balance_label_shift_only`,
        `balance_helps_raw_only_unresolved`, `mixed`, `balance_hurts`,
        `equivalent`, or `unresolved`.

    Raises:
        ValueError: Either arm does not have three seeds.
    """
    _check_seeds(core)
    _check_seeds(natural)

    core_t2 = [s.t2_correct for s in core]
    nat_t2 = [s.t2_correct for s in natural]
    core_t2_cv = [s.t2_with_cv_offsets for s in core]
    nat_t2_cv = [s.t2_with_cv_offsets for s in natural]

    p_t2_raw, p_t2_cv = rules_c.holm(
        [
            rules_c.welch_p(core_t2, nat_t2),
            rules_c.welch_p(core_t2_cv, nat_t2_cv),
        ]
    )
    t2_raw = _compare_labeled(
        core_t2,
        nat_t2,
        p_holm=p_t2_raw,
        labels=_BALANCE_VERDICTS,
        allow_equivalence=True,
    )
    t2_cv = _compare_labeled(
        core_t2_cv,
        nat_t2_cv,
        p_holm=p_t2_cv,
        labels=_BALANCE_VERDICTS,
        allow_equivalence=True,
    )

    core_t2_dev = [s.t2_with_dev_offsets for s in core]
    nat_t2_dev = [s.t2_with_dev_offsets for s in natural]
    core_px = [s.pixmo_correct for s in core]
    nat_px = [s.pixmo_correct for s in natural]
    core_px_cv = [s.pixmo_with_cv_offsets for s in core]
    nat_px_cv = [s.pixmo_with_cv_offsets for s in natural]

    p_dev, p_px, p_px_cv = rules_c.holm(
        [
            rules_c.welch_p(core_t2_dev, nat_t2_dev),
            rules_c.welch_p(core_px, nat_px),
            rules_c.welch_p(core_px_cv, nat_px_cv),
        ]
    )
    t2_dev = _compare_labeled(
        core_t2_dev,
        nat_t2_dev,
        p_holm=p_dev,
        labels=_BALANCE_VERDICTS,
        allow_equivalence=True,
    )
    pixmo_raw = _compare_labeled(
        core_px,
        nat_px,
        p_holm=p_px,
        labels=_BALANCE_VERDICTS,
        allow_equivalence=False,
    )
    pixmo_cv = _compare_labeled(
        core_px_cv,
        nat_px_cv,
        p_holm=p_px_cv,
        labels=_BALANCE_VERDICTS,
        allow_equivalence=False,
    )

    v_raw = t2_raw["verdict"]
    v_cv = t2_cv["verdict"]
    if v_raw == "balance_helps" and v_cv == "balance_helps":
        overall = "balance_helps_beyond_prior"
    elif v_raw == "balance_helps" and v_cv == "equivalent":
        overall = "balance_label_shift_only"
    elif v_raw == "balance_helps" and v_cv == "unresolved":
        overall = "balance_helps_raw_only_unresolved"
    elif (v_raw == "balance_helps" and v_cv == "balance_hurts") or (
        v_raw == "balance_hurts" and v_cv == "balance_helps"
    ):
        overall = "mixed"
    elif (v_raw == "balance_hurts" and v_cv != "balance_helps") or (
        v_cv == "balance_hurts" and v_raw != "balance_helps"
    ):
        overall = "balance_hurts"
    elif v_raw == "equivalent" and v_cv == "equivalent":
        overall = "equivalent"
    else:
        overall = "unresolved"

    core_gain = float(np.mean(core_t2)) - base.t2_correct
    helps_raw = v_raw == "balance_helps" and core_gain > 0.0
    return {
        "co_primary": {
            "t2_raw": t2_raw,
            "t2_with_cv_offsets": t2_cv,
        },
        "secondary": {
            "t2_with_dev_offsets": t2_dev,
            "pixmo_raw": pixmo_raw,
            "pixmo_with_cv_offsets": pixmo_cv,
        },
        "share_of_t2_gain": (
            t2_raw["mean_difference_items"] / core_gain if helps_raw else None
        ),
        "natural_caps": _caps_for_seeds(natural, base=base),
        "verdict": overall,
    }


def _compare_retention_metric(
    core_vals: Sequence[float],
    norep_vals: Sequence[float],
    *,
    p_holm: float,
) -> dict[str, Any]:
    diff = float(np.mean(core_vals) - np.mean(norep_vals))
    if p_holm <= ALPHA and diff != 0.0:
        verdict = "replay_higher" if diff > 0.0 else "replay_lower"
    else:
        verdict = "no_difference_shown"
    return {
        "mean_difference_pp": diff,
        "ci95_pp": _welch_float_interval(core_vals, norep_vals, 0.95),
        "p_welch": rules_c.welch_p(core_vals, norep_vals),
        "p_holm": p_holm,
        "verdict": verdict,
    }


def decide_replay_ablation(
    core: Sequence[SeedEndpoints],
    norep: Sequence[SeedEndpoints],
    *,
    base: BaseAnchors,
    core_seed1_in50k_pct: float | None = None,
    norep_seed1_in50k_pct: float | None = None,
) -> dict[str, Any]:
    """Compares CC3M InfoNCE replay (`core`) against no replay (`norep`).

    Retention family (Holm-2): ImageNet-1k 10k top-1 and Flickr30k 1k R@1
    (`core` minus `norep`). Counting family (Holm-2): T2 raw and PixMo-Count
    primary wording (`core` minus `norep`).

    Args:
        core: Three seeds of the core recipe with CC3M replay.
        norep: Three seeds of the no-replay ablation (`lambda_rep=0`).
        base: Measured frozen-base anchors.
        core_seed1_in50k_pct: Optional full 50k ImageNet-1k top-1 of core
            seed 1 (%).
        norep_seed1_in50k_pct: Optional full 50k ImageNet-1k top-1 of no-replay
            seed 1 (%).

    Returns:
        Retention and counting comparisons, cap verdicts for both arms, and
        overall `verdict`: `replay_protects_retention`,
        `replay_unnecessary_for_caps`, or `replay_insufficient`.

    Raises:
        ValueError: Either arm does not have three seeds.
    """
    _check_seeds(core)
    _check_seeds(norep)

    core_in10k = [s.in10k_pct for s in core]
    norep_in10k = [s.in10k_pct for s in norep]
    core_fl = [s.flickr_pct for s in core]
    norep_fl = [s.flickr_pct for s in norep]

    p_in10k, p_fl = rules_c.holm(
        [
            rules_c.welch_p(core_in10k, norep_in10k),
            rules_c.welch_p(core_fl, norep_fl),
        ]
    )
    ret_in10k = _compare_retention_metric(
        core_in10k, norep_in10k, p_holm=p_in10k
    )
    ret_fl = _compare_retention_metric(core_fl, norep_fl, p_holm=p_fl)

    core_t2 = [s.t2_correct for s in core]
    norep_t2 = [s.t2_correct for s in norep]
    core_px = [s.pixmo_correct for s in core]
    norep_px = [s.pixmo_correct for s in norep]

    p_t2, p_px = rules_c.holm(
        [
            rules_c.welch_p(core_t2, norep_t2),
            rules_c.welch_p(core_px, norep_px),
        ]
    )
    cnt_t2 = _compare_labeled(
        core_t2,
        norep_t2,
        p_holm=p_t2,
        labels=_REPLAY_COUNT_VERDICTS,
        allow_equivalence=True,
    )
    cnt_px = _compare_labeled(
        core_px,
        norep_px,
        p_holm=p_px,
        labels=_REPLAY_COUNT_VERDICTS,
        allow_equivalence=False,
    )

    core_caps = _caps_for_seeds(
        core, base=base, seed1_in50k_pct=core_seed1_in50k_pct
    )
    norep_caps = _caps_for_seeds(
        norep, base=base, seed1_in50k_pct=norep_seed1_in50k_pct
    )
    if not all(core_caps.values()):
        overall = "replay_insufficient"
    elif (
        not all(norep_caps.values())
        or ret_in10k["verdict"] == "replay_higher"
        or ret_fl["verdict"] == "replay_higher"
    ):
        overall = "replay_protects_retention"
    else:
        overall = "replay_unnecessary_for_caps"

    return {
        "retention": {
            "in10k": ret_in10k,
            "flickr": ret_fl,
        },
        "counting": {
            "t2_raw": cnt_t2,
            "pixmo_raw": cnt_px,
        },
        "core_caps": core_caps,
        "norep_caps": norep_caps,
        "verdict": overall,
    }
