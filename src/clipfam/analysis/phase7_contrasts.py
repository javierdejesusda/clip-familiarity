"""Contrasts between Phase 7 arms, computed from stored results.

Run with `python -m clipfam.analysis.phase7_contrasts`. It writes
`results/phase7-recheck/contrasts.json`:

  - `towers`: image adapters only against text adapters only, paired by seed.
  - `offset_interaction`: what number offsets recover for the natural-count
    arm minus what they recover for the balanced arm.
  - `balance_unscaled`: the balance ablation at step 400 without weights.
  - `without_image`: TallyQA-VG scores under the mean image vector and under
    the image of another item, for the tuned arms of every encoder.
  - `gain_seeds_and_items`: the main gains with a bootstrap over seeds and
    items. It needs the Stage 7C cosines, kept outside version control.

All of these analyses are post hoc.
"""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import json
import pathlib
from typing import Any

import numpy as np
from scipy import stats

from clipfam.analysis import phase7_paper_checks as checks
from clipfam.analysis import phase7_recheck as recheck

OFFSET_KEYS = {
    "cross_validated": "with_cv_offsets",
    "development": "with_dev_offsets",
}
BENCHMARK_KEYS = {"T2": "t2", "PixMo-Count": "pixmo_count"}
STAGE7E_BASE = {
    "l14-core": "l14-openai",
    "l14-nat": "l14-openai",
    "l14-norep": "l14-openai",
    "dfn-core": "dfn-l14-dfn2b",
}


def welch(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """Compares two arms with different runs per seed.

    Args:
        first: One value per seed of the first arm.
        second: One value per seed of the second arm.

    Returns:
        The difference of the means, its 95% Welch interval, and the p-value.
    """
    test = stats.ttest_ind(first, second, equal_var=False)
    interval = test.confidence_interval(0.95)
    return {
        "difference": float(np.mean(first) - np.mean(second)),
        "ci95": [float(interval.low), float(interval.high)],
        "p": float(test.pvalue),
    }


def paired(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """Compares two readings of the same runs.

    Args:
        first: One value per seed.
        second: One value per seed, in the same order.

    Returns:
        The differences per seed, their mean, and its 95% t-interval.
    """
    result = checks.mean_interval(
        [float(a) - float(b) for a, b in zip(first, second, strict=True)]
    )
    return {
        "per_seed": result["per_seed"],
        "difference": result["mean"],
        "ci95": result["ci95"],
    }


def offset_interaction(
    raw_first: Sequence[float],
    offset_first: Sequence[float],
    raw_second: Sequence[float],
    offset_second: Sequence[float],
) -> dict[str, Any]:
    """Tests whether offsets recover more for one arm than for the other.

    Args:
        raw_first: Correct items per seed of the first arm.
        offset_first: The same with number offsets.
        raw_second: Correct items per seed of the second arm.
        offset_second: The same with number offsets.

    Returns:
        The recovered items of both arms and their Welch comparison.
    """
    first = [
        float(o) - float(r)
        for o, r in zip(offset_first, raw_first, strict=True)
    ]
    second = [
        float(o) - float(r)
        for o, r in zip(offset_second, raw_second, strict=True)
    ]
    return {
        "recovered_first": first,
        "recovered_second": second,
        **welch(first, second),
    }


def kept_without_image(
    arm: Mapping[str, float], base: Mapping[str, float]
) -> dict[str, float]:
    """Returns the part of a gain that stays when the image is removed.

    Args:
        arm: Totals of the tuned model with the keys `seen`, `mean_image`,
            and `wrong_image`.
        base: The same totals of the frozen model.

    Returns:
        The gain with the image, and the net gain under each control.
    """
    return {
        "gain": arm["seen"] - base["seen"],
        "mean_image": arm["mean_image"] - base["mean_image"],
        "wrong_image": arm["wrong_image"] - base["wrong_image"],
    }


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tallyqa(stage: pathlib.Path, model: str) -> dict[str, float]:
    blind = _load(stage / "controls" / f"{model}.json")["image_blind"]["T4"]
    return {
        "seen": blind["seen_correct"],
        "mean_image": blind["mean_image_correct"],
        "wrong_image": blind["shuffle_mean_correct"],
        "items": blind["items"],
        "threshold": blind["threshold"],
    }


def _without_image(results: pathlib.Path) -> dict[str, Any]:
    stage7c, stage7e = results / "phase7-stage7c", results / "phase7-stage7e"
    groups = [
        (stage7c, arm, recheck.BASE, names)
        for arm, names in checks.ARMS.items()
    ] + [
        (stage7e, arm, STAGE7E_BASE[arm], names)
        for arm, names in checks.STAGE7E.items()
    ]
    record: dict[str, Any] = {}
    for stage, arm, base_name, names in groups:
        base = _tallyqa(stage, base_name)
        totals = [_tallyqa(stage, name) for name in names]
        record[arm] = {
            "frozen": base,
            "per_seed": totals,
            "kept": [kept_without_image(t, base) for t in totals],
        }
    return record


def run_tracked(results: pathlib.Path) -> dict[str, Any]:
    """Computes the contrasts that need tracked files only.

    Args:
        results: The repository's `results` directory.

    Returns:
        The record without `gain_seeds_and_items`.
    """
    siglip = _load(results / "phase7-stage7c" / "controls.json")["models"]
    other = _load(results / "phase7-stage7e" / "controls.json")["models"]
    towers: dict[str, Any] = {}
    for arm, names, models in (
        ("core", checks.ARMS["core"], siglip),
        *((arm, names, other) for arm, names in checks.STAGE7E.items()),
    ):
        towers[arm] = {
            benchmark: paired(
                [models[m][key]["vision_only"] for m in names],
                [models[m][key]["text_only"] for m in names],
            )
            for benchmark, key in BENCHMARK_KEYS.items()
        }

    natural, balanced = checks.STAGE7E["l14-nat"], checks.STAGE7E["l14-core"]

    def raw(names: Sequence[str], key: str) -> list[float]:
        if key == "t2":
            return [other[m]["t2"]["correct"] for m in names]
        return [
            other[m]["pixmo_count"]["primary_metrics"]["correct"] for m in names
        ]

    def offset(names: Sequence[str], key: str, kind: str) -> list[float]:
        return [other[m][key][OFFSET_KEYS[kind]] for m in names]

    return {
        "post_hoc": True,
        "towers": towers,
        "offset_interaction": {
            benchmark: {
                kind: offset_interaction(
                    raw(natural, key),
                    offset(natural, key, kind),
                    raw(balanced, key),
                    offset(balanced, key, kind),
                )
                for kind in OFFSET_KEYS
            }
            for benchmark, key in BENCHMARK_KEYS.items()
        },
        "balance_unscaled": {
            benchmark: welch(
                [other[m][key]["step400"] for m in balanced],
                [other[m][key]["step400"] for m in natural],
            )
            for benchmark, key in BENCHMARK_KEYS.items()
        },
        "without_image": _without_image(results),
    }


def _gains(results: pathlib.Path) -> dict[str, Any]:
    stage7c, stage7e = results / "phase7-stage7c", results / "phase7-stage7e"
    removed = _load(stage7c / "pixmo-overlap.json")["removed_image_sha256"]

    def correct(model: str, benchmark: str) -> checks.FloatArray:
        predicted, truth, _ = checks._predictions(
            stage7c, model, benchmark, removed
        )
        return np.asarray(predicted == truth, dtype=np.float64)

    def stored(path: pathlib.Path) -> checks.FloatArray:
        record = _load(path)["scores"]["t2"]
        _, truth, _ = checks._predictions(stage7c, recheck.BASE, "T2", removed)
        return recheck._t2_correct(record, truth)

    return {
        "siglip2": {
            benchmark: recheck.seed_item_interval(
                [correct(m, benchmark) for m in checks.ARMS["core"]],
                correct(recheck.BASE, benchmark),
            )
            for benchmark in recheck.BENCHMARKS
        },
        "l14": {
            "T2": recheck.seed_item_interval(
                [
                    stored(stage7e / "arms" / m / "eval_merged.json")
                    for m in checks.STAGE7E["l14-core"]
                ],
                stored(stage7e / "base" / "l14-openai.json"),
            )
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the record.

    Args:
        argv: Command-line arguments, `sys.argv[1:]` when None.

    Returns:
        Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=pathlib.Path, default=pathlib.Path("results")
    )
    args = parser.parse_args(argv)
    record = run_tracked(args.results)
    record["gain_seeds_and_items"] = _gains(args.results)
    out = args.results / "phase7-recheck" / "contrasts.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
