"""Item-level rechecks of the Phase 7 claims from stored scores.

Run with `python -m clipfam.analysis.phase7_recheck`. It reads the saved
Stage 7C cosines (kept outside version control) and the tracked result files,
and writes `results/phase7-recheck/recheck.json`:

  - `cv_offsets`: number offsets fitted by stratified 10-fold cross-validation
    on each benchmark, averaged over ten fold seeds, for the SigLIP 2 base and
    the Stage 7C arms.
  - `vismin`: paired tests of the ViT-L/14 core seeds against VisMin.
  - `balance`: the share of the raw ViT-L/14 gain lost without count balance.
  - `scale`: rank correlation of parameter count and CountBench items over the
    35 frozen dual encoders.

Every interval resamples training seeds and test items together. All of these
analyses are post hoc.
"""

import argparse
from collections.abc import Sequence
import concurrent.futures
import json
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from clipfam.analysis import phase7c_controls as ctl

FOLDS = 10
FOLD_SEEDS = tuple(range(10))
DRAWS = 10_000
BOOTSTRAP_SEED = 0
BASE = "siglip2-gopt-384"
ARMS = {
    "core": tuple(f"p7c-std-lora-seed{s}" for s in (1, 2, 3)),
    "one_wrong_number": tuple(f"p7c-single-neg-seed{s}" for s in (1, 2, 3)),
}
AUDITS = ("phase7-audit", "phase6-audit", "phase5-step-a")
NOT_FROZEN_DUAL = frozenset(
    {"vismin-l14", "b32-laion2b-countercurate", "qwen3-vl-embedding-2b"}
)
FROZEN_ENCODERS = 35
BENCHMARKS = {"T2": ctl.READOUT, "PixMo-Count": ctl.PRIMARY_TEMPLATE}

FloatArray = npt.NDArray[np.float64]


def out_of_fold_correct(
    cosines: npt.ArrayLike,
    truth: npt.ArrayLike,
    logit_scale: float,
    fold_seeds: Sequence[int] = FOLD_SEEDS,
) -> FloatArray:
    """Scores each item with number offsets fitted on the other folds.

    Args:
        cosines: Cosine of each item to its nine captions, shape `(n, 9)`.
        truth: True count of each item, shape `(n,)`.
        logit_scale: The model's exponentiated logit scale.
        fold_seeds: Shuffle seeds of the stratified 10-fold splits.

    Returns:
        One row per fold seed with 1.0 where the item is correct, shape
        `(len(fold_seeds), n)`.
    """
    cos = np.asarray(cosines, dtype=np.float64)
    y = np.asarray(truth, dtype=np.int64)
    correct = np.zeros((len(fold_seeds), len(y)), dtype=np.float64)
    for row, seed in enumerate(fold_seeds):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
        for fit, held in folds.split(cos, y):
            offsets = ctl.fit_offsets(cos[fit], y[fit], logit_scale)
            shifted = float(logit_scale) * cos[held] + offsets
            correct[row, held] = ctl.predictions(shifted) == y[held]
    return correct


def _seed_item_sums(
    arm: FloatArray, rng: np.random.Generator, items: npt.NDArray[np.int64]
) -> float:
    seeds = rng.integers(len(arm), size=len(arm))
    return float(arm[seeds].mean(axis=0)[items].sum())


def seed_item_interval(
    arm: npt.ArrayLike,
    reference: npt.ArrayLike,
    base: npt.ArrayLike | None = None,
    *,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Bootstraps the difference of two models over seeds and items.

    Args:
        arm: Correctness per seed and item, shape `(seeds, n)`.
        reference: Correctness of the comparator, shape `(seeds, n)`; a fixed
            model has one row.
        base: Optional correctness of the frozen base, shape `(1, n)`. It adds
            the share `(arm - reference) / (arm - base)`.
        draws: Number of bootstrap draws.

    Returns:
        The mean difference in items and its 95% percentile interval, and the
        share with its interval when `base` is given.
    """
    a = np.atleast_2d(np.asarray(arm, dtype=np.float64))
    r = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    b = None if base is None else np.asarray(base, dtype=np.float64).ravel()
    n = a.shape[1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = np.empty(draws)
    shares = np.empty(draws)
    for draw in range(draws):
        items = np.asarray(rng.integers(n, size=n), dtype=np.int64)
        arm_sum = _seed_item_sums(a, rng, items)
        differences[draw] = arm_sum - _seed_item_sums(r, rng, items)
        if b is not None:
            shares[draw] = differences[draw] / (arm_sum - b[items].sum())
    mean = float(a.mean(axis=0).sum() - r.mean(axis=0).sum())
    record: dict[str, Any] = {
        "difference": mean,
        "ci95": np.percentile(differences, [2.5, 97.5]).tolist(),
    }
    if b is not None:
        record["share"] = mean / float(a.mean(axis=0).sum() - b.sum())
        record["share_ci95"] = np.percentile(shares, [2.5, 97.5]).tolist()
    return record


def mcnemar(first: npt.ArrayLike, second: npt.ArrayLike) -> dict[str, Any]:
    """Runs the exact two-sided McNemar test on paired correctness.

    Args:
        first: Correctness of the first model per item.
        second: Correctness of the second model per item.

    Returns:
        Items only the first model has right, items only the second has right,
        and the p-value (1.0 when the models never disagree).
    """
    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    won, lost = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(won, won + lost).pvalue if won + lost else 1.0
    return {"won": won, "lost": lost, "p": float(p)}


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _calibrate(
    job: tuple[pathlib.Path, str, str, list[str]],
) -> tuple[str, str, dict[str, Any], FloatArray]:
    stage, model, benchmark, removed = job
    scale = float(_load(stage / "controls" / f"{model}.json")["logit_scale"])
    with np.load(stage / "scores" / f"{model}.npz") as arrays:
        cos = arrays[f"{benchmark}.{BENCHMARKS[benchmark]}"]
        truth = arrays[f"{benchmark}.truth"]
        if benchmark == "PixMo-Count":
            kept = ~np.isin(arrays[f"{benchmark}.image_sha256"], removed)
            cos, truth = cos[kept], truth[kept]
    by_seed = out_of_fold_correct(cos, truth, scale)
    totals = by_seed.sum(axis=1)
    record = {
        "items": len(truth),
        "raw_correct": ctl.correct_count(cos, truth),
        "calibrated_mean": float(totals.mean()),
        "calibrated_range": [int(totals.min()), int(totals.max())],
    }
    return model, benchmark, record, by_seed.mean(axis=0)


def _cv_offsets(stage: pathlib.Path, workers: int) -> dict[str, Any]:
    removed = _load(stage / "pixmo-overlap.json")["removed_image_sha256"]
    models = [BASE, *(m for arm in ARMS.values() for m in arm)]
    jobs = [(stage, m, b, removed) for m in models for b in BENCHMARKS]
    records: dict[str, dict[str, Any]] = {b: {} for b in BENCHMARKS}
    correct: dict[tuple[str, str], FloatArray] = {}
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for model, benchmark, record, by_item in pool.map(_calibrate, jobs):
            records[benchmark][model] = record
            correct[model, benchmark] = by_item
    gains = {
        benchmark: {
            arm: seed_item_interval(
                [correct[m, benchmark] for m in seeds],
                correct[BASE, benchmark],
            )
            for arm, seeds in ARMS.items()
        }
        for benchmark in BENCHMARKS
    }
    return {
        "folds": FOLDS,
        "fold_seeds": list(FOLD_SEEDS),
        "models": records,
        "calibrated_gain": gains,
    }


def _t2_correct(
    record: dict[str, Any], truth: npt.NDArray[np.int64]
) -> FloatArray:
    predicted = np.asarray(record["predictions"], dtype=np.int64)
    correct: FloatArray = (predicted == truth).astype(np.float64)
    if int(correct.sum()) != record["correct"]:
        raise ValueError("stored predictions do not match the item order")
    return correct


def _scale(results: pathlib.Path) -> dict[str, Any]:
    encoders: dict[str, tuple[int, int]] = {}
    for audit in AUDITS:
        for path in sorted((results / audit).glob("*.json")):
            if path.stem.startswith("t4-") or path.stem in NOT_FROZEN_DUAL:
                continue
            record = _load(path)
            if "t2" in record and "params" in record:
                encoders[path.stem] = (
                    int(record["params"]["total"]),
                    int(record["t2"]["correct"]),
                )
    if len(encoders) != FROZEN_ENCODERS:
        raise ValueError(f"expected 35 frozen encoders, got {len(encoders)}")
    size, correct = zip(*encoders.values(), strict=True)
    rho, p = stats.spearmanr(size, correct)
    return {
        "encoders": len(encoders),
        "spearman": float(rho),
        "p": float(p),
        "values": {k: list(v) for k, v in sorted(encoders.items())},
    }


def run(results: pathlib.Path, workers: int) -> dict[str, Any]:
    """Computes every recheck.

    Args:
        results: The repository's `results` directory.
        workers: Number of worker processes for the offset fits.

    Returns:
        The full recheck record.

    Raises:
        ValueError: Stored predictions disagree with their stored totals, or
            the number of frozen encoders is not 35.
    """
    stage7c = results / "phase7-stage7c"
    stage7e = results / "phase7-stage7e"
    with np.load(stage7c / "scores" / f"{BASE}.npz") as arrays:
        truth = arrays["T2.truth"].astype(np.int64)

    def arm(name: str) -> list[FloatArray]:
        paths = (
            stage7e / "arms" / f"p7e-l14-{name}-seed{s}" / "eval_merged.json"
            for s in (1, 2, 3)
        )
        return [_t2_correct(_load(p)["scores"]["t2"], truth) for p in paths]

    vismin = _t2_correct(
        _load(results / "phase5-step-a" / "vismin-l14.json")["t2"], truth
    )
    base = _t2_correct(
        _load(stage7e / "base" / "l14-openai.json")["scores"]["t2"], truth
    )
    core, natural = arm("core"), arm("nat")
    return {
        "post_hoc": True,
        "draws": DRAWS,
        "cv_offsets": _cv_offsets(stage7c, workers),
        "vismin": {
            "per_seed": [mcnemar(c, vismin) for c in core],
            **seed_item_interval(core, vismin),
        },
        "balance": seed_item_interval(core, natural, base),
        "scale": _scale(results),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the recheck record.

    Args:
        argv: Command-line arguments, `sys.argv[1:]` when None.

    Returns:
        Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=pathlib.Path, default=pathlib.Path("results")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    out = args.results / "phase7-recheck" / "recheck.json"
    record = run(args.results, args.workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
