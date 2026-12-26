"""Descriptive checks for the paper, computed from stored Phase 7 scores.

Run with `python -m clipfam.analysis.phase7_paper_checks`. It reads the saved
Stage 7C cosines (kept outside version control) and the tracked result files,
and writes two files under `results/phase7-recheck/`:

  - `paper-checks.json`: count retrieval on COCO, error size and per-count
    accuracy of the SigLIP 2 arms, PixMo-Count accuracy on its public test
    split, retention intervals over training seeds, selected against unscaled
    ViT-L/14 weights, the caption axis relative to the image probe, and the
    recipe comparison with the exploratory seed added.
  - `pixmo-predictions.json`: the predicted count of every PixMo-Count item.

All of these analyses are post hoc.
"""

import argparse
from collections.abc import Sequence
import json
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

from clipfam.analysis import phase7_recheck as recheck
from clipfam.analysis import phase7c_controls as ctl

DRAWS = 2_000
BOOTSTRAP_SEED = 0
COUNTS = tuple(range(2, 11))
CUTOFFS = (1, 5, 10)
PIXMO_TEST_ITEMS = 464
BASE = recheck.BASE
ARMS = {**recheck.ARMS, "casp": ("casp-r1",)}
STAGE7E = {
    "l14-core": tuple(f"p7e-l14-core-seed{s}" for s in (1, 2, 3)),
    "l14-nat": tuple(f"p7e-l14-nat-seed{s}" for s in (1, 2, 3)),
    "l14-norep": tuple(f"p7e-l14-norep-seed{s}" for s in (1, 2, 3)),
    "dfn-core": tuple(f"p7e-dfn-core-seed{s}" for s in (1, 2, 3)),
}
EXPLORATORY_SEED = "p7-abl-std-lora"
CASP_SEEDS = ("casp-r1", "p7-casp-gopt-seed1", "p7-casp-gopt-seed2")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def retrieval_metrics(
    similarity: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
    cutoffs: Sequence[int] = CUTOFFS,
) -> dict[str, FloatArray]:
    """Scores the query "n objects of this category" for every pair.

    The candidates of a query are all images of its category. Ties keep the
    item order.

    Args:
        similarity: Similarity of each item to its category's nine count
            captions, N = 2 to 10, shape `(items, 9)`.
        count: True count of each item.
        category: Category of each item.
        cutoffs: Ranks at which precision is read.

    Returns:
        One value per (category, count) query with an exact match: `mrr` and
        `p@k` for each cutoff.

    Raises:
        ValueError: `similarity` is not `(items, 9)`.
    """
    sim = np.asarray(similarity, dtype=np.float64)
    counts = np.asarray(count, dtype=np.int64)
    names = np.asarray(category, dtype=np.str_)
    if sim.shape != (len(counts), len(COUNTS)):
        raise ValueError("similarity must have shape (items, 9)")
    out: dict[str, list[float]] = {"mrr": [], **{f"p@{k}": [] for k in cutoffs}}
    for name in np.unique(names):
        rows = np.flatnonzero(names == name)
        for column, n in enumerate(COUNTS):
            order = rows[np.argsort(-sim[rows, column], kind="stable")]
            relevant = counts[order] == n
            if not relevant.any():
                continue
            out["mrr"].append(1.0 / (int(np.argmax(relevant)) + 1))
            for k in cutoffs:
                out[f"p@{k}"].append(float(relevant[:k].mean()))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def seed_query_interval(
    arm: npt.ArrayLike, base: npt.ArrayLike, draws: int = DRAWS
) -> list[float]:
    """Bootstraps a mean gain over training seeds and queries.

    Args:
        arm: Metric per seed and query, shape `(seeds, queries)`.
        base: Metric of the frozen base per query.
        draws: Number of bootstrap draws.

    Returns:
        The 95% percentile interval of the mean gain.
    """
    gain = np.atleast_2d(np.asarray(arm, dtype=np.float64)) - np.asarray(base)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = np.empty(draws)
    for draw in range(draws):
        seeds = rng.integers(gain.shape[0], size=gain.shape[0])
        queries = rng.integers(gain.shape[1], size=gain.shape[1])
        values[draw] = gain[seeds].mean(axis=0)[queries].mean()
    interval: list[float] = np.percentile(values, [2.5, 97.5]).tolist()
    return interval


def error_summary(
    predicted: npt.ArrayLike, truth: npt.ArrayLike
) -> dict[str, Any]:
    """Summarizes the size of the counting errors of one model.

    Args:
        predicted: Predicted count per item.
        truth: True count per item.

    Returns:
        Correct items, mean absolute error, the share of items within one,
        and the accuracy for each true count.
    """
    p = np.asarray(predicted, dtype=np.int64)
    y = np.asarray(truth, dtype=np.int64)
    error = np.abs(p - y)
    return {
        "items": len(y),
        "correct": int((error == 0).sum()),
        "mae": float(error.mean()),
        "within_1": float((error <= 1).mean()),
        "per_count": {
            str(n): float((p[y == n] == n).mean()) for n in COUNTS if n in y
        },
    }


def mean_interval(values: Sequence[float]) -> dict[str, Any]:
    """Returns the mean of the seeds with its two-sided 95% t-interval.

    Args:
        values: One value per training seed.

    Returns:
        The values, their mean, and the interval.
    """
    data = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, data.size - 1) * stats.sem(data)
    mean = float(data.mean())
    return {
        "per_seed": data.tolist(),
        "mean": mean,
        "ci95": [mean - float(half), mean + float(half)],
    }


def unpaired_drop_interval(
    base_correct: int, arm_correct: int, items: int
) -> dict[str, Any]:
    """Bounds an accuracy drop when only the two totals are stored.

    The interval treats the two scores as independent. Both models saw the
    same images, so a paired interval would be narrower.

    Args:
        base_correct: Correct images of the frozen base.
        arm_correct: Correct images of the tuned model.
        items: Number of images.

    Returns:
        The drop in points and its 95% normal interval.
    """
    b, a = base_correct / items, arm_correct / items
    half = 1.959964 * np.sqrt((b * (1 - b) + a * (1 - a)) / items)
    drop = 100 * (b - a)
    return {
        "drop": drop,
        "ci95": [drop - 100 * float(half), drop + 100 * float(half)],
    }


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _predictions(
    stage: pathlib.Path, model: str, benchmark: str, removed: Sequence[str]
) -> tuple[IntArray, IntArray, npt.NDArray[np.bool_]]:
    """Returns predictions, truth, and the test-split mask of kept items."""
    with np.load(stage / "scores" / f"{model}.npz") as arrays:
        cos = arrays[f"{benchmark}.{recheck.BENCHMARKS[benchmark]}"]
        truth = arrays[f"{benchmark}.truth"].astype(np.int64)
        kept = np.ones(len(truth), dtype=bool)
        if benchmark == "PixMo-Count":
            kept = ~np.isin(arrays[f"{benchmark}.image_sha256"], removed)
    in_test = np.arange(len(truth)) < PIXMO_TEST_ITEMS
    predicted = np.asarray(ctl.predictions(cos), dtype=np.int64)
    return predicted[kept], truth[kept], in_test[kept]


def _retrieval(results: pathlib.Path) -> dict[str, Any]:
    manifest = _load(results / "phase4-fetch" / "manifest-coco-fresh.json")
    ranking = [item for item in manifest["items"] if item["ranking"]]
    count = np.asarray([item["count"] for item in ranking])
    category = [item["category"] for item in ranking]
    metrics = {}
    for model in (BASE, *(m for arm in ARMS.values() for m in arm)):
        path = results / "phase7-stage7c" / "scores" / f"{model}.npz"
        with np.load(path) as arrays:
            if not np.array_equal(arrays["T1.truth"], count):
                raise ValueError(f"{model}: T1 items differ from the manifest")
            similarity = arrays[f"T1.{ctl.READOUT}"]
        metrics[model] = retrieval_metrics(similarity, count, category)
    base = metrics[BASE]
    sizes = [
        category.count(name) for name in sorted(set(category)) for _ in COUNTS
    ]
    return {
        "queries": len(base["mrr"]),
        "candidates": [min(sizes), max(sizes)],
        "chance_precision": 1 / len(COUNTS),
        "models": {
            model: {k: float(v.mean()) for k, v in values.items()}
            for model, values in metrics.items()
        },
        "gain": {
            arm: {
                k: {
                    "difference": float(
                        np.mean([metrics[m][k] for m in seeds]) - base[k].mean()
                    ),
                    "ci95": seed_query_interval(
                        [metrics[m][k] for m in seeds], base[k]
                    ),
                }
                for k in base
            }
            for arm, seeds in ARMS.items()
        },
    }


def _retention(results: pathlib.Path) -> dict[str, Any]:
    def drops(scores: Sequence[Any], base: Any) -> dict[str, Any]:
        return {
            "imagenet_10k": mean_interval(
                [
                    base["imagenet_10k"]["top1"] - s["imagenet_10k"]["top1"]
                    for s in scores
                ]
            ),
            "flickr": mean_interval(
                [base["flickr_1k"]["r1"] - s["flickr_1k"]["r1"] for s in scores]
            ),
        }

    def full(base: Any, arm: Any) -> dict[str, Any]:
        return unpaired_drop_interval(
            base["n_correct"], arm["n_correct"], arm["n_images"]
        )

    casp = results / "phase7-casp"
    seeds = [
        _load(casp / m / "eval_merged.json")["scores"] for m in ARMS["core"]
    ]
    audit = _load(results / "phase6-audit" / "siglip2-gopt-384.json")
    full_base = _load(results / "phase6-audit" / "imagenet-50k.json")[BASE]
    base = {
        "imagenet_10k": {"top1": audit["parity"]["measured_top1"]},
        "flickr_1k": audit["flickr_1k"],
    }
    out = {"gopt-core": drops(seeds, base)}
    out["gopt-core"]["imagenet_50k_seed1"] = full(
        full_base, seeds[0]["imagenet_50k"]
    )
    stage = results / "phase7-stage7e"
    for arm, names in STAGE7E.items():
        root = "l14-openai" if arm.startswith("l14") else "dfn-l14-dfn2b"
        frozen = _load(stage / "base" / f"{root}.json")["scores"]
        scores = [
            _load(stage / "arms" / m / "eval_merged.json")["scores"]
            for m in names
        ]
        out[arm] = drops(scores, frozen)
        if scores[0].get("imagenet_50k"):
            out[arm]["imagenet_50k_seed1"] = full(
                frozen["imagenet_50k"], scores[0]["imagenet_50k"]
            )
    return out


def _axis_share(results: pathlib.Path) -> dict[str, Any]:
    out = {}
    for name in ("coco-fresh", "pixmo-points"):
        axis, probe = [], []
        for path in sorted((results / "phase4").glob("*.json")):
            sets = _load(path).get("sets")
            if not sets:
                continue
            axis.append(sets[name]["q1"]["rho_wc"]["value"])
            probe.append(sets[name]["q4"]["probe"]["rho_wc"])
        share = np.asarray(axis) / np.asarray(probe)
        out[name] = {
            "checkpoints": len(axis),
            "axis_median": float(np.median(axis)),
            "probe_median": float(np.median(probe)),
            "share_median": float(np.median(share)),
            "share_range": [float(share.min()), float(share.max())],
        }
    return out


def _unscaled(results: pathlib.Path) -> dict[str, Any]:
    models = _load(results / "phase7-stage7e" / "controls.json")["models"]
    return {
        arm: {
            "t2_selected": [models[m]["t2"]["correct"] for m in names],
            "t2_step400": [models[m]["t2"]["step400"] for m in names],
            "pixmo_selected": [
                models[m]["pixmo_count"]["primary_metrics"]["correct"]
                for m in names
            ],
            "pixmo_step400": [
                models[m]["pixmo_count"]["step400"] for m in names
            ],
        }
        for arm, names in STAGE7E.items()
    }


def _seed_zero(results: pathlib.Path) -> dict[str, Any]:
    def correct(model: str) -> int:
        path = results / "phase7-casp" / model / "eval_merged.json"
        if model == "casp-r1":
            path = results / "phase7-stage7c" / "controls" / f"{model}.json"
            return int(_load(path)["registered_correct"]["T2"])
        return int(_load(path)["scores"]["t2"]["correct"])

    casp = [correct(m) for m in CASP_SEEDS]
    core = [correct(m) for m in ARMS["core"]]
    with_zero = [correct(EXPLORATORY_SEED), *core]
    test = stats.ttest_ind(with_zero, casp, equal_var=False)
    interval = test.confidence_interval(0.95)
    return {
        "core_with_seed0": with_zero,
        "casp": casp,
        "difference": float(np.mean(with_zero) - np.mean(casp)),
        "ci95": [float(interval.low), float(interval.high)],
    }


def run(results: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Computes every check.

    Args:
        results: The repository's `results` directory.

    Returns:
        The check record and the PixMo-Count predictions.

    Raises:
        ValueError: Stored scores do not follow the items of their benchmark.
    """
    stage = results / "phase7-stage7c"
    removed = _load(stage / "pixmo-overlap.json")["removed_image_sha256"]
    models = (BASE, *(m for arm in ARMS.values() for m in arm))
    errors: dict[str, Any] = {name: {} for name in recheck.BENCHMARKS}
    test_split: dict[str, Any] = {}
    exported: dict[str, Any] = {}
    truth: IntArray = np.empty(0, dtype=np.int64)
    for model in models:
        for name in recheck.BENCHMARKS:
            predicted, truth, in_test = _predictions(
                stage, model, name, removed
            )
            errors[name][model] = error_summary(predicted, truth)
            if name == "PixMo-Count":
                test_split[model] = error_summary(
                    predicted[in_test], truth[in_test]
                )
                exported[model] = predicted.tolist()
    with np.load(stage / "scores" / f"{BASE}.npz") as arrays:
        hashes = arrays["PixMo-Count.image_sha256"]
    items = [str(h) for h in hashes if h not in removed]
    checks = {
        "post_hoc": True,
        "retrieval_coco_fresh": _retrieval(results),
        "errors": errors,
        "pixmo_count_test_split": test_split,
        "retention": _retention(results),
        "selected_vs_unscaled": _unscaled(results),
        "axis_vs_probe": _axis_share(results),
        "core_with_seed0_vs_casp": _seed_zero(results),
    }
    predictions = {
        "wording": ctl.PRIMARY_TEMPLATE,
        "image_sha256": items,
        "truth": truth.tolist(),
        "predictions": exported,
    }
    return checks, predictions


def main(argv: Sequence[str] | None = None) -> int:
    """Writes both records.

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
    checks, predictions = run(args.results)
    out = args.results / "phase7-recheck"
    out.mkdir(parents=True, exist_ok=True)
    for name, record, indent in (
        ("paper-checks.json", checks, 2),
        ("pixmo-predictions.json", predictions, None),
    ):
        text = json.dumps(record, indent=indent) + "\n"
        (out / name).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
