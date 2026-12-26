"""Count retrieval over the whole index of balanced COCO images.

The paper ranks the images of one category for a query with a number, so every
candidate shows the category. Here the candidates of the query "n objects of
category c" are all images of the balanced COCO set, whatever they show, and
the relevant ones hold exactly n objects of c in the COCO annotations.

Run with `python -m clipfam.analysis.phase7f_index --stage <stage>`:
  - `counts`: Reads the pinned COCO annotations and writes the objects per
    image and category to `coco-counts.json`.
  - `score`: Ranks the vectors saved by `phase7f_inference --stage models` and
    writes `whole-index.json`.

Post hoc. The rule was committed before any vector was read: a recipe is
`better` when the 95% interval of its precision at 10 gain over the frozen
model, over seeds and queries, lies above zero, `worse` when it lies below,
else `open`. The share of the top 10 that shows the category is reported next
to it, because a model can gain on the number and lose the object.
"""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import json
import logging
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt

from clipfam import phase3_registry
from clipfam import phase4_registry as p4
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_registry as p5_reg
from clipfam.analysis import phase7_paper_checks as checks
from clipfam.analysis import phase7c_controls as ctl

_LOG = logging.getLogger(__name__)

STAGE7F_DIR = pathlib.Path("results/phase7-stage7f")
MANIFEST = pathlib.Path("results/phase4-fetch/manifest-coco-fresh.json")
COUNTS_FILE = "coco-counts.json"
OUT_FILE = "whole-index.json"
CROWD = -1
"""Marks an image with a crowd region of the category: never a candidate."""
TOP = 10
RULE_METRIC = f"p@{TOP}"
RECIPES: Mapping[str, str] = {
    "p7c-std-lora": "siglip2-gopt-384",
    "p7e-l14-core": "l14-openai",
    "p7e-l14-norep": "l14-openai",
    "p7e-dfn-core": "dfn-l14-dfn2b",
}
"""Frozen model of each recipe."""
SEEDS = (1, 2, 3)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def index_metrics(
    similarity: npt.ArrayLike, objects: npt.ArrayLike
) -> dict[str, FloatArray]:
    """Scores the query "n objects of this category" over the whole index.

    Ties keep the image order.

    Args:
        similarity: Similarity of each image to the count captions, N = 2 to
            10, of each category, shape `(images, categories, 9)`.
        objects: Objects per image and category, `CROWD` where the
            annotations hold a crowd region, shape `(images, categories)`.

    Returns:
        One value per (category, count) query with a relevant image: `mrr`
        and `p@k`; `shows@10`, the share of the top 10 that shows the
        category; and `chance`, the share of relevant candidates.

    Raises:
        ValueError: The shapes do not match.
    """
    sim = np.asarray(similarity, dtype=np.float64)
    held = np.asarray(objects, dtype=np.int64)
    if sim.shape != (*held.shape, len(checks.COUNTS)):
        raise ValueError("similarity must have shape (images, categories, 9)")
    shows = f"shows@{TOP}"
    names = ["mrr", *(f"p@{k}" for k in checks.CUTOFFS), shows, "chance"]
    out: dict[str, list[float]] = {name: [] for name in names}
    for column in range(held.shape[1]):
        rows = np.flatnonzero(held[:, column] != CROWD)
        for position, n in enumerate(checks.COUNTS):
            order = rows[
                np.argsort(-sim[rows, column, position], kind="stable")
            ]
            ranked = held[order, column]
            relevant = ranked == n
            if not relevant.any():
                continue
            out["mrr"].append(1.0 / (int(np.argmax(relevant)) + 1))
            for k in checks.CUTOFFS:
                out[f"p@{k}"].append(float(relevant[:k].mean()))
            out[shows].append(float((ranked[:TOP] > 0).mean()))
            out["chance"].append(float(relevant.mean()))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def gain_verdict(interval: Sequence[float]) -> str:
    """Applies the rule to the interval of the precision at 10 gain.

    Args:
        interval: Lower and upper end of the 95% interval.

    Returns:
        `better`, `worse` or `open`.
    """
    low, high = interval
    return "better" if low > 0 else "worse" if high < 0 else "open"


def object_table(
    instances: Mapping[str, Mapping[str, Any]],
    image_ids: Sequence[int],
    categories: Sequence[str],
) -> IntArray:
    """Counts the annotated objects per image and category.

    Args:
        instances: Parsed COCO instance files by split.
        image_ids: COCO image ids, one per row.
        categories: Category names, one per column.

    Returns:
        The counts, `CROWD` where the category has a crowd region.

    Raises:
        ValueError: An image is in no split.
    """
    row = {image: i for i, image in enumerate(image_ids)}
    column = {name: j for j, name in enumerate(categories)}
    known = {
        image["id"] for table in instances.values() for image in table["images"]
    }
    if missing := set(row) - known:
        raise ValueError(f"images without annotations: {sorted(missing)[:5]}")
    counts = np.zeros((len(row), len(column)), dtype=np.int64)
    crowd = np.zeros_like(counts, dtype=np.bool_)
    for table in instances.values():
        names = {c["id"]: c["name"] for c in table["categories"]}
        for annotation in table["annotations"]:
            i = row.get(annotation["image_id"])
            j = column.get(names[annotation["category_id"]])
            if i is None or j is None:
                continue
            if annotation["iscrowd"]:
                crowd[i, j] = True
            else:
                counts[i, j] += 1
    counts[crowd] = CROWD
    return counts


def _ranking_items(manifest: pathlib.Path) -> list[dict[str, Any]]:
    record = json.loads(manifest.read_text(encoding="utf-8"))
    return [item for item in record["items"] if item["ranking"]]


def run_counts(
    instances: Mapping[str, Mapping[str, Any]],
    *,
    manifest: pathlib.Path = MANIFEST,
    out_dir: pathlib.Path = STAGE7F_DIR,
) -> dict[str, Any]:
    """Writes the objects per image and category of the balanced COCO set.

    Args:
        instances: Parsed COCO instance files by split.
        manifest: The manifest of the balanced COCO set.
        out_dir: Stage 7F results directory.

    Returns:
        The record written to `coco-counts.json`.

    Raises:
        ValueError: An annotated count differs from the manifest.
    """
    items = _ranking_items(manifest)
    images = {item["sha256"]: int(item["image_id"]) for item in items}
    categories = sorted({item["category"] for item in items})
    table = object_table(instances, list(images.values()), categories)
    row = {digest: i for i, digest in enumerate(images)}
    for item in items:
        found = table[row[item["sha256"]], categories.index(item["category"])]
        if found != item["count"]:
            raise ValueError(
                f"image {item['image_id']} holds {found} {item['category']}, "
                f"manifest {item['count']}"
            )
    record = {
        "categories": categories,
        "objects": {
            digest: table[i].tolist() for digest, i in sorted(row.items())
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / COUNTS_FILE).write_text(
        json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return record


def model_metrics(
    path: pathlib.Path, counts: Mapping[str, Any]
) -> dict[str, FloatArray]:
    """Ranks the saved vectors of one model.

    Args:
        path: A file of `phase7f_inference --stage models`.
        counts: The record of `coco-counts.json`.

    Returns:
        `index_metrics` of the model.

    Raises:
        ValueError: The vectors belong to other images than the counts.
    """
    categories = counts["categories"]
    grids = ctl.template_grids([p5_reg.PLURALS[name] for name in categories])
    with np.load(path) as arrays:
        digests = arrays["image_sha256"].tolist()
        if set(digests) != set(counts["objects"]):
            raise ValueError(f"{path}: images differ from {COUNTS_FILE}")
        position = {t: i for i, t in enumerate(arrays["captions"].tolist())}
        columns = np.array(
            [[position[text] for text in row] for row in grids[ctl.READOUT]]
        )
        cosine = arrays["images"].astype(np.float64) @ arrays["texts"].T
    objects = np.array([counts["objects"][digest] for digest in digests])
    return index_metrics(cosine[:, columns], objects)


def run_score(out_dir: pathlib.Path = STAGE7F_DIR) -> dict[str, Any]:
    """Compares every recipe with its frozen model.

    Args:
        out_dir: Stage 7F results directory.

    Returns:
        The record written to `whole-index.json`.
    """
    counts = json.loads((out_dir / COUNTS_FILE).read_text(encoding="utf-8"))

    def load(name: str) -> dict[str, FloatArray]:
        return model_metrics(out_dir / "vectors" / f"{name}.npz", counts)

    frozen = {name: load(name) for name in sorted(set(RECIPES.values()))}
    models = dict(frozen)
    gain: dict[str, Any] = {}
    for recipe, base in RECIPES.items():
        seeds = {f"{recipe}-seed{s}": load(f"{recipe}-seed{s}") for s in SEEDS}
        models |= seeds
        gain[recipe] = {
            metric: {
                "difference": float(
                    np.mean([m[metric] for m in seeds.values()]) - values.mean()
                ),
                "ci95": checks.seed_query_interval(
                    [m[metric] for m in seeds.values()], values
                ),
            }
            for metric, values in frozen[base].items()
            if metric != "chance"
        }
        gain[recipe]["verdict"] = gain_verdict(
            gain[recipe][RULE_METRIC]["ci95"]
        )
    first = next(iter(frozen.values()))
    record = {
        "post_hoc": True,
        "images": len(counts["objects"]),
        "queries": len(first["mrr"]),
        "chance_precision": float(first["chance"].mean()),
        "models": {
            name: {k: float(v.mean()) for k, v in values.items()}
            for name, values in models.items()
        },
        "gain": gain,
    }
    (out_dir / OUT_FILE).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one stage.

    Args:
        argv: Command line, without the program name.

    Returns:
        The exit code.
    """
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("counts", "score"), required=True)
    args = parser.parse_args(argv)
    if args.stage == "counts":
        path = phase3_registry.fetch_pinned(p4.COCO_FILES[0])
        record = run_counts(devsplit.read_instances(path))
        _LOG.info("%d images", len(record["objects"]))
    else:
        _LOG.info("gain: %s", json.dumps(run_score()["gain"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
