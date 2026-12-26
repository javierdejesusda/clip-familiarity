"""Tests of count retrieval over the whole index."""

import json
import pathlib
from typing import Any

import numpy as np
import pytest

from clipfam import phase5_registry as p5_reg
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7f_index as index


def _similarity(images: int, categories: int = 1) -> np.ndarray:
    return np.zeros((images, categories, 9))


def test_an_image_without_the_category_is_a_candidate() -> None:
    similarity = _similarity(3)
    similarity[:, 0, 1] = [0.9, 0.8, 0.7]  # Query "three".
    metrics = index.index_metrics(similarity, [[0], [3], [5]])
    # Queries "three" and "five" have a relevant image, the other seven none.
    assert metrics["mrr"].tolist() == [0.5, pytest.approx(1 / 3)]
    assert metrics["p@1"].tolist() == [0.0, 0.0]
    assert metrics["shows@10"].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert metrics["chance"].tolist() == pytest.approx([1 / 3, 1 / 3])


def test_an_image_with_a_crowd_region_is_no_candidate() -> None:
    similarity = _similarity(2)
    similarity[:, 0, 0] = [0.9, 0.1]
    metrics = index.index_metrics(similarity, [[index.CROWD], [2]])
    assert metrics["mrr"].tolist() == [1.0]
    assert metrics["chance"].tolist() == [1.0]


def test_more_than_ten_objects_show_the_category_but_match_no_query() -> None:
    similarity = _similarity(2)
    similarity[:, 0, 8] = [0.9, 0.1]  # Query "ten".
    metrics = index.index_metrics(similarity, [[14], [10]])
    assert metrics["mrr"].tolist() == [0.5]
    assert metrics["shows@10"].tolist() == [1.0]


def test_similarity_of_another_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="shape"):
        index.index_metrics(np.zeros((2, 9)), [[1], [2]])


@pytest.mark.parametrize(
    ("interval", "verdict"),
    [
        ([0.01, 0.2], "better"),
        ([-0.2, -0.01], "worse"),
        ([0.0, 0.2], "open"),
        ([-0.1, 0.0], "open"),
    ],
)
def test_the_rule_reads_the_interval(
    interval: list[float], verdict: str
) -> None:
    assert index.gain_verdict(interval) == verdict


def _instances() -> dict[str, dict[str, Any]]:
    def objects(image: int, category: int, n: int, crowd: int = 0) -> list:
        row = {"image_id": image, "category_id": category, "iscrowd": crowd}
        return [row] * n

    categories = [{"id": 1, "name": "apple"}, {"id": 2, "name": "car"}]
    return {
        "train2017": {
            "categories": categories,
            "images": [{"id": 10}, {"id": 11}],
            "annotations": objects(10, 1, 2)
            + objects(11, 1, 3)
            + objects(11, 2, 4)
            + objects(11, 2, 1, crowd=1),
        },
        "val2017": {
            "categories": categories,
            "images": [{"id": 12}],
            "annotations": objects(12, 2, 2),
        },
    }


def test_object_table_reads_both_splits_and_marks_crowds() -> None:
    table = index.object_table(_instances(), [12, 11, 10], ["apple", "car"])
    assert table.tolist() == [[0, 2], [3, index.CROWD], [2, 0]]
    with pytest.raises(ValueError, match="99"):
        index.object_table(_instances(), [99], ["apple"])


def _manifest(path: pathlib.Path, apples: int = 2) -> pathlib.Path:
    def item(image: int, category: str, count: int, ranking: bool) -> dict:
        return {
            "image_id": image,
            "sha256": f"sha{image}",
            "category": category,
            "count": count,
            "ranking": ranking,
        }

    items = [
        item(10, "apple", apples, True),
        item(12, "car", 2, True),
        item(11, "apple", 3, False),
    ]
    path.write_text(json.dumps({"items": items}), encoding="utf-8")
    return path


def test_counts_keep_the_ranking_images_and_check_the_manifest(
    tmp_path: pathlib.Path,
) -> None:
    record = index.run_counts(
        _instances(),
        manifest=_manifest(tmp_path / "manifest.json"),
        out_dir=tmp_path,
    )
    assert record == {
        "categories": ["apple", "car"],
        "objects": {"sha10": [2, 0], "sha12": [0, 2]},
    }
    assert json.loads((tmp_path / index.COUNTS_FILE).read_text()) == record
    with pytest.raises(ValueError, match="manifest 5"):
        index.run_counts(
            _instances(),
            manifest=_manifest(tmp_path / "manifest.json", apples=5),
            out_dir=tmp_path,
        )


def _save_vectors(
    out_dir: pathlib.Path, name: str, counts: dict[str, Any], *, good: bool
) -> None:
    """Saves vectors whose cosine is 1 for the true caption, or always 0."""
    grids = ctl.template_grids(
        [p5_reg.PLURALS[c] for c in counts["categories"]]
    )
    captions = [text for row in grids[ctl.READOUT] for text in row]
    order = np.random.default_rng(0).permutation(len(captions))
    digests = list(counts["objects"])[::-1]
    images = np.zeros((len(digests), len(captions)), dtype=np.float32)
    for i, digest in enumerate(digests):
        for j, n in enumerate(counts["objects"][digest]):
            if good and n >= 2:
                images[i, 9 * j + n - 2] = 1.0
    (out_dir / "vectors").mkdir(exist_ok=True)
    np.savez(
        out_dir / "vectors" / f"{name}.npz",
        images=images,
        texts=np.eye(len(captions), dtype=np.float32)[order],
        captions=np.array(captions)[order],
        image_sha256=np.array(digests),
    )


def test_score_compares_each_recipe_with_its_frozen_model(
    tmp_path: pathlib.Path,
) -> None:
    objects = {f"none{i}": [0, 0] for i in range(20)}
    objects |= {f"a{n}": [n, 0] for n in range(2, 11)}
    objects |= {f"c{n}": [0, n] for n in range(2, 11)}
    counts = {"categories": ["apple", "car"], "objects": objects}
    (tmp_path / index.COUNTS_FILE).write_text(json.dumps(counts))
    for recipe, base in index.RECIPES.items():
        _save_vectors(tmp_path, base, counts, good=False)
        for seed in index.SEEDS:
            _save_vectors(tmp_path, f"{recipe}-seed{seed}", counts, good=True)
    record = index.run_score(tmp_path)
    assert record["queries"] == 18
    assert record["images"] == 38
    assert record["chance_precision"] == pytest.approx(1 / 38)
    assert record["models"]["p7e-dfn-core-seed2"]["mrr"] == 1.0
    assert record["models"]["p7e-dfn-core-seed2"]["p@10"] == pytest.approx(0.1)
    for recipe in index.RECIPES:
        assert record["gain"][recipe]["verdict"] == "better"
        assert "chance" not in record["gain"][recipe]


def test_vectors_of_other_images_are_refused(tmp_path: pathlib.Path) -> None:
    counts = {"categories": ["apple"], "objects": {"a": [2]}}
    _save_vectors(tmp_path, "model", counts, good=True)
    with pytest.raises(ValueError, match="images differ"):
        index.model_metrics(
            tmp_path / "vectors" / "model.npz",
            {"categories": ["apple"], "objects": {"b": [2]}},
        )
