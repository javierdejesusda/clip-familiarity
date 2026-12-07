"""Tests the Phase 5 dev split, closures, fitting set and sampler."""

from collections.abc import Mapping
import hashlib
import json
import pathlib
from typing import Any
import zipfile

import pytest

from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_devsplit as dev

_NAMES = ("apple", "bear", "cat", "dog")


def _split(
    images: Mapping[int, Mapping[str, int]],
    crowd: Mapping[int, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    ids = {name: index + 1 for index, name in enumerate(_NAMES)}
    annotations = []
    for table, flag in ((images, 0), (crowd or {}, 1)):
        for image_id, counts in table.items():
            for name, count in counts.items():
                annotations.extend(
                    {
                        "image_id": image_id,
                        "category_id": ids[name],
                        "iscrowd": flag,
                    }
                    for _ in range(count)
                )
    return {
        "images": [{"id": image_id} for image_id in images],
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for n, i in ids.items()],
    }


def _instances(
    train: Mapping[int, Mapping[str, int]],
    val: Mapping[int, Mapping[str, int]] | None = None,
    crowd: Mapping[int, Mapping[str, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    return {"train2017": _split(train, crowd), "val2017": _split(val or {})}


def test_cell_key_is_sha256_of_image_and_category() -> None:
    expected = hashlib.sha256(b"12:teddy bear").hexdigest()
    assert dev.cell_key(12, "teddy bear") == expected


def test_read_instances_reads_both_splits(tmp_path: pathlib.Path) -> None:
    instances = _instances({1: {"apple": 2}}, {2: {"bear": 3}})
    path = tmp_path / "annotations_trainval2017.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for split, table in instances.items():
            archive.writestr(
                f"annotations/instances_{split}.json", json.dumps(table)
            )
    assert dev.read_instances(path) == instances


def test_coco_images_lists_both_splits_in_id_order() -> None:
    instances = _instances({7: {}, 3: {"apple": 1}}, {5: {}})
    assert dev.coco_images(instances) == (3, 5, 7)


def test_count_cells_keeps_counts_two_to_ten() -> None:
    instances = _instances(
        {1: {"apple": 2, "bear": 1, "cat": 11}, 2: {"apple": 10}}
    )
    cells = dev.count_cells(instances, {1, 2})
    assert cells == {("apple", 2): [1], ("apple", 10): [2]}


def test_count_cells_skips_a_category_with_a_crowd_annotation() -> None:
    instances = _instances(
        {1: {"apple": 3, "bear": 2}, 2: {"apple": 4}}, crowd={1: {"apple": 1}}
    )
    cells = dev.count_cells(instances, {1, 2})
    assert cells == {("bear", 2): [1], ("apple", 4): [2]}


def test_count_cells_reads_both_splits_and_only_pool_images() -> None:
    instances = _instances({1: {"apple": 2}, 2: {"apple": 2}}, {3: {"cat": 5}})
    cells = dev.count_cells(instances, {1, 3})
    assert cells == {("apple", 2): [1], ("cat", 5): [3]}


def test_id_closure_removes_excluded_ids_with_their_reason() -> None:
    closure = dev.id_closure([4, 1, 9, 6], {9, 1, 100}, "coco-fresh")
    assert closure.kept == frozenset({4, 6})
    assert closure.removed == (
        dev.Removal(1, "id", "coco-fresh:1", None),
        dev.Removal(9, "id", "coco-fresh:9", None),
    )


def test_hash_closure_removes_images_within_distance_four() -> None:
    hashes = {1: 0b1111, 2: 0b111111, 3: 0, 4: 0b111111 << 40}
    references = {"imagenet-val:b": 0, "flickr30k:a": 0b1}
    closure = dev.hash_closure([1, 2, 3, 4], hashes, references)
    assert closure.kept == frozenset({2, 4})
    assert closure.removed == (
        dev.Removal(1, "hash", "flickr30k:a", 3),
        dev.Removal(3, "hash", "imagenet-val:b", 0),
    )


def test_hash_closure_breaks_distance_ties_by_label() -> None:
    references = {"b:1": 0b10, "a:1": 0b01}
    closure = dev.hash_closure([5], {5: 0}, references)
    assert closure.removed == (dev.Removal(5, "hash", "a:1", 1),)


def test_hash_closure_raises_on_an_image_without_a_hash() -> None:
    with pytest.raises(ValueError, match="no difference hash"):
        dev.hash_closure([1, 2], {1: 0}, {"a:1": 0})


def _manifest(set_name: str, items: list[dict[str, Any]]) -> pipe.Manifest:
    return pipe.Manifest(set_name, "available", {}, tuple(items), "0" * 64)


def test_manifest_ids_and_hashes_read_each_image_once() -> None:
    manifest = _manifest(
        "coco-fresh",
        [
            {"image_id": 12, "dhash": "000000000000000f"},
            {"image_id": 12, "dhash": "000000000000000f"},
            {"image_id": 30, "dhash": "ffffffffffffffff"},
        ],
    )
    assert dev.manifest_ids(manifest) == frozenset({12, 30})
    assert dev.manifest_hashes(manifest) == {
        "coco-fresh:12": 0xF,
        "coco-fresh:30": 2**64 - 1,
    }


def _cells(
    sizes: Mapping[str, Mapping[int, int]], offset: int = 0
) -> dict[tuple[str, int], list[int]]:
    cells = {}
    for index, (category, by_n) in enumerate(sizes.items()):
        for n, size in by_n.items():
            start = offset + 100_000 * index + 1_000 * n
            cells[(category, n)] = list(range(start, start + size))
    return cells


def _uniform(size: int) -> dict[int, int]:
    return dict.fromkeys(dev.COUNTS, size)


def test_dev_quotas_follow_the_scarcest_count() -> None:
    sizes = {
        "apple": _uniform(40),
        "bear": _uniform(10),
        "cat": _uniform(21) | {7: 9},
        "dog": {n: 50 for n in dev.COUNTS if n != 5},
    }
    quotas = dev.dev_quotas(_cells(sizes))
    assert quotas == {"apple": 15, "bear": 5}


def test_dev_quotas_use_byte_order() -> None:
    sizes = {
        "zebra": _uniform(12),
        "Zebra": _uniform(30),
        "apple": _uniform(22),
    }
    assert list(dev.dev_quotas(_cells(sizes))) == ["Zebra", "apple", "zebra"]


def test_build_dev_takes_quota_per_count_in_key_order() -> None:
    cells = _cells({"bear": _uniform(10), "apple": _uniform(11)})
    split = dev.build_dev(cells)
    assert split.quotas == {"apple": 5, "bear": 5}
    for (category, n), images in cells.items():
        taken = [
            i.image_id
            for i in split.items
            if (i.category, i.count)
            == (
                category,
                n,
            )
        ]
        ordered = sorted(images, key=lambda i, c=category: dev.cell_key(i, c))
        assert taken == ordered[:5]
    assert len(split.items) == 2 * 5 * len(dev.COUNTS)
    assert split.images == frozenset(i.image_id for i in split.items)


def test_build_dev_orders_categories_then_counts_ten_down_to_two() -> None:
    split = dev.build_dev(_cells({"bear": _uniform(10), "apple": _uniform(10)}))
    order = [(i.category, i.count) for i in split.items]
    expected = [
        (category, n)
        for category in ("apple", "bear")
        for n in reversed(dev.COUNTS)
        for _ in range(5)
    ]
    assert order == expected


def test_build_dev_alternates_halves_inside_each_cell() -> None:
    split = dev.build_dev(_cells({"apple": _uniform(10)}))
    halves = [i.half for i in split.items if i.count == 4]
    assert halves == ["D_a", "D_b", "D_a", "D_b", "D_a"]
    assert len(split.half("D_a")) == 27
    assert len(split.half("D_b")) == 18
    assert all(i.half == "D_a" for i in split.half("D_a"))


def test_build_dev_uses_each_image_once() -> None:
    cells = _cells({"apple": _uniform(10), "bear": _uniform(14)})
    first = dev.build_dev({k: v for k, v in cells.items() if k[0] == "apple"})
    shared = sorted(i.image_id for i in first.items if i.count == 10)
    cells[("bear", 10)] = shared + cells[("bear", 10)]
    ranked = sorted(cells[("bear", 10)], key=lambda i: dev.cell_key(i, "bear"))
    assert set(ranked[:7]) & set(shared)
    split = dev.build_dev(cells)
    bear = [i.image_id for i in split.items if i.category == "bear"]
    assert not set(bear) & set(shared)
    assert len(bear) == len(set(bear)) == 7 * len(dev.COUNTS)
    assert len(split.images) == len(split.items)


def test_build_dev_raises_when_a_quota_cannot_be_met() -> None:
    cells = _cells({"apple": _uniform(10), "bear": _uniform(10)})
    apple = dev.build_dev({k: v for k, v in cells.items() if k[0] == "apple"})
    taken = [i.image_id for i in apple.items if i.count in (3, 4)]
    cells[("bear", 3)] = taken[:6] + cells[("bear", 3)][:4]
    with pytest.raises(ValueError, match=r"bear.*N = 3.*4 of 5"):
        dev.build_dev(cells)


def test_training_cells_keep_pool_images_in_key_order() -> None:
    cells = {("apple", 2): [5, 1, 9, 3], ("bear", 4): [7], ("cat", 2): [2]}
    training = dev.training_cells(cells, {1, 3, 5, 7, 9} - {7, 9})
    assert training == {
        ("apple", 2): tuple(
            sorted([1, 3, 5], key=lambda i: dev.cell_key(i, "apple"))
        )
    }


def _pool_hash(image_id: int) -> int:
    digest = hashlib.sha256(str(image_id).encode()).hexdigest()
    return int(digest[:16], 16)


def _apple_instances() -> dict[str, dict[str, Any]]:
    train = {1000 * n + j: {"apple": n} for n in dev.COUNTS for j in range(12)}
    return _instances(train, {9: {}, 5: {"bear": 1}})


def test_build_split_without_hashes_applies_the_id_part_only() -> None:
    instances = _apple_instances()
    split = dev.build_split(instances, {"coco-fresh": {2000, 77}}, None)
    images = set(dev.coco_images(instances))
    assert split.pool == frozenset(images - {2000})
    assert split.exclusion == (
        dev.Removal(2000, "id", "coco-fresh:2000", None),
    )
    cells = dev.count_cells(instances, split.pool)
    assert split.dev == dev.build_dev(cells)
    assert split.dev_closure == ()
    assert split.training == dev.training_cells(
        cells, split.pool - split.dev.images
    )


def test_build_split_applies_both_hash_closures_in_order() -> None:
    instances = _apple_instances()
    plain = dev.build_split(instances, {"coco-fresh": {2000}}, None)
    pool = {i: _pool_hash(i) for i in dev.coco_images(instances)}
    pool[3000] = 0xFF
    exclusion = {"imagenet-val:x": 0xFC, "flickr30k:y": 0xF0}
    shifted = dev.build_split(
        instances,
        {"coco-fresh": {2000}},
        dev.SplitHashes(pool, exclusion),
    )
    assert shifted.exclusion == (
        dev.Removal(2000, "id", "coco-fresh:2000", None),
        dev.Removal(3000, "hash", "imagenet-val:x", 2),
    )
    assert shifted.pool == plain.pool - {3000}
    cells = dev.count_cells(instances, shifted.pool)
    assert shifted.dev == dev.build_dev(cells)
    near_dev = min(shifted.dev.images)
    twin = min(
        image for image in shifted.pool - shifted.dev.images if image > 1000
    )
    pool[twin] = pool[near_dev] ^ 1
    split = dev.build_split(
        instances,
        {"coco-fresh": {2000}},
        dev.SplitHashes(pool, exclusion),
    )
    assert split.dev == shifted.dev
    assert split.dev_closure == (dev.Removal(twin, "hash", f"D:{near_dev}", 1),)
    assert split.training == dev.training_cells(
        cells, split.pool - split.dev.images - {twin}
    )


def test_fitting_set_caps_each_count_in_key_order() -> None:
    training = {
        ("apple", 2): (1, 2, 3),
        ("bear", 2): (1, 4),
        ("apple", 3): (8,),
    }
    fitting = dev.fitting_set(training, cap=3)
    at_two = sorted(
        ((c, i) for c in ("apple", "bear") for i in training[(c, 2)]),
        key=lambda t: dev.cell_key(t[1], t[0]),
    )[:3]
    expected = [dev.CellItem(c, 2, i) for c, i in at_two]
    expected.append(dev.CellItem("apple", 3, 8))
    assert fitting == tuple(expected)
    assert dev.FIT_CAP == 2222


def _sampler_training() -> dict[tuple[str, int], tuple[int, ...]]:
    sizes = {
        "apple": {2: 9, 3: 16, 4: 4},
        "bear": {2: 100, 3: 44},
        "cat": {2: 50, 3: 3},
        "dog": {2: 4},
    }
    return {k: tuple(v) for k, v in _cells(sizes).items()}


def test_sampler_counts_need_five_cells_at_two_counts() -> None:
    assert dev.sampler_counts(_sampler_training()) == {
        "apple": {2: 9, 3: 16},
        "bear": {2: 100, 3: 44},
    }


def test_sampler_probabilities_follow_square_root_of_cells() -> None:
    eligible = dev.sampler_counts(_sampler_training())
    assert dev.category_probabilities(eligible) == pytest.approx(
        {"apple": 5 / 17, "bear": 12 / 17}
    )
    assert dev.count_probabilities(eligible) == pytest.approx(
        {
            ("apple", 2): 5 / 34,
            ("apple", 3): 5 / 34,
            ("bear", 2): 6 / 17,
            ("bear", 3): 6 / 17,
        }
    )
    assert dev.draws_per_cell(eligible) == pytest.approx(
        {
            ("apple", 2): 5 / 34 * 10_000 / 9,
            ("apple", 3): 5 / 34 * 10_000 / 16,
            ("bear", 2): 6 / 17 * 10_000 / 100,
            ("bear", 3): 6 / 17 * 10_000 / 44,
        }
    )


def test_sampler_statistics_report_the_measured_shares() -> None:
    stats = dev.sampler_statistics(_sampler_training())
    assert stats.categories == ("apple", "bear")
    assert stats.dropped == ("cat", "dog")
    assert stats.category_share == pytest.approx(
        {"apple": 5 / 17, "bear": 12 / 17}
    )
    assert stats.count_share == pytest.approx({2: 0.5, 3: 0.5})
    assert stats.share_at_count == {
        2: pytest.approx({"apple": 5 / 17, "bear": 12 / 17}),
        3: pytest.approx({"apple": 5 / 17, "bear": 12 / 17}),
    }
    assert stats.max_draws_per_cell == pytest.approx(5 / 34 * 10_000 / 9)


def _ordered(images: tuple[int, ...], category: str) -> tuple[int, ...]:
    return tuple(sorted(images, key=lambda i: dev.cell_key(i, category)))


def test_water_fill_levels_categories_then_byte_order_remainder() -> None:
    sizes = {"cat": {2: 10}, "apple": {2: 5}, "bear": {2: 2}, "dog": {2: 8}}
    training = {k: tuple(v) for k, v in _cells(sizes).items()}
    filled = dev.water_fill(training, {2: 9}, {"apple", "bear", "cat"})
    expected = {
        (c, 2): _ordered(training[(c, 2)], c)[:take]
        for c, take in (("apple", 4), ("bear", 2), ("cat", 3))
    }
    assert filled == expected


def test_water_fill_takes_everything_when_target_exceeds_cells() -> None:
    training = {("apple", 2): (3, 1), ("bear", 3): (5,)}
    filled = dev.water_fill(training, {2: 50, 3: 0}, {"apple", "bear"})
    assert filled == {
        ("apple", 2): _ordered((3, 1), "apple"),
        ("bear", 3): (),
    }


_FETCH = pathlib.Path(__file__).parents[1] / "results" / "phase4-fetch"


@pytest.mark.network
@pytest.mark.slow
def test_reproduces_the_protocol_counts_before_the_hash_parts() -> None:
    annotations = phase3_registry.fetch_pinned(p4.COCO_FILES[0])
    digest = hashlib.sha256(annotations.read_bytes()).hexdigest()
    assert digest == p4.COCO_FILES[0].sha256
    fresh = pipe.load_manifest(_FETCH / "manifest-coco-fresh.json")
    instances = dev.read_instances(annotations)
    split = dev.build_split(
        instances, {fresh.set_name: dev.manifest_ids(fresh)}, None
    )
    assert len(split.pool) == 116_556
    assert len(split.dev.quotas) == 28
    assert set(split.dev.quotas) - set(fresh.quotas) == {
        "bicycle",
        "horse",
        "potted plant",
        "skis",
        "suitcase",
        "teddy bear",
        "traffic light",
        "zebra",
    }
    assert len(set(split.dev.quotas) & set(fresh.quotas)) == 20
    assert len(split.dev.items) == len(split.dev.images) == 2_349
    assert len(split.dev.half("D_a")) == 1_242
    assert len(split.dev.half("D_b")) == 1_107
    per_n = [
        sum(len(v) for (_, n), v in split.training.items() if n == count)
        for count in dev.COUNTS
    ]
    assert per_n == [
        53_135,
        22_356,
        12_856,
        7_823,
        5_358,
        3_746,
        2_853,
        2_199,
        1_825,
    ]
    assert sum(per_n) == 112_151
    assert len(dev.fitting_set(split.training)) == 19_578
    stats = dev.sampler_statistics(split.training)
    assert len(stats.categories) == 78
    assert stats.dropped == ("hair drier", "toaster")
    assert round(stats.category_share["person"], 3) == 0.069
    assert round(stats.share_at_count[10]["person"], 3) == 0.104
    assert round(stats.count_share[2], 3) == 0.136
    assert round(stats.count_share[10], 3) == 0.074
    assert round(stats.max_draws_per_cell, 3) == 5.234
