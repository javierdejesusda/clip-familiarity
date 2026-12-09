"""Tests the Phase 5 step-B training cells, counting sampler and CD and DM."""

from collections import Counter
from collections.abc import Mapping
import hashlib
import itertools
import json
import math
import pathlib
from typing import Any
import zipfile

import numpy as np
import pytest

from clipfam import captions
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data as data
from clipfam import phase5_devsplit as dev
from clipfam import phase5_registry
from clipfam import phase5_sampler as sampler
from clipfam.analysis import phase5_metrics as metrics

_FETCH = pathlib.Path("results/phase4-fetch")
_NAMES = ("cat", "dog", "knife", "person", "sheep")
_TEMPLATES = (
    "a photo of {n} {plural}.",
    "{n} {plural}.",
    "there are {n} {plural} in the picture.",
    "an image with {n} {plural}.",
)


def _cells(
    sizes: Mapping[tuple[str, int], int],
) -> dict[dev.Cell, tuple[int, ...]]:
    """Builds training cells with distinct image ids per (category, N)."""
    cells = {}
    next_id = 1
    for cell, size in sizes.items():
        cells[cell] = tuple(range(next_id, next_id + size))
        next_id += size
    return cells


def _training() -> dict[dev.Cell, tuple[int, ...]]:
    return _cells(
        {
            ("cat", 2): 40,
            ("cat", 3): 6,
            ("cat", 4): 4,
            ("dog", 2): 9,
            ("dog", 5): 5,
            ("knife", 2): 30,
            ("knife", 10): 8,
            ("person", 2): 100,
            ("person", 3): 50,
            ("person", 10): 20,
            ("sheep", 2): 12,
            ("sheep", 6): 7,
            ("bus", 2): 50,
        }
    )


def test_sampler_eligibility_follows_the_section_one_rule() -> None:
    counting = sampler.CountingSampler(_training())
    assert counting.eligible == dev.sampler_counts(_training())
    assert "bus" not in counting.eligible
    assert counting.eligible["cat"] == {2: 40, 3: 6}


def test_required_images_cover_every_cell_the_sampler_can_draw() -> None:
    training = _training()
    expected = sorted(
        image_id
        for category, by_n in dev.sampler_counts(training).items()
        for n in by_n
        for image_id in training[(category, n)]
    )
    assert sampler.required_images(training) == tuple(expected)


def test_each_step_holds_four_distinct_single_category_blocks() -> None:
    counting = sampler.CountingSampler(_training())
    for step in range(50):
        batch = counting.draw()
        assert batch.step == step
        assert len(batch.cells) == 64
        assert len(batch.blocks) == 4
        assert len(set(batch.categories)) == 4
        for category, block in zip(batch.categories, batch.blocks, strict=True):
            assert len(block) == 16
            assert {cell.category for cell in block} == {category}
        assert batch.cells == tuple(itertools.chain(*batch.blocks))


def test_cells_are_drawn_from_eligible_counts_of_their_category() -> None:
    training = _training()
    counting = sampler.CountingSampler(training)
    for _ in range(50):
        for cell in counting.draw().cells:
            assert cell.count in counting.eligible[cell.category]
            assert cell.image_id in training[(cell.category, cell.count)]


def test_draws_are_reproducible_from_the_seed_and_default_to_zero() -> None:
    def run(**kwargs: int) -> list[sampler.CountBatch]:
        counting = sampler.CountingSampler(_training(), **kwargs)
        return [counting.draw() for _ in range(5)]

    assert run() == run(seed=0)
    assert run(seed=1) != run(seed=0)
    assert sampler.DEFAULT_SEED == 0


def _inclusion(probabilities: Mapping[str, float]) -> dict[str, float]:
    """Exact inclusion probability of 4 draws without replacement."""
    inclusion = dict.fromkeys(probabilities, 0.0)
    for order in itertools.permutations(probabilities, 4):
        p, left = 1.0, 1.0
        for category in order:
            p *= probabilities[category] / left
            left -= probabilities[category]
        for category in order:
            inclusion[category] += p
    return inclusion


def test_categories_are_drawn_in_turn_proportional_to_square_root() -> None:
    training = _training()
    probabilities = dev.category_probabilities(dev.sampler_counts(training))
    counting = sampler.CountingSampler(training)
    steps = 3000
    first: Counter[str] = Counter()
    included: Counter[str] = Counter()
    for _ in range(steps):
        batch = counting.draw()
        first[batch.categories[0]] += 1
        included.update(batch.categories)
    for category, p in probabilities.items():
        assert first[category] / steps == pytest.approx(p, abs=0.03)
    for category, p in _inclusion(probabilities).items():
        assert included[category] / steps == pytest.approx(p, abs=0.03)


def test_counts_are_uniform_over_eligible_counts_and_cells_within() -> None:
    training = _training()
    counting = sampler.CountingSampler(training)
    by_count: Counter[int] = Counter()
    by_image: Counter[int] = Counter()
    for _ in range(1500):
        for cell in counting.draw().cells:
            if cell.category == "person":
                by_count[cell.count] += 1
                if cell.count == 10:
                    by_image[cell.image_id] += 1
    total = sum(by_count.values())
    for n in (2, 3, 10):
        assert by_count[n] / total == pytest.approx(1 / 3, abs=0.03)
    assert set(by_image) == set(training[("person", 10)])
    expected = by_count[10] / 20
    assert max(by_image.values()) < 1.6 * expected
    assert min(by_image.values()) > 0.5 * expected


def test_each_cell_carries_its_template_captions_and_readout() -> None:
    counting = sampler.CountingSampler(_training())
    templates: Counter[int] = Counter()
    for _ in range(200):
        for cell in counting.draw().cells:
            templates[cell.template] += 1
            plural = phase5_registry.PLURALS[cell.category]
            assert cell.captions == tuple(
                _TEMPLATES[cell.template].format(
                    n=captions.number_word(n), plural=plural
                )
                for n in range(2, 11)
            )
            assert cell.target == cell.count - 2
            assert cell.readout == metrics.readout_captions(plural)
    total = sum(templates.values())
    assert set(templates) == {0, 1, 2, 3}
    for count in templates.values():
        assert count / total == pytest.approx(0.25, abs=0.02)


def test_count_captions_spell_the_counts_in_the_chosen_template() -> None:
    texts = sampler.count_captions("person", 3, 2)
    assert sampler.TEMPLATES == _TEMPLATES
    assert texts[0] == "there are two people in the picture."
    assert texts[1] == "there are three people in the picture."
    assert texts[8] == "there are ten people in the picture."
    assert sampler.count_captions("knife", 10, 1)[-1] == "ten knives."


def test_count_captions_reject_a_count_outside_two_to_ten() -> None:
    with pytest.raises(ValueError, match="count"):
        sampler.count_captions("person", 11, 0)
    with pytest.raises(ValueError, match="template"):
        sampler.count_captions("person", 3, 4)


def test_test_categories_are_the_categories_of_ranking_items() -> None:
    manifest = pipe.Manifest(
        p4.COCO_FRESH,
        "available",
        {},
        (
            {"category": "person", "ranking": True},
            {"category": "dog", "ranking": True},
            {"category": "cat", "ranking": False},
        ),
        "c" * 64,
    )
    assert sampler.test_categories(manifest) == frozenset({"person", "dog"})


def _world_cells() -> dict[dev.Cell, tuple[int, ...]]:
    return _cells(
        {
            ("person", 2): 30,
            ("person", 3): 12,
            ("dog", 2): 6,
            ("dog", 3): 6,
            ("cat", 2): 20,
            ("cat", 3): 8,
            ("cat", 4): 3,
            ("knife", 2): 9,
            ("knife", 3): 5,
            ("sheep", 2): 9,
            ("sheep", 3): 6,
            ("bus", 2): 7,
            ("bus", 3): 2,
            ("apple", 2): 14,
        }
    )


def test_cd_keeps_the_non_test_categories_and_reports_them() -> None:
    training = _world_cells()
    cd = sampler.cd_cells(training, frozenset({"person", "dog"}))
    assert set(cd.training) == {
        cell for cell in training if cell[0] not in {"person", "dog"}
    }
    assert all(cd.training[c] == training[c] for c in cd.training)
    assert cd.sampled == ("cat", "knife", "sheep")
    assert cd.cells_per_n == {
        2: 20 + 9 + 9 + 7 + 14,
        3: 8 + 5 + 6 + 2,
        **{n: 3 if n == 4 else 0 for n in range(4, 11)},
    }
    assert cd.eligible_per_n == {
        n: {2: 3, 3: 3}.get(n, 0) for n in range(2, 11)
    }
    statistics = dev.sampler_statistics(cd.training)
    assert cd.count_share == statistics.count_share


def test_dm_takes_test_and_largest_non_test_categories() -> None:
    training = _world_cells()
    test = frozenset({"person", "dog"})
    cd = sampler.cd_cells(training, test)
    dm = sampler.dm_cells(training, test, cd)
    assert dm.categories == ("cat", "dog", "person")
    filled = dev.water_fill(training, cd.cells_per_n, set(dm.categories))
    assert dm.training == {c: v for c, v in filled.items() if v}
    assert {c: len(v) for c, v in dm.training.items() if c[1] == 3} == {
        ("cat", 3): 8,
        ("dog", 3): 6,
        ("person", 3): 7,
    }
    assert dm.cells_per_n == {
        n: {2: 56, 3: 21, 4: 3}.get(n, 0) for n in range(2, 11)
    }


def test_dm_ties_in_training_cells_break_in_byte_order() -> None:
    training = _cells(
        {
            ("person", 2): 9,
            ("person", 3): 9,
            ("dog", 2): 8,
            ("dog", 3): 8,
            ("cat", 2): 8,
            ("cat", 3): 8,
            ("bus", 2): 16,
        }
    )
    test = frozenset({"person"})
    cd = sampler.cd_cells(training, test)
    assert cd.sampled == ("cat", "dog")
    dm = sampler.dm_cells(training, test, cd)
    assert dm.categories == ("bus", "person")


def test_lost_eligibility_reports_counts_below_the_floor() -> None:
    before = _cells({("microwave", 2): 30, ("microwave", 3): 7})
    after = {
        ("microwave", 2): before[("microwave", 2)],
        ("microwave", 3): before[("microwave", 3)][:4],
    }
    assert sampler.lost_eligibility(before, after) == (
        sampler.LostCount("microwave", 3, 7, 4),
    )
    assert sampler.lost_eligibility(before, before) == ()


def _split_instances(
    images: Mapping[int, Mapping[str, int]],
) -> dict[str, Any]:
    names = sorted({name for counts in images.values() for name in counts})
    ids = {name: index + 1 for index, name in enumerate(names)}
    annotations = [
        {"image_id": image_id, "category_id": ids[name], "iscrowd": 0}
        for image_id, counts in images.items()
        for name, count in counts.items()
        for _ in range(count)
    ]
    table = {
        "images": [{"id": image_id} for image_id in images],
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for n, i in ids.items()],
    }
    empty: dict[str, list[Any]] = {
        "images": [],
        "annotations": [],
        "categories": [],
    }
    return {"train2017": table, "val2017": empty}


def _pin(filename: str, content: bytes) -> phase3_registry.HubFile:
    return phase3_registry.HubFile(
        "test/repo",
        "0" * 40,
        filename,
        len(content),
        hashlib.sha256(content).hexdigest(),
        "dataset",
    )


class _World:
    """A prepared split on synthetic annotations and cached hashes."""

    def __init__(self, root: pathlib.Path) -> None:
        images = {k: {"cat": 2 + (k - 1) // 12} for k in range(1, 109)}
        images.update({k: {"dog": 2} for k in range(109, 121)})
        self.instances = _split_instances(images)
        zip_path = root / "annotations_trainval2017.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            for split, table in self.instances.items():
                archive.writestr(
                    f"annotations/instances_{split}.json", json.dumps(table)
                )
        blob = zip_path.read_bytes()
        rng = np.random.default_rng(0)
        self.pool_hashes = {
            k: int(rng.integers(0, 2**63)) for k in sorted(images)
        }
        self.fresh = pipe.Manifest(
            p4.COCO_FRESH,
            "available",
            {},
            ({"image_id": 120, "dhash": f"{self.pool_hashes[1]:016x}"},),
            "c" * 64,
        )
        self.points = pipe.Manifest(
            p4.PIXMO_POINTS,
            "available",
            {},
            ({"image_id": "ab" * 32, "dhash": f"{2**62:016x}"},),
            "d" * 64,
        )

        def load_manifest(path: pathlib.Path) -> pipe.Manifest:
            name = path.name.removeprefix("manifest-").removesuffix(".json")
            return {p4.COCO_FRESH: self.fresh, p4.PIXMO_POINTS: self.points}[
                name
            ]

        self.sources = data.Sources(
            fetch=lambda pin: zip_path,
            load_manifest=load_manifest,
            coco_files=(
                _pin("annotations_trainval2017.zip", blob),
                _pin("train2017.zip", b"train"),
                _pin("val2017.zip", b"val"),
            ),
        )
        self.results = root / "results"
        self.cache = root / "cache"
        self.manifests = root / "manifests"
        self.others = {
            "imagenet": {"7": 2**61},
            "flickr30k": {"111.jpg": 2**60},
            "countbench": {"0": 2**59},
        }
        self.pins: dict[str, Any] = {
            "coco": data._file_pins(self.sources.coco_files),
            "imagenet": {"repo": "imagenet", "revision": "1", "files": []},
            "flickr30k": {"repo": "flickr", "revision": "2", "files": {}},
            "countbench": {"repo": "countbench", "revision": "3"},
            "manifests": {
                p4.COCO_FRESH: self.fresh.sha256,
                p4.PIXMO_POINTS: self.points.sha256,
            },
            "dhash_max_distance": p4.DHASH_MAX_DISTANCE,
        }
        self.write_cache(
            "coco", {str(k): v for k, v in self.pool_hashes.items()}
        )
        for name, hashes in self.others.items():
            self.write_cache(name, hashes)
        self.split = self.expected_split()
        self.write_split(self.split)

    def write_cache(self, name: str, hashes: Mapping[str, int]) -> None:
        data._cached(
            self.cache / f"dhash-{name}.json",
            self.pins[name],
            lambda: hashes,
        )

    def expected_split(self) -> dev.Split:
        _, exclusion, _ = data.reference_sets(self.manifests, self.sources)
        labels = {
            "imagenet": data.IMAGENET_LABEL,
            "flickr30k": data.FLICKR_LABEL,
            "countbench": data.T2_LABEL,
        }
        for name, label in labels.items():
            exclusion.update(
                {f"{label}:{k}": v for k, v in self.others[name].items()}
            )
        return dev.build_split(
            self.instances,
            {data.COCO_FRESH_LABEL: frozenset({120})},
            dev.SplitHashes(self.pool_hashes, exclusion),
        )

    def write_split(self, split: dev.Split) -> None:
        record = data.split_record(
            split, dev.fitting_set(split.training), self.pins
        )
        phase4_run._write(
            self.results / data.SPLIT_FILE, phase4_run._canonical(record)
        )

    def load(self) -> dev.Split:
        return sampler.load_training(
            results_dir=self.results,
            cache_dir=self.cache,
            manifests_dir=self.manifests,
            sources=self.sources,
        )


def test_load_training_rebuilds_the_training_cells(
    tmp_path: pathlib.Path,
) -> None:
    world = _World(tmp_path)
    split = world.load()
    assert split.training == world.split.training
    assert split.dev == world.split.dev
    assert any(r.reason == "hash" for r in split.exclusion)
    assert len(split.dev_closure) == 0
    assert split.training


def test_load_training_raises_when_the_counts_differ(
    tmp_path: pathlib.Path,
) -> None:
    world = _World(tmp_path)
    path = world.results / data.SPLIT_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["counts"]["training_cells_per_n"]["2"] += 1
    record["counts"]["training_cells"] += 1
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(p4.IntegrityError, match="training_cells"):
        world.load()


def test_load_training_raises_on_a_cache_with_other_pins(
    tmp_path: pathlib.Path,
) -> None:
    world = _World(tmp_path)
    (world.cache / "dhash-imagenet.json").unlink()
    world.pins = {**world.pins, "imagenet": {"repo": "other"}}
    world.write_cache("imagenet", world.others["imagenet"])
    with pytest.raises(p4.IntegrityError, match="other pins"):
        world.load()


def test_load_training_raises_on_a_missing_cache(
    tmp_path: pathlib.Path,
) -> None:
    world = _World(tmp_path)
    (world.cache / "dhash-flickr30k.json").unlink()
    with pytest.raises(p4.IntegrityError, match="dhash-flickr30k"):
        world.load()


def test_load_training_raises_on_other_annotations_or_manifests(
    tmp_path: pathlib.Path,
) -> None:
    world = _World(tmp_path)
    world.fresh = pipe.Manifest(
        p4.COCO_FRESH, "available", {}, world.fresh.items, "e" * 64
    )
    with pytest.raises(p4.IntegrityError, match="manifests"):
        world.load()
    (tmp_path / "other").mkdir()
    world = _World(tmp_path / "other")
    world.sources = data.Sources(
        fetch=world.sources.fetch,
        load_manifest=world.sources.load_manifest,
        coco_files=(
            _pin("annotations_trainval2017.zip", b"other"),
            *world.sources.coco_files[1:],
        ),
    )
    with pytest.raises(p4.IntegrityError, match="coco"):
        world.load()


@pytest.mark.network
@pytest.mark.slow
def test_reproduces_the_protocol_cd_and_dm_numbers() -> None:
    annotations = phase3_registry.fetch_pinned(p4.COCO_FILES[0])
    fresh = pipe.load_manifest(_FETCH / "manifest-coco-fresh.json")
    split = dev.build_split(
        dev.read_instances(annotations),
        {fresh.set_name: dev.manifest_ids(fresh)},
        None,
    )
    test = sampler.test_categories(fresh)
    assert len(test) == 24
    cd = sampler.cd_cells(split.training, test)
    assert sum(cd.cells_per_n.values()) == 46_304
    assert cd.cells_per_n[10] == 204
    assert len(cd.sampled) == 54
    assert len(cd.training[("microwave", 3)]) == 7
    dm = sampler.dm_cells(split.training, test, cd)
    assert len(dm.categories) == 54
    assert len(set(dm.categories) - test) == 30
    assert dm.cells_per_n == cd.cells_per_n
    assert list(dm.eligible_per_n.values()) == [
        54, 54, 54, 54, 53, 53, 49, 46, 15
    ]  # fmt: skip
    assert list(cd.eligible_per_n.values()) == [
        54, 54, 53, 47, 43, 37, 32, 26, 20
    ]  # fmt: skip
    assert math.isclose(dm.count_share[10], 0.031, abs_tol=5e-4)
    assert math.isclose(cd.count_share[10], 0.052, abs_tol=5e-4)
