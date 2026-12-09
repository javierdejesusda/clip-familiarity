import argparse
import concurrent.futures
import csv
import dataclasses
import functools
import hashlib
import http.client
import io
import itertools
import json
import pathlib
import threading
from typing import Any
from typing import BinaryIO
import zipfile

import huggingface_hub
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clipfam import fetch
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_data as data
from clipfam import phase5_devsplit as dev
from clipfam import phase5_parity as parity

CAT = 1
DOG = 2
CATEGORIES = [{"id": CAT, "name": "cat"}, {"id": DOG, "name": "dog"}]
IMAGENET_ROWS = 36
IMAGENET_CLASSES = 3
FLICKR_FILES = ("111.jpg", "222.jpg")
T3_IMAGE = "ab" * 32


def _jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _dhash(image: bytes) -> int:
    return p4.difference_hash(p4.decode_rgb(image))


def _pin(filename: str, content: bytes) -> phase3_registry.HubFile:
    return phase3_registry.HubFile(
        "test/repo",
        "0" * 40,
        filename,
        len(content),
        hashlib.sha256(content).hexdigest(),
        "dataset",
    )


def _stored_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _parquet(table: pa.Table, row_group_size: int = 5) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(table, buffer, row_group_size=row_group_size)
    return buffer.getvalue()


def _images_column(images: list[bytes]) -> pa.Array:
    return pa.array(
        [{"bytes": image, "path": None} for image in images],
        type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )


@dataclasses.dataclass
class World:
    """A tiny synthetic copy of every source the data stage reads."""

    root: pathlib.Path
    blobs: dict[str, bytes]
    coco: dict[int, bytes]
    imagenet: list[bytes]
    labels: list[int]
    flickr: dict[str, bytes]
    countbench: list[bytes]
    manifests: dict[str, pipe.Manifest]
    sources: data.Sources
    reads: list[tuple[str, int, int]]
    shards: list[str]


def _instances(
    annotations: dict[int, tuple[int, int]], split_of: dict[int, str]
) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    next_id = 1
    for split in ("train2017", "val2017"):
        images = []
        rows = []
        for image_id in sorted(annotations):
            if split_of[image_id] != split:
                continue
            images.append({"id": image_id, "file_name": f"{image_id:012d}.jpg"})
            category, n = annotations[image_id]
            for _ in range(n):
                rows.append(
                    {
                        "id": next_id,
                        "image_id": image_id,
                        "category_id": category,
                        "iscrowd": 0,
                    }
                )
                next_id += 1
        tables[split] = {
            "images": images,
            "annotations": rows,
            "categories": CATEGORIES,
        }
    return tables


def _dev_image() -> int:
    annotations = {k: (CAT, 2 + (k - 1) // 10) for k in range(1, 91)}
    split_of = {k: "train2017" for k in annotations}
    split = dev.build_split(_instances(annotations, split_of), {}, None)
    return split.dev.items[0].image_id


def _world(root: pathlib.Path) -> World:
    imagenet = [_jpeg(1000 + i) for i in range(IMAGENET_ROWS)]
    labels = [i % IMAGENET_CLASSES for i in range(IMAGENET_ROWS)]
    flickr = {name: _jpeg(2000 + i) for i, name in enumerate(FLICKR_FILES)}
    countbench = [_jpeg(3000 + i) for i in range(3)]
    t3_bytes = _jpeg(4000)
    fresh_far = _jpeg(4001)

    coco = {k: _jpeg(k) for k in range(1, 100)}
    annotations = {k: (CAT, 2 + (k - 1) // 10) for k in range(1, 91)}
    annotations.update(
        {
            91: (DOG, 3),
            92: (DOG, 3),
            93: (DOG, 3),
            94: (DOG, 3),
            95: (DOG, 3),
            96: (DOG, 3),
            97: (DOG, 2),
            98: (DOG, 4),
            99: (DOG, 4),
        }
    )
    coco[91] = imagenet[4]
    coco[92] = flickr["222.jpg"]
    coco[93] = countbench[1]
    coco[94] = t3_bytes
    coco[96] = fresh_far
    coco[97] = coco[_dev_image()]
    split_of = {k: "val2017" if k % 3 == 0 else "train2017" for k in coco}
    instances = _instances(annotations, split_of)

    blobs: dict[str, bytes] = {}
    blobs["annotations_trainval2017.zip"] = _stored_zip(
        {
            f"annotations/instances_{split}.json": json.dumps(table).encode()
            for split, table in instances.items()
        }
    )
    for split in ("train2017", "val2017"):
        members = {f"{split}/": b""}
        for image_id, image in coco.items():
            if split_of[image_id] == split:
                members[f"{split}/{image_id:012d}.jpg"] = image
        blobs[f"{split}.zip"] = _stored_zip(members)

    flickr_zip = io.BytesIO()
    with zipfile.ZipFile(flickr_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("images_flickr_1k_test/", b"")
        for name, image in flickr.items():
            archive.writestr(f"images_flickr_1k_test/{name}", image)
            archive.writestr(f"__MACOSX/images_flickr_1k_test/._{name}", b"x")
        archive.writestr("images_flickr_1k_test/333.jpg", b"not an image")
    blobs["images_flickr_1k_test.zip"] = flickr_zip.getvalue()
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(
        ["sentids", "imgid", "split", "filename", "tokens", "raw", "sentid"]
    )
    for i, name in enumerate(FLICKR_FILES):
        writer.writerow(["[1]", f"[{i}]", "test", name, "[]", "[]", "1"])
    blobs["test_1k_flickr.csv"] = text.getvalue().encode()

    blobs["data/test-00000-of-00001.parquet"] = _parquet(
        pa.table(
            {
                "image": _images_column(countbench),
                "text": ["two cats", "three dogs", "four birds"],
                "question": ["q", "q", "q"],
                "number": [2, 3, 4],
            }
        )
    )
    shards = ["data/validation-00000.parquet", "data/validation-00001.parquet"]
    half = IMAGENET_ROWS // 2
    for index, name in enumerate(shards):
        rows = slice(index * half, (index + 1) * half)
        blobs[name] = _parquet(
            pa.table(
                {
                    "image": _images_column(imagenet[rows]),
                    "label": pa.array(labels[rows], type=pa.int64()),
                }
            )
        )

    manifests = {
        p4.COCO_FRESH: pipe.Manifest(
            p4.COCO_FRESH,
            "available",
            {},
            (
                {"image_id": 95, "dhash": f"{_dhash(coco[95]):016x}"},
                {"image_id": 5000, "dhash": f"{_dhash(fresh_far):016x}"},
            ),
            "c" * 64,
        ),
        p4.PIXMO_POINTS: pipe.Manifest(
            p4.PIXMO_POINTS,
            "available",
            {},
            ({"image_id": T3_IMAGE, "dhash": f"{_dhash(t3_bytes):016x}"},),
            "d" * 64,
        ),
    }

    files = root / "hub"
    files.mkdir()
    for name, blob in blobs.items():
        path = files / name.replace("/", "_")
        path.write_bytes(blob)
    reads: list[tuple[str, int, int]] = []
    opened: list[str] = []

    def fetch_file(pin: phase3_registry.HubFile) -> pathlib.Path:
        return files / pin.filename.replace("/", "_")

    def range_reader(pin: phase3_registry.HubFile) -> p4.RangeReader:
        blob = blobs[pin.filename]

        def read(start: int, length: int) -> bytes:
            reads.append((pin.filename, start, length))
            return blob[start : start + length]

        return read

    def open_shard(name: str) -> BinaryIO:
        opened.append(name)
        return io.BytesIO(blobs[name])

    def load_manifest(path: pathlib.Path) -> pipe.Manifest:
        name = path.name.removeprefix("manifest-").removesuffix(".json")
        return manifests[name]

    sources = data.Sources(
        fetch=fetch_file,
        range_reader=range_reader,
        open_shard=open_shard,
        load_manifest=load_manifest,
        coco_files=tuple(
            _pin(name, blobs[name])
            for name in (
                "annotations_trainval2017.zip",
                "train2017.zip",
                "val2017.zip",
            )
        ),
        imagenet_files=tuple(shards),
        imagenet_classes=IMAGENET_CLASSES,
        flickr_files=(
            _pin(
                "images_flickr_1k_test.zip",
                blobs["images_flickr_1k_test.zip"],
            ),
            _pin("test_1k_flickr.csv", blobs["test_1k_flickr.csv"]),
        ),
        countbench_file=_pin(
            "data/test-00000-of-00001.parquet",
            blobs["data/test-00000-of-00001.parquet"],
        ),
    )
    return World(
        root,
        blobs,
        coco,
        imagenet,
        labels,
        flickr,
        countbench,
        manifests,
        sources,
        reads,
        opened,
    )


def _prepare(world: World, workers: int = 1) -> pathlib.Path:
    return data.prepare_split(
        results_dir=world.root / "results",
        data_dir=world.root / "data",
        cache_dir=world.root / "cache",
        manifests_dir=world.root / "manifests",
        workers=workers,
        sources=world.sources,
    )


@pytest.fixture
def world(tmp_path: pathlib.Path) -> World:
    return _world(tmp_path)


@pytest.fixture
def prepared(world: World) -> tuple[World, pathlib.Path]:
    return world, _prepare(world)


def _json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_hash_coco_hashes_every_image_over_several_spans(world: World) -> None:
    instances = dev.read_instances(
        world.sources.fetch(world.sources.coco_files[0])
    )
    with data.executor(1) as pool:
        hashes = data.hash_coco(
            instances, world.sources, pool, span_bytes=4_000
        )
    assert hashes == {k: _dhash(image) for k, image in world.coco.items()}
    image_reads = [r for r in world.reads if r[2] > 1_000]
    assert len(image_reads) > 4


@pytest.mark.parametrize(
    "failure",
    [OSError("reset"), http.client.IncompleteRead(b"")],
    ids=["os-error", "incomplete-read"],
)
def test_hash_coco_retries_a_failed_span_read(
    world: World, failure: Exception
) -> None:
    reader = world.sources.range_reader
    failed: list[int] = []
    with zipfile.ZipFile(io.BytesIO(world.blobs["train2017.zip"])) as archive:
        starts = {i.header_offset for i in archive.infolist() if i.file_size}

    def flaky(pin: phase3_registry.HubFile) -> p4.RangeReader:
        read = reader(pin)

        def once(start: int, length: int) -> bytes:
            if pin.filename == "train2017.zip" and start in starts:
                if failed:
                    return read(start, length)
                failed.append(start)
                raise failure
            return read(start, length)

        return once

    sources = dataclasses.replace(world.sources, range_reader=flaky)
    instances = dev.read_instances(sources.fetch(sources.coco_files[0]))
    with data.executor(1) as pool:
        hashes = data.hash_coco(instances, sources, pool, span_bytes=4_000)
    assert failed
    assert hashes == {k: _dhash(image) for k, image in world.coco.items()}


def test_hash_coco_runs_in_worker_processes(world: World) -> None:
    instances = dev.read_instances(
        world.sources.fetch(world.sources.coco_files[0])
    )
    with data.executor(2) as pool:
        hashes = data.hash_coco(
            instances, world.sources, pool, span_bytes=20_000
        )
    assert hashes == {k: _dhash(image) for k, image in world.coco.items()}


def _replace_image(world: World, image_id: int, content: bytes) -> None:
    split = "val2017" if image_id % 3 == 0 else "train2017"
    with zipfile.ZipFile(io.BytesIO(world.blobs[f"{split}.zip"])) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members[f"{split}/{image_id:012d}.jpg"] = content
    world.blobs[f"{split}.zip"] = _stored_zip(members)
    pins = list(world.sources.coco_files)
    index = 1 if split == "train2017" else 2
    pins[index] = _pin(f"{split}.zip", world.blobs[f"{split}.zip"])
    world.sources = dataclasses.replace(world.sources, coco_files=tuple(pins))


def test_hash_coco_raises_on_an_undecodable_image(world: World) -> None:
    _replace_image(world, 3, b"not an image")
    instances = dev.read_instances(
        world.sources.fetch(world.sources.coco_files[0])
    )
    with (
        data.executor(1) as pool,
        pytest.raises(p4.IntegrityError, match=r"val2017/000000000003\.jpg"),
    ):
        data.hash_coco(instances, world.sources, pool)


def test_hash_coco_rejects_a_member_with_a_bad_crc(world: World) -> None:
    blob = world.blobs["val2017.zip"]
    start = blob.index(world.coco[3])
    world.blobs["val2017.zip"] = blob[:start] + b"" + blob[start + 1 :]
    instances = dev.read_instances(
        world.sources.fetch(world.sources.coco_files[0])
    )
    with (
        data.executor(1) as pool,
        pytest.raises(p4.IntegrityError, match=r"CRC-32"),
    ):
        data.hash_coco(instances, world.sources, pool)


def _directory_reads(blob: bytes) -> int:
    reads: list[int] = []

    def read(start: int, length: int) -> bytes:
        reads.append(start)
        return blob[start : start + length]

    p4.zip_members(read, len(blob))
    return len(reads)


def _world_instances(world: World) -> dict[str, Any]:
    return dev.read_instances(world.sources.fetch(world.sources.coco_files[0]))


def _zip_reads(world: World, name: str) -> list[tuple[int, int]]:
    return [(start, length) for f, start, length in world.reads if f == name]


def test_save_coco_images_reads_one_span_per_zip(world: World) -> None:
    out = world.root / "saved"
    data.save_coco_images(
        world.coco, _world_instances(world), world.sources, out
    )
    for name in ("train2017.zip", "val2017.zip"):
        directory = _directory_reads(world.blobs[name])
        assert len(_zip_reads(world, name)) == directory + 1
    assert {int(p.stem) for p in out.glob("*.jpg")} == set(world.coco)
    for image_id, image in world.coco.items():
        assert (out / f"{image_id}.jpg").read_bytes() == image
    assert not list(out.glob("*.partial"))


def test_save_coco_images_reads_consecutive_spans(world: World) -> None:
    out = world.root / "saved"
    data.save_coco_images(
        world.coco,
        _world_instances(world),
        world.sources,
        out,
        span_bytes=4_000,
    )
    for name in ("train2017.zip", "val2017.zip"):
        reads = _zip_reads(world, name)
        spans = reads[_directory_reads(world.blobs[name]) :]
        members = world.blobs[name].count(b"PK\x03\x04") - 1
        assert 1 < len(spans) < members
        for (start, length), (following, _) in itertools.pairwise(spans):
            assert start + length == following
    for image_id, image in world.coco.items():
        assert (out / f"{image_id}.jpg").read_bytes() == image


def test_save_coco_images_rejects_a_member_with_a_bad_crc(
    world: World,
) -> None:
    blob = world.blobs["val2017.zip"]
    start = blob.index(world.coco[3])
    world.blobs["val2017.zip"] = blob[:start] + b"\1" + blob[start + 1 :]
    out = world.root / "saved"
    with pytest.raises(p4.IntegrityError, match=r"CRC-32"):
        data.save_coco_images([3], _world_instances(world), world.sources, out)
    assert not (out / "3.jpg").exists()


def test_save_coco_images_skips_existing_files(world: World) -> None:
    out = world.root / "saved"
    out.mkdir()
    (out / "4.jpg").write_bytes(b"kept")
    instances = _world_instances(world)
    data.save_coco_images([4, 5], instances, world.sources, out)
    assert (out / "4.jpg").read_bytes() == b"kept"
    assert (out / "5.jpg").read_bytes() == world.coco[5]
    world.reads.clear()
    data.save_coco_images([4, 5], instances, world.sources, out)
    assert world.reads == []


def test_save_coco_images_raises_on_a_member_absent_from_its_zip(
    world: World,
) -> None:
    instances = _world_instances(world)
    instances["train2017"]["images"].append(
        {"id": 500, "file_name": "000000000500.jpg"}
    )
    with pytest.raises(p4.IntegrityError, match=r"not in train2017\.zip"):
        data.save_coco_images(
            [500], instances, world.sources, world.root / "saved"
        )


def test_prepare_split_writes_the_split_schema(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, path = prepared
    assert path == world.root / "results" / "split.json"
    record = _json(path)
    assert set(record) == {
        "schema",
        "pins",
        "counts",
        "quotas",
        "dev",
        "fitting",
        "sampler",
    }
    assert record["schema"] == 1
    assert record["counts"] == {
        "pool_images": 93,
        "e_removed_by_id": 1,
        "e_removed_by_hash": 5,
        "dev_items": 45,
        "dev_a": 27,
        "dev_b": 18,
        "d_closure_removed": 1,
        "training_cells": 47,
        "training_cells_per_n": {
            "2": 5,
            "3": 5,
            "4": 7,
            "5": 5,
            "6": 5,
            "7": 5,
            "8": 5,
            "9": 5,
            "10": 5,
        },
        "fitting_cells": 47,
    }
    assert record["quotas"] == {"cat": 5}
    assert set(record["dev"][0]) == {"category", "count", "image_id", "half"}
    assert set(record["fitting"][0]) == {"category", "count", "image_id"}
    assert record["sampler"]["categories"] == ["cat"]
    assert record["sampler"]["dropped"] == ["dog"]
    assert set(record["sampler"]) == {
        "categories",
        "dropped",
        "category_share",
        "count_share",
        "share_at_count",
        "max_draws_per_cell",
    }


def test_prepare_split_records_every_source_pin(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, path = prepared
    pins = _json(path)["pins"]
    sources = world.sources
    assert pins["coco"]["files"] == {
        pin.filename: pin.sha256 for pin in sources.coco_files
    }
    assert pins["coco"]["revision"] == sources.coco_files[0].revision
    assert pins["imagenet"] == {
        "repo": parity.IMAGENET_REPO,
        "revision": parity.IMAGENET_REVISION,
        "files": list(sources.imagenet_files),
    }
    assert pins["flickr30k"]["files"] == {
        pin.filename: pin.sha256 for pin in sources.flickr_files
    }
    assert pins["countbench"]["files"] == {
        sources.countbench_file.filename: sources.countbench_file.sha256
    }
    assert pins["manifests"] == {
        p4.COCO_FRESH: "c" * 64,
        p4.PIXMO_POINTS: "d" * 64,
    }


def test_prepare_split_logs_every_removal_with_its_closure(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    lines = (world.root / "results" / "removals.jsonl").read_text("utf-8")
    removals = [json.loads(line) for line in lines.splitlines()]
    by_image = {r["image_id"]: r for r in removals}
    assert by_image[95] == {
        "image_id": 95,
        "reason": "id",
        "match": "coco-fresh:95",
        "distance": None,
        "closure": "E",
    }
    assert by_image[91]["match"] == "imagenet-val:4"
    assert by_image[92]["match"] == "flickr30k-1k:222"
    assert by_image[93]["match"] == "T2:1"
    assert by_image[94]["match"] == f"T3:{T3_IMAGE}"
    assert by_image[96]["match"] == "coco-fresh:5000"
    for image_id in (91, 92, 93, 94, 96):
        assert by_image[image_id]["reason"] == "hash"
        assert by_image[image_id]["distance"] == 0
        assert by_image[image_id]["closure"] == "E"
    assert by_image[97]["closure"] == "D"
    assert by_image[97]["match"] == f"D:{_dev_image()}"
    assert len(removals) == 7


def test_prepare_split_writes_the_imagenet_parity_subset(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    folder = world.root / "data" / "imagenet"
    labels = _json(folder / "labels.json")
    subset_10 = parity.parity_subset(world.labels, 10, n_classes=3).tolist()
    subset_1 = parity.parity_subset(world.labels, 1, n_classes=3).tolist()
    assert labels == {
        "revision": parity.IMAGENET_REVISION,
        "rows": {str(row): world.labels[row] for row in subset_10},
        "subset_1000": subset_1,
        "subset_10000": subset_10,
    }
    written = sorted(int(p.stem) for p in folder.glob("*.bin"))
    assert written == subset_10
    for row in subset_10:
        assert (folder / f"{row}.bin").read_bytes() == world.imagenet[row]


def test_prepare_split_caches_hashes_with_their_pins(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    cache = world.root / "cache"
    coco = _json(cache / "dhash-coco.json")
    assert coco["hashes"] == {
        str(k): f"{_dhash(image):016x}" for k, image in world.coco.items()
    }
    assert coco["pins"]["files"] == {
        pin.filename: pin.sha256 for pin in world.sources.coco_files
    }
    imagenet = _json(cache / "dhash-imagenet.json")
    assert imagenet["hashes"] == {
        str(i): f"{_dhash(image):016x}"
        for i, image in enumerate(world.imagenet)
    }
    flickr = _json(cache / "dhash-flickr30k.json")
    assert flickr["hashes"] == {
        "111": f"{_dhash(world.flickr['111.jpg']):016x}",
        "222": f"{_dhash(world.flickr['222.jpg']):016x}",
    }
    countbench = _json(cache / "dhash-countbench.json")
    assert countbench["hashes"] == {
        str(i): f"{_dhash(image):016x}"
        for i, image in enumerate(world.countbench)
    }


def test_prepare_split_saves_every_dev_and_fitting_image(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, path = prepared
    record = _json(path)
    wanted = {r["image_id"] for r in record["dev"] + record["fitting"]}
    folder = world.root / "data" / "coco"
    assert {int(p.stem) for p in folder.glob("*.jpg")} == wanted
    for image_id in wanted:
        assert (folder / f"{image_id}.jpg").read_bytes() == world.coco[image_id]


def test_prepare_split_resumes_without_reading_sources_again(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, path = prepared
    first = path.read_bytes()
    world.reads.clear()
    world.shards.clear()
    assert _prepare(world) == path
    assert path.read_bytes() == first
    assert world.reads == []
    assert world.shards == []


def test_prepare_split_rewrites_a_missing_imagenet_subset_file(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    lost = world.root / "data" / "imagenet" / "7.bin"
    lost.unlink()
    world.shards.clear()
    _prepare(world)
    assert lost.read_bytes() == world.imagenet[7]
    assert world.shards


def test_prepare_split_rebuilds_an_imagenet_subset_of_another_revision(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    labels = world.root / "data" / "imagenet" / "labels.json"
    expected = labels.read_bytes()
    record = _json(labels)
    record["revision"] = "1" * 40
    labels.write_text(json.dumps(record), encoding="utf-8")
    world.shards.clear()
    _prepare(world)
    assert world.shards
    assert labels.read_bytes() == expected


def test_prepare_split_refuses_a_cache_with_other_pins(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, _ = prepared
    pins = list(world.sources.coco_files)
    pins[1] = dataclasses.replace(pins[1], sha256="1" * 64)
    world.sources = dataclasses.replace(world.sources, coco_files=tuple(pins))
    with pytest.raises(p4.IntegrityError, match=r"dhash-coco\.json"):
        _prepare(world)


def test_prepare_split_rejects_a_corrupt_member_when_saving(
    world: World,
) -> None:
    dev_image = _dev_image()
    split = "val2017" if dev_image % 3 == 0 else "train2017"
    good = world.blobs[f"{split}.zip"]
    _prepare(world)
    (world.root / "data" / "coco" / f"{dev_image}.jpg").unlink()
    start = good.index(world.coco[dev_image])
    world.blobs[f"{split}.zip"] = good[:start] + b"\1" + good[start + 1 :]
    with pytest.raises(p4.IntegrityError, match=r"CRC-32"):
        _prepare(world)


def test_prepare_split_prints_counts_against_the_protocol(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(world)
    out = capsys.readouterr().out
    expected = "pool_images: 93 (protocol pre-hash 116,556; shrinkage 116,463)"
    assert expected in out
    assert "fitting_cells: 47 (protocol pre-hash 19,578" in out


def test_summary_reports_differences_as_shrinkage() -> None:
    counts = {
        "pool_images": 116_500,
        "dev_items": 2_349,
        "dev_a": 1_242,
        "dev_b": 1_107,
        "training_cells": 112_000,
        "fitting_cells": 19_578,
    }
    lines = data.summary(counts).splitlines()
    assert lines == [
        "pool_images: 116,500 (protocol pre-hash 116,556; shrinkage 56)",
        "dev_items: 2,349 (protocol pre-hash 2,349; shrinkage 0)",
        "dev_a: 1,242 (protocol pre-hash 1,242; shrinkage 0)",
        "dev_b: 1,107 (protocol pre-hash 1,107; shrinkage 0)",
        "training_cells: 112,000 (protocol pre-hash 112,151; shrinkage 151)",
        "fitting_cells: 19,578 (protocol pre-hash 19,578; shrinkage 0)",
    ]


def test_load_split_rebuilds_the_split_exactly(
    prepared: tuple[World, pathlib.Path],
) -> None:
    world, path = prepared
    instances = dev.read_instances(
        world.sources.fetch(world.sources.coco_files[0])
    )
    hashes = _json(world.root / "cache" / "dhash-coco.json")["hashes"]
    exclusion = {
        "imagenet-val:4": _dhash(world.imagenet[4]),
        "flickr30k-1k:222": _dhash(world.flickr["222.jpg"]),
        "T2:1": _dhash(world.countbench[1]),
    }
    exclusion.update(
        dev.manifest_hashes(world.manifests[p4.COCO_FRESH]),
    )
    exclusion[f"T3:{T3_IMAGE}"] = int(
        world.manifests[p4.PIXMO_POINTS].items[0]["dhash"], 16
    )
    split = dev.build_split(
        instances,
        {p4.COCO_FRESH: frozenset({95, 5000})},
        dev.SplitHashes(
            {int(k): int(v, 16) for k, v in hashes.items()}, exclusion
        ),
    )
    loaded = data.load_split(path.parent)
    assert loaded.dev == split.dev
    assert loaded.fitting == dev.fitting_set(split.training)
    assert loaded.counts == _json(path)["counts"]
    assert loaded.pins == _json(path)["pins"]


@pytest.mark.parametrize(
    "change",
    [
        {"schema": 2},
        {"extra": 1},
        {"dev": [{"category": "cat", "count": 2, "image_id": 1}]},
        {"dev": [{"category": "cat", "count": 2, "image_id": 1, "half": "x"}]},
        {"fitting": []},
    ],
    ids=["schema", "extra-key", "dev-fields", "dev-half", "fitting-count"],
)
def test_load_split_rejects_a_malformed_record(
    prepared: tuple[World, pathlib.Path], change: dict[str, Any]
) -> None:
    _, path = prepared
    record = _json(path)
    record.update(change)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(p4.IntegrityError):
        data.load_split(path.parent)


def test_load_split_raises_without_a_split(tmp_path: pathlib.Path) -> None:
    with pytest.raises(p4.IntegrityError, match=r"split\.json"):
        data.load_split(tmp_path)


def test_prepare_split_rejects_fewer_than_one_worker(world: World) -> None:
    with pytest.raises(ValueError, match="workers"):
        _prepare(world, workers=0)


def test_prepare_split_shuts_the_pool_down_when_a_fetch_fails(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    pools: list[concurrent.futures.Executor] = []
    original = data.executor

    def tracked(workers: int) -> concurrent.futures.Executor:
        pools.append(original(workers))
        return pools[-1]

    def broken(pin: phase3_registry.HubFile) -> pathlib.Path:
        raise OSError(f"cannot fetch {pin.filename}")

    monkeypatch.setattr(data, "executor", tracked)
    world.sources = dataclasses.replace(world.sources, fetch=broken)
    with pytest.raises(OSError, match="cannot fetch"):
        _prepare(world)
    assert len(pools) == 1
    with pytest.raises(RuntimeError, match="shutdown"):
        pools[0].submit(int)


def test_reference_sets_read_the_committed_manifests() -> None:
    fresh, hashes, pins = data.reference_sets(
        pathlib.Path("results/phase4-fetch"), data.Sources()
    )
    assert len(fresh) == 6_731
    assert sum(k.startswith("coco-fresh:") for k in hashes) == 6_731
    assert sum(k.startswith("T3:") for k in hashes) == 2_600
    assert len(hashes) == 6_731 + 2_600
    assert set(pins) == {p4.COCO_FRESH, p4.PIXMO_POINTS}


_MANIFEST_PINS = {p4.COCO_FRESH: "c" * 64, p4.PIXMO_POINTS: "d" * 64}


def test_check_split_pins_accepts_the_recorded_pins() -> None:
    pins = {
        "dhash_max_distance": p4.DHASH_MAX_DISTANCE,
        "manifests": dict(_MANIFEST_PINS),
    }
    data.check_split_pins(pathlib.Path("split.json"), pins, _MANIFEST_PINS)


def test_check_split_pins_refuses_another_dhash_distance() -> None:
    pins = {"dhash_max_distance": 5, "manifests": dict(_MANIFEST_PINS)}
    with pytest.raises(p4.IntegrityError, match="another dhash distance"):
        data.check_split_pins(pathlib.Path("split.json"), pins, _MANIFEST_PINS)


def test_check_split_pins_refuses_other_manifests() -> None:
    pins = {
        "dhash_max_distance": p4.DHASH_MAX_DISTANCE,
        "manifests": {**_MANIFEST_PINS, p4.COCO_FRESH: "e" * 64},
    }
    with pytest.raises(p4.IntegrityError, match="records other manifests"):
        data.check_split_pins(pathlib.Path("split.json"), pins, _MANIFEST_PINS)


def test_read_hash_cache_reads_a_cache_with_the_same_pins(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "dhash-flickr30k.json"
    data._cached(path, {"repo": "r"}, lambda: {"111.jpg": 13})
    assert data.read_hash_cache(path, {"repo": "r"}) == {"111.jpg": 13}


def test_read_hash_cache_refuses_a_cache_with_other_pins(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "dhash-flickr30k.json"
    data._cached(path, {"repo": "r"}, lambda: {"111.jpg": 13})
    with pytest.raises(p4.IntegrityError, match="other pins"):
        data.read_hash_cache(path, {"repo": "other"})


def test_read_hash_cache_refuses_a_missing_cache(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "dhash-flickr30k.json"
    with pytest.raises(p4.IntegrityError, match="No difference-hash cache at"):
        data.read_hash_cache(path, {"repo": "r"})
    assert not path.exists()


def test_countbench_pin_matches_the_phase3_source() -> None:
    repo, revision, files = fetch._IMAGE_SOURCES["countbench"]
    pin = data.COUNTBENCH_FILE
    assert (pin.repo_id, pin.revision, pin.filename) == (
        repo,
        revision,
        files[0],
    )
    assert pin.repo_type == "dataset"


def test_default_sources_use_the_pinned_files() -> None:
    sources = data.Sources()
    assert sources.coco_files == p4.COCO_FILES
    assert sources.imagenet_files == parity.VALIDATION_FILES
    assert sources.imagenet_classes == parity.IMAGENET_CLASSES
    assert sources.flickr_files == data.FLICKR_FILES
    assert {pin.revision for pin in data.FLICKR_FILES} == {
        "c4a4cdc67b77fce148b45484a067957bf75ec4c3"
    }


def test_configure_parser_sets_the_defaults() -> None:
    parser = argparse.ArgumentParser()
    data.configure_parser(parser)
    args = parser.parse_args([])
    assert args.results_dir == pathlib.Path("results")
    assert args.data_dir == pathlib.Path("data/phase5")
    assert args.cache_dir == pathlib.Path("cache/phase5")
    assert args.workers == 8


def test_run_passes_the_flags_to_prepare_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    calls: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> pathlib.Path:
        calls.append(kwargs)
        return tmp_path / "split.json"

    monkeypatch.setattr(data, "prepare_split", fake)
    parser = argparse.ArgumentParser()
    data.configure_parser(parser)
    args = parser.parse_args(
        [
            "--results-dir",
            str(tmp_path / "r"),
            "--data-dir",
            str(tmp_path / "d"),
            "--cache-dir",
            str(tmp_path / "c"),
            "--workers",
            "3",
        ]
    )
    assert data.run(args) == 0
    assert calls == [
        {
            "results_dir": tmp_path / "r" / "phase5-split",
            "manifests_dir": tmp_path / "r" / "phase4-fetch",
            "data_dir": tmp_path / "d",
            "cache_dir": tmp_path / "c",
            "workers": 3,
        }
    ]


@pytest.mark.network
def test_flickr_pins_match_the_hub() -> None:
    info = huggingface_hub.HfApi().dataset_info(
        data.FLICKR_FILES[0].repo_id,
        revision=data.FLICKR_FILES[0].revision,
        files_metadata=True,
    )
    found = {
        s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None)
        for s in info.siblings or ()
    }
    for pin in data.FLICKR_FILES:
        assert found[pin.filename] == (pin.size, pin.sha256)


def test_read_ahead_keeps_the_call_order_and_leaves_no_thread() -> None:
    lock = threading.Lock()
    active = [0, 0]

    def call(i: int) -> int:
        with lock:
            active[0] += 1
            active[1] = max(active)
        threading.Event().wait(0.01 * (6 - i))
        with lock:
            active[0] -= 1
        return i * i

    before = threading.active_count()
    calls = (functools.partial(call, i) for i in range(6))

    assert list(data.read_ahead(calls, depth=3)) == [i * i for i in range(6)]
    assert 1 < active[1] <= 3
    assert threading.active_count() == before
