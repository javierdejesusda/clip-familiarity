"""Phase 5 data preparation: difference hashes, closures and the dev split.

Runs first in the Colab session (protocol section 1, step-A and S2 parts):
it hashes every COCO 2017 image and every image of the exclusion set E,
applies the E closure, builds D and applies the D closure
(`phase5_devsplit.build_split`), writes `split.json` with the dev and S2
fitting sets, and saves the bytes the scoring and S2 stages read. Each
expensive stage caches its output with the pins it used and refuses a cache
whose pins differ. The replay closures run in the step-B session.
"""

import argparse
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import csv
import dataclasses
import functools
import http.client
import itertools
import json
import multiprocessing
import pathlib
from types import MappingProxyType
from typing import Any
from typing import NoReturn
import zipfile

import pyarrow.parquet as pq

from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_parity as parity

FLICKR_FILES = tuple(
    phase3_registry.HubFile(
        "nlphuji/flickr_1k_test_image_text_retrieval",
        "c4a4cdc67b77fce148b45484a067957bf75ec4c3",
        filename,
        size,
        sha256,
        "dataset",
    )
    for filename, size, sha256 in (
        (
            "images_flickr_1k_test.zip",
            140_829_215,
            "b0fa9970cc1680a9334818b9da151a62024772b72b961e1454eb6e9866dd7cee",
        ),
        (
            "test_1k_flickr.csv",
            1_125_896,
            "a427bd870759196b9af09ba9cbd3f0a49c6e6a50c7eafcd9001fdd9f81219105",
        ),
    )
)
"""The Flickr30k 1k test guard (protocol line 32): image zip, then CSV."""
FLICKR_PREFIX = "images_flickr_1k_test/"
"""Folder of the Flickr30k images inside the zip."""
COUNTBENCH_FILE = phase3_registry.HubFile(
    "vikhyatk/CountBenchQA",
    "76d600309e9d6147bd3713b4cd431518ac1206c8",
    "data/test-00000-of-00001.parquet",
    23_385_624,
    "a3345e936f1c78742038c906314fb440a5b8e206d66468a64d3cdb05d81190bd",
    "dataset",
)
"""The T2 parquet, the CountBench source of `fetch.py` with its LFS pin."""

SPAN_BYTES = 16 << 20
"""Most bytes of one range read when streaming a COCO image zip."""
READ_AHEAD = 4
"""COCO range reads in flight ahead of the hashing workers."""
IN_FLIGHT = 24
"""Hashing tasks queued or running at once; bounds the bytes in memory."""
ROW_BATCH = 64
"""Reference images per hashing task."""
MANIFESTS_DIR = pathlib.Path("results/phase4-fetch")
"""The committed Phase 4 manifests."""
SPLIT_RUN = "phase5-split"
"""Directory of `split.json` under the results root."""
COCO_FRESH_LABEL = p4.COCO_FRESH
"""Set label of the T1 (`coco-fresh`) images in E."""
T3_LABEL = "T3"
"""Set label of the T3 (`pixmo-points`) images in E."""
T2_LABEL = "T2"
"""Set label of the T2 (CountBench) images in E."""
IMAGENET_LABEL = "imagenet-val"
"""Set label of the ImageNet-1k validation guard images in E."""
FLICKR_LABEL = "flickr30k-1k"
"""Set label of the Flickr30k 1k test guard images in E."""
SPLIT_SCHEMA = 1
"""Schema version of `split.json`."""
SPLIT_FILE = "split.json"
"""The dev split, fitting set, counts and pins, read by `load_split`."""
REMOVALS_FILE = "removals.jsonl"
"""The audit log of every closure removal."""
PROTOCOL_PRE_HASH = MappingProxyType(
    {
        "pool_images": 116_556,
        "dev_items": 2_349,
        "dev_a": 1_242,
        "dev_b": 1_107,
        "training_cells": 112_151,
        "fitting_cells": 19_578,
    }
)
"""The protocol's counts measured before the hash parts (lines 24-30, 65)."""
_COUNT_FIELDS = frozenset(
    {
        "pool_images",
        "e_removed_by_id",
        "e_removed_by_hash",
        "dev_items",
        "dev_a",
        "dev_b",
        "d_closure_removed",
        "training_cells",
        "training_cells_per_n",
        "fitting_cells",
    }
)
_SPLIT_FIELDS = frozenset(
    {"schema", "pins", "counts", "quotas", "dev", "fitting", "sampler"}
)
_DEV_FIELDS = frozenset({"category", "count", "image_id", "half"})
_CELL_FIELDS = frozenset({"category", "count", "image_id"})


def _hub_range_reader(pin: phase3_registry.HubFile) -> p4.RangeReader:
    return p4.http_range_reader(p4.hub_url(pin))


@dataclasses.dataclass(frozen=True)
class Sources:
    """Where the data stage reads each pinned source.

    Attributes:
        fetch: Returns a verified local copy of a pinned file.
        range_reader: Returns a range reader of a pinned remote file.
        open_shard: Opens an ImageNet-1k validation shard by repository path.
        load_manifest: Loads a committed Phase 4 manifest.
        coco_files: The COCO annotations zip, then the train2017 and val2017
            image zips.
        imagenet_files: ImageNet-1k validation shards in dataset order.
        imagenet_classes: Number of ImageNet classes.
        flickr_files: The Flickr30k 1k test image zip, then its CSV.
        countbench_file: The CountBench (T2) parquet.
    """

    fetch: Callable[[phase3_registry.HubFile], pathlib.Path] = (
        phase3_registry.fetch_pinned
    )
    range_reader: Callable[[phase3_registry.HubFile], p4.RangeReader] = (
        _hub_range_reader
    )
    open_shard: parity.ShardOpener = parity.hub_shard
    load_manifest: Callable[[pathlib.Path], pipe.Manifest] = pipe.load_manifest
    coco_files: Sequence[phase3_registry.HubFile] = p4.COCO_FILES
    imagenet_files: Sequence[str] = parity.VALIDATION_FILES
    imagenet_classes: int = parity.IMAGENET_CLASSES
    flickr_files: Sequence[phase3_registry.HubFile] = FLICKR_FILES
    countbench_file: phase3_registry.HubFile = COUNTBENCH_FILE


DEFAULT_SOURCES = Sources()
"""The pinned sources, read from the Hugging Face Hub."""


def executor(workers: int) -> concurrent.futures.Executor:
    """Returns the pool that decodes and hashes images.

    Args:
        workers: Hashing processes; 1 hashes in this process.

    Returns:
        A process pool started with "spawn", or one thread for 1 worker.

    Raises:
        ValueError: `workers` is below 1.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if workers == 1:
        return concurrent.futures.ThreadPoolExecutor(1)
    return concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    )


def _image_hash(name: str, image: bytes) -> int:
    try:
        return p4.difference_hash(p4.decode_rgb(image))
    except p4.DecodeError as e:
        raise p4.IntegrityError(f"{name}: {e}") from e


def _span_reader(span: bytes, start: int) -> p4.RangeReader:
    """Returns a range reader of the archive bytes held by one span."""

    def read(offset: int, length: int) -> bytes:
        return span[offset - start : offset - start + length]

    return read


def _hash_span(
    span: bytes, start: int, members: Sequence[tuple[int, p4.ZipMember]]
) -> list[tuple[int, int]]:
    """Hashes the stored members held by one span of a zip.

    Args:
        span: Bytes of the archive from offset `start`.
        start: Archive offset of the span.
        members: Image id and central directory entry of each member.

    Returns:
        (image id, difference hash) of each member.

    Raises:
        IntegrityError: A member fails its size or CRC-32 check, or does not
            decode.
    """
    read = _span_reader(span, start)
    hashes = []
    for image_id, member in members:
        image, _ = p4.read_stored_member(read, member, attempts=1)
        hashes.append((image_id, _image_hash(member.name, image)))
    return hashes


def _bounded[T](
    pool: concurrent.futures.Executor,
    function: Callable[..., list[T]],
    tasks: Iterable[tuple[Any, ...]],
    window: int = IN_FLIGHT,
) -> Iterator[T]:
    """Runs `function` over tasks with at most `window` in flight.

    Yields:
        Every item of every result, in completion order.
    """
    pending: set[concurrent.futures.Future[list[T]]] = set()
    for task in tasks:
        if len(pending) >= window:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                yield from future.result()
        pending.add(pool.submit(function, *task))
    for future in concurrent.futures.as_completed(pending):
        yield from future.result()


def read_ahead[T](calls: Iterable[Callable[[], T]], depth: int) -> Iterator[T]:
    """Runs the calls in `depth` threads, ahead, yielding results in order.

    At most `depth` calls run or wait for their result at once. Exhausting
    or closing the iterator shuts the threads down; a call that raises
    raises at its position.

    Args:
        calls: Zero-argument calls, read lazily.
        depth: Threads, and calls started ahead of the consumer.

    Yields:
        The result of each call, in the order of `calls`.
    """
    with concurrent.futures.ThreadPoolExecutor(depth) as threads:
        queue: deque[concurrent.futures.Future[T]] = deque()
        for call in calls:
            queue.append(threads.submit(call))
            if len(queue) >= depth:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def _coco_names(
    instances: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Returns the image id of each zip member name, per split."""
    return {
        split: {
            f"{split}/{image['file_name']}": int(image["id"])
            for image in table["images"]
        }
        for split, table in instances.items()
    }


def _coco_zips(sources: Sources) -> dict[str, phase3_registry.HubFile]:
    return dict(
        zip(phase4_run.COCO_INSTANCES, sources.coco_files[1:], strict=True)
    )


def _members(
    pin: phase3_registry.HubFile,
    read: p4.RangeReader,
    names: Mapping[str, int],
) -> list[tuple[int, p4.ZipMember, int]]:
    """Returns the wanted members in archive order with the end of each.

    The end of a member is the offset of the next local header, or the end
    of the archive, so a span read holds every byte of its members.

    Raises:
        IntegrityError: A wanted member is not in the archive.
    """
    found = p4.zip_members(read, pin.size)
    missing = sorted(set(names) - found.keys())
    if missing:
        raise p4.IntegrityError(
            f"{len(missing)} images are not in {pin.filename}, first "
            f"{missing[:3]}"
        )
    offsets = sorted(m.header_offset for m in found.values())
    following = dict(itertools.pairwise(offsets))
    ordered = sorted(
        (found[name] for name in names), key=lambda m: m.header_offset
    )
    return [
        (names[m.name], m, following.get(m.header_offset, pin.size))
        for m in ordered
    ]


def _spans(
    members: Sequence[tuple[int, p4.ZipMember, int]], span_bytes: int
) -> Iterator[tuple[int, int, list[tuple[int, p4.ZipMember]]]]:
    """Groups members into consecutive spans of at most `span_bytes`.

    A member longer than `span_bytes` gets a span of its own.

    Yields:
        (start, length, members) of each span.
    """
    group: list[tuple[int, p4.ZipMember]] = []
    start = end = 0
    for image_id, member, member_end in members:
        if group and member_end - start > span_bytes:
            yield start, end - start, group
            group = []
        if not group:
            start = member.header_offset
        group.append((image_id, member))
        end = member_end
    if group:
        yield start, end - start, group


def _read_span(
    read: p4.RangeReader, start: int, length: int, name: str
) -> bytes:
    """Reads one span, retrying failed or short reads.

    Raises:
        IntegrityError: No attempt returned the whole span.
    """
    error: Exception | None = None
    for _ in range(p4.COCO_RANGE_ATTEMPTS):
        try:
            span = read(start, length)
        except (OSError, http.client.HTTPException) as e:
            error = e
            continue
        if len(span) == length:
            return span
        error = OSError(f"read {len(span)} of {length} bytes")
    raise p4.IntegrityError(
        f"{name}: bytes {start}..{start + length} unreadable after "
        f"{p4.COCO_RANGE_ATTEMPTS} attempts: {error}"
    )


def hash_coco(
    instances: Mapping[str, Mapping[str, Any]],
    sources: Sources,
    pool: concurrent.futures.Executor,
    *,
    span_bytes: int = SPAN_BYTES,
) -> dict[int, int]:
    """Hashes every train2017 and val2017 image while streaming the zips.

    The image zips are read in consecutive spans, a few ahead of the
    hashing workers, so only a bounded number of spans is in memory. Every
    member is checked against its central directory size and CRC-32 and
    decoded as Phase 4 decodes (`phase4_registry.decode_rgb`).

    Args:
        instances: Output of `phase5_devsplit.read_instances`.
        sources: Where the image zips are read.
        pool: Workers that check, decode and hash the spans.
        span_bytes: Most bytes of one range read.

    Returns:
        The difference hash of every image by COCO image id.

    Raises:
        IntegrityError: An image is missing from its zip, a span cannot be
            read, or a member fails its checks or does not decode.
    """
    hashes: dict[int, int] = {}
    names = _coco_names(instances)
    for split, pin in _coco_zips(sources).items():
        read = sources.range_reader(pin)
        spans = list(_spans(_members(pin, read, names[split]), span_bytes))
        data = read_ahead(
            (
                functools.partial(_read_span, read, start, length, pin.filename)
                for start, length, _ in spans
            ),
            READ_AHEAD,
        )
        tasks = (
            (span, start, group)
            for span, (start, _, group) in zip(data, spans, strict=True)
        )
        hashes.update(_bounded(pool, _hash_span, tasks))
    return hashes


def _hash_images(items: Sequence[tuple[str, bytes]]) -> list[tuple[str, int]]:
    """Hashes encoded images.

    Args:
        items: (key, encoded bytes) of each image.

    Returns:
        (key, difference hash) of each image.

    Raises:
        IntegrityError: An image does not decode.
    """
    return [(key, _image_hash(key, image)) for key, image in items]


def _batched_hashes(
    pool: concurrent.futures.Executor, items: Iterable[tuple[str, bytes]]
) -> dict[str, int]:
    tasks = ((list(batch),) for batch in itertools.batched(items, ROW_BATCH))
    return dict(_bounded(pool, _hash_images, tasks))


def hash_imagenet(
    sources: Sources,
    pool: concurrent.futures.Executor,
    out_dir: pathlib.Path,
) -> dict[int, int]:
    """Hashes every ImageNet-1k validation image and keeps the parity subset.

    Streams the pinned validation split once in dataset order
    (`phase5_parity.iter_validation`). The rows of the 10,000-image parity
    subset (`parity_subset(labels, 10)`) are written to
    `<out_dir>/<row_index>.bin` as stored on the Hub, then `labels.json`
    with the label of each written row and both subsets.

    Args:
        sources: Where the validation shards are read.
        pool: Workers that decode and hash the images.
        out_dir: `data/phase5/imagenet/`.

    Returns:
        The difference hash of every row by row index.

    Raises:
        IntegrityError: The 1,000-image subset is not inside the
            10,000-image subset, a streamed row disagrees with the label
            column, or an image does not decode.
    """
    labels = parity.read_labels(sources.open_shard, sources.imagenet_files)
    classes = sources.imagenet_classes
    subset_10000 = parity.parity_subset(labels, 10, n_classes=classes)
    subset_1000 = parity.parity_subset(labels, 1, n_classes=classes)
    kept = {int(row) for row in subset_10000}
    if not kept.issuperset(int(row) for row in subset_1000):
        raise p4.IntegrityError("The 1,000-image subset is not in the 10,000")

    def rows() -> Iterator[tuple[str, bytes]]:
        streamed = 0
        for row in parity.iter_validation(
            None, sources.open_shard, sources.imagenet_files
        ):
            if row.row_index != streamed or row.label != labels[streamed]:
                raise p4.IntegrityError(
                    f"ImageNet row {row.row_index} disagrees with the label "
                    f"column at row {streamed}"
                )
            if row.row_index in kept:
                phase4_run._write_bytes(
                    out_dir / f"{row.row_index}.bin", row.image
                )
            streamed += 1
            yield str(row.row_index), row.image
        if streamed != len(labels):
            raise p4.IntegrityError(
                f"Streamed {streamed} ImageNet rows of {len(labels)}"
            )

    hashes = {int(k): v for k, v in _batched_hashes(pool, rows()).items()}
    record = {
        "revision": parity.IMAGENET_REVISION,
        "rows": {str(row): int(labels[row]) for row in sorted(kept)},
        "subset_1000": [int(row) for row in subset_1000],
        "subset_10000": [int(row) for row in subset_10000],
    }
    phase4_run._write(out_dir / "labels.json", phase4_run._canonical(record))
    return hashes


def hash_flickr(
    sources: Sources, pool: concurrent.futures.Executor
) -> dict[str, int]:
    """Hashes every image of the Flickr30k 1k test guard.

    The CSV names the test images; only those members of the zip are read.

    Args:
        sources: Where the pinned zip and CSV are fetched.
        pool: Workers that decode and hash the images.

    Returns:
        The difference hash of every image by its file name stem.

    Raises:
        IntegrityError: The CSV repeats a file name, or an image is missing
            from the zip or does not decode.
    """
    images, listing = (sources.fetch(pin) for pin in sources.flickr_files)
    with listing.open(encoding="utf-8", newline="") as handle:
        names = [row["filename"] for row in csv.DictReader(handle)]
    if len(set(names)) != len(names):
        raise p4.IntegrityError(f"{listing} repeats an image file name")
    with zipfile.ZipFile(images) as archive:
        found = set(archive.namelist())
        missing = [n for n in names if FLICKR_PREFIX + n not in found]
        if missing:
            raise p4.IntegrityError(
                f"{len(missing)} Flickr30k images are not in {images}, "
                f"first {missing[:3]}"
            )
        items = (
            (
                pathlib.PurePosixPath(name).stem,
                archive.read(FLICKR_PREFIX + name),
            )
            for name in names
        )
        return _batched_hashes(pool, items)


def hash_countbench(
    sources: Sources, pool: concurrent.futures.Executor
) -> dict[int, int]:
    """Hashes every T2 (CountBench) image.

    Args:
        sources: Where the pinned parquet is fetched.
        pool: Workers that decode and hash the images.

    Returns:
        The difference hash of every row by row index.

    Raises:
        IntegrityError: A row has no image bytes, or an image does not
            decode.
    """
    path = sources.fetch(sources.countbench_file)

    def rows() -> Iterator[tuple[str, bytes]]:
        index = 0
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(columns=["image"]):
                for image in batch.column("image").to_pylist():
                    data = image.get("bytes") if image else None
                    if not isinstance(data, bytes):
                        raise p4.IntegrityError(
                            f"CountBench row {index} has no image bytes"
                        )
                    yield str(index), data
                    index += 1

    return {int(k): v for k, v in _batched_hashes(pool, rows()).items()}


def _file_pins(files: Sequence[phase3_registry.HubFile]) -> dict[str, Any]:
    """Returns the repository, revision and file SHA-256 pins of a source.

    Raises:
        ValueError: The files come from different repositories or revisions.
    """
    origins = {(pin.repo_id, pin.revision) for pin in files}
    if len(origins) != 1:
        raise ValueError(f"Files of one source differ in origin: {origins}")
    repo, revision = origins.pop()
    return {
        "repo": repo,
        "revision": revision,
        "files": {pin.filename: pin.sha256 for pin in files},
    }


def _imagenet_pins(sources: Sources) -> dict[str, Any]:
    return {
        "repo": parity.IMAGENET_REPO,
        "revision": parity.IMAGENET_REVISION,
        "files": list(sources.imagenet_files),
    }


def _imagenet_complete(folder: pathlib.Path) -> bool:
    """Returns whether the parity subset is whole and at the pinned revision.

    A `labels.json` written from another revision of the validation split
    marks the folder incomplete, so the subset is rebuilt.
    """
    labels = folder / "labels.json"
    if not labels.is_file():
        return False
    record = json.loads(phase4_run._read(labels))
    if record.get("revision") != parity.IMAGENET_REVISION:
        return False
    rows = record["subset_10000"]
    return all((folder / f"{row}.bin").is_file() for row in rows)


def _cached(
    path: pathlib.Path,
    pins: Mapping[str, Any],
    compute: Callable[[], Mapping[Any, int]],
    *,
    complete: Callable[[], bool] = lambda: True,
) -> dict[str, int]:
    """Returns the cached hashes of a stage, computing them on a miss.

    Args:
        path: The cache file.
        pins: Pins of the sources the stage reads.
        compute: Computes the hashes by key.
        complete: Whether the other outputs of the stage are in place; when
            not, the stage runs again.

    Returns:
        The difference hash of every image by its key as text.

    Raises:
        IntegrityError: The cache was written with other pins.
    """
    pins = json.loads(json.dumps(pins))
    if path.is_file():
        content = json.loads(phase4_run._read(path))
        if content["pins"] != pins:
            raise p4.IntegrityError(
                f"{path} was written with other pins: {content['pins']}; "
                f"this run pins {pins}"
            )
        if complete():
            return {k: int(v, 16) for k, v in content["hashes"].items()}
    hashes = {str(k): v for k, v in compute().items()}
    record = {
        "pins": pins,
        "hashes": {k: f"{v:016x}" for k, v in hashes.items()},
    }
    phase4_run._write(path, phase4_run._canonical(record))
    return hashes


def read_hash_cache(
    path: pathlib.Path, pins: Mapping[str, Any]
) -> dict[str, int]:
    """Reads the hashes a step-A stage cached, never computing them.

    Args:
        path: The cache file.
        pins: Pins of the sources the stage read.

    Returns:
        The difference hash of every image by its key as text.

    Raises:
        IntegrityError: The cache is missing or was written with other pins.
    """

    def missing() -> NoReturn:
        raise p4.IntegrityError(f"No difference-hash cache at {path}")

    return _cached(path, pins, missing)


def check_split_pins(
    path: pathlib.Path,
    pins: Mapping[str, Any],
    manifest_pins: Mapping[str, str],
) -> None:
    """Checks the pins `split.json` records against this checkout.

    Args:
        path: The `split.json` the pins come from, for the messages.
        pins: The pins it records.
        manifest_pins: The manifest pins `reference_sets` read.

    Raises:
        IntegrityError: The recorded difference-hash distance is not
            DHASH_MAX_DISTANCE, or the recorded manifests differ.
    """
    if pins["dhash_max_distance"] != p4.DHASH_MAX_DISTANCE:
        raise p4.IntegrityError(f"{path} records another dhash distance")
    if manifest_pins != pins["manifests"]:
        raise p4.IntegrityError(
            f"{path} records other manifests: {pins['manifests']}; "
            f"read {manifest_pins}"
        )


def reference_sets(
    manifests_dir: pathlib.Path, sources: Sources
) -> tuple[frozenset[int], dict[str, int], dict[str, str]]:
    """Reads the `coco-fresh` and T3 parts of E from their manifests.

    Args:
        manifests_dir: `results/phase4-fetch/`.
        sources: Gives the manifest loader.

    Returns:
        The `coco-fresh` image ids, the hash of each image of both sets by
        its "<set>:<image id>" label (sets `coco-fresh` and T3), and the
        manifest hash of each set.
    """
    fresh = sources.load_manifest(
        manifests_dir / f"manifest-{p4.COCO_FRESH}.json"
    )
    points = sources.load_manifest(
        manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
    )
    hashes = devsplit.manifest_hashes(fresh)
    prefix = f"{p4.PIXMO_POINTS}:"
    hashes.update(
        {
            f"{T3_LABEL}:{label.removeprefix(prefix)}": value
            for label, value in devsplit.manifest_hashes(points).items()
        }
    )
    pins = {p4.COCO_FRESH: fresh.sha256, p4.PIXMO_POINTS: points.sha256}
    return devsplit.manifest_ids(fresh), hashes, pins


def _labeled(label: str, hashes: Mapping[str, int]) -> dict[str, int]:
    return {f"{label}:{key}": value for key, value in hashes.items()}


def _coco_members(
    instances: Mapping[str, Mapping[str, Any]],
) -> dict[int, tuple[str, str]]:
    return {
        image_id: (split, name)
        for split, names in _coco_names(instances).items()
        for name, image_id in names.items()
    }


def save_coco_images(
    image_ids: Iterable[int],
    instances: Mapping[str, Mapping[str, Any]],
    sources: Sources,
    out_dir: pathlib.Path,
    *,
    span_bytes: int = SPAN_BYTES,
) -> None:
    """Saves the raw bytes of COCO images as `<out_dir>/<image_id>.jpg`.

    The wanted members of each pinned zip are read in consecutive spans, a
    few ahead (as `hash_coco` reads them), so a zip costs its central
    directory reads plus one range read per span and only a bounded number
    of spans is in memory. Every member is checked against its central
    directory size and CRC-32 (`phase4_registry.read_stored_member`).
    Files are written under a temporary name and renamed, so an existing
    file is complete and is not read again.

    Args:
        image_ids: COCO image ids to save.
        instances: Output of `phase5_devsplit.read_instances`.
        sources: Where the image zips are read.
        out_dir: `data/phase5/coco/`.
        span_bytes: Most bytes of one range read.

    Raises:
        IntegrityError: An image is not in its zip, a span cannot be read,
            or a member fails its checks.
    """
    members = _coco_members(instances)
    missing = sorted(
        i for i in set(image_ids) if not (out_dir / f"{i}.jpg").is_file()
    )
    for split, pin in _coco_zips(sources).items():
        names = {members[i][1]: i for i in missing if members[i][0] == split}
        if not names:
            continue
        read = sources.range_reader(pin)
        spans = list(_spans(_members(pin, read, names), span_bytes))
        data = read_ahead(
            (
                functools.partial(_read_span, read, start, length, pin.filename)
                for start, length, _ in spans
            ),
            READ_AHEAD,
        )
        for span, (start, _, group) in zip(data, spans, strict=True):
            _save_span(span, start, group, out_dir)


def _save_span(
    span: bytes,
    start: int,
    members: Sequence[tuple[int, p4.ZipMember]],
    out_dir: pathlib.Path,
) -> None:
    """Saves the stored members held by one span of a zip.

    Args:
        span: Bytes of the archive from offset `start`.
        start: Archive offset of the span.
        members: Image id and central directory entry of each member.
        out_dir: Where `<image_id>.jpg` is written.

    Raises:
        IntegrityError: A member fails its size or CRC-32 check.
    """
    read = _span_reader(span, start)
    for image_id, member in members:
        image, _ = p4.read_stored_member(read, member, attempts=1)
        phase4_run._write_bytes(out_dir / f"{image_id}.jpg", image)


def split_counts(
    split: devsplit.Split, fitting: Sequence[devsplit.CellItem]
) -> dict[str, Any]:
    """Returns the counts recorded in `split.json`.

    Args:
        split: Output of `phase5_devsplit.build_split`.
        fitting: The S2 fitting set.

    Returns:
        The counts of the pool, the closures, D, its halves, the training
        cells (also per N) and the fitting set.
    """
    per_n = {
        str(n): sum(
            len(images)
            for (_, count), images in split.training.items()
            if count == n
        )
        for n in devsplit.COUNTS
    }
    return {
        "pool_images": len(split.pool),
        "e_removed_by_id": sum(r.reason == "id" for r in split.exclusion),
        "e_removed_by_hash": sum(r.reason == "hash" for r in split.exclusion),
        "dev_items": len(split.dev.items),
        "dev_a": len(split.dev.half(devsplit.HALVES[0])),
        "dev_b": len(split.dev.half(devsplit.HALVES[1])),
        "d_closure_removed": len(split.dev_closure),
        "training_cells": sum(per_n.values()),
        "training_cells_per_n": per_n,
        "fitting_cells": len(fitting),
    }


def _sampler_record(stats: devsplit.SamplerStatistics) -> dict[str, Any]:
    return {
        "categories": list(stats.categories),
        "dropped": list(stats.dropped),
        "category_share": dict(stats.category_share),
        "count_share": {str(n): p for n, p in stats.count_share.items()},
        "share_at_count": {
            str(n): dict(shares) for n, shares in stats.share_at_count.items()
        },
        "max_draws_per_cell": stats.max_draws_per_cell,
    }


def split_record(
    split: devsplit.Split,
    fitting: Sequence[devsplit.CellItem],
    pins: Mapping[str, Any],
) -> dict[str, Any]:
    """Returns the content of `split.json`.

    Args:
        split: Output of `phase5_devsplit.build_split`.
        fitting: The S2 fitting set.
        pins: Every source revision and file SHA-256 used.

    Returns:
        The record `load_split` reads.
    """
    return {
        "schema": SPLIT_SCHEMA,
        "pins": dict(pins),
        "counts": split_counts(split, fitting),
        "quotas": dict(split.dev.quotas),
        "dev": [dataclasses.asdict(item) for item in split.dev.items],
        "fitting": [dataclasses.asdict(item) for item in fitting],
        "sampler": _sampler_record(devsplit.sampler_statistics(split.training)),
    }


def removal_lines(split: devsplit.Split) -> str:
    """Returns `removals.jsonl`: one JSON object per closure removal.

    Args:
        split: Output of `phase5_devsplit.build_split`.

    Returns:
        The E removals, then the D closure removals, one line each.
    """
    lines = [
        json.dumps({**dataclasses.asdict(removal), "closure": closure})
        for closure, removals in (
            ("E", split.exclusion),
            ("D", split.dev_closure),
        )
        for removal in removals
    ]
    return "".join(f"{line}\n" for line in lines)


def summary(counts: Mapping[str, Any]) -> str:
    """Compares the counts with the protocol's pre-hash numbers.

    Differences are the shrinkage the hash parts of the closures cause.

    Args:
        counts: The counts of `split.json`.

    Returns:
        One line per count the protocol states.
    """
    lines = []
    for name, expected in PROTOCOL_PRE_HASH.items():
        value = int(counts[name])
        lines.append(
            f"{name}: {value:,} (protocol pre-hash {expected:,}; shrinkage "
            f"{expected - value:,})"
        )
    return "\n".join(lines)


def prepare_split(
    *,
    results_dir: pathlib.Path = pathlib.Path("results/phase5-split"),
    data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    manifests_dir: pathlib.Path = MANIFESTS_DIR,
    workers: int = 8,
    sources: Sources = DEFAULT_SOURCES,
) -> pathlib.Path:
    """Runs the step-A and S2 data preparation (protocol line 13 order).

    Stages: the COCO, ImageNet, Flickr30k and T2 difference hashes (each
    cached under `cache_dir` with its pins); the `coco-fresh` and T3 hashes
    from their manifests; the E closure, D and the D closure; the bytes of
    every D and fitting-set image under `<data_dir>/coco/`; then
    `removals.jsonl` and, last, `split.json`, so a present `split.json`
    marks a finished preparation.

    Args:
        results_dir: `results/phase5-split/`.
        data_dir: `data/phase5/`.
        cache_dir: `cache/phase5/`.
        manifests_dir: The committed Phase 4 manifests.
        workers: Hashing processes; 1 hashes in this process.
        sources: Where every pinned source is read.

    Returns:
        The path of `split.json`.

    Raises:
        ValueError: `workers` is below 1, or a dev quota is not met.
        IntegrityError: A cache has other pins, or a source fails its
            checks.
    """
    imagenet_dir = data_dir / "imagenet"
    with executor(workers) as pool:
        instances = devsplit.read_instances(
            sources.fetch(sources.coco_files[0])
        )
        pins: dict[str, Any] = {
            "coco": _file_pins(sources.coco_files),
            "imagenet": _imagenet_pins(sources),
            "flickr30k": _file_pins(sources.flickr_files),
            "countbench": _file_pins([sources.countbench_file]),
        }
        coco = _cached(
            cache_dir / "dhash-coco.json",
            pins["coco"],
            lambda: hash_coco(instances, sources, pool),
        )
        imagenet = _cached(
            cache_dir / "dhash-imagenet.json",
            pins["imagenet"],
            lambda: hash_imagenet(sources, pool, imagenet_dir),
            complete=lambda: _imagenet_complete(imagenet_dir),
        )
        flickr = _cached(
            cache_dir / "dhash-flickr30k.json",
            pins["flickr30k"],
            lambda: hash_flickr(sources, pool),
        )
        countbench = _cached(
            cache_dir / "dhash-countbench.json",
            pins["countbench"],
            lambda: hash_countbench(sources, pool),
        )
    fresh, exclusion, pins["manifests"] = reference_sets(manifests_dir, sources)
    pins["dhash_max_distance"] = p4.DHASH_MAX_DISTANCE
    exclusion.update(_labeled(T2_LABEL, countbench))
    exclusion.update(_labeled(IMAGENET_LABEL, imagenet))
    exclusion.update(_labeled(FLICKR_LABEL, flickr))
    split = devsplit.build_split(
        instances,
        {COCO_FRESH_LABEL: fresh},
        devsplit.SplitHashes({int(k): v for k, v in coco.items()}, exclusion),
    )
    fitting = devsplit.fitting_set(split.training)
    save_coco_images(
        [item.image_id for item in split.dev.items]
        + [cell.image_id for cell in fitting],
        instances,
        sources,
        data_dir / "coco",
    )
    record = split_record(split, fitting, pins)
    phase4_run._write(results_dir / REMOVALS_FILE, removal_lines(split))
    path = results_dir / SPLIT_FILE
    phase4_run._write(path, phase4_run._canonical(record))
    print(summary(record["counts"]))
    return path


@dataclasses.dataclass(frozen=True)
class LoadedSplit:
    """The dev split and S2 fitting set read back from `split.json`.

    Attributes:
        dev: The dev set D with its halves.
        fitting: The S2 fitting set, in fitting order.
        counts: The recorded counts.
        pins: The recorded source pins.
    """

    dev: devsplit.DevSplit
    fitting: tuple[devsplit.CellItem, ...]
    counts: Mapping[str, Any]
    pins: Mapping[str, Any]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_entry(entry: object, fields: frozenset[str], where: str) -> None:
    if not isinstance(entry, dict) or set(entry) != fields:
        raise p4.IntegrityError(f"{where} does not hold {sorted(fields)}")
    if (
        not isinstance(entry["category"], str)
        or not _is_int(entry["image_id"])
        or entry["count"] not in devsplit.COUNTS
        or not _is_int(entry["count"])
    ):
        raise p4.IntegrityError(f"{where} has a malformed field: {entry}")


def _check_record(record: object, path: pathlib.Path) -> dict[str, Any]:
    """Checks the schema of a `split.json` record.

    Raises:
        IntegrityError: The record does not follow schema SPLIT_SCHEMA or
            its counts disagree with its items.
    """
    if not isinstance(record, dict) or set(record) != _SPLIT_FIELDS:
        raise p4.IntegrityError(
            f"{path} does not hold exactly {sorted(_SPLIT_FIELDS)}"
        )
    if record["schema"] != SPLIT_SCHEMA:
        raise p4.IntegrityError(f"{path} has schema {record['schema']}")
    counts = record["counts"]
    if not isinstance(counts, dict) or set(counts) != _COUNT_FIELDS:
        raise p4.IntegrityError(
            f"{path} counts do not hold {sorted(_COUNT_FIELDS)}"
        )
    for i, entry in enumerate(record["dev"]):
        _check_entry(entry, _DEV_FIELDS, f"{path} dev item {i}")
        if entry["half"] not in devsplit.HALVES:
            raise p4.IntegrityError(f"{path} dev item {i} has no half")
    for i, entry in enumerate(record["fitting"]):
        _check_entry(entry, _CELL_FIELDS, f"{path} fitting cell {i}")
    halves = [entry["half"] for entry in record["dev"]]
    found = {
        "dev_items": len(halves),
        "dev_a": halves.count(devsplit.HALVES[0]),
        "dev_b": halves.count(devsplit.HALVES[1]),
        "fitting_cells": len(record["fitting"]),
    }
    for name, value in found.items():
        if counts[name] != value:
            raise p4.IntegrityError(
                f"{path} records {name} = {counts[name]} but holds {value}"
            )
    categories = {entry["category"] for entry in record["dev"]}
    if set(record["quotas"]) != categories:
        raise p4.IntegrityError(f"{path} quotas do not match the dev items")
    return record


def load_split(
    results_dir: pathlib.Path = pathlib.Path("results/phase5-split"),
) -> LoadedSplit:
    """Reads `split.json` and rebuilds the dev split and fitting set.

    Args:
        results_dir: `results/phase5-split/`.

    Returns:
        The split as `prepare_split` built it.

    Raises:
        IntegrityError: The file is missing or fails its schema checks.
    """
    path = results_dir / SPLIT_FILE
    if not path.is_file():
        raise p4.IntegrityError(f"No split at {path}")
    record = _check_record(json.loads(phase4_run._read(path)), path)
    dev = devsplit.DevSplit(
        {str(c): int(q) for c, q in record["quotas"].items()},
        tuple(devsplit.DevItem(**entry) for entry in record["dev"]),
    )
    fitting = tuple(devsplit.CellItem(**entry) for entry in record["fitting"])
    return LoadedSplit(dev, fitting, record["counts"], record["pins"])


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Adds the flags of `clipfam phase5-split`.

    Args:
        parser: The subcommand parser.
    """
    parser.add_argument(
        "--results-dir",
        type=pathlib.Path,
        default=pathlib.Path("results"),
        help=(
            "results root (the CLI default is CLIPFAM_RESULTS_DIR, else "
            "results): the Phase 4 manifests are read from phase4-fetch/, "
            "split.json and removals.jsonl are written to phase5-split/"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/phase5"),
        help="where the ImageNet subset and COCO image bytes are saved",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("cache/phase5"),
        help="where the difference hashes are cached",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="hashing processes (1 hashes in this process)",
    )


def run(args: argparse.Namespace) -> int:
    """Runs `clipfam phase5-split`.

    Args:
        args: Parsed flags of `configure_parser`.

    Returns:
        The exit status, 0.
    """
    prepare_split(
        results_dir=args.results_dir / SPLIT_RUN,
        manifests_dir=args.results_dir / phase4_run.FETCH_RUN,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    return 0
