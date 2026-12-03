"""Orchestration of the Phase 4 run (memo sections 3.1, 3.2, 7 and 8).

Ties the U1 registry, the U2 selection and the U5 pipeline into the steps of
the run sequence: the reference export, the fetch with its records, the
offline replay with gates G1 and G4, the per-checkpoint run and the decision
(gate G5). Every rule lives in those modules; this one orders the calls,
reads and writes the committed records and injects network access, so the
whole sequence runs offline in tests.
"""

from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import functools
import hashlib
import io
import itertools
import json
import pathlib
import threading
from typing import Any
import urllib.request
import zipfile

import numpy.typing as npt
import pyarrow.parquet as pq

from clipfam import models
from clipfam import phase3_pipeline
from clipfam import phase3_registry
from clipfam import phase4_benchmarks as bench
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import realbench
from clipfam.analysis import phase4_decision as decision
from clipfam.analysis import phase4_stats as st

REFERENCE_RUN = "phase4-reference"
"""Result directory of the committed reference directions (memo 3.1)."""
FETCH_RUN = "phase4-fetch"
"""Result directory of the fetch records (memo 3.2)."""
RUN = "phase4"
"""Default result directory of the per-checkpoint records."""

SELECTION_LOG = "selection_log.jsonl"
INVENTORY = "reference_inventory.json"
AUDIT_SAMPLE = "audit_sample.json"
"""The 100 items of the PixMo audit, before any judgment (memo 3.2)."""
FRESHNESS = "freshness.json"
"""The record of gate G4, written by the replay."""
DECISION = "decision.json"

NO_DETECTED_OVERLAP = "no detected overlap under F1 to F6"
"""The freshness statement of gate G4 (memo sections 3.2 and 7)."""
_DROP_RULES = ("F1", "F2", "F3", "F4", "F5", "F6")

COCO_READERS = 8
"""Range reads of COCO members in flight while the walk runs."""

_COCO = "coco"
_PIXMO = "pixmo"


def _source(set_name: str) -> str:
    if set_name in p4.COCO_SETS:
        return _COCO
    if set_name in p4.PIXMO_SETS:
        return _PIXMO
    raise ValueError(f"Unknown set: {set_name!r}")


def _canonical(obj: object) -> str:
    return (
        json.dumps(
            obj, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False
        )
        + "\n"
    )


def _write_bytes(path: pathlib.Path, data: bytes) -> None:
    """Writes bytes to a temporary name, then renames it to `path`.

    A write stopped part way leaves at most the temporary file, never a
    truncated file under the final name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    partial.replace(path)


def _write(path: pathlib.Path, text: str) -> None:
    """Writes UTF-8 text with LF line ends on every platform."""
    _write_bytes(path, text.encode("utf-8"))


def _read(path: pathlib.Path) -> str:
    return path.read_bytes().decode("utf-8")


def export_references(
    *,
    results_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    out_dir: pathlib.Path,
    embedder: Callable[[str], Callable[[tuple[str, ...]], npt.NDArray[Any]]],
) -> dict[str, pipe.Reference]:
    """Exports the reference directions of the 18 checkpoints (step 1).

    Each checkpoint takes Route A from `cache/<checkpoint>/` CACHE_FILE when
    its digest matches, otherwise Route B through `embedder`, which is only
    called for a checkpoint that needs it. Nothing is written unless all 18
    succeed.

    Args:
        results_dir: Root results directory with the committed `phase3/`.
        cache_dir: Root of the Phase 3 embedding caches.
        out_dir: Target directory, normally `results/phase4-reference/`.
        embedder: Returns the raw caption encoder of a checkpoint.

    Returns:
        The reference of every checkpoint.

    Raises:
        IntegrityError: A checkpoint has no route or fails its scalars.
    """
    references = {}
    for name in pipe.CHECKPOINTS:
        result = json.loads(
            _read(results_dir / phase3_pipeline.RUN / f"{name}.json")
        )

        def embed(texts: tuple[str, ...], name: str = name) -> npt.NDArray[Any]:
            return embedder(name)(texts)

        references[name] = pipe.export_reference(
            name,
            result,
            cache_path=cache_dir / name / pipe.CACHE_FILE,
            embed_captions=embed,
        )
    pipe.write_references(out_dir, references)
    return references


@dataclasses.dataclass(frozen=True)
class PinnedTables:
    """The parsed pinned tables the fetch and the replay start from.

    Attributes:
        coco_instances: Parsed `instances_<split>.json` per COCO split.
        vg_images: Rows of Visual Genome `image_data.json`.
        pixmo_count_rows: `image_url` and `image_sha256` of official
            PixMo-Count, all three splits.
        pixmo_points_rows: Rows of both pinned PixMo-Points files.
    """

    coco_instances: Mapping[str, Mapping[str, Any]]
    vg_images: Sequence[Mapping[str, Any]]
    pixmo_count_rows: Sequence[Mapping[str, Any]]
    pixmo_points_rows: Sequence[Mapping[str, Any]]


@dataclasses.dataclass(frozen=True)
class Prepared:
    """Candidates of the four sets and the table facts of F1 to F3.

    Attributes:
        candidates: Candidates per set name.
        table_drops: Images F1 and F2 dropped per source (A13).
        flickr: The Flickr photo IDs of rule F2.
        vg_coco_ids: The Visual Genome `coco_id` values of rule F1.
        coco_flickr_urls: `flickr_url` per COCO image id.
        coco_members: (split, file name) per COCO image id.
        pixmo_aliases: Aliases per PixMo `image_sha256`.
        pixmo_count_sha256: `image_sha256` of official PixMo-Count (F3).
    """

    candidates: Mapping[str, tuple[bench.Candidate, ...]]
    table_drops: Mapping[str, Mapping[str, int]]
    flickr: bench.FlickrIds
    vg_coco_ids: frozenset[int]
    coco_flickr_urls: Mapping[int, str]
    coco_members: Mapping[int, tuple[str, str]]
    pixmo_aliases: Mapping[str, tuple[str, ...]]
    pixmo_count_sha256: frozenset[str]


def prepare(tables: PinnedTables) -> Prepared:
    """Builds the candidates of the four sets from the pinned tables.

    Args:
        tables: The parsed pinned tables.

    Returns:
        Candidates and the table facts the gates recheck.
    """
    vg_coco_ids = frozenset(
        int(row["coco_id"]) for row in tables.vg_images if row.get("coco_id")
    )
    coco_urls = {
        int(image["id"]): str(image["flickr_url"])
        for table in tables.coco_instances.values()
        for image in table["images"]
    }
    flickr = bench.FlickrIds(
        visual_genome=frozenset(
            int(row["flickr_id"])
            for row in tables.vg_images
            if row.get("flickr_id")
        ),
        pixmo_count=bench.flickr_ids(
            str(row["image_url"]) for row in tables.pixmo_count_rows
        ),
        coco=bench.flickr_ids(coco_urls.values()),
    )
    coco = bench.coco_tables(
        tables.coco_instances.values(), vg_coco_ids=vg_coco_ids, flickr=flickr
    )
    pixmo = bench.pixmo_tables(tables.pixmo_points_rows, flickr=flickr)
    return Prepared(
        candidates={**coco.candidates, **pixmo.candidates},
        table_drops={_COCO: dict(coco.drops), _PIXMO: dict(pixmo.drops)},
        flickr=flickr,
        vg_coco_ids=vg_coco_ids,
        coco_flickr_urls=coco_urls,
        coco_members={
            int(image["id"]): (split, str(image["file_name"]))
            for split, table in tables.coco_instances.items()
            for image in table["images"]
        },
        pixmo_aliases=dict(pixmo.aliases),
        pixmo_count_sha256=frozenset(
            str(row["image_sha256"]) for row in tables.pixmo_count_rows
        ),
    )


def _fetch_reference(ref: p4.ReferenceFile, folder: pathlib.Path) -> bytes:
    """Returns a pinned reference file, downloading it when not cached.

    A download takes its final name only after it matched its pin.
    """
    path = folder / ref.name
    if path.is_file():
        data = path.read_bytes()
        _check_pin(ref, data, path)
        return data
    with urllib.request.urlopen(ref.url, timeout=120) as response:
        data = bytes(response.read())
    _check_pin(ref, data, path)
    _write_bytes(path, data)
    return data


def _check_pin(ref: p4.ReferenceFile, data: bytes, path: pathlib.Path) -> None:
    if len(data) != ref.size or hashlib.sha256(data).hexdigest() != ref.sha256:
        raise p4.IntegrityError(f"{path} differs from its pin")


def _zip_json(data: bytes, member: str) -> Any:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read(member))


def _rows(
    paths: Iterable[pathlib.Path], columns: list[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return rows


VG_MEMBER = "image_data.json"
COCO_INSTANCES = ("train2017", "val2017")
"""COCO splits whose `annotations/instances_<split>.json` define the cells."""


def load_pinned_tables(folder: pathlib.Path) -> PinnedTables:
    """Fetches and parses the pinned tables (Hugging Face cache and URLs).

    Args:
        folder: Directory that keeps the reference files of memo 2.1.

    Returns:
        The parsed tables.

    Raises:
        IntegrityError: A reference file differs from its pin.
        ValueError: A Hugging Face file differs from its pin.
    """
    annotations = phase3_registry.fetch_pinned(p4.COCO_FILES[0])
    with zipfile.ZipFile(annotations) as archive:
        instances = {
            split: json.loads(
                archive.read(f"annotations/instances_{split}.json")
            )
            for split in COCO_INSTANCES
        }
    visual_genome = next(
        ref for ref in p4.REFERENCE_FILES if ref.name.startswith("image_data")
    )
    vg = _zip_json(_fetch_reference(visual_genome, folder), VG_MEMBER)
    count_files = (
        phase3_registry.fetch_pinned(p4.PIXMO_COUNT_TRAIN),
        *phase3_registry.fetch_dataset_files("pixmo-official"),
    )
    points = [
        phase3_registry.fetch_pinned(pin) for pin in p4.PIXMO_POINTS_FILES
    ]
    return PinnedTables(
        coco_instances=instances,
        vg_images=vg,
        pixmo_count_rows=_rows(count_files, ["image_url", "image_sha256"]),
        pixmo_points_rows=_rows(
            points,
            [
                "image_url",
                "image_sha256",
                "label",
                "points",
                "collection_method",
            ],
        ),
    )


def load_coverage(results_dir: pathlib.Path) -> dict[str, frozenset[str] | int]:
    """Reads the committed Phase 3 records the inventory must cover.

    `countbench`, `pixmo-test` and `tallyqa-simple` give the keys of
    `metrics.images` of `phase3-covariates/<benchmark>.json`; `pixmo-val`
    gives the `items` of the committed `metrics.pool_scan`, which must agree
    across the 18 decision checkpoints.

    Args:
        results_dir: Root results directory.

    Returns:
        The coverage argument of `phase4_benchmarks.select`.

    Raises:
        IntegrityError: The committed pool scans disagree.
    """
    coverage: dict[str, frozenset[str] | int] = {
        name: bench.covariate_hashes(
            results_dir / phase3_pipeline.COVARIATES_RUN / f"{name}.json"
        )
        for name in phase3_pipeline.COVARIATE_BENCHMARKS
    }
    pools = {
        json.loads(_read(results_dir / phase3_pipeline.RUN / f"{name}.json"))[
            "metrics"
        ]["pool_scan"]["items"]
        for name in pipe.CHECKPOINTS
    }
    if len(pools) != 1:
        raise p4.IntegrityError(f"The committed pool scans disagree: {pools}")
    coverage[phase3_pipeline.POOL] = int(pools.pop())
    return coverage


def phase3_images() -> Iterator[tuple[str, bytes]]:
    """Yields the images Phase 3 embedded, the call Phase 3 itself makes.

    Yields:
        (benchmark, image bytes) for every benchmark of `load_benchmarks`,
        read with the retained scan's `wanted` set.

    Raises:
        ValueError: A Phase 3 integrity gate fails.
    """
    for key, benchmark in phase3_pipeline.load_benchmarks().items():
        wanted = {item.image_sha256 for item in benchmark.scan.items}
        for _, data in realbench.iter_images(
            benchmark.paths, key, wanted=wanted
        ):
            yield key, data


class ImageStore:
    """The obtained image bytes and their fetch records, one file each.

    A record is written after its bytes, so it marks a finished fetch; a
    resumed fetch reads it instead of repeating the attempt.
    """

    def __init__(self, root: pathlib.Path) -> None:
        """Keeps the store under `root`, one folder per source."""
        self.root = root

    def _path(self, source: str, image_id: str) -> pathlib.Path:
        return self.root / source / image_id

    def _record(self, source: str, image_id: str) -> pathlib.Path:
        return self.root / source / f"{image_id}.json"

    def recorded(self, source: str, image_id: str) -> bool:
        """Returns whether an image has a finished fetch, without its bytes.

        Args:
            source: 'coco' or 'pixmo'.
            image_id: COCO image id or PixMo `image_sha256`.
        """
        return self._record(source, image_id).is_file()

    def read(self, set_name: str, image_id: str) -> bytes:
        """Returns the bytes of a manifest image.

        Raises:
            OSError: The bytes are missing.
        """
        return self._path(_source(set_name), str(image_id)).read_bytes()

    def load_coco(self, image_id: str) -> tuple[bytes, int] | None:
        """Returns the stored bytes and range attempts of a COCO image."""
        record = self._record(_COCO, image_id)
        if not record.is_file():
            return None
        attempts = json.loads(_read(record))["range_attempts"]
        return self._path(_COCO, image_id).read_bytes(), int(attempts)

    def save_coco(self, image_id: str, value: tuple[bytes, int]) -> None:
        """Stores the bytes of a COCO image, then its record."""
        data, attempts = value
        _write_bytes(self._path(_COCO, image_id), data)
        _write(
            self._record(_COCO, image_id),
            _canonical({"range_attempts": attempts}),
        )

    def load_pixmo(self, image_sha256: str) -> p4.ImageFetch | None:
        """Returns the stored fetch of a PixMo image."""
        record = self._record(_PIXMO, image_sha256)
        if not record.is_file():
            return None
        content = json.loads(_read(record))
        attempts = tuple(p4.AliasAttempt(**row) for row in content["attempts"])
        data = (
            self._path(_PIXMO, image_sha256).read_bytes()
            if content["fetched"]
            else None
        )
        return p4.ImageFetch(image_sha256, attempts, data)

    def save_pixmo(self, image_sha256: str, fetch: p4.ImageFetch) -> None:
        """Stores the bytes of a PixMo image, if any, then its record."""
        if fetch.data is not None:
            _write_bytes(self._path(_PIXMO, image_sha256), fetch.data)
        record = {
            "fetched": fetch.data is not None,
            "attempts": [dataclasses.asdict(a) for a in fetch.attempts],
        }
        _write(self._record(_PIXMO, image_sha256), _canonical(record))


def walk_order(
    candidates: Mapping[str, Sequence[bench.Candidate]],
) -> dict[str, tuple[str, ...]]:
    """Returns the images of each source in the order the walk reaches them.

    The order of memo section 3.2: sets in SET_ORDER, pre-eligible
    categories in byte order, counts 10 down to 1, candidates in key order;
    each image at its first occurrence. The walk may stop a cell early, so
    this is the order of reading ahead, not the selection.

    Args:
        candidates: Candidates per set name.

    Returns:
        Image identifiers per source ('coco' and 'pixmo').
    """
    order: dict[str, dict[str, None]] = {_COCO: {}, _PIXMO: {}}
    for set_name in p4.SET_ORDER:
        found = candidates.get(set_name, ())
        cells: dict[tuple[str, int], list[p4.Phase4Item]] = {}
        for candidate in found:
            item = candidate.item
            cells.setdefault((item.category, item.count), []).append(item)
        table = bench.pre_eligible(found)
        for category in sorted(table, key=lambda name: name.encode("utf-8")):
            for count in range(p4.COUNT_MAX, 0, -1):
                cell = sorted(cells.get((category, count), ()), key=_key)
                for item in cell:
                    order[_source(set_name)].setdefault(item.image_id)
    return {source: tuple(images) for source, images in order.items()}


def _key(item: p4.Phase4Item) -> str:
    return item.key


class _ReadAhead[T]:
    """Fetches images ahead of the walk, each at most once per run.

    `get` returns a stored result, or requests the image first when it is
    not yet in flight and moves the read-ahead past it, so images the walk
    skipped are never requested later. Every result is saved as it arrives
    and only the awaited one is kept in memory; a failure is kept until its
    image is asked for, and that image is then released, so asking again
    fetches it again.
    """

    def __init__(
        self,
        order: Sequence[str],
        fetch_many: Callable[[Iterator[str]], Iterator[tuple[str, Any]]],
        recorded: Callable[[str], bool],
        load: Callable[[str], T | None],
        save: Callable[[str, T], None],
    ) -> None:
        self._order = order
        self._index = {key: i for i, key in enumerate(order)}
        self._fetch_many = fetch_many
        self._recorded = recorded
        self._load = load
        self._save = save
        self._cursor = 0
        self._urgent: deque[str] = deque()
        self._requested: set[str] = set()
        self._errors: dict[str, BaseException] = {}
        self._stream: Iterator[tuple[str, Any]] | None = None

    def _keys(self) -> Iterator[str]:
        while True:
            if self._urgent:
                key = self._urgent.popleft()
            elif self._cursor < len(self._order):
                key = self._order[self._cursor]
                self._cursor += 1
                if key in self._requested or self._recorded(key):
                    continue
            else:
                return
            self._requested.add(key)
            yield key

    def _fail(self, key: str, error: BaseException) -> BaseException:
        self._requested.discard(key)
        return error

    def get(self, key: str) -> T:
        """Returns the result of `key`, fetching it when needed.

        Raises:
            IntegrityError: The fetch ended without a result for `key`.
            BaseException: The error the fetch returned for `key`.
        """
        stored = self._load(key)
        if stored is not None:
            return stored
        if key in self._errors:
            raise self._fail(key, self._errors.pop(key))
        if key not in self._requested:
            self._urgent.append(key)
            self._cursor = max(self._cursor, self._index.get(key, -1) + 1)
        while True:
            if self._stream is None:
                self._stream = self._fetch_many(self._keys())
            try:
                done, value = next(self._stream)
            except StopIteration:
                self._stream = None
                if key in self._requested:
                    raise self._fail(
                        key,
                        p4.IntegrityError(
                            f"The fetch gave no result for {key}"
                        ),
                    ) from None
                continue
            if isinstance(value, BaseException):
                if done == key:
                    raise self._fail(key, value)
                self._errors[done] = value
                continue
            result: T = value
            self._save(done, result)
            if done == key:
                return result

    def close(self) -> None:
        """Ends the stream in flight, if any."""
        if self._stream is not None:
            close = getattr(self._stream, "close", None)
            self._stream = None
            if close is not None:
                close()


def _parallel[T](
    function: Callable[[str], T], keys: Iterator[str], workers: int
) -> Iterator[tuple[str, T | BaseException]]:
    """Runs `function` over keys with a bounded window, in completion order.

    Closing the iterator cancels the calls not yet started.
    """
    pool = concurrent.futures.ThreadPoolExecutor(workers)
    try:
        pending: dict[concurrent.futures.Future[T], str] = {}
        while True:
            for key in itertools.islice(keys, 2 * workers - len(pending)):
                pending[pool.submit(function, key)] = key
            if not pending:
                return
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                key = pending.pop(future)
                error = future.exception()
                yield key, (future.result() if error is None else error)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class Obtainer:
    """The obtain step of the walk over stored, read-ahead fetches.

    Calling it obtains the image of an item; `close` ends the read-ahead.
    """

    def __init__(
        self,
        obtain: Callable[[p4.Phase4Item], bench.Obtained],
        read_aheads: Sequence[_ReadAhead[Any]],
    ) -> None:
        """Wraps `obtain` and the read-aheads it draws from."""
        self._obtain = obtain
        self._read_aheads = read_aheads

    def __call__(self, item: p4.Phase4Item) -> bench.Obtained:
        """Returns the outcome of obtaining the image of `item`."""
        return self._obtain(item)

    def close(self) -> None:
        """Ends every fetch in flight."""
        for read_ahead in self._read_aheads:
            read_ahead.close()


def obtainer(
    prepared: Prepared,
    store: ImageStore,
    *,
    read_coco: Callable[[int], tuple[bytes, int]],
    fetch_pixmo_many: Callable[
        [Iterable[tuple[str, tuple[str, ...]]]], Iterator[p4.ImageFetch]
    ],
    coco_readers: int = COCO_READERS,
) -> Obtainer:
    """Returns the obtain step of the walk over stored, read-ahead fetches.

    Images are read ahead in walk order; every finished fetch is stored, so
    an interrupted fetch resumes without repeating a recorded attempt. The
    outcome is built by `phase4_benchmarks.obtain_images`.

    Args:
        prepared: Candidates and PixMo aliases.
        store: Where bytes and records are kept.
        read_coco: Reads a COCO member with its range attempts; raises
            IntegrityError when it cannot (the fetch then stops when the
            walk reaches that image).
        fetch_pixmo_many: Fetches PixMo images over their aliases, for
            example `phase4_registry.fetch_images`, which keeps the request
            caps.
        coco_readers: COCO range reads in flight.

    Returns:
        A callable from an item to the outcome of obtaining its image, with
        a `close` that ends the read-ahead.
    """
    order = walk_order(prepared.candidates)

    def coco_many(keys: Iterator[str]) -> Iterator[tuple[str, Any]]:
        return _parallel(lambda key: read_coco(int(key)), keys, coco_readers)

    def pixmo_many(keys: Iterator[str]) -> Iterator[tuple[str, Any]]:
        pairs = ((key, prepared.pixmo_aliases[key]) for key in keys)
        for fetched in fetch_pixmo_many(pairs):
            yield fetched.image_sha256, fetched

    coco = _ReadAhead(
        order[_COCO],
        coco_many,
        functools.partial(store.recorded, _COCO),
        store.load_coco,
        store.save_coco,
    )
    pixmo = _ReadAhead(
        order[_PIXMO],
        pixmo_many,
        functools.partial(store.recorded, _PIXMO),
        store.load_pixmo,
        store.save_pixmo,
    )
    obtain = bench.obtain_images(
        read_coco=lambda image_id: coco.get(str(image_id)),
        fetch_pixmo=pixmo.get,
    )
    return Obtainer(obtain, (coco, pixmo))


def coco_reader(
    prepared: Prepared,
    *,
    range_reader: Callable[[str], p4.RangeReader] = lambda url: (
        p4.http_range_reader(url)
    ),
) -> Callable[[int], tuple[bytes, int]]:
    """Returns a reader of COCO images by range from the pinned zips.

    Args:
        prepared: Gives the split and file name of every image.
        range_reader: Builds a range reader of a URL.

    Returns:
        A function from an image id to its bytes and range attempts.
    """
    tables: dict[str, tuple[p4.RangeReader, Mapping[str, Any]]] = {}
    lock = threading.Lock()

    def members(split: str) -> tuple[p4.RangeReader, Mapping[str, Any]]:
        with lock:
            if split not in tables:
                pin = p4.COCO_ZIPS[split]
                read = range_reader(p4.hub_url(pin))
                tables[split] = (read, p4.zip_members(read, pin.size))
            return tables[split]

    def read(image_id: int) -> tuple[bytes, int]:
        split, file_name = prepared.coco_members[image_id]
        reader, found = members(split)
        name = f"{split}/{file_name}"
        if name not in found:
            raise p4.IntegrityError(f"{name} is not in the pinned zip")
        return p4.read_stored_member(reader, found[name])

    return read


def fetch(
    prepared: Prepared,
    *,
    inventory: Sequence[bench.InventoryEntry],
    coverage: Mapping[str, frozenset[str] | int],
    obtain: Obtainer,
    out_dir: pathlib.Path,
    expected_categories: Mapping[str, int] = p4.PRE_ELIGIBLE_CATEGORIES,
    expected_tables: Mapping[str, Mapping[str, p4.QuotaRow]] = p4.QUOTA_TABLES,
) -> bench.Selection:
    """Runs the walk of memo section 3.2 and writes its records (step 2).

    The `coco-prominent` tables are checked against memo section 2.1 (A15)
    and `select` checks the inventory coverage and the pre-eligibility
    before any image is obtained (A17). The records are written only after
    the walk finished: the selection log, every walked manifest, the
    reference inventory and, when `pixmo-points` is available, the audit
    sample.

    Args:
        prepared: Candidates and table facts.
        inventory: The reference inventory of the Phase 3 images.
        coverage: The committed Phase 3 records the inventory must cover.
        obtain: Obtains and decodes the image of an item; closed when the
            walk ends or raises.
        out_dir: `results/phase4-fetch/`.
        expected_categories: Pre-eligible categories per set (memo 2.1).
        expected_tables: Quota tables per set (memo 2.1).

    Returns:
        The selection.

    Raises:
        IntegrityError: A table, coverage or pin check fails.
    """
    try:
        pipe.check_prominent_tables(prepared.candidates[p4.COCO_PROMINENT])
        selection = bench.select(
            prepared.candidates,
            obtain,
            bench.References(tuple(inventory), prepared.pixmo_count_sha256),
            coverage=coverage,
            expected_categories=expected_categories,
            expected_tables=expected_tables,
        )
    finally:
        obtain.close()
    _write(out_dir / INVENTORY, bench.inventory_json(inventory))
    _write(out_dir / SELECTION_LOG, selection.log)
    for name, text in selection.manifests.items():
        _write(out_dir / f"manifest-{name}.json", text)
    if selection.status.get(p4.PIXMO_POINTS) == "available":
        sample = bench.audit_sample(selection.manifests[p4.PIXMO_POINTS])
        _write(out_dir / AUDIT_SAMPLE, _canonical(sample))
    return selection


_BLOCKS = p4.DHASH_MAX_DISTANCE + 1
_BOUNDS = tuple(64 * i // _BLOCKS for i in range(_BLOCKS + 1))


class _NearIndex:
    """Difference hashes indexed for the queries of rules F4 to F6.

    Two hashes within DHASH_MAX_DISTANCE agree exactly on at least one of
    DHASH_MAX_DISTANCE + 1 disjoint bit blocks, so only hashes sharing a
    block are compared, with `phase4_registry.near_duplicate`.
    """

    def __init__(self) -> None:
        self._buckets: dict[tuple[int, int], list[tuple[int, object]]] = {}

    def _parts(self, dhash: int) -> Iterator[tuple[int, int]]:
        for block in range(_BLOCKS):
            low, high = _BOUNDS[block], _BOUNDS[block + 1]
            yield block, (dhash >> low) & ((1 << (high - low)) - 1)

    def add(self, dhash: int, owner: object) -> None:
        for part in self._parts(dhash):
            self._buckets.setdefault(part, []).append((dhash, owner))

    def near(self, dhash: int) -> list[object]:
        found: dict[int, object] = {}
        for part in self._parts(dhash):
            for other, owner in self._buckets.get(part, ()):
                if p4.near_duplicate(dhash, other):
                    found.setdefault(id(owner), owner)
        return list(found.values())


@dataclasses.dataclass(frozen=True)
class _Image:
    source: str
    image_id: str
    sha256: str
    dhash: int


def _manifest_images(manifests: Mapping[str, pipe.Manifest]) -> list[_Image]:
    images: dict[tuple[str, str], _Image] = {}
    for manifest in manifests.values():
        source = _source(manifest.set_name)
        for item in manifest.items:
            image = _Image(
                source,
                str(item["image_id"]),
                str(item["sha256"]),
                int(str(item["dhash"]), 16),
            )
            if images.setdefault((source, image.image_id), image) != image:
                raise p4.IntegrityError(
                    f"Gate G4: {source} image {image.image_id} has two "
                    "byte records across the manifests"
                )
    return list(images.values())


def _table_identity(image: _Image, prepared: Prepared) -> None:
    """Rechecks rules F1 and F2 on one manifest image."""
    banned = prepared.flickr.visual_genome | prepared.flickr.pixmo_count
    name = f"Gate G4: {image.source} image {image.image_id}"
    if image.source == _COCO:
        image_id = int(image.image_id)
        if image_id not in prepared.coco_flickr_urls:
            raise p4.IntegrityError(f"{name} is not in the pinned tables")
        if image_id in prepared.vg_coco_ids:
            raise p4.IntegrityError(f"{name} matches F1")
        url = prepared.coco_flickr_urls[image_id]
        if bench.flickr_photo_id(url) in banned:
            raise p4.IntegrityError(f"{name} matches F2")
        return
    if image.image_id not in prepared.pixmo_aliases:
        raise p4.IntegrityError(f"{name} is not in the pinned tables")
    ids = bench.flickr_ids(prepared.pixmo_aliases[image.image_id])
    if not ids.isdisjoint(banned | prepared.flickr.coco):
        raise p4.IntegrityError(f"{name} matches F2")


def check_g4(
    manifests: Mapping[str, pipe.Manifest],
    prepared: Prepared,
    *,
    inventory: Sequence[bench.InventoryEntry],
    coverage: Mapping[str, frozenset[str] | int],
    log: str,
) -> dict[str, Any]:
    """Applies gate G4 (memo section 7) to the replayed manifests.

    The inventory must pass its coverage check; the F1 to F6 drop counts are
    recorded (F1 and F2 from the tables of both sources, F3 to F6 from the
    log, A13); no manifest image may match F1 to F4, and no two different
    images across the four manifests may be byte-identical or within
    difference-hash distance DHASH_MAX_DISTANCE.

    Args:
        manifests: The loaded manifests of the four sets.
        prepared: The table facts.
        inventory: The committed reference inventory.
        coverage: The committed Phase 3 records the inventory must cover.
        log: Text of the committed selection log.

    Returns:
        The G4 record with the freshness statement.

    Raises:
        IntegrityError: The coverage check fails or an overlap is found.
    """
    bench.check_coverage(inventory, coverage)
    images = _manifest_images(manifests)
    reference_hashes = {entry.sha256 for entry in inventory}
    references = _NearIndex()
    for entry in inventory:
        references.add(entry.dhash, entry)
    by_bytes: dict[str, _Image] = {}
    accepted = _NearIndex()
    for image in images:
        name = f"Gate G4: {image.source} image {image.image_id}"
        _table_identity(image, prepared)
        if (
            image.sha256 in reference_hashes
            or image.sha256 in prepared.pixmo_count_sha256
        ):
            raise p4.IntegrityError(f"{name} matches F3")
        if references.near(image.dhash):
            raise p4.IntegrityError(f"{name} matches F4")
        twin = by_bytes.setdefault(image.sha256, image)
        if twin is not image:
            raise p4.IntegrityError(
                f"{name} is byte-identical to {twin.source} image "
                f"{twin.image_id}"
            )
        for other in accepted.near(image.dhash):
            assert isinstance(other, _Image)
            raise p4.IntegrityError(
                f"{name} is within difference-hash distance "
                f"{p4.DHASH_MAX_DISTANCE} of {other.source} image "
                f"{other.image_id}"
            )
        accepted.add(image.dhash, image)
    table_drops = {
        source: dict(sorted(drops.items()))
        for source, drops in prepared.table_drops.items()
    }
    drops = {
        rule: sum(found.get(rule, 0) for found in table_drops.values())
        for rule in _DROP_RULES[:2]
    }
    return {
        "statement": NO_DETECTED_OVERLAP,
        "coverage": "passed",
        "drops": drops | bench.drop_counts(log),
        "table_drops": table_drops,
        "manifests": {name: m.sha256 for name, m in manifests.items()},
        "images": {"checked": len(images), "inventory": len(inventory)},
    }


def replay_fetch(
    prepared: Prepared,
    *,
    coverage: Mapping[str, frozenset[str] | int],
    fetch_dir: pathlib.Path,
    expected_categories: Mapping[str, int] = p4.PRE_ELIGIBLE_CATEGORIES,
    expected_tables: Mapping[str, Mapping[str, p4.QuotaRow]] = p4.QUOTA_TABLES,
) -> dict[str, Any]:
    """Replays the fetch offline and applies gates G1 and G4 (step 3).

    The manifests are rebuilt from the pinned tables, the committed log and
    the committed reference inventory, without network or image bytes, and
    must equal the committed files byte for byte. An earlier FRESHNESS is
    removed first, and the G4 record is written only when every gate passed.

    Args:
        prepared: Candidates and table facts of the pinned tables.
        coverage: The committed Phase 3 records the inventory must cover.
        fetch_dir: `results/phase4-fetch/` with the committed records.
        expected_categories: As in `fetch`.
        expected_tables: As in `fetch`.

    Returns:
        The G4 record.

    Raises:
        IntegrityError: A check of A15, the coverage, the replay, G1 or G4
            fails.
    """
    (fetch_dir / FRESHNESS).unlink(missing_ok=True)
    inventory = bench.load_inventory(_read(fetch_dir / INVENTORY))
    log = _read(fetch_dir / SELECTION_LOG)
    pipe.check_prominent_tables(prepared.candidates[p4.COCO_PROMINENT])
    selection = bench.replay(
        prepared.candidates,
        log,
        bench.References(inventory, prepared.pixmo_count_sha256),
        coverage=coverage,
        expected_categories=expected_categories,
        expected_tables=expected_tables,
    )
    for name, text in selection.manifests.items():
        path = fetch_dir / f"manifest-{name}.json"
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            raise p4.IntegrityError(
                f"Gate G1: the replay does not reproduce {path} byte for byte"
            )
    try:
        manifests = pipe.load_manifests(fetch_dir)
    except p4.IntegrityError as error:
        message = str(error)
        if not message.startswith("Gate G1"):
            message = f"Gate G1: {message}"
        raise p4.IntegrityError(message) from error
    record = check_g4(
        manifests, prepared, inventory=inventory, coverage=coverage, log=log
    )
    _write(fetch_dir / FRESHNESS, _canonical(record))
    return record


def check_freshness(
    fetch_dir: pathlib.Path, manifests: Mapping[str, pipe.Manifest]
) -> None:
    """Requires the G4 record of exactly these manifests before a run.

    Args:
        fetch_dir: `results/phase4-fetch/`.
        manifests: The loaded manifests.

    Raises:
        IntegrityError: The record is missing or not a JSON object, lacks
            the freshness statement, the passed coverage check or the F1 to
            F6 drop counts, or was written for other manifests.
    """
    path = fetch_dir / FRESHNESS
    if not path.is_file():
        raise p4.IntegrityError(
            f"Gate G4: no {path}; run clipfam fetch --phase4 --replay"
        )
    try:
        record = json.loads(_read(path))
    except ValueError as error:
        raise p4.IntegrityError(f"Gate G4: {path} is not JSON") from error
    if not isinstance(record, dict):
        raise p4.IntegrityError(f"Gate G4: {path} is not a JSON object")
    if record.get("statement") != NO_DETECTED_OVERLAP:
        raise p4.IntegrityError(f"Gate G4: {path} lacks the statement")
    if record.get("coverage") != "passed":
        raise p4.IntegrityError(f"Gate G4: {path} lacks the coverage check")
    drops = record.get("drops")
    if not (
        isinstance(drops, dict)
        and set(drops) == set(_DROP_RULES)
        and all(type(n) is int and n >= 0 for n in drops.values())
    ):
        raise p4.IntegrityError(f"Gate G4: {path} lacks the F1 to F6 drops")
    hashes = {name: m.sha256 for name, m in manifests.items()}
    if record.get("manifests") != hashes:
        raise p4.IntegrityError(
            f"Gate G4: {path} was written for other manifests"
        )


def checkpoint_pin(spec: models.ModelSpec) -> str:
    """Returns the identifier of the pinned checkpoint files (gate G2)."""
    text = json.dumps(dataclasses.asdict(spec), sort_keys=True)
    return f"{spec.name}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def preprocess_id(open_clip_version: str) -> str:
    """Returns the identifier of the image preprocessing (gate G2)."""
    return (
        f"open-clip-torch {open_clip_version}; phase4_registry.decode_rgb; "
        "model preprocess"
    )


def run_checkpoint(
    encoder: pipe.Encoder,
    *,
    checkpoint: str,
    references: Mapping[str, pipe.Reference],
    manifests: Mapping[str, pipe.Manifest],
    committed: Mapping[str, float],
    read_image: Callable[[str, str], bytes],
    cache_dir: pathlib.Path,
    checkpoint_pin: str,
    preprocess: str,
    replicates: int = st.BOOTSTRAP,
    null_samples: int = decision.NULL_SAMPLES,
) -> dict[str, Any]:
    """Embeds every available set, then measures the checkpoint (step 4).

    `embed_set` and `measure_checkpoint` get the same checkpoint pin and
    preprocessing identifier, so the embeddings are bound to them (G2).

    Args:
        encoder: The checkpoint's towers.
        checkpoint: One of the 18 decision checkpoints.
        references: The committed references (G3).
        manifests: The loaded manifests.
        committed: committed_scalars of the checkpoint.
        read_image: Bytes of an image by set name and manifest identifier.
        cache_dir: The checkpoint's embedding cache directory.
        checkpoint_pin: Identifier of the pinned checkpoint files.
        preprocess: Identifier of the image preprocessing.
        replicates: Bootstrap replicates.
        null_samples: Draws per null band.

    Returns:
        The per-checkpoint record of `measure_checkpoint`.

    Raises:
        IntegrityError: Gate G1, G2 or G3 fails.
    """
    images = {
        name: pipe.embed_set(
            encoder,
            manifest,
            read_image=functools.partial(read_image, name),
            cache_path=cache_dir / f"phase4-{name}.npz",
            checkpoint_pin=checkpoint_pin,
            preprocess=preprocess,
        )
        for name, manifest in manifests.items()
        if manifest.status == "available"
    }
    return pipe.measure_checkpoint(
        encoder,
        checkpoint=checkpoint,
        references=references,
        manifests=manifests,
        images=images,
        committed=committed,
        checkpoint_pin=checkpoint_pin,
        preprocess=preprocess,
        replicates=replicates,
        null_samples=null_samples,
    )


def _check_record(
    record: Any,
    name: str,
    path: pathlib.Path,
    manifests: Mapping[str, pipe.Manifest],
) -> None:
    """Binds one per-checkpoint record to its checkpoint and the manifests."""
    seed = record["seed"]
    if record["checkpoint"] != name or type(seed) is not int or seed != 0:
        raise p4.IntegrityError(f"{path} is not the seed 0 record of {name}")
    for set_name, manifest in manifests.items():
        found = record["sets"][set_name]
        if found["status"] != manifest.status:
            raise p4.IntegrityError(
                f"{path} records the status of {set_name} as "
                f"{found['status']!r}, its manifest as {manifest.status!r}"
            )
        if manifest.status == "available" and (
            found["manifest_sha256"] != manifest.sha256
        ):
            raise p4.IntegrityError(
                f"{path} was measured on another manifest of {set_name}"
            )


def update_decision(
    run_dir: pathlib.Path, manifests: Mapping[str, pipe.Manifest]
) -> decision.Phase4Decision | None:
    """Writes DECISION once all 18 checkpoints have a record (gate G5).

    A stale DECISION is removed first, so a missing checkpoint or a failed
    check leaves none.

    Args:
        run_dir: `results/<run>/` with `<checkpoint>.json`.
        manifests: The loaded manifests every record must be bound to.

    Returns:
        The decision, or None while a checkpoint has no record.

    Raises:
        IntegrityError: A record is malformed, is not the integer seed 0
            record of its checkpoint, has a set status other than its
            manifest's or was measured on other manifests, or the records'
            settings differ.
        ValueError: `decide_phase4` refuses the inputs.
    """
    (run_dir / DECISION).unlink(missing_ok=True)
    paths = {name: run_dir / f"{name}.json" for name in pipe.CHECKPOINTS}
    if not all(path.is_file() for path in paths.values()):
        return None
    results: dict[str, dict[str, decision.BenchmarkResult]] = {
        name: {} for name in decision.DECISION_BENCHMARKS
    }
    settings: list[dict[str, Any]] = []
    for name, path in paths.items():
        try:
            record = json.loads(_read(path))
            _check_record(record, name, path, manifests)
            settings.append(record["settings"])
            found = pipe.benchmark_results(record)
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise p4.IntegrityError(
                f"{path} is not a well-formed record of {name}: "
                f"{type(error).__name__}: {error}"
            ) from error
        for bench_name, result in found.items():
            results[bench_name][name] = result
    if any(found != settings[0] for found in settings):
        raise p4.IntegrityError(f"The records in {run_dir} differ in settings")
    decided = decision.decide_phase4(results, settings=settings[0])
    _write(run_dir / DECISION, _canonical(decided.to_dict()))
    return decided


@dataclasses.dataclass(frozen=True)
class Summary:
    """The verdict block of `summary.md` (a `report.Verdict`).

    Attributes:
        decision: The overall Phase 4 verdict.
        reasons: Every failed condition with its numbers, then the
            checkpoints whose reference directions were reconstructed.
    """

    decision: str
    reasons: tuple[str, ...]


def summary(
    decided: decision.Phase4Decision, references: Mapping[str, pipe.Reference]
) -> Summary:
    """Returns the verdict block of the run's `summary.md` (memo 3.1, 7).

    Args:
        decided: The decision of the 18 checkpoints.
        references: The committed references with their routes.

    Returns:
        The verdict, every failed condition and the reconstructed (Route B)
        checkpoints, or "none".
    """
    rebuilt = [
        name
        for name in pipe.CHECKPOINTS
        if references[name].route == pipe.RECONSTRUCTED
    ]
    listed = ", ".join(rebuilt) if rebuilt else "none"
    return Summary(
        decided.decision,
        (
            *decided.reasons,
            f"Reconstructed reference directions (Route B): {listed}",
        ),
    )
