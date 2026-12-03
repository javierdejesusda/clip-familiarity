"""Benchmark selection of the Phase 4 study (memo sections 3.2 and 3.3).

Builds the candidates of the four Phase 4 sets from the pinned tables, walks
them with the stop rule and the freshness rules F3 to F6, and writes the
selection log and the manifests. Network and file access are injected, so
the same walk replays from the committed log without either.
"""

from collections import defaultdict
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import statistics
from typing import Any

import numpy as np
import numpy.typing as npt

from clipfam import covariates
from clipfam import phase4_registry as p4

_FLICKR_ID = re.compile(
    r"/(\d+)_[0-9a-z]+(?:_[a-z0-9])?\.(?:jpg|png)", re.IGNORECASE
)
_RULES = ("F3", "F4", "F5", "F6")
_FACTS = ("sha256", "size", "dhash", "mean_gradient", "jpeg_bpp")
_FETCH_FAILURES = frozenset(
    {
        "timeout",
        "too_large",
        "redirect_limit",
        "connection_error",
        "hash_mismatch",
        "blocked_address",
    }
)
_HTTP_FAILURE = re.compile(r"http_([0-9]{3})")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_DHASH_HEX = re.compile(r"[0-9a-f]{16}")


def flickr_photo_id(url: str) -> int | None:
    """Returns the Flickr photo ID of a URL (rule F2).

    Args:
        url: Any image URL.

    Returns:
        Group 1 of the F2 pattern as an integer, or None without a match.
    """
    match = _FLICKR_ID.search(url)
    return int(match.group(1)) if match else None


def flickr_ids(urls: Iterable[str]) -> frozenset[int]:
    """Returns the Flickr photo IDs found in some URLs.

    Args:
        urls: Image URLs; those without an ID are skipped.

    Returns:
        The distinct photo IDs.
    """
    found = (flickr_photo_id(url) for url in urls)
    return frozenset(photo for photo in found if photo is not None)


@dataclasses.dataclass(frozen=True)
class FlickrIds:
    """The Flickr photo IDs that rule F2 drops against.

    Attributes:
        visual_genome: The Visual Genome `flickr_id` values.
        pixmo_count: IDs of the official PixMo-Count URLs, all three splits.
        coco: IDs of the COCO 2017 `flickr_url` values (PixMo sets only).
    """

    visual_genome: frozenset[int] = frozenset()
    pixmo_count: frozenset[int] = frozenset()
    coco: frozenset[int] = frozenset()


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A candidate item with the covariates read from the pinned tables.

    Attributes:
        item: The item; its benchmark is the set it is a candidate of.
        covariates: Table covariates of memo section 3.3 (and the method on
            `pixmo-mixed`), copied into the manifest.
    """

    item: p4.Phase4Item
    covariates: Mapping[str, object]


@dataclasses.dataclass(frozen=True)
class Tables:
    """Candidates of the sets of one source and the drops of F1 and F2.

    Attributes:
        candidates: Candidates per set name, sorted by category, N and key.
        drops: Images dropped per table rule.
        aliases: PixMo aliases per `image_sha256`; empty for COCO.
    """

    candidates: Mapping[str, tuple[Candidate, ...]]
    drops: Mapping[str, int]
    aliases: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=dict
    )


def _sorted(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    return tuple(
        sorted(
            candidates,
            key=lambda c: (c.item.category, c.item.count, c.item.key),
        )
    )


def _coco_cells(
    image: Mapping[str, Any],
    annotations: Sequence[Mapping[str, Any]],
    names: Mapping[int, str],
) -> Iterable[tuple[str, int, dict[str, object]]]:
    pixels = image["width"] * image["height"]
    crowded = {a["category_id"] for a in annotations if a["iscrowd"] == 1}
    plain = [a for a in annotations if a["iscrowd"] == 0]
    by_category: dict[int, list[float]] = defaultdict(list)
    for annotation in plain:
        by_category[annotation["category_id"]].append(annotation["area"])
    for category_id, areas in sorted(by_category.items()):
        if category_id in crowded or len(areas) > p4.COUNT_MAX:
            continue
        yield (
            names[category_id],
            len(areas),
            {
                "item_area": statistics.median(areas) / pixels,
                "n_other": len(plain) - len(areas),
                "cover": math.fsum(areas) / pixels,
                "has_crowd": bool(crowded),
            },
        )


def coco_tables(
    instances: Iterable[Mapping[str, Any]],
    *,
    vg_coco_ids: Set[int],
    flickr: FlickrIds,
) -> Tables:
    """Builds the candidates of `coco-fresh` and `coco-prominent`.

    A cell is an (image, category) pair with 1..10 annotations of the
    category, none of them a crowd region, on an image that passes F1 (no
    Visual Genome `coco_id`) and F2 (no Visual Genome or PixMo-Count Flickr
    photo ID). `item_area` is the median annotation area over the image area
    and `cover` their sum, each taken over the image area once.

    Args:
        instances: Parsed `instances_train2017.json` and
            `instances_val2017.json`.
        vg_coco_ids: The Visual Genome `coco_id` values.
        flickr: Flickr photo IDs of Visual Genome and PixMo-Count.

    Returns:
        Candidates of both COCO sets and the images dropped by F1 and F2.
    """
    banned = flickr.visual_genome | flickr.pixmo_count
    drops = {"F1": 0, "F2": 0}
    fresh: list[Candidate] = []
    prominent: list[Candidate] = []
    for table in instances:
        names = {c["id"]: c["name"] for c in table["categories"]}
        by_image: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for annotation in table["annotations"]:
            by_image[annotation["image_id"]].append(annotation)
        for image in table["images"]:
            image_id = image["id"]
            if image_id in vg_coco_ids:
                drops["F1"] += 1
                continue
            if flickr_photo_id(image["flickr_url"]) in banned:
                drops["F2"] += 1
                continue
            cells = _coco_cells(image, by_image[image_id], names)
            for category, count, values in cells:
                fresh.append(
                    Candidate(
                        p4.Phase4Item(
                            p4.COCO_FRESH, str(image_id), category, count
                        ),
                        values,
                    )
                )
                cover = values["cover"]
                if isinstance(cover, float) and cover >= p4.PROMINENCE_HIGH:
                    prominent.append(
                        Candidate(
                            p4.Phase4Item(
                                p4.COCO_PROMINENT,
                                str(image_id),
                                category,
                                count,
                            ),
                            values,
                        )
                    )
    return Tables(
        {p4.COCO_FRESH: _sorted(fresh), p4.COCO_PROMINENT: _sorted(prominent)},
        drops,
    )


def _pixmo_groups(
    rows: Iterable[tuple[str, str, int, str]], set_name: str
) -> dict[tuple[str, str], tuple[int, str]]:
    groups: dict[tuple[str, str], set[tuple[int, str]]] = defaultdict(set)
    for sha, category, count, method in rows:
        groups[(sha, category)].add((count, method))
    kept = {}
    for cell, values in groups.items():
        counts = {count for count, _ in values}
        if len(counts) != 1 or (
            set_name == p4.PIXMO_MIXED and len(values) != 1
        ):
            continue
        count, method = min(values)
        if 1 <= count <= p4.COUNT_MAX:
            kept[cell] = (count, method)
    return kept


def pixmo_tables(
    rows: Iterable[Mapping[str, Any]], *, flickr: FlickrIds
) -> Tables:
    """Builds the candidates of `pixmo-points` and `pixmo-mixed`.

    A label matches when `label.lower().strip()` equals a form of an
    allowlist entry. Rows are grouped by (`image_sha256`, category); a group
    whose rows disagree on the count (the number of points) is dropped, and
    on `pixmo-mixed` so is a group that mixes methods. `pixmo-points` uses
    the pointing rows only. An image is dropped by F2 when one of its
    aliases carries a Visual Genome, PixMo-Count or COCO Flickr photo ID.

    Args:
        rows: Rows of both pinned parquet files with `image_sha256`,
            `image_url`, `label`, `points` and `collection_method`.
        flickr: Flickr photo IDs of Visual Genome, PixMo-Count and COCO.

    Returns:
        Candidates of both PixMo sets, the images dropped by F2 and the
        aliases of every image.
    """
    urls: dict[str, list[str]] = defaultdict(list)
    labels: dict[str, set[str]] = defaultdict(set)
    matched: list[tuple[str, str, int, str]] = []
    for row in rows:
        sha = row["image_sha256"]
        label = row["label"].lower().strip()
        count = len(row["points"])
        urls[sha].append(row["image_url"])
        if count:
            labels[sha].add(label)
        if label in p4.PIXMO_LABEL_FORMS:
            matched.append(
                (
                    sha,
                    p4.PIXMO_LABEL_FORMS[label],
                    count,
                    row["collection_method"],
                )
            )
    aliases = {sha: p4.pixmo_aliases(found) for sha, found in urls.items()}
    banned = flickr.visual_genome | flickr.pixmo_count | flickr.coco
    dropped = {
        sha
        for sha, found in aliases.items()
        if not flickr_ids(found).isdisjoint(banned)
    }
    pointing = [row for row in matched if row[3] == "pointing"]
    sets: dict[str, tuple[Candidate, ...]] = {}
    for set_name, used in (
        (p4.PIXMO_POINTS, pointing),
        (p4.PIXMO_MIXED, matched),
    ):
        candidates = []
        for (sha, category), (count, method) in _pixmo_groups(
            used, set_name
        ).items():
            if sha in dropped:
                continue
            other = labels[sha] - set(p4.pixmo_label_forms(category))
            values: dict[str, object] = {"n_labels_other": len(other)}
            if set_name == p4.PIXMO_MIXED:
                values["method"] = method
            candidates.append(
                Candidate(p4.Phase4Item(set_name, sha, category, count), values)
            )
        sets[set_name] = _sorted(candidates)
    return Tables(sets, {"F2": len(dropped)}, aliases)


def quota_of(available: Sequence[int]) -> int:
    """Returns the quota `m_c` of a category (memo section 3.2).

    Args:
        available: Available candidates at counts 1..10, in that order.

    Returns:
        min(30, the fewest at counts 2..10, floor(got(1) / 3),
        floor(got(2) / 3)).

    Raises:
        ValueError: Not exactly ten counts.
    """
    if len(available) != p4.COUNT_MAX:
        raise ValueError(
            f"Expected {p4.COUNT_MAX} counts, got {len(available)}"
        )
    return min(
        p4.QUOTA_CAP,
        *available[1:],
        available[0] // p4.BOUNDARY_FACTOR,
        available[1] // p4.BOUNDARY_FACTOR,
    )


def pre_eligible(candidates: Iterable[Candidate]) -> dict[str, p4.QuotaRow]:
    """Returns the pre-eligible categories of a set with their quota rows.

    Every candidate counts as available here.

    Args:
        candidates: Candidates of one set.

    Returns:
        Categories with `m_c >= 10` in ascending byte order of their names.
    """
    counts: dict[str, list[int]] = defaultdict(lambda: [0] * p4.COUNT_MAX)
    for candidate in candidates:
        counts[candidate.item.category][candidate.item.count - 1] += 1
    table = {}
    for category in sorted(counts, key=lambda name: name.encode("utf-8")):
        quota = quota_of(counts[category])
        if quota >= p4.QUOTA_FLOOR:
            table[category] = p4.QuotaRow(quota, tuple(counts[category]))
    return table


@dataclasses.dataclass(frozen=True)
class ImageFacts:
    """Values derived from the bytes of one obtained and decoded image.

    Attributes:
        sha256: SHA-256 of the bytes.
        size: Length of the bytes.
        dhash: 64-bit difference hash of the decoded image.
        mean_gradient: `covariates.image_statistics` mean gradient.
        jpeg_bpp: `covariates.image_statistics` JPEG bits per pixel.
    """

    sha256: str
    size: int
    dhash: int
    mean_gradient: float
    jpeg_bpp: float


@dataclasses.dataclass(frozen=True)
class Obtained:
    """The outcome of obtaining and decoding one image, before F3 to F6.

    Attributes:
        outcome: 'ok', 'decode_error' or the failure of the first alias
            attempt ('http_<status>', 'timeout', and so on).
        facts: Byte facts, exactly when the outcome is 'ok'.
        attempts: Every alias attempt of a PixMo image, in order.
        range_attempts: Range attempts of a COCO image.
    """

    outcome: str
    facts: ImageFacts | None = None
    attempts: tuple[p4.AliasAttempt, ...] = ()
    range_attempts: int | None = None

    def __post_init__(self) -> None:
        """Checks that facts come with an 'ok' outcome and only then.

        Raises:
            ValueError: Facts are missing or present against the outcome.
        """
        if (self.outcome == "ok") != (self.facts is not None):
            raise ValueError("Facts are given exactly for the outcome 'ok'")


def inspect_image(data: bytes) -> ImageFacts | None:
    """Decodes image bytes and derives their facts.

    Args:
        data: Encoded image bytes.

    Returns:
        The facts, or None when the Phase 3 decoder rejects the bytes.
    """
    try:
        image = p4.decode_rgb(data)
    except p4.DecodeError:
        return None
    stats = covariates.image_statistics(image)
    return ImageFacts(
        hashlib.sha256(data).hexdigest(),
        len(data),
        p4.difference_hash(image),
        stats.mean_gradient,
        stats.jpeg_bpp,
    )


def _inspected(
    data: bytes,
    *,
    attempts: tuple[p4.AliasAttempt, ...] = (),
    range_attempts: int | None = None,
) -> Obtained:
    facts = inspect_image(data)
    return Obtained(
        "ok" if facts else "decode_error", facts, attempts, range_attempts
    )


def obtain_images(
    *,
    read_coco: Callable[[int], tuple[bytes, int]],
    fetch_pixmo: Callable[[str], p4.ImageFetch],
) -> Callable[[p4.Phase4Item], Obtained]:
    """Returns the obtain step of the walk over injected readers.

    Args:
        read_coco: Reads the bytes of a COCO image id from the pinned zips
            and returns them with the number of range attempts; it raises
            `IntegrityError` when the member cannot be read, which stops
            the fetch.
        fetch_pixmo: Fetches a PixMo image by `image_sha256` over its
            aliases (for example `phase4_registry.fetch_image`).

    Returns:
        A function from an item to the outcome of obtaining its image. An
        unfetchable PixMo image takes the outcome of its first alias
        attempt.
    """

    def obtain(item: p4.Phase4Item) -> Obtained:
        if item.benchmark in p4.COCO_SETS:
            data, attempts = read_coco(int(item.image_id))
            return _inspected(data, range_attempts=attempts)
        fetched = fetch_pixmo(item.image_id)
        if fetched.data is not None:
            return _inspected(fetched.data, attempts=fetched.attempts)
        if not fetched.attempts:
            raise ValueError(f"PixMo image {item.image_id} has no alias")
        return Obtained(fetched.attempts[0].outcome, attempts=fetched.attempts)

    return obtain


@dataclasses.dataclass(frozen=True, order=True)
class InventoryEntry:
    """One image Phase 3 embedded.

    Attributes:
        benchmark: Phase 3 benchmark key.
        sha256: SHA-256 of the embedded bytes.
        dhash: Difference hash of the decoded image.
    """

    benchmark: str
    sha256: str
    dhash: int


def build_inventory(
    images: Iterable[tuple[str, bytes]],
) -> tuple[InventoryEntry, ...]:
    """Builds the reference inventory of the Phase 3 images.

    Args:
        images: (benchmark, image bytes) pairs, for example from
            `realbench.iter_images` with the retained scan's `wanted` set.

    Returns:
        One entry per distinct image of each benchmark, sorted by
        benchmark and byte hash.

    Raises:
        IntegrityError: An image does not decode.
    """
    entries: dict[tuple[str, str], InventoryEntry] = {}
    for benchmark, data in images:
        sha = hashlib.sha256(data).hexdigest()
        if (benchmark, sha) in entries:
            continue
        try:
            image = p4.decode_rgb(data)
        except p4.DecodeError as e:
            raise p4.IntegrityError(
                f"{benchmark}: undecodable reference image {sha}"
            ) from e
        entries[(benchmark, sha)] = InventoryEntry(
            benchmark, sha, p4.difference_hash(image)
        )
    return tuple(sorted(entries.values()))


def check_coverage(
    inventory: Iterable[InventoryEntry],
    expected: Mapping[str, frozenset[str] | int],
) -> None:
    """Checks the inventory against the committed Phase 3 records.

    Args:
        inventory: The reference inventory.
        expected: Per benchmark, either the exact set of byte hashes (the
            keys of `metrics.images` of its committed covariates JSON) or
            the exact number of images (`pixmo-val`, the committed
            `pool_scan`).

    Raises:
        IntegrityError: The benchmarks differ or one benchmark's images do
            not match; the fetch stops.
    """
    found: dict[str, set[str]] = defaultdict(set)
    for entry in inventory:
        found[entry.benchmark].add(entry.sha256)
    if set(found) != set(expected):
        raise p4.IntegrityError(
            f"Inventory coverage: benchmarks {sorted(found)}, "
            f"expected {sorted(expected)}"
        )
    for benchmark, want in expected.items():
        hashes = found[benchmark]
        if isinstance(want, int) and len(hashes) != want:
            raise p4.IntegrityError(
                f"Inventory coverage: {benchmark} holds {len(hashes)} images, "
                f"expected {want}"
            )
        if not isinstance(want, int) and hashes != want:
            raise p4.IntegrityError(
                f"Inventory coverage: {benchmark} differs from the committed "
                f"hashes ({len(hashes - want)} extra, {len(want - hashes)} "
                "missing)"
            )


def covariate_hashes(path: str | pathlib.Path) -> frozenset[str]:
    """Reads the image hashes of a committed Phase 3 covariates JSON.

    Args:
        path: `results/phase3-covariates/<benchmark>.json`.

    Returns:
        The keys of its `metrics.images`.
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return frozenset(data["metrics"]["images"])


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=True) + "\n"


def _dhash_hex(value: int) -> str:
    return f"{value:016x}"


def inventory_json(inventory: Iterable[InventoryEntry]) -> str:
    """Renders `reference_inventory.json`.

    Args:
        inventory: The reference inventory.

    Returns:
        Canonical JSON text with the sorted entries and a final newline.
    """
    entries = [
        {
            "benchmark": e.benchmark,
            "sha256": e.sha256,
            "dhash": _dhash_hex(e.dhash),
        }
        for e in sorted(inventory)
    ]
    return _canonical({"entries": entries})


def load_inventory(text: str) -> tuple[InventoryEntry, ...]:
    """Parses `reference_inventory.json`, the inverse of `inventory_json`.

    Args:
        text: Text of the committed inventory.

    Returns:
        The entries, sorted by benchmark and byte hash.

    Raises:
        IntegrityError: The text is malformed, holds a duplicate image or
            is not the canonical rendering of its entries.
    """
    try:
        entries = []
        for row in json.loads(text)["entries"]:
            benchmark, sha, dhash = (
                row["benchmark"],
                row["sha256"],
                row["dhash"],
            )
            if not isinstance(benchmark, str):
                raise ValueError(f"benchmark {benchmark!r} is not a string")
            if not isinstance(sha, str) or not _SHA256_HEX.fullmatch(sha):
                raise ValueError(f"sha256 {sha!r} is not 64 hex digits")
            if not isinstance(dhash, str) or not _DHASH_HEX.fullmatch(dhash):
                raise ValueError(f"dhash {dhash!r} is not 16 hex digits")
            entries.append(InventoryEntry(benchmark, sha, int(dhash, 16)))
    except (KeyError, TypeError, ValueError) as e:
        raise p4.IntegrityError(f"Malformed reference inventory: {e}") from e
    inventory = tuple(entries)
    if len({(e.benchmark, e.sha256) for e in inventory}) != len(inventory):
        raise p4.IntegrityError("The reference inventory repeats an image")
    if inventory_json(inventory) != text:
        raise p4.IntegrityError("The reference inventory is not canonical")
    return inventory


@dataclasses.dataclass(frozen=True)
class References:
    """The images every candidate is checked against by F3 and F4.

    Attributes:
        inventory: The reference inventory; `select` checks its coverage.
        pixmo_count_sha256: `image_sha256` of official PixMo-Count, all
            three splits.
    """

    inventory: tuple[InventoryEntry, ...]
    pixmo_count_sha256: frozenset[str]


@dataclasses.dataclass(frozen=True)
class Selection:
    """The outcome of the walk over the sets.

    Attributes:
        log: Text of `selection_log.jsonl`.
        manifests: Text of `manifest-<set>.json` per set.
        status: 'available' or 'unavailable' per set.
    """

    log: str
    manifests: Mapping[str, str]
    status: Mapping[str, str]


class _HashIndex:
    """Difference hashes with a vectorized near-duplicate query."""

    def __init__(self) -> None:
        self._values: npt.NDArray[np.uint64] = np.empty(64, dtype=np.uint64)
        self._size = 0

    def add(self, value: int) -> None:
        if self._size == len(self._values):
            self._values = np.concatenate([self._values, self._values])
        self._values[self._size] = value
        self._size += 1

    def near(self, value: int) -> bool:
        distances = np.bitwise_count(
            self._values[: self._size] ^ np.uint64(value)
        )
        return bool((distances <= p4.DHASH_MAX_DISTANCE).any())


def _source(set_name: str) -> str:
    if set_name in p4.COCO_SETS:
        return "coco"
    if set_name in p4.PIXMO_SETS:
        return "pixmo"
    raise ValueError(f"Unknown set {set_name!r}")


def _json_id(item: p4.Phase4Item) -> int | str:
    return (
        int(item.image_id) if item.benchmark in p4.COCO_SETS else item.image_id
    )


def _is_fetch_failure(outcome: object) -> bool:
    """Tells whether an outcome is a failure the alias fetcher can produce.

    The fetcher never yields 'http_200' (200 is its success branch) nor a
    status below 101: '100 Continue' is skipped by `http.client` and a
    shorter status line is a connection error.

    Args:
        outcome: The outcome of one alias attempt or of a PixMo image.

    Returns:
        True for 'timeout', 'too_large', 'redirect_limit',
        'connection_error', 'hash_mismatch', 'blocked_address', or
        'http_<status>' with three digits, 101 <= status <= 999 and
        status != 200.
    """
    if not isinstance(outcome, str):
        return False
    if outcome in _FETCH_FAILURES:
        return True
    match = _HTTP_FAILURE.fullmatch(outcome)
    if match is None:
        return False
    status = int(match[1])
    return 101 <= status <= 999 and status != 200


def _is_failure(source: str, outcome: str) -> bool:
    """Tells whether an outcome may stand without byte facts.

    COCO range failures stop the fetch, so only a decode failure may; a
    PixMo image may also fail its fetch (`phase4_registry.AliasFetch`).

    Args:
        source: 'coco' or 'pixmo'.
        outcome: The outcome of obtaining the image.

    Returns:
        True for a failure found before F3 to F6 apply.
    """
    if outcome == "decode_error":
        return True
    return source == "pixmo" and _is_fetch_failure(outcome)


def _check_finite(name: str, values: Mapping[str, object]) -> None:
    for key, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise p4.IntegrityError(f"{name}: covariate {key} is not finite")


class _Walker:
    """The state of one walk: images seen, accepted lists and the log."""

    def __init__(
        self,
        obtain: Callable[[p4.Phase4Item], Obtained],
        references: References,
    ) -> None:
        self._obtain = obtain
        self._known_bytes = references.pixmo_count_sha256 | {
            e.sha256 for e in references.inventory
        }
        self._inventory: dict[str, _HashIndex] = {}
        for entry in sorted(references.inventory):
            self._inventory.setdefault(entry.benchmark, _HashIndex()).add(
                entry.dhash
            )
        self._accepted = {"coco": _HashIndex(), "pixmo": _HashIndex()}
        self._accepted_bytes: dict[str, set[str]] = {
            "coco": set(),
            "pixmo": set(),
        }
        self.images: dict[tuple[str, str], tuple[Obtained, str]] = {}
        self.lines: list[str] = []

    def _check(self, source: str, obtained: Obtained) -> str:
        facts = obtained.facts
        if facts is None:
            if not _is_failure(source, obtained.outcome):
                raise p4.IntegrityError(
                    f"{source}: outcome {obtained.outcome!r} without byte facts"
                )
            return obtained.outcome
        _check_finite("image", dataclasses.asdict(facts))
        if facts.sha256 in self._known_bytes:
            return "F3"
        for benchmark, index in self._inventory.items():
            if index.near(facts.dhash):
                return f"F4:{benchmark}"
        other = "pixmo" if source == "coco" else "coco"
        if facts.sha256 in self._accepted_bytes[other] or self._accepted[
            other
        ].near(facts.dhash):
            return "F5"
        if self._accepted[source].near(facts.dhash):
            return "F6"
        self._accepted[source].add(facts.dhash)
        self._accepted_bytes[source].add(facts.sha256)
        return "available"

    def reach(self, item: p4.Phase4Item, rank: int) -> bool:
        image = (_source(item.benchmark), item.image_id)
        if image not in self.images:
            obtained = self._obtain(item)
            self.images[image] = (obtained, self._check(image[0], obtained))
        obtained, outcome = self.images[image]
        line: dict[str, object] = {
            "set": item.benchmark,
            "category": item.category,
            "count": item.count,
            "rank": rank,
            "image_id": _json_id(item),
            "key": item.key,
            "outcome": outcome,
        }
        if item.benchmark in p4.COCO_SETS:
            line["range_attempts"] = obtained.range_attempts
        else:
            line["attempts"] = [
                dataclasses.asdict(a) for a in obtained.attempts
            ]
        if obtained.facts is not None:
            line.update(dataclasses.asdict(obtained.facts))
            line["dhash"] = _dhash_hex(obtained.facts.dhash)
        self.lines.append(
            json.dumps(
                line, sort_keys=True, ensure_ascii=True, separators=(",", ":")
            )
        )
        return outcome == "available"

    def walk(
        self,
        set_name: str,
        candidates: Sequence[Candidate],
        categories: Iterable[str],
    ) -> str:
        cells: dict[tuple[str, int], list[Candidate]] = defaultdict(list)
        for candidate in candidates:
            cells[(candidate.item.category, candidate.item.count)].append(
                candidate
            )
        quotas: dict[str, int] = {}
        items: list[dict[str, object]] = []
        for category in categories:
            got: dict[int, list[Candidate]] = {}
            for count in range(p4.COUNT_MAX, 0, -1):
                queue = sorted(
                    cells[(category, count)], key=lambda c: c.item.key
                )
                found: list[Candidate] = []
                for rank, candidate in enumerate(queue, start=1):
                    if len(found) == p4.cell_need(count):
                        break
                    if self.reach(candidate.item, rank):
                        found.append(candidate)
                if len(found) < p4.cell_floor(count):
                    break
                got[count] = found
            else:
                quota = quota_of(
                    [len(got[n]) for n in range(1, p4.COUNT_MAX + 1)]
                )
                quotas[category] = quota
                items += self._items(got, quota)
        status = (
            "available" if len(quotas) >= p4.MIN_CATEGORIES else "unavailable"
        )
        items.sort(key=lambda i: (i["category"], i["count"], i["key"]))
        return _canonical(
            {
                "set": set_name,
                "status": status,
                "quotas": quotas,
                "items": items,
            }
        )

    def _items(
        self, got: Mapping[int, Sequence[Candidate]], quota: int
    ) -> list[dict[str, object]]:
        items = []
        for count, found in got.items():
            take = quota if count > p4.COUNT_MIN else p4.BOUNDARY_FACTOR * quota
            for index, candidate in enumerate(found[:take]):
                item = candidate.item
                obtained, _ = self.images[
                    (_source(item.benchmark), item.image_id)
                ]
                if obtained.facts is None:
                    raise p4.IntegrityError(
                        f"{item.key}: an accepted image has no byte facts"
                    )
                entry: dict[str, object] = {
                    "image_id": _json_id(item),
                    "category": item.category,
                    "count": count,
                    "key": item.key,
                    "ranking": count >= p4.COUNT_MIN and index < quota,
                    "boundary": count <= p4.COUNT_MIN,
                    **candidate.covariates,
                    **dataclasses.asdict(obtained.facts),
                    "dhash": _dhash_hex(obtained.facts.dhash),
                }
                _check_finite(item.key, entry)
                items.append(entry)
        return items


def _check_candidates(set_name: str, candidates: Sequence[Candidate]) -> None:
    keys = set()
    for candidate in candidates:
        if candidate.item.benchmark != set_name:
            raise ValueError(
                f"A candidate of {candidate.item.benchmark} is listed under "
                f"{set_name}"
            )
        keys.add(candidate.item.key)
    if len(keys) != len(candidates):
        raise ValueError(f"{set_name}: duplicate candidates")


def select(
    candidates: Mapping[str, Sequence[Candidate]],
    obtain: Callable[[p4.Phase4Item], Obtained],
    references: References,
    *,
    coverage: Mapping[str, frozenset[str] | int],
    expected_categories: Mapping[str, int] = p4.PRE_ELIGIBLE_CATEGORIES,
    expected_tables: Mapping[str, Mapping[str, p4.QuotaRow]] = p4.QUOTA_TABLES,
) -> Selection:
    """Walks the sets with the stop rule and F3 to F6 (memo section 3.2).

    The inventory coverage and the candidates and pre-eligibility of every
    set are checked before the first image is obtained. Sets are walked in
    `SET_ORDER`; inside a set the pre-eligible categories in ascending byte
    order, inside a category the counts 10 down to 1 and inside a cell the
    candidates in key order. A cell stops at `cell_need(N)` available
    candidates or the end of its queue; a cell that ends below
    `cell_floor(N)` abandons its category. Each image is obtained and
    checked once, when the walk first reaches it, and keeps that outcome.
    F4 reports the first Phase 3 benchmark, in ascending name order,
    holding a near duplicate. A primary set that ends unavailable stops
    the walk: gate G1 stops the run, so later sets are not walked.

    Args:
        candidates: Candidates per set name (a subset of `SET_ORDER`).
        obtain: Obtains and decodes the image of an item.
        references: Images of F3 and F4.
        coverage: The committed Phase 3 records the inventory must cover,
            as in `check_coverage`; checked before any image is obtained.
        expected_categories: Pre-eligible categories per set (memo 2.1).
        expected_tables: Quota tables per set, where the memo has one.

    Returns:
        The selection log, the manifests and the status of every walked
        set.

    Raises:
        IntegrityError: The inventory coverage or pre-eligibility differs
            from the records, a covariate is not finite, or `obtain` could
            not read pinned content.
        ValueError: A set name is unknown or a candidate is misplaced.
    """
    unknown = set(candidates) - set(p4.SET_ORDER)
    if unknown:
        raise ValueError(f"Unknown sets: {sorted(unknown)}")
    check_coverage(references.inventory, coverage)
    tables: dict[str, dict[str, p4.QuotaRow]] = {}
    for set_name in p4.SET_ORDER:
        if set_name not in candidates:
            continue
        cells = candidates[set_name]
        _check_candidates(set_name, cells)
        table = pre_eligible(cells)
        if len(table) != expected_categories[set_name]:
            raise p4.IntegrityError(
                f"{set_name}: {len(table)} pre-eligible categories, expected "
                f"{expected_categories[set_name]}"
            )
        rows = expected_tables.get(set_name)
        if rows is not None and dict(rows) != table:
            raise p4.IntegrityError(
                f"{set_name}: the quota table differs from memo section 2.1"
            )
        tables[set_name] = table
    walker = _Walker(obtain, references)
    manifests: dict[str, str] = {}
    status: dict[str, str] = {}
    for set_name, table in tables.items():
        manifests[set_name] = walker.walk(set_name, candidates[set_name], table)
        status[set_name] = json.loads(manifests[set_name])["status"]
        if set_name in p4.PRIMARY_SETS and status[set_name] == "unavailable":
            break
    log = "".join(line + "\n" for line in walker.lines)
    return Selection(log, manifests, status)


def _is_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _logged_facts(line: Mapping[str, Any]) -> ImageFacts:
    """Reads the byte facts of a log line.

    Args:
        line: A parsed log line.

    Returns:
        The facts.

    Raises:
        KeyError: A fact is missing.
        ValueError: A fact has the wrong type or form.
    """
    sha, size, dhash = line["sha256"], line["size"], line["dhash"]
    gradient, bpp = line["mean_gradient"], line["jpeg_bpp"]
    if not isinstance(sha, str) or not _SHA256_HEX.fullmatch(sha):
        raise ValueError(f"sha256 {sha!r} is not 64 lowercase hex digits")
    if not isinstance(dhash, str) or not _DHASH_HEX.fullmatch(dhash):
        raise ValueError(f"dhash {dhash!r} is not 16 lowercase hex digits")
    if not isinstance(size, int) or isinstance(size, bool):
        raise ValueError(f"size {size!r} is not an integer")
    if not _is_real(gradient) or not _is_real(bpp):
        raise ValueError("mean_gradient and jpeg_bpp must be finite reals")
    return ImageFacts(sha, size, int(dhash, 16), gradient, bpp)


def _check_attempts(
    outcome: str,
    facts: ImageFacts | None,
    attempts: Sequence[p4.AliasAttempt],
) -> None:
    """Checks that a PixMo line's attempts agree with its outcome.

    Replay cannot prove availability offline, but the fetcher stops at the
    first 'ok' attempt and an unfetchable image takes the outcome of its
    first attempt (A10), so a line breaking either is refused.

    Args:
        outcome: The logged outcome of the image.
        facts: The logged byte facts, if any.
        attempts: The logged alias attempts.

    Raises:
        ValueError: The attempts and the outcome disagree.
    """
    if not attempts:
        raise ValueError("a PixMo line has no alias attempt")
    for index, attempt in enumerate(attempts):
        if attempt.index != index:
            raise ValueError(f"attempt {index} has index {attempt.index!r}")
    if not all(_is_fetch_failure(a.outcome) for a in attempts[:-1]):
        raise ValueError("a non-final attempt is not a fetch failure")
    last = attempts[-1]
    fetched = last.outcome == "ok" and last.status == 200
    if facts is not None:
        consistent = fetched and last.received == facts.size
    elif outcome == "decode_error":
        consistent = fetched
    else:
        consistent = (
            _is_fetch_failure(outcome)
            and _is_fetch_failure(last.outcome)
            and outcome == attempts[0].outcome
        )
    if not consistent:
        raise ValueError(f"outcome {outcome!r} disagrees with its attempts")


def _recorded(log: str) -> dict[tuple[str, str], Obtained]:
    recorded: dict[tuple[str, str], Obtained] = {}
    for raw in log.splitlines():
        try:
            line = json.loads(raw)
            image = (_source(line["set"]), str(line["image_id"]))
            if image in recorded:
                continue
            attempts = tuple(
                p4.AliasAttempt(**a) for a in line.get("attempts", ())
            )
            facts = None
            outcome = line["outcome"]
            if any(key in line for key in _FACTS):
                facts = _logged_facts(line)
                outcome = "ok"
            elif not isinstance(outcome, str) or not _is_failure(
                image[0], outcome
            ):
                raise ValueError(f"outcome {outcome!r} without byte facts")
            if image[0] == "pixmo":
                _check_attempts(outcome, facts, attempts)
            recorded[image] = Obtained(
                outcome, facts, attempts, line.get("range_attempts")
            )
        except (KeyError, TypeError, ValueError) as e:
            raise p4.IntegrityError(
                f"replay: malformed log line {raw!r}"
            ) from e
    return recorded


def replay(
    candidates: Mapping[str, Sequence[Candidate]],
    log: str,
    references: References,
    *,
    coverage: Mapping[str, frozenset[str] | int],
    expected_categories: Mapping[str, int] = p4.PRE_ELIGIBLE_CATEGORIES,
    expected_tables: Mapping[str, Mapping[str, p4.QuotaRow]] = p4.QUOTA_TABLES,
) -> Selection:
    """Rebuilds the selection from the tables and the log, offline.

    The fetch and decode outcome and the byte facts of every image come
    from its first log line; the walk, F3 to F6, quotas and manifests are
    recomputed and the walk must reproduce the log byte for byte (gate G1).

    Args:
        candidates: Candidates per set name, from the pinned tables.
        log: Text of the committed `selection_log.jsonl`.
        references: Images of F3 and F4.
        coverage: As in `select`.
        expected_categories: As in `select`.
        expected_tables: As in `select`.

    Returns:
        The rebuilt selection; its manifests are compared with the
        committed files by the caller.

    Raises:
        IntegrityError: The inventory coverage differs from the records,
            the log is malformed, lacks an image the walk reaches, or
            differs from the walk.
    """
    recorded = _recorded(log)

    def obtain(item: p4.Phase4Item) -> Obtained:
        image = (_source(item.benchmark), item.image_id)
        if image not in recorded:
            raise p4.IntegrityError(
                f"replay: image {item.image_id} is not in the log"
            )
        return recorded[image]

    selection = select(
        candidates,
        obtain,
        references,
        coverage=coverage,
        expected_categories=expected_categories,
        expected_tables=expected_tables,
    )
    if selection.log != log:
        raise p4.IntegrityError("replay: the walk does not reproduce the log")
    return selection


def drop_counts(log: str) -> dict[str, int]:
    """Counts the distinct images each of F3 to F6 dropped.

    Args:
        log: Text of `selection_log.jsonl`.

    Returns:
        Images per rule; every `F4:<benchmark>` outcome counts as F4.
    """
    dropped: dict[str, set[tuple[str, str]]] = {rule: set() for rule in _RULES}
    for raw in log.splitlines():
        line = json.loads(raw)
        rule = line["outcome"].split(":")[0]
        if rule in dropped:
            dropped[rule].add((_source(line["set"]), str(line["image_id"])))
    return {rule: len(images) for rule, images in dropped.items()}


def audit_sample(manifest: str) -> list[dict[str, Any]]:
    """Returns the audit sample of the PixMo points (memo section 3.2).

    Args:
        manifest: Text of `manifest-pixmo-points.json`.

    Returns:
        The first `AUDIT_PER_COUNT` items at each count 1..10 in ascending
        `audit_key` order: boundary items at N = 1, ranking items at
        N = 2..10; ordered by count, then audit key.

    Raises:
        ValueError: The manifest is not that of an available
            `pixmo-points`, or a count holds fewer than `AUDIT_PER_COUNT`
            items of its role.
    """
    data = json.loads(manifest)
    if data["set"] != p4.PIXMO_POINTS:
        raise ValueError(f"Audit needs {p4.PIXMO_POINTS}, got {data['set']}")
    if data["status"] != "available":
        raise ValueError(f"Audit needs an available set, got {data['status']}")
    sample = []
    for count in range(1, p4.COUNT_MAX + 1):
        role = "boundary" if count == 1 else "ranking"
        pool = [i for i in data["items"] if i["count"] == count and i[role]]
        if len(pool) < p4.AUDIT_PER_COUNT:
            raise ValueError(
                f"Audit needs {p4.AUDIT_PER_COUNT} {role} items at count "
                f"{count}, got {len(pool)}"
            )
        pool.sort(key=lambda i: p4.audit_key(i["image_id"], i["category"]))
        sample += pool[: p4.AUDIT_PER_COUNT]
    return sample
