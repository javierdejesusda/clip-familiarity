"""Phase 5 dev split: closures, D, D_a and D_b, fitting set and sampler.

Implements section 1 of the adopted Phase 5 protocol on the pinned COCO 2017
annotations. Closure order: (1) the E closure (ids, then difference hash) on
the pool; (2) the dev set D on the remaining pool; (3) the D difference-hash
closure on the training cells. The hash parts take precomputed difference
hashes, since the images are hashed where they are stored.
"""

from collections import Counter
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set
import dataclasses
import hashlib
import json
import math
import pathlib
from typing import Any
import zipfile

from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam.near_index import NearIndex

COUNTS = tuple(range(2, 11))
"""Instance counts N of a cell."""
DEV_MIN_SCARCEST = 10
"""Cells at the scarcest count a category needs to enter D."""
DEV_QUOTA_CAP = 15
"""Upper bound of the dev quota q_c."""
HALVES = ("D_a", "D_b")
"""The two halves of D, alternating inside each (category, N) cell."""
DEV_LABEL = "D"
"""Set name of the dev images in the D closure's match labels."""
FIT_CAP = 2222
"""Training cells per N in the S2 fitting set."""
SAMPLER_FLOOR = 5
"""Training cells a count needs to be eligible for a category."""
SAMPLER_MIN_COUNTS = 2
"""Eligible counts a category needs to be sampled."""
DRAWS = 10_000
"""Draws over which the expected draws per cell are reported."""

type Cell = tuple[str, int]
"""A (category, N) cell of the pool."""

type Cells = Mapping[Cell, Sequence[int]]
"""Image ids of each (category, N) cell."""


def cell_key(image_id: int, category: str) -> str:
    """Returns the ordering key of a candidate cell.

    Args:
        image_id: COCO image id.
        category: COCO category name.

    Returns:
        The hex SHA-256 of "image_id:category".
    """
    return hashlib.sha256(f"{image_id}:{category}".encode()).hexdigest()


def read_instances(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Reads the COCO instances of both splits from the annotations zip.

    Args:
        path: `annotations_trainval2017.zip` (pin `phase4_registry.COCO_FILES`
            entry 0).

    Returns:
        Parsed `instances_<split>.json` per split of
        `phase4_run.COCO_INSTANCES`.
    """
    with zipfile.ZipFile(path) as archive:
        return {
            split: json.loads(
                archive.read(f"annotations/instances_{split}.json")
            )
            for split in phase4_run.COCO_INSTANCES
        }


def coco_images(instances: Mapping[str, Mapping[str, Any]]) -> tuple[int, ...]:
    """Returns every image id of the COCO splits in ascending order.

    Args:
        instances: Output of `read_instances`.

    Returns:
        The image ids of train2017 and val2017.
    """
    return tuple(
        sorted(
            image["id"]
            for table in instances.values()
            for image in table["images"]
        )
    )


def count_cells(
    instances: Mapping[str, Mapping[str, Any]], pool: Set[int]
) -> dict[Cell, list[int]]:
    """Collects the cells of the pool images.

    A cell is an (image, category) pair with N in COUNTS non-crowd instances
    and no `iscrowd` annotation of that category.

    Args:
        instances: Output of `read_instances`.
        pool: Image ids of the pool.

    Returns:
        Image ids of each (category, N) cell, in annotation-file order.
    """
    cells: dict[Cell, list[int]] = defaultdict(list)
    for table in instances.values():
        names = {c["id"]: c["name"] for c in table["categories"]}
        counts: dict[int, Counter[int]] = defaultdict(Counter)
        crowd: dict[int, set[int]] = defaultdict(set)
        for annotation in table["annotations"]:
            image_id = annotation["image_id"]
            if annotation["iscrowd"]:
                crowd[image_id].add(annotation["category_id"])
            else:
                counts[image_id][annotation["category_id"]] += 1
        for image in table["images"]:
            image_id = image["id"]
            if image_id not in pool:
                continue
            for category_id, n in counts[image_id].items():
                if category_id not in crowd[image_id] and n in COUNTS:
                    cells[(names[category_id], n)].append(image_id)
    return dict(cells)


@dataclasses.dataclass(frozen=True)
class Removal:
    """One image removed by a closure, for the audit log.

    Attributes:
        image_id: The removed COCO image id.
        reason: "id" (removed by id) or "hash" (difference hash).
        match: The "<set>:<image id>" label of the matching image.
        distance: Difference-hash distance to the match; None for "id".
    """

    image_id: int
    reason: str
    match: str
    distance: int | None


@dataclasses.dataclass(frozen=True)
class Closure:
    """The result of one closure step.

    Attributes:
        kept: Image ids left in the pool.
        removed: The removals in ascending image id.
    """

    kept: frozenset[int]
    removed: tuple[Removal, ...]


def id_closure(
    images: Iterable[int], excluded: Set[int], label: str
) -> Closure:
    """Removes the excluded image ids.

    Args:
        images: Image ids of the pool.
        excluded: Image ids to remove; ids outside the pool are ignored.
        label: Set name of the excluded images, used in the match label.

    Returns:
        The kept ids and one "id" removal per removed image.
    """
    pool = frozenset(images)
    removed = tuple(
        Removal(image_id, "id", f"{label}:{image_id}", None)
        for image_id in sorted(pool & excluded)
    )
    return Closure(pool - excluded, removed)


def hash_closure(
    images: Iterable[int],
    hashes: Mapping[int, int],
    references: Mapping[str, int],
) -> Closure:
    """Removes images within DHASH_MAX_DISTANCE of any reference image.

    Args:
        images: Image ids of the pool.
        hashes: Difference hash of every pool image.
        references: Difference hash of each reference image by its
            "<set>:<image id>" label.

    Returns:
        The kept ids and one "hash" removal per removed image, naming its
        nearest reference (ties in label order).

    Raises:
        ValueError: A pool image has no difference hash.
    """
    pool = frozenset(images)
    missing = sorted(pool - hashes.keys())
    if missing:
        raise ValueError(
            f"{len(missing)} pool images have no difference hash, "
            f"first {missing[:5]}"
        )
    index: NearIndex[str] = NearIndex()
    for label, dhash in references.items():
        index.add(dhash, label)
    removed = []
    for image_id in sorted(pool):
        dhash = hashes[image_id]
        found = index.near(dhash)
        if found:
            distance, label = min(
                (p4.hamming(dhash, references[f]), f) for f in found
            )
            removed.append(Removal(image_id, "hash", label, distance))
    return Closure(pool - {r.image_id for r in removed}, tuple(removed))


def manifest_ids(manifest: pipe.Manifest) -> frozenset[int]:
    """Returns the COCO image ids of a COCO manifest.

    Args:
        manifest: A loaded COCO manifest (`phase4_pipeline.load_manifest`).

    Returns:
        The distinct image ids of its items.
    """
    return frozenset(int(item["image_id"]) for item in manifest.items)


def manifest_hashes(manifest: pipe.Manifest) -> dict[str, int]:
    """Returns the recorded difference hash of each manifest image.

    Args:
        manifest: A loaded manifest (`phase4_pipeline.load_manifest`).

    Returns:
        The hash of each image by its "<set>:<image id>" label.
    """
    return {
        f"{manifest.set_name}:{item['image_id']}": int(str(item["dhash"]), 16)
        for item in manifest.items
    }


def _byte_order(categories: Iterable[str]) -> list[str]:
    return sorted(categories, key=str.encode)


def _key_order(images: Iterable[int], category: str) -> list[int]:
    return sorted(images, key=lambda image_id: cell_key(image_id, category))


def dev_quotas(cells: Cells) -> dict[str, int]:
    """Returns the dev quota q_c of each eligible category.

    A category is eligible when its scarcest count among COUNTS has at least
    DEV_MIN_SCARCEST cells; q_c = min(DEV_QUOTA_CAP, floor(scarcest / 2)).

    Args:
        cells: Pool cells, as returned by `count_cells`.

    Returns:
        q_c of each eligible category, in byte order of the name.
    """
    quotas = {}
    for category in _byte_order({c for c, _ in cells}):
        scarcest = min(len(cells.get((category, n), ())) for n in COUNTS)
        if scarcest >= DEV_MIN_SCARCEST:
            quotas[category] = min(DEV_QUOTA_CAP, scarcest // 2)
    return quotas


@dataclasses.dataclass(frozen=True)
class DevItem:
    """One item of the dev set D.

    Attributes:
        category: COCO category name.
        count: The instance count N.
        image_id: COCO image id.
        half: "D_a" or "D_b".
    """

    category: str
    count: int
    image_id: int
    half: str


@dataclasses.dataclass(frozen=True)
class DevSplit:
    """The dev set D with its halves.

    Attributes:
        quotas: q_c of each dev category, in byte order.
        items: The items in category byte order, N from 10 down to 2, then
            key order.
    """

    quotas: Mapping[str, int]
    items: tuple[DevItem, ...]

    @property
    def images(self) -> frozenset[int]:
        """The image ids of D."""
        return frozenset(item.image_id for item in self.items)

    def half(self, name: str) -> tuple[DevItem, ...]:
        """Returns the items of one half, "D_a" or "D_b", in item order."""
        return tuple(item for item in self.items if item.half == name)


def build_dev(cells: Cells) -> DevSplit:
    """Selects the dev set D and its halves D_a and D_b.

    For each category of `dev_quotas` in byte order and each N from 10 down
    to 2, the first q_c cells in ascending `cell_key` whose image is not yet
    in D are taken; inside each (category, N) cell the items alternate
    between D_a and D_b, the first to D_a.

    Args:
        cells: Pool cells after the E closure, as returned by `count_cells`.

    Returns:
        The dev split.

    Raises:
        ValueError: A dev quota cannot be met.
    """
    used: set[int] = set()
    items = []
    quotas = dev_quotas(cells)
    for category, quota in quotas.items():
        for n in reversed(COUNTS):
            taken = 0
            for image_id in _key_order(cells.get((category, n), ()), category):
                if taken == quota:
                    break
                if image_id in used:
                    continue
                used.add(image_id)
                items.append(DevItem(category, n, image_id, HALVES[taken % 2]))
                taken += 1
            if taken != quota:
                raise ValueError(
                    f"Dev quota not met: {category} at N = {n} has "
                    f"{taken} of {quota} cells"
                )
    return DevSplit(quotas, tuple(items))


def training_cells(
    cells: Cells, images: Set[int]
) -> dict[Cell, tuple[int, ...]]:
    """Restricts the cells to the training images.

    Args:
        cells: Pool cells, as returned by `count_cells`.
        images: Image ids left for training.

    Returns:
        The non-empty cells, each in ascending `cell_key`.
    """
    training = {}
    for (category, n), members in cells.items():
        kept = _key_order((i for i in members if i in images), category)
        if kept:
            training[(category, n)] = tuple(kept)
    return training


@dataclasses.dataclass(frozen=True)
class SplitHashes:
    """Difference hashes for the hash parts of the closures.

    Attributes:
        pool: The hash of every COCO pool image by image id.
        exclusion: The hash of every image of E by its "<set>:<image id>"
            label (coco-fresh, T3, T2 and the guard images).
    """

    pool: Mapping[int, int]
    exclusion: Mapping[str, int]


@dataclasses.dataclass(frozen=True)
class Split:
    """The pool, D and the training cells after the closures.

    Attributes:
        pool: Image ids of the pool after the E closure.
        exclusion: E closure removals, the id part then the hash part.
        dev: The dev set D with its halves.
        dev_closure: Removals of the D difference-hash closure.
        training: Training cells after D and the D closure, in key order.
    """

    pool: frozenset[int]
    exclusion: tuple[Removal, ...]
    dev: DevSplit
    dev_closure: tuple[Removal, ...]
    training: Mapping[Cell, tuple[int, ...]]


def build_split(
    instances: Mapping[str, Mapping[str, Any]],
    excluded: Mapping[str, Set[int]],
    hashes: SplitHashes | None,
) -> Split:
    """Applies the E closure, builds D and applies the D closure.

    Without hashes only the id part of E runs and D's own images leave the
    training cells: the protocol's counts measured before the hash parts.

    Args:
        instances: Output of `read_instances`.
        excluded: COCO image ids of E by set name (the `coco-fresh`
            images; the other sets of E are not COCO images).
        hashes: Hashes for the hash parts, or None to skip them.

    Returns:
        The split.

    Raises:
        ValueError: A pool image has no hash, or a dev quota is not met.
    """
    pool = frozenset(coco_images(instances))
    exclusion: list[Removal] = []
    for label, ids in excluded.items():
        closure = id_closure(pool, ids, label)
        pool = closure.kept
        exclusion.extend(closure.removed)
    if hashes is not None:
        closure = hash_closure(pool, hashes.pool, hashes.exclusion)
        pool = closure.kept
        exclusion.extend(closure.removed)
    cells = count_cells(instances, pool)
    dev = build_dev(cells)
    training = pool - dev.images
    dev_removed: tuple[Removal, ...] = ()
    if hashes is not None:
        references = {
            f"{DEV_LABEL}:{image_id}": hashes.pool[image_id]
            for image_id in sorted(dev.images)
        }
        closure = hash_closure(training, hashes.pool, references)
        training, dev_removed = closure.kept, closure.removed
    return Split(
        pool,
        tuple(exclusion),
        dev,
        dev_removed,
        training_cells(cells, training),
    )


@dataclasses.dataclass(frozen=True)
class CellItem:
    """One training cell.

    Attributes:
        category: COCO category name.
        count: The instance count N.
        image_id: COCO image id.
    """

    category: str
    count: int
    image_id: int


def fitting_set(training: Cells, cap: int = FIT_CAP) -> tuple[CellItem, ...]:
    """Selects the S2 fitting set.

    Args:
        training: Training cells, as in `Split.training`.
        cap: Training cells kept per N.

    Returns:
        Up to `cap` cells per N in ascending `cell_key`, N ascending.
    """
    items = []
    for n in COUNTS:
        at_n = [
            CellItem(category, n, image_id)
            for (category, count), images in training.items()
            if count == n
            for image_id in images
        ]
        at_n.sort(key=lambda item: cell_key(item.image_id, item.category))
        items.extend(at_n[:cap])
    return tuple(items)


def sampler_counts(
    training: Cells,
) -> dict[str, dict[int, int]]:
    """Returns the training cells of each sampled category at eligible N.

    A count N is eligible for a category with at least SAMPLER_FLOOR
    training cells at N; a category is sampled only with at least
    SAMPLER_MIN_COUNTS eligible counts.

    Args:
        training: Training cells, as in `Split.training`.

    Returns:
        Cells per eligible N (ascending) of each sampled category, in byte
        order.
    """
    eligible: dict[str, dict[int, int]] = {}
    for category, n in sorted(training, key=lambda c: (c[0].encode(), c[1])):
        size = len(training[(category, n)])
        if size >= SAMPLER_FLOOR:
            eligible.setdefault(category, {})[n] = size
    return {
        category: by_n
        for category, by_n in eligible.items()
        if len(by_n) >= SAMPLER_MIN_COUNTS
    }


def category_probabilities(
    eligible: Mapping[str, Mapping[int, int]],
) -> dict[str, float]:
    """Returns the probability of drawing each sampled category.

    Args:
        eligible: Output of `sampler_counts`.

    Returns:
        Probabilities proportional to the square root of the category's
        training cells at eligible counts.
    """
    weights = {c: math.sqrt(sum(by_n.values())) for c, by_n in eligible.items()}
    total = sum(weights.values())
    return {category: weight / total for category, weight in weights.items()}


def count_probabilities(
    eligible: Mapping[str, Mapping[int, int]],
) -> dict[Cell, float]:
    """Returns the probability that one draw lands in each (category, N).

    Args:
        eligible: Output of `sampler_counts`.

    Returns:
        The category probability over its number of eligible counts, since
        each cell draws N uniformly over the eligible counts.
    """
    probabilities = category_probabilities(eligible)
    return {
        (category, n): probabilities[category] / len(by_n)
        for category, by_n in eligible.items()
        for n in by_n
    }


def draws_per_cell(
    eligible: Mapping[str, Mapping[int, int]], draws: int = DRAWS
) -> dict[Cell, float]:
    """Returns the expected draws of one training cell of each (category, N).

    Args:
        eligible: Output of `sampler_counts`.
        draws: Number of draws.

    Returns:
        Expected draws per cell over `draws` draws, the cell drawn uniformly
        within its (category, N).
    """
    return {
        (category, n): p * draws / eligible[category][n]
        for (category, n), p in count_probabilities(eligible).items()
    }


@dataclasses.dataclass(frozen=True)
class SamplerStatistics:
    """The measured statistics of the counting sampler.

    Attributes:
        categories: Sampled categories, in byte order.
        dropped: Training categories with fewer than SAMPLER_MIN_COUNTS
            eligible counts, in byte order.
        category_share: Share of draws of each sampled category.
        count_share: Share of draws at each N.
        share_at_count: Share of each category among the draws at each N.
        max_draws_per_cell: The largest expected draws of one cell per
            DRAWS draws.
    """

    categories: tuple[str, ...]
    dropped: tuple[str, ...]
    category_share: Mapping[str, float]
    count_share: Mapping[int, float]
    share_at_count: Mapping[int, Mapping[str, float]]
    max_draws_per_cell: float


def sampler_statistics(
    training: Cells, draws: int = DRAWS
) -> SamplerStatistics:
    """Measures the counting sampler on the training cells.

    Args:
        training: Training cells, as in `Split.training`.
        draws: Number of draws for the expected draws per cell.

    Returns:
        The sampler statistics.
    """
    eligible = sampler_counts(training)
    cell_p = count_probabilities(eligible)
    count_share: dict[int, float] = {}
    for (_, n), p in sorted(cell_p.items(), key=lambda kv: kv[0][1]):
        count_share[n] = count_share.get(n, 0.0) + p
    share_at_count = {
        n: {c: p / total for (c, m), p in cell_p.items() if m == n}
        for n, total in count_share.items()
    }
    dropped = {c for c, _ in training} - eligible.keys()
    return SamplerStatistics(
        tuple(eligible),
        tuple(_byte_order(dropped)),
        category_probabilities(eligible),
        count_share,
        share_at_count,
        max(draws_per_cell(eligible, draws).values()),
    )


def water_fill(
    training: Cells,
    target: Mapping[int, int],
    categories: Set[str],
) -> dict[Cell, tuple[int, ...]]:
    """Splits target[N] cells per N by water-filling over fixed categories.

    For each N of `target`, the largest level L with sum_c min(cells_c,
    L) <= target[N] is found over the chosen categories with cells at N;
    each keeps min(cells_c, L) cells in ascending `cell_key`, and the
    remainder goes one cell each to categories with more than L cells, in
    byte order. A target above the available cells takes them all.

    Args:
        training: Training cells, as in `Split.training`.
        target: Cells wanted at each N.
        categories: The categories that share the cells.

    Returns:
        The selected cells of each chosen category at each N of `target`.
    """
    filled = {}
    for n, wanted in target.items():
        by_category = {
            category: _key_order(images, category)
            for (category, count), images in training.items()
            if count == n and category in categories
        }
        deepest = max((len(v) for v in by_category.values()), default=0)
        level = 0
        while level < deepest and (
            sum(min(len(v), level + 1) for v in by_category.values()) <= wanted
        ):
            level += 1
        rest = wanted - sum(min(len(v), level) for v in by_category.values())
        for category in _byte_order(by_category):
            images = by_category[category]
            take = min(len(images), level)
            if rest > 0 and len(images) > level:
                take += 1
                rest -= 1
            filled[(category, n)] = tuple(images[:take])
    return filled
