"""Phase 5 step B: training cells, counting batch sampler, CD and DM cells.

Rebuilds the training cells that `split.json` does not store, draws the
counting half of each step-B batch with the pinned section-1 sampler
(protocol lines 30 and 76), attaches the count captions of lines 77, 80 and
82, and builds the cell sets of the CD and DM runs (lines 94 and 95).
"""

from collections.abc import Mapping
from collections.abc import Set
import dataclasses
import json
import pathlib

import numpy as np

from clipfam import captions
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_data as data
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_registry
from clipfam.analysis import phase5_metrics as metrics

DEFAULT_SEED = 0
"""Seed of the counting sampler's numpy Generator."""
BLOCKS = 4
"""Blocks of a step, one category each, the categories distinct."""
BLOCK_SIZE = 16
"""Counting cells of a block."""
TEMPLATES = (
    metrics.READOUT_TEMPLATE,
    "{n} {plural}.",
    "there are {n} {plural} in the picture.",
    "an image with {n} {plural}.",
)
"""Count caption templates, one drawn uniformly per cell (line 77)."""
_LABELED_CACHES = (
    ("imagenet", data.IMAGENET_LABEL),
    ("flickr30k", data.FLICKR_LABEL),
    ("countbench", data.T2_LABEL),
)


def count_captions(category: str, count: int, template: int) -> tuple[str, ...]:
    """Returns a cell's 9 number-swapped captions.

    Args:
        category: COCO category name.
        count: The cell's instance count N, 2 to 10.
        template: Index into TEMPLATES.

    Returns:
        The captions for N = two..ten in the template.

    Raises:
        ValueError: `count` is outside 2 to 10 or `template` is unknown.
    """
    if count not in devsplit.COUNTS:
        raise ValueError(f"count must be in 2..10, got {count}")
    if not 0 <= template < len(TEMPLATES):
        raise ValueError(f"No template {template}")
    plural = phase5_registry.PLURALS[category]
    return tuple(
        TEMPLATES[template].format(n=captions.number_word(n), plural=plural)
        for n in devsplit.COUNTS
    )


@dataclasses.dataclass(frozen=True)
class CountCell:
    """One counting cell of a batch with its captions.

    Attributes:
        category: COCO category name.
        count: The instance count N.
        image_id: COCO image id.
        template: Index into TEMPLATES of the cell's sampled template.
        captions: The 9 number-swapped captions (N = 2..10) in that
            template, for L_count.
        readout: The 9 readout captions "a photo of {n} {plural}.", for
            readout s and L_ord.
    """

    category: str
    count: int
    image_id: int
    template: int
    captions: tuple[str, ...]
    readout: tuple[str, ...]

    @property
    def target(self) -> int:
        """Index of the true count among `captions` and `readout`."""
        return devsplit.COUNTS.index(self.count)


@dataclasses.dataclass(frozen=True)
class CountBatch:
    """The counting cells of one step.

    Attributes:
        step: Index of the step, from 0.
        categories: The distinct category of each block, in draw order.
        cells: BLOCKS x BLOCK_SIZE cells, block after block.
    """

    step: int
    categories: tuple[str, ...]
    cells: tuple[CountCell, ...]

    @property
    def blocks(self) -> tuple[tuple[CountCell, ...], ...]:
        """The cells split into their blocks, in category order."""
        size = len(self.cells) // len(self.categories)
        return tuple(
            self.cells[i : i + size] for i in range(0, len(self.cells), size)
        )


class CountingSampler:
    """The pinned counting sampler of protocol line 30.

    Each step draws BLOCKS categories one after another without
    replacement, each with probability proportional to the square root of
    its training cells at eligible counts (renormalized over the categories
    not yet drawn). Each cell of a block draws N uniformly over the
    category's eligible counts, then a cell uniformly within (category, N),
    then a template uniformly, independently.

    Attributes:
        eligible: Training cells of each sampled category at its eligible
            counts (`phase5_devsplit.sampler_counts`).
    """

    def __init__(
        self, training: devsplit.Cells, *, seed: int = DEFAULT_SEED
    ) -> None:
        """Initializes the sampler.

        Args:
            training: Training cells, as in `Split.training`.
            seed: Seed of the numpy Generator.

        Raises:
            ValueError: Fewer than BLOCKS categories are sampled.
        """
        self.eligible = devsplit.sampler_counts(training)
        if len(self.eligible) < BLOCKS:
            raise ValueError(
                f"{len(self.eligible)} sampled categories, {BLOCKS} needed"
            )
        self._training = training
        probabilities = devsplit.category_probabilities(self.eligible)
        self._categories = tuple(probabilities)
        self._weights = np.array(list(probabilities.values()))
        self._rng = np.random.default_rng(seed)
        self._step = 0

    def _draw_categories(self) -> tuple[str, ...]:
        left = list(range(len(self._categories)))
        drawn = []
        for _ in range(BLOCKS):
            weights = self._weights[left]
            index = int(self._rng.choice(len(left), p=weights / weights.sum()))
            drawn.append(self._categories[left.pop(index)])
        return tuple(drawn)

    def _draw_block(self, category: str) -> list[CountCell]:
        counts = list(self.eligible[category])
        sizes = np.array([self.eligible[category][n] for n in counts])
        picks = self._rng.integers(len(counts), size=BLOCK_SIZE)
        members = self._rng.integers(sizes[picks])
        templates = self._rng.integers(len(TEMPLATES), size=BLOCK_SIZE)
        readout = metrics.readout_captions(phase5_registry.PLURALS[category])
        block = []
        for pick, member, template in zip(
            picks, members, templates, strict=True
        ):
            count = counts[pick]
            block.append(
                CountCell(
                    category,
                    count,
                    self._training[(category, count)][member],
                    int(template),
                    count_captions(category, count, int(template)),
                    readout,
                )
            )
        return block

    def draw(self) -> CountBatch:
        """Draws the counting cells of the next step.

        Returns:
            The step's batch.
        """
        categories = self._draw_categories()
        cells = tuple(c for name in categories for c in self._draw_block(name))
        batch = CountBatch(self._step, categories, cells)
        self._step += 1
        return batch


def required_images(training: devsplit.Cells) -> tuple[int, ...]:
    """Returns the training images the counting sampler can draw.

    CD and DM cells are subsets of these, so their JPEGs are the ones step
    B must have.

    Args:
        training: Training cells, as in `Split.training`.

    Returns:
        The image ids of every cell at an eligible count of a sampled
        category, ascending and distinct.
    """
    return tuple(
        sorted(
            {
                image_id
                for category, by_n in devsplit.sampler_counts(training).items()
                for n in by_n
                for image_id in training[(category, n)]
            }
        )
    )


def test_categories(manifest: pipe.Manifest) -> frozenset[str]:
    """Returns the T1 test categories: those of the ranking items.

    Args:
        manifest: The `coco-fresh` manifest.

    Returns:
        The categories of the items with `ranking: true`.
    """
    return frozenset(
        str(item["category"]) for item in manifest.items if item["ranking"]
    )


@dataclasses.dataclass(frozen=True)
class CellSet:
    """The training cells of a CD or DM run and their sampler numbers.

    Attributes:
        categories: The categories whose cells the set may hold, in byte
            order.
        training: The non-empty cells of the set, each in key order.
        sampled: The categories the counting sampler draws, in byte order.
        cells_per_n: Cells at each N = 2..10.
        eligible_per_n: Sampled categories eligible at each N = 2..10.
        count_share: Share of sampler draws at each eligible N.
    """

    categories: tuple[str, ...]
    training: Mapping[devsplit.Cell, tuple[int, ...]]
    sampled: tuple[str, ...]
    cells_per_n: Mapping[int, int]
    eligible_per_n: Mapping[int, int]
    count_share: Mapping[int, float]


def _cell_set(
    categories: Set[str], training: Mapping[devsplit.Cell, tuple[int, ...]]
) -> CellSet:
    training = {cell: images for cell, images in training.items() if images}
    eligible = devsplit.sampler_counts(training)
    return CellSet(
        tuple(sorted(categories, key=str.encode)),
        training,
        tuple(eligible),
        {
            n: sum(len(v) for (_, m), v in training.items() if m == n)
            for n in devsplit.COUNTS
        },
        {
            n: sum(n in by_n for by_n in eligible.values())
            for n in devsplit.COUNTS
        },
        devsplit.sampler_statistics(training).count_share,
    )


def cd_cells(training: devsplit.Cells, test: Set[str]) -> CellSet:
    """Builds the CD cells: the training cells of the non-test categories.

    Args:
        training: Training cells, as in `Split.training`.
        test: The T1 test categories (`test_categories`).

    Returns:
        The CD cell set (protocol line 94).
    """
    kept = {
        (category, n): tuple(images)
        for (category, n), images in training.items()
        if category not in test
    }
    return _cell_set({category for category, _ in kept}, kept)


def dm_cells(training: devsplit.Cells, test: Set[str], cd: CellSet) -> CellSet:
    """Builds the DM cells, the data-matched control of CD (line 95).

    The category set is the test categories plus the K non-test categories
    with the most training cells (ties in byte order), K = len(cd.sampled)
    - len(test); CD's cells per N are split over it by water-filling.

    Args:
        training: Training cells, as in `Split.training`.
        test: The T1 test categories (`test_categories`).
        cd: Output of `cd_cells` on the same training cells.

    Returns:
        The DM cell set.

    Raises:
        ValueError: CD samples fewer categories than there are test
            categories.
    """
    k = len(cd.sampled) - len(test)
    if k < 0:
        raise ValueError(f"K = {k}: CD samples fewer than {len(test)}")
    sizes: dict[str, int] = {}
    for (category, _), images in training.items():
        sizes[category] = sizes.get(category, 0) + len(images)
    others = sorted(
        (c for c in sizes if c not in test),
        key=lambda c: (-sizes[c], c.encode()),
    )
    chosen = set(test) | set(others[:k])
    return _cell_set(
        chosen, devsplit.water_fill(training, cd.cells_per_n, chosen)
    )


@dataclasses.dataclass(frozen=True)
class LostCount:
    """An eligible count that fell below the sampler floor.

    Attributes:
        category: COCO category name.
        count: The instance count N.
        before: Training cells before (eligible).
        after: Training cells after (below SAMPLER_FLOOR).
    """

    category: str
    count: int
    before: int
    after: int


def lost_eligibility(
    before: devsplit.Cells, after: devsplit.Cells
) -> tuple[LostCount, ...]:
    """Reports the counts that stop being eligible (line 95, microwave).

    Args:
        before: Training cells before the hash closures.
        after: Training cells after them.

    Returns:
        Each (category, N) at least SAMPLER_FLOOR cells before and fewer
        after, in category byte order and ascending N.
    """
    lost = []
    for cell in sorted(before, key=lambda c: (c[0].encode(), c[1])):
        was, now = len(before[cell]), len(after.get(cell, ()))
        if was >= devsplit.SAMPLER_FLOOR > now:
            lost.append(LostCount(cell[0], cell[1], was, now))
    return tuple(lost)


def load_training(
    *,
    results_dir: pathlib.Path = pathlib.Path("results/phase5-split"),
    cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    manifests_dir: pathlib.Path = data.MANIFESTS_DIR,
    sources: data.Sources = data.DEFAULT_SOURCES,
) -> devsplit.Split:
    """Rebuilds the split with its training cells from the step-A inputs.

    `split.json` stores D and the fitting set only, so the split is built
    again with `build_split` from the inputs `prepare_split` used: the
    pinned annotations, the cached difference hashes and the committed
    manifests, each checked against the pins `split.json` records.

    Args:
        results_dir: `results/phase5-split/`.
        cache_dir: `cache/phase5/`, holding the cached hashes.
        manifests_dir: The committed Phase 4 manifests.
        sources: Where the annotations and manifests are read.

    Returns:
        The rebuilt split.

    Raises:
        IntegrityError: A pin differs from `split.json`, a hash cache is
            missing or has other pins, or the rebuilt counts differ from
            `split.json["counts"]`.
    """
    recorded = data.load_split(results_dir)
    path = results_dir / data.SPLIT_FILE
    pins = recorded.pins
    if data._file_pins(sources.coco_files) != pins["coco"]:
        raise p4.IntegrityError(f"{path} records other coco pins")
    instances = devsplit.read_instances(sources.fetch(sources.coco_files[0]))
    fresh, exclusion, manifest_pins = data.reference_sets(
        manifests_dir, sources
    )
    data.check_split_pins(path, pins, manifest_pins)
    coco = data.read_hash_cache(cache_dir / "dhash-coco.json", pins["coco"])
    pool = {int(k): v for k, v in coco.items()}
    for name, label in _LABELED_CACHES:
        hashes = data.read_hash_cache(
            cache_dir / f"dhash-{name}.json", pins[name]
        )
        exclusion.update(data._labeled(label, hashes))
    split = devsplit.build_split(
        instances,
        {data.COCO_FRESH_LABEL: fresh},
        devsplit.SplitHashes(pool, exclusion),
    )
    counts = data.split_counts(split, devsplit.fitting_set(split.training))
    expected = json.loads(json.dumps(recorded.counts))
    differ = sorted(k for k in counts if counts[k] != expected.get(k))
    if differ:
        raise p4.IntegrityError(
            f"Rebuilt counts differ from {path}: "
            + "; ".join(f"{k} {counts[k]} != {expected.get(k)}" for k in differ)
        )
    return split
