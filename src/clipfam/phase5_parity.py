"""Measures Phase 5 loader parity on ImageNet-1k validation subsets.

The only image source is the validation split of `ILSVRC/imagenet-1k` on the
Hugging Face Hub, pinned to one revision. Dataset order is the order of
`VALIDATION_FILES` (shard number), then row order inside each shard (row
groups in file order). That is the order of the Hub's parquet shards, which
are shuffled relative to the ILSVRC2012_val file numbering. Hub label k is
open_clip's ImageNet class k.

The near-threshold fixed point and the kill rule live with the decision code;
this module measures one encoder on one subset.
"""

import bisect
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses
import enum
import itertools
import math
from typing import Any
from typing import BinaryIO
from typing import NamedTuple
from typing import cast

import huggingface_hub
import numpy as np
import numpy.typing as npt
from open_clip import zero_shot_metadata
from PIL import Image
import pyarrow.parquet as pq

from clipfam import embed
from clipfam import phase4_pipeline
from clipfam import phase4_registry
from clipfam.analysis import _arrays

IMAGENET_REPO = "ILSVRC/imagenet-1k"
IMAGENET_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
VALIDATION_FILES: tuple[str, ...] = tuple(
    f"data/validation-{shard:05d}-of-00014.parquet" for shard in range(14)
)
VALIDATION_ROWS = 50_000
IMAGENET_CLASSES = 1_000
CLASS_NAMES: tuple[str, ...] = zero_shot_metadata.IMAGENET_CLASSNAMES
PER_CLASS: dict[int, int] = {1_000: 1, 10_000: 10}

FULL_CHECK_TOLERANCE = 1.5
SUBSET_CHECK_POINTS = 3.0
SUBSET_CHECK_STANDARD_ERRORS = 2.4

# Absorbs float error in differences of one-decimal inputs, so that
# 62.9 against 64.4 counts as 1.5 points.
_ROUNDING = 1e-9
_HUB_BLOCK_SIZE = 2**16

type ShardOpener = Callable[[str], BinaryIO]
type FloatArray = npt.NDArray[np.float64]


class ValidationRow(NamedTuple):
    """One validation image.

    Attributes:
        row_index: Position in dataset order, from 0.
        label: Class index, as in `CLASS_NAMES`.
        image: Encoded image bytes, as stored on the Hub.
    """

    row_index: int
    label: int
    image: bytes


class TemplateRule(enum.StrEnum):
    """Which source supplied the zero-shot templates."""

    RECORDED = "recorded"
    CARD = "card"
    OPENAI = "openai-80"


@dataclasses.dataclass(frozen=True)
class TemplateChoice:
    """Templates for the parity classifier and the rule that chose them.

    Attributes:
        templates: Format strings with one '{}' or callables of a class name.
        rule: The rule that applied.
    """

    templates: tuple[embed.Prompt, ...]
    rule: TemplateRule


@dataclasses.dataclass(frozen=True)
class ParityResult:
    """One encoder's loader parity check, as the lock file records it.

    Attributes:
        encoder: Encoder name.
        subset_size: Subset size checked, 1,000 or 10,000 images.
        measured_top1: Measured zero-shot top-1, in percent.
        published_top1: Published ImageNet-1k zero-shot top-1, in percent.
        template_rule: Which template rule applied.
        passed: Whether the measured top-1 is within tolerance.
        n_correct: Images classified correctly.
        n_images: Images scored.
        imagenet_revision: Hub revision of the validation split.
    """

    encoder: str
    subset_size: int
    measured_top1: float
    published_top1: float
    template_rule: TemplateRule
    passed: bool
    n_correct: int
    n_images: int
    imagenet_revision: str

    def as_dict(self) -> dict[str, Any]:
        """Returns the record with JSON types only."""
        record = dataclasses.asdict(self)
        record["template_rule"] = str(self.template_rule)
        return record


def hub_shard(filename: str) -> BinaryIO:
    """Opens one validation shard at the pinned revision for ranged reads.

    Only the parquet column chunks a reader asks for are downloaded.

    Args:
        filename: Repository path of the shard.

    Returns:
        A binary file object; the caller closes it.
    """
    system = huggingface_hub.HfFileSystem()
    return cast(
        BinaryIO,
        system.open(
            f"datasets/{IMAGENET_REPO}@{IMAGENET_REVISION}/{filename}",
            "rb",
            block_size=_HUB_BLOCK_SIZE,
        ),
    )


def read_labels(
    open_shard: ShardOpener = hub_shard,
    files: Sequence[str] = VALIDATION_FILES,
) -> npt.NDArray[np.int64]:
    """Reads the label column of every shard, in dataset order.

    Args:
        open_shard: Opens a shard by repository path.
        files: Shards in dataset order.

    Returns:
        One label per validation row.
    """
    parts = []
    for name in files:
        with open_shard(name) as handle:
            table = pq.ParquetFile(handle).read(columns=["label"])
        parts.append(table.column("label").to_numpy())
    return np.concatenate(parts).astype(np.int64)


def _wanted(indices: Iterable[int] | npt.NDArray[np.integer]) -> list[int]:
    wanted = [int(index) for index in np.asarray(indices).ravel()]
    if (wanted and wanted[0] < 0) or any(
        a >= b for a, b in itertools.pairwise(wanted)
    ):
        raise ValueError("indices must be nonnegative and strictly increasing")
    return wanted


def iter_validation(
    indices: Iterable[int] | npt.NDArray[np.integer] | None = None,
    open_shard: ShardOpener = hub_shard,
    files: Sequence[str] = VALIDATION_FILES,
) -> Iterator[ValidationRow]:
    """Streams validation rows in dataset order, one row group at a time.

    Row groups without a requested row are not read, and reading stops after
    the last requested row.

    Args:
        indices: Rows to yield, in increasing dataset order; None yields all.
        open_shard: Opens a shard by repository path.
        files: Shards in dataset order.

    Yields:
        The requested rows, in dataset order.

    Raises:
        ValueError: Indices are negative or not strictly increasing, or a
            requested row has no image bytes.
        IndexError: A requested index is past the end of the split.
    """
    wanted = None if indices is None else _wanted(indices)
    position = 0
    offset = 0
    for name in files:
        if wanted is not None and position == len(wanted):
            return
        with open_shard(name) as handle:
            shard = pq.ParquetFile(handle)
            for group in range(shard.num_row_groups):
                stop = offset + shard.metadata.row_group(group).num_rows
                if wanted is None:
                    selected = list(range(offset, stop))
                else:
                    end = bisect.bisect_left(wanted, stop, lo=position)
                    selected = wanted[position:end]
                    position = end
                if selected:
                    yield from _group_rows(shard, group, offset, selected, name)
                offset = stop
    if wanted is not None and position < len(wanted):
        raise IndexError(
            f"row {wanted[position]} is past the {offset} rows of the split"
        )


def _group_rows(
    shard: pq.ParquetFile,
    group: int,
    offset: int,
    selected: Sequence[int],
    name: str,
) -> Iterator[ValidationRow]:
    table = shard.read_row_group(group, columns=["image", "label"])
    if len(selected) < table.num_rows:
        table = table.take([index - offset for index in selected])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    for index, image, label in zip(selected, images, labels, strict=True):
        data = image["bytes"]
        if data is None:
            raise ValueError(f"{name}: row {index} has no image bytes")
        yield ValidationRow(
            row_index=index, label=int(label), image=bytes(data)
        )


def parity_subset(
    labels: npt.ArrayLike,
    per_class: int,
    *,
    n_classes: int = IMAGENET_CLASSES,
) -> npt.NDArray[np.intp]:
    """Selects the first rows of each class in dataset order.

    Args:
        labels: One class index per row, in dataset order.
        per_class: Rows to take per class: 10 for the 10,000-image check, 1
            for the 1,000-image check.
        n_classes: Number of classes, all of which must be present.

    Returns:
        Selected row indices, in increasing dataset order.

    Raises:
        ValueError: per_class is not positive, a label is outside the classes,
            or a class has fewer than per_class rows.
    """
    if per_class < 1:
        raise ValueError("per_class must be positive")
    values = np.asarray(labels, dtype=np.int64).ravel()
    if values.size and (values.min() < 0 or values.max() >= n_classes):
        raise ValueError(f"labels outside 0..{n_classes - 1}")
    counts = np.bincount(values, minlength=n_classes)
    short = np.flatnonzero(counts < per_class)
    if short.size:
        first = int(short[0])
        raise ValueError(
            f"class {first} has {counts[first]} rows, needs {per_class}"
        )
    order = np.argsort(values, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rank = np.arange(values.size) - np.repeat(starts, counts)
    subset: npt.NDArray[np.intp] = np.sort(order[rank < per_class])
    return subset.astype(np.intp)


def _checked(templates: Sequence[str], source: str) -> tuple[str, ...]:
    if not templates:
        raise ValueError(f"{source} template set is empty")
    for template in templates:
        placeholders = template.count("{}")
        if placeholders != 1:
            raise ValueError(
                f"template {template!r} has {placeholders} '{{}}', expected 1"
            )
    return tuple(templates)


def choose_templates(
    recorded: Sequence[str] | None, card: Sequence[str] | None
) -> TemplateChoice:
    """Applies the protocol's template rule for one encoder.

    The template set recorded with the published number wins where its
    source states one, else the card's templates where stated, else
    open_clip's 80 OpenAI templates.

    Args:
        recorded: Templates recorded with the published number, or None.
        card: Templates stated on the model card, or None.

    Returns:
        The templates and the rule that applied.

    Raises:
        ValueError: The chosen set is empty or a template does not have
            exactly one '{}'.
    """
    if recorded is not None:
        return TemplateChoice(
            _checked(recorded, "recorded"), TemplateRule.RECORDED
        )
    if card is not None:
        return TemplateChoice(_checked(card, "card"), TemplateRule.CARD)
    return TemplateChoice(tuple(embed.ENSEMBLE_TEMPLATES), TemplateRule.OPENAI)


def classifier_weights(
    encoder: phase4_pipeline.Encoder,
    templates: Sequence[embed.Prompt],
    class_names: Sequence[str] = CLASS_NAMES,
) -> FloatArray:
    """Builds open_clip's zero-shot classifier from a template ensemble.

    Each class weight is the normalized mean of its normalized template
    embeddings.

    Args:
        encoder: Encoder whose text tower embeds prompts verbatim.
        templates: Format strings with one '{}' or callables of a class name.
        class_names: Class names in label order.

    Returns:
        Unit class weights of shape (classes, width).

    Raises:
        ValueError: No templates were given.
    """
    if not templates:
        raise ValueError("Provide at least one template")
    prompts = [
        template.format(name) if isinstance(template, str) else template(name)
        for name in class_names
        for template in templates
    ]
    unit = _arrays.unit_rows(
        np.asarray(encoder.embed_texts(prompts), dtype=np.float64)
    )
    mean = unit.reshape(len(class_names), len(templates), -1).mean(axis=1)
    return _arrays.unit_rows(mean)


def count_correct(
    image_embeddings: npt.ArrayLike,
    labels: npt.ArrayLike,
    weights: npt.ArrayLike,
) -> int:
    """Counts images whose highest-cosine class is their label.

    Args:
        image_embeddings: Image embeddings of shape (images, width).
        labels: Class index per image.
        weights: Class weights of shape (classes, width).

    Returns:
        Number of correct top-1 predictions.

    Raises:
        ValueError: Image rows and labels differ in number.
    """
    images = np.asarray(image_embeddings, dtype=np.float64)
    truth = np.asarray(labels).ravel()
    if images.shape[0] != truth.size:
        raise ValueError(
            f"{images.shape[0]} image rows and {truth.size} labels"
        )
    cosine = (
        _arrays.unit_rows(images)
        @ _arrays.unit_rows(np.asarray(weights, dtype=np.float64)).T
    )
    return int(np.sum(np.argmax(cosine, axis=1) == truth))


def _subset_size(n_images: int) -> None:
    if n_images not in PER_CLASS:
        raise ValueError(f"n_images must be 1000 or 10000, got {n_images}")


def tolerance(published: float, n_images: int) -> float:
    """Returns the parity tolerance in points of top-1.

    The 10,000-image check allows 1.5 points. The 1,000-image check allows
    3 points or 2.4 binomial standard errors at the published accuracy,
    whichever is larger. The protocol's "3 points is 2.4 standard errors at
    80% top-1" is rounded: at 80% the standard-error term is 3.036 points
    and wins; both terms are 3 points at about 19.38% and 80.62%.

    Args:
        published: Published top-1, in percent.
        n_images: Subset size, 1,000 or 10,000.

    Returns:
        Largest allowed absolute difference, in points.

    Raises:
        ValueError: The subset size is not 1,000 or 10,000, or published is
            outside 0 to 100.
    """
    _subset_size(n_images)
    if not 0.0 <= published <= 100.0:
        raise ValueError(f"published top-1 {published} is outside 0..100")
    if n_images == 10_000:
        return FULL_CHECK_TOLERANCE
    p = published / 100.0
    standard_error = 100.0 * math.sqrt(p * (1.0 - p) / n_images)
    return max(
        SUBSET_CHECK_POINTS, SUBSET_CHECK_STANDARD_ERRORS * standard_error
    )


def parity_passes(measured: float, published: float, n_images: int) -> bool:
    """Checks a measured top-1 against the published one.

    Args:
        measured: Measured top-1, in percent.
        published: Published top-1, in percent.
        n_images: Subset size, 1,000 or 10,000.

    Returns:
        Whether the difference is at most the tolerance; the boundary passes.

    Raises:
        ValueError: As `tolerance`.
    """
    return bool(
        abs(measured - published) <= tolerance(published, n_images) + _ROUNDING
    )


def check_parity(
    encoder: phase4_pipeline.Encoder,
    name: str,
    rows: Iterable[ValidationRow],
    *,
    published: float,
    templates: TemplateChoice,
    revision: str = IMAGENET_REVISION,
) -> ParityResult:
    """Measures zero-shot top-1 on a parity subset and applies the tolerance.

    Images are decoded and embedded as the rows stream in.

    Args:
        encoder: Encoder under check.
        name: Encoder name for the record.
        rows: The subset's rows, from `iter_validation`.
        published: Published ImageNet-1k zero-shot top-1, in percent.
        templates: Templates from `choose_templates`.
        revision: Hub revision the rows were read from.

    Returns:
        The parity record.

    Raises:
        ValueError: The number of rows is not 1,000 or 10,000, or as
            `tolerance`.
    """
    weights = classifier_weights(encoder, templates.templates)
    labels: list[int] = []

    def images() -> Iterator[Image.Image]:
        for row in rows:
            labels.append(row.label)
            yield phase4_registry.decode_rgb(row.image)

    embeddings = encoder.embed_images(images())
    n_images = len(labels)
    if n_images not in PER_CLASS:
        raise ValueError(f"{n_images} images, expected 1000 or 10000")
    n_correct = count_correct(embeddings, labels, weights)
    measured = 100.0 * n_correct / n_images
    return ParityResult(
        encoder=name,
        subset_size=n_images,
        measured_top1=measured,
        published_top1=published,
        template_rule=templates.rule,
        passed=parity_passes(measured, published, n_images),
        n_correct=n_correct,
        n_images=n_images,
        imagenet_revision=revision,
    )
