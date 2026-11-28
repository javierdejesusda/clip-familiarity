"""Streams labeled image rows from Let It Wag or CIFAR-100 parquet."""

from collections import Counter
from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses
import io
import json
import pathlib
from typing import Any

from PIL import Image
from pyarrow import parquet


@dataclasses.dataclass(frozen=True)
class ImageRow:
    """A decoded image and its official class.

    Attributes:
        image: Independent, decoded RGB image.
        label: Integer class index in the source taxonomy.
        label_name: String name for that index.
    """

    image: Image.Image
    label: int
    label_name: str


def _class_names(source: Any, label_column: str) -> tuple[str, ...]:
    metadata = source.schema_arrow.metadata or {}
    features = json.loads(metadata.get(b"huggingface", b"{}"))
    labels = features.get("info", {}).get("features", {}).get(label_column, {})
    names = labels.get("names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError(f"Missing class names for column {label_column!r}")
    return tuple(names)


def _columns(source: Any) -> tuple[str, str]:
    # CIFAR-100 uses fine_label for its 100 classes and coarse_label for 20.
    if "fine_label" in source.schema_arrow.names:
        return "img", "fine_label"
    return "image", "label"


def shard_class_names(path: str | pathlib.Path) -> tuple[str, ...]:
    """Returns names in integer label order from the shard's schema metadata."""
    with parquet.ParquetFile(path) as source:
        _, label_column = _columns(source)
        return _class_names(source, label_column)


def iter_image_rows(
    shards: Sequence[str | pathlib.Path],
    per_class_cap: int | None = None,
    *,
    shard_indices: Sequence[int] | None = None,
    batch_size: int = 64,
) -> Iterator[ImageRow]:
    """Decodes batches from one local parquet file at a time.

    Args:
        shards: Ordered list of local parquet files.
        per_class_cap: Maximum images per label across all selected shards.
            None reads every image.
        shard_indices: Optional ordered selection of zero-based shard indices.
        batch_size: Number of rows to read per Arrow batch.

    Yields:
        Image rows in shard and row order, taking the first rows up to the cap.

    Raises:
        ValueError: Invalid cap, shard index, batch size, taxonomy or row data.
    """
    if per_class_cap is not None and per_class_cap < 0:
        raise ValueError("per_class_cap must be nonnegative")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    indices = range(len(shards)) if shard_indices is None else shard_indices
    if any(index < 0 or index >= len(shards) for index in indices):
        raise ValueError("Invalid shard index")
    seen: Counter[int] = Counter()
    class_names = None
    for index in indices:
        with parquet.ParquetFile(shards[index]) as source:
            image_column, label_column = _columns(source)
            names = _class_names(source, label_column)
            if class_names is not None and names != class_names:
                raise ValueError("Image shards have different class taxonomies")
            class_names = names
            for batch in source.iter_batches(
                batch_size=batch_size, columns=[image_column, label_column]
            ):
                images = batch.column(image_column)
                labels = batch.column(label_column)
                for row_index, label in enumerate(labels.to_pylist()):
                    if not isinstance(label, int) or not 0 <= label < len(
                        names
                    ):
                        raise ValueError(f"Invalid image label: {label!r}")
                    if (
                        per_class_cap is not None
                        and seen[label] >= per_class_cap
                    ):
                        continue
                    row_image = images[row_index].as_py()
                    payload = row_image.get("bytes") if row_image else None
                    if not isinstance(payload, bytes):
                        raise ValueError(
                            "Parquet image is missing embedded bytes"
                        )
                    with (
                        io.BytesIO(payload) as buffer,
                        Image.open(buffer) as image,
                    ):
                        rgb = image.convert("RGB")
                    seen[label] += 1
                    yield ImageRow(rgb, label, names[label])
