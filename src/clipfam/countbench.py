"""Streams CountBenchQA images and builds Paiss et al. candidate captions."""

from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses
import io
import pathlib
import re

from PIL import Image
from pyarrow import parquet

from clipfam import captions

COUNTBENCH_COUNTS = tuple(range(2, 11))
"""Integer counts evaluated in CountBenchQA."""


@dataclasses.dataclass(frozen=True)
class CountBenchRow:
    """One decoded CountBenchQA photograph and its caption metadata.

    Attributes:
        image: Independent, decoded RGB image.
        text: Original web caption containing the spelled count word.
        question: CountBenchQA counting question.
        number: Ground-truth integer count in COUNTBENCH_COUNTS.
    """

    image: Image.Image
    text: str
    question: str
    number: int


def _match_case(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template[:1].isupper():
        return replacement.capitalize()
    return replacement


def candidate_captions(
    text: str,
    count: int,
    counts: Sequence[int] = COUNTBENCH_COUNTS,
) -> tuple[str, ...]:
    """Replaces the spelled number word in a caption across candidate counts.

    Args:
        text: Caption containing the spelled English word for count.
        count: True count named in text.
        counts: Candidate integer counts in output order.

    Returns:
        One candidate caption per entry in counts, preserving capitalization.

    Raises:
        ValueError: Count is not in counts, or its spelled word is absent.
    """
    if count not in counts:
        raise ValueError(f"{count} is not a supported count")
    source_word = captions.number_word(count)
    pattern = re.compile(rf"\b{re.escape(source_word)}\b", re.IGNORECASE)
    if pattern.search(text) is None:
        raise ValueError(
            f"Number word {source_word!r} not found in caption {text!r}"
        )
    candidates = []
    for target in counts:
        word = captions.number_word(target)

        def _replace(match: re.Match[str], replacement: str = word) -> str:
            return _match_case(match.group(0), replacement)

        candidates.append(pattern.sub(_replace, text))
    return tuple(candidates)


def read_countbench_metadata(path: str | pathlib.Path) -> list[tuple[str, int]]:
    """Reads caption text and integer counts without decoding image bytes.

    Args:
        path: Local CountBenchQA parquet file.

    Returns:
        List of ``(text, number)`` pairs in shard row order.

    Raises:
        ValueError: Out-of-range or non-integer count.
    """
    valid = set(COUNTBENCH_COUNTS)
    table = parquet.read_table(path, columns=["text", "number"])
    texts = table.column("text").to_pylist()
    numbers = table.column("number").to_pylist()
    rows: list[tuple[str, int]] = []
    for text, count in zip(texts, numbers, strict=True):
        if not isinstance(count, int) or count not in valid:
            raise ValueError(f"Unsupported CountBench count: {count!r}")
        rows.append((str(text), count))
    return rows


def iter_countbench_rows(
    path: str | pathlib.Path,
    *,
    batch_size: int = 64,
) -> Iterator[CountBenchRow]:
    """Decodes CountBenchQA rows one Arrow batch at a time.

    Args:
        path: Local CountBenchQA parquet file.
        batch_size: Number of rows to read per Arrow batch.

    Yields:
        Decoded CountBenchRow objects in shard row order.

    Raises:
        ValueError: Invalid batch size, out-of-range count, or missing bytes.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    valid = set(COUNTBENCH_COUNTS)
    with parquet.ParquetFile(path) as source:
        for batch in source.iter_batches(
            batch_size=batch_size,
            columns=["image", "text", "question", "number"],
        ):
            images = batch.column("image")
            texts = batch.column("text").to_pylist()
            questions = batch.column("question").to_pylist()
            numbers = batch.column("number").to_pylist()
            for index, count in enumerate(numbers):
                if not isinstance(count, int) or count not in valid:
                    raise ValueError(f"Unsupported CountBench count: {count!r}")
                row_image = images[index].as_py()
                payload = row_image.get("bytes") if row_image else None
                if not isinstance(payload, bytes):
                    raise ValueError("Parquet image is missing embedded bytes")
                with (
                    io.BytesIO(payload) as buffer,
                    Image.open(buffer) as image,
                ):
                    rgb = image.convert("RGB")
                yield CountBenchRow(
                    rgb, str(texts[index]), str(questions[index]), count
                )
