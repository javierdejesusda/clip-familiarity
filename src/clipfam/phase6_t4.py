"""Phase 6 sealed natural-caption count-swap benchmark T4 (TallyQA-VG).

Constructs a strictly balanced N = 2..10 natural-caption count-swap test set
from the pinned `vikhyatk/tallyqa-test` dataset (Visual Genome subset),
closed at difference-hash distance <= 4 against Phase 5's exclusion set E.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import pathlib
import re
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import pyarrow.parquet as pq

from clipfam import captions
from clipfam import countbench
from clipfam import near_index
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_run
from clipfam.analysis import _arrays
from clipfam.analysis import phase5_metrics as pm

TALLYQA_TEST_REPO = "vikhyatk/tallyqa-test"
TALLYQA_TEST_REVISION = "2636200d9845bf54d545ed9e66b2957532c5bf13"
TALLYQA_TEST_SHARDS = tuple(
    f"data/test-{index:05d}-of-00019.parquet" for index in range(19)
)
T4_SET = "T4"
DEFAULT_DATA_SOURCES = ("imported_genome", "amt")
DEFAULT_PER_COUNT_QUOTA = 50

_HOW_MANY = re.compile(r"^how many\s+(.+)$", re.IGNORECASE)
_ARE_THERE = re.compile(r"^(.+?)\s+are there(\s+.+)?$", re.IGNORECASE)
_CAN_YOU_SEE = re.compile(r"^(.+?)\s+can you see(\s+.+)?$", re.IGNORECASE)
_DO_YOU_SEE = re.compile(r"^(.+?)\s+do you see(\s+.+)?$", re.IGNORECASE)
_EXISTING_NUMBER = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class RawQa:
    """One raw TallyQA question-answer annotation on an image."""

    question: str
    answer: int
    data_source: str
    is_simple: bool


@dataclasses.dataclass(frozen=True)
class RawTallyRow:
    """One decoded parquet row from `vikhyatk/tallyqa-test`."""

    shard: int
    row_index: int
    image_bytes: bytes
    questions: tuple[RawQa, ...]


@dataclasses.dataclass(frozen=True)
class T4Item:
    """One sealed T4 evaluation item on a distinct image."""

    key: str
    image_sha256: str
    dhash: int
    count: int
    question: str
    caption: str
    data_source: str
    is_simple: bool
    shard: int
    row_index: int

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-ready dict with hex-encoded dhash."""
        return {
            "key": self.key,
            "image_sha256": self.image_sha256,
            "dhash": f"{self.dhash:016x}",
            "count": self.count,
            "question": self.question,
            "caption": self.caption,
            "data_source": self.data_source,
            "is_simple": self.is_simple,
            "shard": self.shard,
            "row_index": self.row_index,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "T4Item":
        """Reconstructs a T4Item from its serialized JSON mapping."""
        return cls(
            key=str(data["key"]),
            image_sha256=str(data["image_sha256"]),
            dhash=int(str(data["dhash"]), 16),
            count=int(data["count"]),
            question=str(data["question"]),
            caption=str(data["caption"]),
            data_source=str(data["data_source"]),
            is_simple=bool(data["is_simple"]),
            shard=int(data["shard"]),
            row_index=int(data["row_index"]),
        )


@dataclasses.dataclass(frozen=True)
class T4Manifest:
    """Frozen, balanced T4 manifest with leakage audit metadata."""

    revision: str
    per_count_quota: int
    e_closure_removed: int
    items: tuple[T4Item, ...]
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        """Returns the JSON-ready manifest payload."""
        return {
            "repo": TALLYQA_TEST_REPO,
            "revision": self.revision,
            "per_count_quota": self.per_count_quota,
            "e_closure_removed": self.e_closure_removed,
            "items": [item.as_dict() for item in self.items],
        }


def question_to_caption(question: str, count: int) -> str | None:
    """Converts a TallyQA counting question into a swappable caption.

    Args:
        question: Raw English question string.
        count: Ground-truth integer count in 2..10.

    Returns:
        Natural declarative caption containing the spelled count word once,
        or None if the question cannot be converted unambiguously.
    """
    if count not in countbench.COUNTBENCH_COUNTS:
        return None
    cleaned = " ".join(question.strip().rstrip("?!.").split())
    match = _HOW_MANY.match(cleaned)
    if match is None:
        return None
    body = match.group(1).strip()
    if not body or _EXISTING_NUMBER.search(body) is not None:
        return None
    word = captions.number_word(count)
    are_there = _ARE_THERE.match(body)
    if are_there is not None:
        subject = are_there.group(1).strip()
        rest = are_there.group(2) or ""
        caption = f"there are {word} {subject}{rest}."
    else:
        can_see = _CAN_YOU_SEE.match(body)
        if can_see is not None:
            subject = can_see.group(1).strip()
            rest = can_see.group(2) or ""
            caption = f"{word} {subject} can be seen{rest}."
        else:
            do_see = _DO_YOU_SEE.match(body)
            if do_see is not None:
                subject = do_see.group(1).strip()
                rest = do_see.group(2) or ""
                caption = f"{word} {subject} are visible{rest}."
            else:
                caption = f"{word} {body}."
    try:
        candidates = countbench.candidate_captions(caption, count)
    except ValueError:
        return None
    if len(set(candidates)) != len(countbench.COUNTBENCH_COUNTS):
        return None
    return caption


def _build_near_index(
    exclusion_hashes: Mapping[str, int],
) -> near_index.NearIndex[str]:
    index: near_index.NearIndex[str] = near_index.NearIndex()
    for label, dhash in exclusion_hashes.items():
        index.add(dhash, label)
    return index


def _sort_key(image_sha256: str, question: str) -> str:
    payload = f"{image_sha256}:{question}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_t4_manifest(
    rows: Iterable[RawTallyRow],
    *,
    exclusion_hashes: Mapping[str, int],
    per_count_quota: int = DEFAULT_PER_COUNT_QUOTA,
    data_sources: Sequence[str] = DEFAULT_DATA_SOURCES,
    revision: str = TALLYQA_TEST_REVISION,
    save_image: Callable[[str, bytes], None] | None = None,
) -> T4Manifest:
    """Builds the balanced, E-closed sealed T4 manifest.

    Args:
        rows: Stream of TallyQA test rows.
        exclusion_hashes: Map of exclusion label to 64-bit difference hash.
        per_count_quota: Exact items selected for each N in 2..10.
        data_sources: Allowed `data_source` values (default Visual Genome).
        revision: Pinned dataset commit SHA.
        save_image: Optional callback saving bytes for each kept image SHA.

    Returns:
        Frozen T4Manifest with `9 * per_count_quota` items on distinct images.

    Raises:
        ValueError: Fewer than `per_count_quota` clean candidates exist for
            some count N in 2..10.
    """
    allowed = frozenset(data_sources)
    excl_index = _build_near_index(exclusion_hashes)
    candidates: dict[int, list[tuple[str, T4Item]]] = {
        n: [] for n in countbench.COUNTBENCH_COUNTS
    }
    image_payloads: dict[str, bytes] = {}
    excluded_images: set[str] = set()
    clean_images: dict[str, int] = {}

    for row in rows:
        raw = row.image_bytes
        sha = hashlib.sha256(raw).hexdigest()
        if sha in excluded_images:
            continue
        if sha not in clean_images:
            try:
                dhash = p4.difference_hash(p4.decode_rgb(raw))
            except p4.DecodeError:
                excluded_images.add(sha)
                continue
            if excl_index.near(dhash):
                excluded_images.add(sha)
                continue
            clean_images[sha] = dhash
        dhash = clean_images[sha]
        added_any = False
        for q_idx, qa in enumerate(row.questions):
            if qa.data_source not in allowed:
                continue
            caption = question_to_caption(qa.question, qa.answer)
            if caption is None:
                continue
            order = _sort_key(sha, qa.question)
            item = T4Item(
                key=f"{sha}:{q_idx}",
                image_sha256=sha,
                dhash=dhash,
                count=qa.answer,
                question=qa.question,
                caption=caption,
                data_source=qa.data_source,
                is_simple=qa.is_simple,
                shard=row.shard,
                row_index=row.row_index,
            )
            candidates[qa.answer].append((order, item))
            added_any = True
        if added_any and save_image is not None and sha not in image_payloads:
            image_payloads[sha] = raw

    selected: list[T4Item] = []
    used_images: set[str] = set()
    selected_index: near_index.NearIndex[str] = near_index.NearIndex()
    # Allocate rarest counts first (10 down to 2) so each image is used once.
    for count in reversed(countbench.COUNTBENCH_COUNTS):
        bucket = sorted(candidates[count], key=lambda pair: pair[0])
        kept = 0
        for _, item in bucket:
            if item.image_sha256 in used_images or selected_index.near(
                item.dhash
            ):
                continue
            used_images.add(item.image_sha256)
            selected_index.add(item.dhash, item.image_sha256)
            selected.append(item)
            kept += 1
            if kept == per_count_quota:
                break
        if kept < per_count_quota:
            raise ValueError(
                f"T4 count {count} met only {kept} of quota {per_count_quota}"
            )

    selected.sort(key=lambda it: (it.count, it.image_sha256, it.key))
    if save_image is not None:
        for item in selected:
            save_image(item.image_sha256, image_payloads[item.image_sha256])

    payload = {
        "repo": TALLYQA_TEST_REPO,
        "revision": revision,
        "per_count_quota": per_count_quota,
        "e_closure_removed": len(excluded_images),
        "items": [item.as_dict() for item in selected],
    }
    canonical = json.dumps(payload, sort_keys=True, indent=1) + "\n"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return T4Manifest(
        revision=revision,
        per_count_quota=per_count_quota,
        e_closure_removed=len(excluded_images),
        items=tuple(selected),
        sha256=digest,
    )


def save_t4_manifest(path: pathlib.Path, manifest: T4Manifest) -> None:
    """Writes a T4Manifest canonically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.as_dict(), sort_keys=True, indent=1) + "\n"
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def load_t4_manifest(path: pathlib.Path) -> T4Manifest:
    """Loads a saved T4Manifest and computes its SHA-256."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    items = tuple(T4Item.from_dict(entry) for entry in data["items"])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return T4Manifest(
        revision=str(data["revision"]),
        per_count_quota=int(data["per_count_quota"]),
        e_closure_removed=int(data["e_closure_removed"]),
        items=items,
        sha256=digest,
    )


def iter_tallyqa_parquet(
    paths: Sequence[pathlib.Path],
) -> Iterator[RawTallyRow]:
    """Streams TallyQA rows from local parquet shards.

    Args:
        paths: Ordered parquet shard paths.

    Yields:
        RawTallyRow for each image row.
    """
    for shard_idx, path in enumerate(paths):
        with pq.ParquetFile(path) as table:
            row_idx = 0
            for batch in table.iter_batches(
                batch_size=128, columns=["image", "qa"]
            ):
                imgs = batch.column("image").to_pylist()
                qas = batch.column("qa").to_pylist()
                for img_obj, qa_list in zip(imgs, qas, strict=True):
                    raw = (
                        img_obj.get("bytes")
                        if isinstance(img_obj, dict)
                        else None
                    )
                    if not isinstance(raw, bytes):
                        row_idx += 1
                        continue
                    parsed = []
                    for entry in qa_list or ():
                        try:
                            answer = int(entry["answer"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        parsed.append(
                            RawQa(
                                question=str(entry.get("question", "")),
                                answer=answer,
                                data_source=str(entry.get("data_source", "")),
                                is_simple=bool(entry.get("is_simple", False)),
                            )
                        )
                    yield RawTallyRow(
                        shard=shard_idx,
                        row_index=row_idx,
                        image_bytes=raw,
                        questions=tuple(parsed),
                    )
                    row_idx += 1


def score_t4(
    *,
    towers: pipe.Encoder,
    token_counts: Callable[[Sequence[str]], npt.NDArray[np.int64]],
    context_length: int,
    manifest: T4Manifest,
    read_image: Callable[[str], bytes],
    cache_path: pathlib.Path,
    checkpoint_pin: str,
    preprocess: str,
) -> dict[str, Any]:
    """Scores an encoder on sealed T4 with the Paiss 9-way caption swap.

    Args:
        towers: Loaded dual encoder.
        token_counts: Returns token count with special tokens per caption.
        context_length: Encoder text context length.
        manifest: Sealed T4 manifest.
        read_image: Returns raw image bytes for an image SHA-256.
        cache_path: Embedding cache path for T4 images.
        checkpoint_pin: Unique identifier of the checkpoint.
        preprocess: Preprocessing identifier.

    Returns:
        JSON-ready dict with top-1, Wilson CI, predictions and truncation.
    """
    texts = tuple(item.caption for item in manifest.items)
    counts = tuple(item.count for item in manifest.items)
    grid = [
        countbench.candidate_captions(text, count)
        for text, count in zip(texts, counts, strict=True)
    ]
    unique = list(dict.fromkeys(text for row in grid for text in row))
    position = {text: idx for idx, text in enumerate(unique)}
    index = np.array([[position[text] for text in row] for row in grid])
    identity = tuple(item.image_sha256 for item in manifest.items)
    key = phase5_run.embedding_key(T4_SET, identity, checkpoint_pin, preprocess)

    def images() -> Iterator[Image.Image]:
        for item in manifest.items:
            yield p4.decode_rgb(read_image(item.image_sha256))

    image_x = phase5_run.cached_images(
        towers,
        images,
        count=len(manifest.items),
        path=cache_path,
        key=key,
    )
    text_x = _arrays.unit_rows(
        np.asarray(towers.embed_texts(unique), dtype=np.float64)
    )
    tokens = token_counts(unique)
    metrics = pm.t2_metrics(
        image_x, text_x[index], counts, tokens[index], context_length
    )
    return {
        "top1": metrics.top1,
        "correct": metrics.correct,
        "items": metrics.items,
        "wilson_low": metrics.wilson_low,
        "wilson_high": metrics.wilson_high,
        "predictions": metrics.predictions.tolist(),
        "truncated_items": metrics.truncated_items,
        "truncated_captions": metrics.truncated_captions,
        "top1_untruncated": metrics.top1_untruncated,
        "context_length": context_length,
        "candidates": len(unique),
        "manifest_sha256": manifest.sha256,
    }
