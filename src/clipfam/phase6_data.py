"""Phase 6B CASP leakage-closed data builders, composites and uniform sampler.

Constructs the E6-closed (Phase 5 E plus sealed T4) and D-closed Phase 6B
training and dev data sources:
  - 24 diverse natural-style count caption templates plus readout templates.
  - TallyQA train (`HuggingFaceM4/the_cauldron`) parser and D_nat/train split.
  - Verified COCO 2017 human natural count captions and grounded bbox centers.
  - On-the-fly clean multi-instance count composites with exact centers.
  - Normalized Gaussian spatial density maps whose spatial sum equals N.
  - Strictly uniform N = 2..10 balanced multi-source batch sampler.
"""

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import math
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
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_registry as p5_reg
from clipfam import phase6_t4 as t4
from clipfam.analysis import phase5_metrics as pm

CAULDRON_REPO = "HuggingFaceM4/the_cauldron"
CAULDRON_REVISION = "847a98a779b1652d65111daf20c972dfcd333605"
CAULDRON_TALLYQA_SHARDS: tuple[str, ...] = (
    "tallyqa/train-00000-of-00009-e0b7d3ce56af002d.parquet",
    "tallyqa/train-00001-of-00009-55b2e0d778642a36.parquet",
    "tallyqa/train-00002-of-00009-bf24d9812115ab99.parquet",
    "tallyqa/train-00003-of-00009-e3ffffa22676988c.parquet",
    "tallyqa/train-00004-of-00009-a2d7d206353e9fc5.parquet",
    "tallyqa/train-00005-of-00009-0c0c59b0a0d43ef3.parquet",
    "tallyqa/train-00006-of-00009-199312763e99f258.parquet",
    "tallyqa/train-00007-of-00009-f53c8b592332cdbc.parquet",
    "tallyqa/train-00008-of-00009-984ced66203554f5.parquet",
)
"""Pinned TallyQA train parquet shards inside `HuggingFaceM4/the_cauldron`."""

NATURAL_TEMPLATES: tuple[str, ...] = (
    pm.READOUT_TEMPLATE,
    "{n} {plural}.",
    "there are {n} {plural} in the picture.",
    "an image with {n} {plural}.",
    "a photograph showing {n} {plural}.",
    "you can see {n} {plural} in this photo.",
    "there are {n} {plural} clearly visible here.",
    "a scene containing {n} {plural}.",
    "this picture features {n} {plural}.",
    "a view of {n} {plural} together.",
    "a group of {n} {plural} can be seen.",
    "here are {n} {plural} in the frame.",
    "a snapshot showing {n} {plural}.",
    "a clear view of {n} {plural}.",
    "{n} {plural} are visible in this image.",
    "a photo capturing {n} {plural}.",
    "in this photograph there are {n} {plural}.",
    "the image depicts {n} {plural}.",
    "looking at {n} {plural} in the scene.",
    "a picture showing a total of {n} {plural}.",
    "there are exactly {n} {plural} shown.",
    "this photograph contains {n} {plural}.",
    "{n} {plural} appear in this picture.",
    "a close view of {n} {plural}.",
)
"""24 distinct natural-English counting templates (N = two..ten)."""

_WORD_TO_COUNT: dict[str, int] = {
    captions.number_word(n): n for n in countbench.COUNTBENCH_COUNTS
}
_ANY_NUMBER = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
    re.IGNORECASE,
)
_HOW_MANY_PREFIX = re.compile(r"^how many\b", re.IGNORECASE)


def natural_count_captions(
    category: str, count: int, template_index: int
) -> tuple[str, ...]:
    """Builds 9 number-swapped captions for a COCO category and template.

    Args:
        category: COCO category name (key in `phase5_registry.PLURALS`).
        count: Ground-truth count in 2..10.
        template_index: Index into `NATURAL_TEMPLATES`.

    Returns:
        Tuple of 9 distinct captions ordered N = 2..10.

    Raises:
        ValueError: `count` outside 2..10 or unknown template index.
    """
    if count not in countbench.COUNTBENCH_COUNTS:
        raise ValueError(f"count must be in 2..10, got {count}")
    if not 0 <= template_index < len(NATURAL_TEMPLATES):
        raise ValueError(f"template_index out of range: {template_index}")
    plural = p5_reg.PLURALS[category]
    template = NATURAL_TEMPLATES[template_index]
    return tuple(
        template.format(n=captions.number_word(n), plural=plural)
        for n in countbench.COUNTBENCH_COUNTS
    )


def parse_cauldron_qa(user: str, assistant: str) -> tuple[str, int] | None:
    """Parses one `the_cauldron` TallyQA turn into `(question, count)`.

    Args:
        user: Raw user turn (may include trailing instruction lines).
        assistant: Raw assistant turn (e.g. `"2."` or `"10"`).

    Returns:
        `(question, count)` with `count` in 2..10, or None if unusable.
    """
    lines = [line.strip() for line in user.strip().splitlines() if line.strip()]
    if not lines:
        return None
    question = lines[0]
    if _HOW_MANY_PREFIX.match(question) is None:
        return None
    ans_clean = assistant.strip().rstrip(".! ")
    if not ans_clean.isdigit():
        return None
    count = int(ans_clean)
    if count not in countbench.COUNTBENCH_COUNTS:
        return None
    return question, count


def extract_coco_natural_caption(
    caption: str,
) -> tuple[int, tuple[str, ...]] | None:
    """Extracts a verified single-number count caption and its 9 swaps.

    Args:
        caption: Raw human caption (e.g. from COCO `captions_train2017.json`).

    Returns:
        `(count, candidate_9_captions)` if `caption` contains exactly one
        spelled number word in `two..ten` and no digits or other numbers,
        else None.
    """
    cleaned = " ".join(caption.strip().split())
    if not cleaned:
        return None
    matches = _ANY_NUMBER.findall(cleaned)
    if len(matches) != 1:
        return None
    token = matches[0].lower()
    count = _WORD_TO_COUNT.get(token)
    if count is None:
        return None
    try:
        candidates = countbench.candidate_captions(cleaned, count)
    except ValueError:
        return None
    if len(set(candidates)) != len(countbench.COUNTBENCH_COUNTS):
        return None
    if candidates[count - 2] != cleaned:
        return None
    return count, candidates


def gaussian_density_map(
    centers: Sequence[tuple[float, float]],
    *,
    grid: tuple[int, int],
    sigma: float = 1.0,
) -> npt.NDArray[np.float32]:
    """Builds a non-negative 2D Gaussian density target summing to N.

    Each object center `(cx, cy)` in `[0, 1]^2` adds a unit-mass 2D isotropic
    Gaussian over the `(rows, cols)` ViT patch grid so the spatial integral
    strictly equals `len(centers)`.

    Args:
        centers: Normalized `(cx, cy)` object centers in `[0, 1]^2`.
        grid: Patch grid `(rows, cols)`.
        sigma: Gaussian standard deviation in patch units.

    Returns:
        Float32 array of shape `(rows, cols)` summing to `len(centers)`.
    """
    rows, cols = grid
    out = np.zeros((rows, cols), dtype=np.float64)
    if not centers:
        return out.astype(np.float32)
    yy, xx = np.meshgrid(
        np.arange(rows, dtype=np.float64),
        np.arange(cols, dtype=np.float64),
        indexing="ij",
    )
    denom = 2.0 * (sigma**2)
    for cx, cy in centers:
        px = float(np.clip(cx, 0.0, 1.0)) * max(1, cols - 1)
        py = float(np.clip(cy, 0.0, 1.0)) * max(1, rows - 1)
        blob = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / denom)
        mass = float(blob.sum())
        if mass > 0.0:
            out += blob / mass
    return out.astype(np.float32)


def _grid_dims(count: int, rng: np.random.Generator) -> tuple[int, int]:
    choices: dict[int, tuple[tuple[int, int], ...]] = {
        2: ((1, 2), (2, 1)),
        3: ((1, 3), (2, 2)),
        4: ((2, 2),),
        5: ((2, 3), (3, 2)),
        6: ((2, 3), (3, 2)),
        7: ((3, 3),),
        8: ((3, 3),),
        9: ((3, 3),),
        10: ((3, 4), (4, 3)),
    }
    options = choices[count]
    return options[int(rng.integers(len(options)))]


def render_composite(
    crops: Sequence[Image.Image],
    *,
    count: int,
    canvas_size: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, tuple[tuple[float, float], ...]]:
    """Renders a clean non-overlapping composite of `count` object crops.

    Args:
        crops: One or more RGB foreground crops of the target category.
        count: Exact number of instances to place (2..10).
        canvas_size: Square output image side length in pixels.
        rng: NumPy random generator for deterministic layout.

    Returns:
        `(composite_image, normalized_centers)` where each center `(cx, cy)`
        is in `(0, 1)^2`.

    Raises:
        ValueError: `crops` is empty or `count` is outside 2..10.
    """
    if not crops:
        raise ValueError("crops must be non-empty")
    if count not in countbench.COUNTBENCH_COUNTS:
        raise ValueError(f"count must be in 2..10, got {count}")
    rows, cols = _grid_dims(count, rng)
    # Soft natural neutral/pastel background avoiding pure black/white bias.
    bg_a = rng.integers(150, 235, size=3, dtype=np.int32)
    bg_b = np.clip(bg_a + rng.integers(-25, 26, size=3), 120, 245)
    t = np.linspace(0.0, 1.0, canvas_size, dtype=np.float32)[:, None, None]
    grad = ((1.0 - t) * bg_a + t * bg_b).astype(np.uint8)
    canvas_arr = np.broadcast_to(grad, (canvas_size, canvas_size, 3)).copy()
    canvas = Image.fromarray(canvas_arr, mode="RGB")

    cell_w = canvas_size / cols
    cell_h = canvas_size / rows
    all_cells = [(r, c) for r in range(rows) for c in range(cols)]
    picked_idx = rng.choice(len(all_cells), size=count, replace=False)
    centers: list[tuple[float, float]] = []

    for idx in picked_idx:
        row, col = all_cells[int(idx)]
        crop = crops[int(rng.integers(len(crops)))].convert("RGB")
        if bool(rng.integers(2)):
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        scale_frac = float(rng.uniform(0.62, 0.80))
        max_w = max(8, int(cell_w * scale_frac))
        max_h = max(8, int(cell_h * scale_frac))
        ratio = min(max_w / max(1, crop.width), max_h / max(1, crop.height))
        new_w = max(8, round(crop.width * ratio))
        new_h = max(8, round(crop.height * ratio))
        resized = crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
        x_lo = math.floor(col * cell_w) + 2
        y_lo = math.floor(row * cell_h) + 2
        x_hi = max(x_lo, math.floor((col + 1) * cell_w) - new_w - 2)
        y_hi = max(y_lo, math.floor((row + 1) * cell_h) - new_h - 2)
        x0 = int(rng.integers(x_lo, x_hi + 1)) if x_hi > x_lo else x_lo
        y0 = int(rng.integers(y_lo, y_hi + 1)) if y_hi > y_lo else y_lo
        canvas.paste(resized, (x0, y0))
        centers.append(
            ((x0 + new_w / 2.0) / canvas_size, (y0 + new_h / 2.0) / canvas_size)
        )
    return canvas, tuple(centers)


def index_from_hashes(
    hashes: Mapping[str, int],
) -> near_index.NearIndex[str]:
    """Builds a `NearIndex` from a label-to-dhash mapping."""
    idx: near_index.NearIndex[str] = near_index.NearIndex()
    for label, dhash in hashes.items():
        idx.add(dhash, label)
    return idx


def build_e6_index(
    *,
    phase5_cache_dir: pathlib.Path,
    phase6_cache_dir: pathlib.Path,
    base_hashes: Mapping[str, int],
) -> near_index.NearIndex[str]:
    """Builds the full E6 exclusion `NearIndex` (Phase 5 E plus sealed T4).

    Args:
        phase5_cache_dir: Directory with Phase 5 `dhash-*.json` caches.
        phase6_cache_dir: Directory holding `dhash-t4.json`.
        base_hashes: Hashes from Phase 4 manifests (`coco-fresh`, `T3`).

    Returns:
        Populated `NearIndex` covering all E6 images.

    Raises:
        IntegrityError: Any required hash cache (including `dhash-t4.json`) is
            missing.
    """
    combined: dict[str, int] = dict(base_hashes)
    required = (
        (phase5_cache_dir / "dhash-imagenet.json", "imagenet-val"),
        (phase5_cache_dir / "dhash-flickr30k.json", "flickr30k-1k"),
        (phase5_cache_dir / "dhash-countbench.json", "T2"),
        (phase6_cache_dir / "dhash-t4.json", "T4"),
    )
    for path, label in required:
        if not path.is_file():
            raise p4.IntegrityError(f"Missing E6 hash cache {path}")
        raw = json.loads(phase4_run._read(path))
        for key, value in raw["hashes"].items():
            combined[f"{label}:{key}"] = int(str(value), 16)
    return index_from_hashes(combined)


@dataclasses.dataclass(frozen=True)
class RawNaturalRecord:
    """One raw natural-caption counting item before E6/D split."""

    image_bytes: bytes
    count: int
    caption: str
    source: str


@dataclasses.dataclass(frozen=True)
class NaturalItem:
    """One E6-closed natural-caption counting item with dhash metadata."""

    key: str
    image_sha256: str
    dhash: int
    count: int
    caption: str
    candidates: tuple[str, ...]
    source: str
    image_bytes: bytes


def split_natural_dev_and_train(
    records: Iterable[RawNaturalRecord],
    *,
    e6_index: near_index.NearIndex[str],
    extra_dev_index: near_index.NearIndex[str],
    dev_per_count: int = 50,
) -> tuple[tuple[NaturalItem, ...], tuple[NaturalItem, ...]]:
    """Filters records through E6 and splits into balanced `D_nat` and train.

    All training items are strictly closed at `dhash <= 4` against `e6_index`,
    `extra_dev_index` (Phase 5 `D` and `D_ret`), and every selected `D_nat`
    item.

    Args:
        records: Stream of raw natural-caption records.
        e6_index: E6 exclusion `NearIndex`.
        extra_dev_index: Existing dev sets (`D`, `D_ret`) `NearIndex`.
        dev_per_count: Exact items allocated per N = 2..10 into `D_nat`.

    Returns:
        `(d_nat_items, train_items)` tuples.

    Raises:
        ValueError: Fewer than `dev_per_count` clean items exist for some N.
    """
    by_count: dict[int, list[tuple[str, NaturalItem]]] = {
        n: [] for n in countbench.COUNTBENCH_COUNTS
    }
    excluded_shas: set[str] = set()
    clean_hashes: dict[str, int] = {}

    for rec_idx, rec in enumerate(records):
        if rec.count not in countbench.COUNTBENCH_COUNTS:
            continue
        sha = hashlib.sha256(rec.image_bytes).hexdigest()
        if sha in excluded_shas:
            continue
        if sha not in clean_hashes:
            try:
                dhash = p4.difference_hash(p4.decode_rgb(rec.image_bytes))
            except p4.DecodeError:
                excluded_shas.add(sha)
                continue
            if e6_index.near(dhash) or extra_dev_index.near(dhash):
                excluded_shas.add(sha)
                continue
            clean_hashes[sha] = dhash
        dhash = clean_hashes[sha]
        try:
            cands = countbench.candidate_captions(rec.caption, rec.count)
        except ValueError:
            continue
        if len(set(cands)) != len(countbench.COUNTBENCH_COUNTS):
            continue
        order = hashlib.sha256(f"{sha}:{rec.caption}".encode()).hexdigest()
        item = NaturalItem(
            key=f"{rec.source}:{sha[:16]}:{rec_idx}",
            image_sha256=sha,
            dhash=dhash,
            count=rec.count,
            caption=rec.caption,
            candidates=cands,
            source=rec.source,
            image_bytes=rec.image_bytes,
        )
        by_count[rec.count].append((order, item))

    d_nat: list[NaturalItem] = []
    d_nat_index: near_index.NearIndex[str] = near_index.NearIndex()
    used_dev_shas: set[str] = set()

    for count in reversed(countbench.COUNTBENCH_COUNTS):
        bucket = sorted(by_count[count], key=lambda pair: pair[0])
        kept = 0
        for _, item in bucket:
            if item.image_sha256 in used_dev_shas or d_nat_index.near(
                item.dhash
            ):
                continue
            used_dev_shas.add(item.image_sha256)
            d_nat_index.add(item.dhash, item.image_sha256)
            d_nat.append(item)
            kept += 1
            if kept == dev_per_count:
                break
        if kept < dev_per_count:
            raise ValueError(
                f"D_nat count {count} met only {kept} of quota {dev_per_count}"
            )

    train: list[NaturalItem] = []
    for count in countbench.COUNTBENCH_COUNTS:
        for _, item in sorted(by_count[count], key=lambda pair: pair[0]):
            if item.image_sha256 in used_dev_shas or d_nat_index.near(
                item.dhash
            ):
                continue
            train.append(item)

    d_nat.sort(key=lambda it: (it.count, it.image_sha256, it.key))
    return tuple(d_nat), tuple(train)


def iter_cauldron_tallyqa(
    paths: Sequence[pathlib.Path],
) -> Iterator[RawNaturalRecord]:
    """Streams parsed `the_cauldron` TallyQA records from parquet shards.

    Args:
        paths: Local parquet shard paths.

    Yields:
        RawNaturalRecord for every convertible question with answer in 2..10.
    """
    for path in paths:
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(
                batch_size=64, columns=["images", "texts"]
            ):
                imgs_col = batch.column("images").to_pylist()
                txts_col = batch.column("texts").to_pylist()
                for img_list, txt_list in zip(imgs_col, txts_col, strict=True):
                    if not img_list:
                        continue
                    first = img_list[0]
                    raw = (
                        first.get("bytes") if isinstance(first, dict) else None
                    )
                    if not isinstance(raw, bytes):
                        continue
                    for turn in txt_list or ():
                        parsed = parse_cauldron_qa(
                            str(turn.get("user", "")),
                            str(turn.get("assistant", "")),
                        )
                        if parsed is None:
                            continue
                        question, count = parsed
                        caption = t4.question_to_caption(question, count)
                        if caption is None:
                            continue
                        yield RawNaturalRecord(
                            image_bytes=raw,
                            count=count,
                            caption=caption,
                            source="tallyqa",
                        )


@dataclasses.dataclass(frozen=True)
class SampledSlot:
    """One sampled slot drawn by `UniformCountSampler`."""

    source: str
    count: int
    item_id: str


class UniformCountSampler:
    """Draws strictly uniform N = 2..10 batches across multiple count sources.

    Every call to `draw()` emits exactly `per_count` items for each N in 2..10
    (total `9 * per_count`), eliminating prior collapse at N = 9 and N = 10.
    """

    def __init__(
        self,
        pools: Mapping[str, Mapping[int, Sequence[str]]],
        *,
        source_weights: Mapping[str, float],
        per_count: int = 6,
        seed: int = 0,
    ) -> None:
        """Initializes the uniform multi-source sampler.

        Args:
            pools: Mapping `source -> {count -> sequence of item IDs}`.
            source_weights: Non-negative sampling weight per source.
            per_count: Exact items sampled per count N = 2..10 per step.
            seed: Seed for the internal NumPy Generator.

        Raises:
            ValueError: Any count N in 2..10 has zero available items across
                all weighted sources.
        """
        self._pools = {
            src: {n: tuple(items) for n, items in by_n.items() if items}
            for src, by_n in pools.items()
            if source_weights.get(src, 0.0) > 0.0
        }
        self._weights = dict(source_weights)
        self._per_count = per_count
        self._rng = np.random.default_rng(seed)
        self._sources_by_n: dict[
            int, tuple[tuple[str, ...], npt.NDArray[Any]]
        ] = {}
        for count in countbench.COUNTBENCH_COUNTS:
            avail = [
                src
                for src, by_n in self._pools.items()
                if count in by_n and len(by_n[count]) > 0
            ]
            if not avail:
                raise ValueError(
                    f"UniformCountSampler has no items for count N={count}"
                )
            raw_w = np.array(
                [self._weights[src] for src in avail], dtype=np.float64
            )
            self._sources_by_n[count] = (tuple(avail), raw_w / raw_w.sum())

    def draw(self) -> tuple[SampledSlot, ...]:
        """Draws one balanced batch (`9 * per_count` slots, uniform over N)."""
        slots: list[SampledSlot] = []
        for count in countbench.COUNTBENCH_COUNTS:
            avail, probs = self._sources_by_n[count]
            chosen_sources = self._rng.choice(
                len(avail), size=self._per_count, p=probs
            )
            for s_idx in chosen_sources:
                src = avail[int(s_idx)]
                bucket = self._pools[src][count]
                item_id = bucket[int(self._rng.integers(len(bucket)))]
                slots.append(
                    SampledSlot(source=src, count=count, item_id=item_id)
                )
        order = self._rng.permutation(len(slots))
        return tuple(slots[int(i)] for i in order)
