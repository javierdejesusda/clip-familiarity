"""Phase 6B CASP runner and Stage 6C confirmatory evaluator.

Executable via `python -m clipfam.phase6_train_run` with four resumable stages:
  - `prepare`: Builds E6-closed and D-closed Phase 6B training and dev data
    (`D_ret` 1k CC3M, CC3M replay pool, `D_nat` and natural train from
    `the_cauldron` TallyQA plus verified COCO natural captions, COCO grounded
    bbox cells, and single-instance crop pool).
  - `teacher-cache`: Precomputes frozen-teacher unit fp16 replay embeddings
    `(f_0, g_0)` and frozen base Dev Suite metrics.
  - `train`: Runs CASP gradient-cached training (`attn_pool` + LoRA +
    training-only `SpatialDensityHead`), Dev Suite checkpoints, and decoupled
    WiSE-FT `(alpha_vis, alpha_text)` sweep strictly on `(D_nat, D_b, D_ret)`.
  - `eval-confirmatory`: Evaluates the locked pure dual encoder (zero extra
    inference heads) on T1, T2, T3 (including 5 unseen transfer categories),
    sealed T4, 50k ImageNet-1k and Flickr30k 1k guards against frozen base,
    linear probe, `C**_frozen` and Paiss et al. (2023).
"""

import argparse
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set
import dataclasses
import gc
import hashlib
import io
import json
import logging
import math
import pathlib
import time
from typing import Any
from typing import cast
import zipfile

from huggingface_hub import hf_hub_download
import numpy as np
import numpy.typing as npt
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

from clipfam import countbench
from clipfam import models
from clipfam import near_index
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_guards as guards
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_replay as p5_replay
from clipfam import phase5_run
from clipfam import phase5_s2
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_audit_run as audit6
from clipfam import phase6_casp as casp
from clipfam import phase6_data as data6
from clipfam import phase6_registry as reg6
from clipfam import phase6_t4 as t4
from clipfam.analysis import _arrays
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm
from clipfam.analysis import phase5_step_b_decision as dec_b

_LOG = logging.getLogger(__name__)

PHASE6_DIR = pathlib.Path("results/phase6-casp")
PHASE6_DATA_DIR = pathlib.Path("data/phase6")
PHASE6_CACHE_DIR = pathlib.Path("cache/phase6")
DEFAULT_D_RET_SIZE = 1_000
DEFAULT_REPLAY_SIZE = 200_000
DEFAULT_DEV_PER_COUNT = 50
DEFAULT_MAX_CROPS = 200
DEFAULT_ALPHA_VIS_GRID: tuple[float, ...] = (
    0.0,
    0.2,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)
DEFAULT_ALPHA_TEXT_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
_D_RET_SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("caption", pa.string()),
        ("image", pa.binary()),
        ("dhash", pa.string()),
    ]
)
_MIN_CROP_SIDE = 32.0
_MIN_CROP_AREA_FRAC = 0.02
_MAX_CROP_ASPECT = 3.5
_MIN_SINGLE_CROPS = 20
_LEVEL = 0.05


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(phase4_run._read(path))
    return loaded


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclasses.dataclass(frozen=True)
class GroundedCell:
    """One E6/D-closed COCO counting cell with normalized bbox centers."""

    image_id: int
    category: str
    count: int
    centers: tuple[tuple[float, float], ...]

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-ready representation."""
        return {
            "image_id": self.image_id,
            "category": self.category,
            "count": self.count,
            "centers": [[c[0], c[1]] for c in self.centers],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GroundedCell":
        """Reconstructs a GroundedCell from JSON."""
        return cls(
            image_id=int(raw["image_id"]),
            category=str(raw["category"]),
            count=int(raw["count"]),
            centers=tuple((float(c[0]), float(c[1])) for c in raw["centers"]),
        )


@dataclasses.dataclass(frozen=True)
class CropBox:
    """One clean foreground object bbox for composite generation."""

    image_id: int
    category: str
    bbox: tuple[float, float, float, float]


def _good_crop_box(
    bbox: Sequence[float], width: float, height: float
) -> tuple[float, float, float, float] | None:
    x, y, w, h = (
        float(bbox[0]),
        float(bbox[1]),
        float(bbox[2]),
        float(bbox[3]),
    )
    if w < _MIN_CROP_SIDE or h < _MIN_CROP_SIDE or width <= 0 or height <= 0:
        return None
    area_frac = (w * h) / (width * height)
    if area_frac < _MIN_CROP_AREA_FRAC:
        return None
    aspect = max(w / h, h / w)
    if aspect > _MAX_CROP_ASPECT:
        return None
    return (x, y, w, h)


def extract_coco_grounded_and_crops(
    instances: Mapping[str, Mapping[str, Any]],
    *,
    allowed_image_ids: Set[int],
    categories: Set[str] | None = None,
    max_crops_per_category: int = DEFAULT_MAX_CROPS,
) -> tuple[tuple[GroundedCell, ...], dict[str, tuple[CropBox, ...]]]:
    """Extracts grounded COCO counting cells and clean object crop boxes.

    Args:
        instances: Parsed COCO instances from `phase5_devsplit.read_instances`.
        allowed_image_ids: COCO image IDs surviving E6 and full D closures.
        categories: Optional allowlist of category names (defaults to
            `phase5_registry.PLURALS` keys).
        max_crops_per_category: Maximum crops retained per category.

    Returns:
        `(grounded_cells, crops_by_category)` where every cell has exact
        normalized `(cx, cy)` bbox centers in `[0, 1]^2`.
    """
    allowed_cats = (
        frozenset(categories)
        if categories is not None
        else frozenset(p5_reg.PLURALS.keys())
    ) - frozenset(dec_b.TRANSFER_CATEGORIES)
    cells: list[GroundedCell] = []
    single_crops: dict[str, list[tuple[str, CropBox]]] = defaultdict(list)
    fallback_crops: dict[str, list[tuple[str, CropBox]]] = defaultdict(list)

    for table in instances.values():
        cat_names = {int(c["id"]): str(c["name"]) for c in table["categories"]}
        img_dims = {
            int(im["id"]): (float(im["width"]), float(im["height"]))
            for im in table["images"]
            if int(im["id"]) in allowed_image_ids
        }
        boxes: dict[
            tuple[int, str], list[tuple[float, float, float, float]]
        ] = defaultdict(list)
        crowded: set[tuple[int, str]] = set()
        for ann in table["annotations"]:
            image_id = int(ann["image_id"])
            if image_id not in img_dims:
                continue
            cat = cat_names.get(int(ann["category_id"]), "")
            if cat not in allowed_cats:
                continue
            key = (image_id, cat)
            if ann.get("iscrowd"):
                crowded.add(key)
                continue
            raw_box = ann["bbox"]
            boxes[key].append(
                (
                    float(raw_box[0]),
                    float(raw_box[1]),
                    float(raw_box[2]),
                    float(raw_box[3]),
                )
            )
        for (image_id, cat), cat_boxes in sorted(boxes.items()):
            if (image_id, cat) in crowded:
                continue
            img_w, img_h = img_dims[image_id]
            if img_w <= 0.0 or img_h <= 0.0:
                continue
            count = len(cat_boxes)
            if count in countbench.COUNTBENCH_COUNTS:
                centers = tuple(
                    (
                        float(np.clip((x + w / 2.0) / img_w, 0.0, 1.0)),
                        float(np.clip((y + h / 2.0) / img_h, 0.0, 1.0)),
                    )
                    for x, y, w, h in cat_boxes
                )
                cells.append(
                    GroundedCell(
                        image_id=image_id,
                        category=cat,
                        count=count,
                        centers=centers,
                    )
                )
            if count == 1:
                good = _good_crop_box(cat_boxes[0], img_w, img_h)
                if good is not None:
                    order = hashlib.sha256(
                        f"{image_id}:{cat}".encode()
                    ).hexdigest()
                    single_crops[cat].append(
                        (order, CropBox(image_id, cat, good))
                    )
            elif 2 <= count <= 4:
                for b_idx, box in enumerate(cat_boxes):
                    good = _good_crop_box(box, img_w, img_h)
                    if good is not None:
                        order = hashlib.sha256(
                            f"{image_id}:{cat}:{b_idx}".encode()
                        ).hexdigest()
                        fallback_crops[cat].append(
                            (order, CropBox(image_id, cat, good))
                        )

    crops_out: dict[str, tuple[CropBox, ...]] = {}
    for cat in sorted(allowed_cats):
        picked = [
            box
            for _, box in sorted(single_crops[cat], key=lambda pair: pair[0])
        ]
        if len(picked) < _MIN_SINGLE_CROPS and fallback_crops[cat]:
            extra = [
                box
                for _, box in sorted(
                    fallback_crops[cat], key=lambda pair: pair[0]
                )
            ]
            picked.extend(extra)
        if picked:
            crops_out[cat] = tuple(picked[:max_crops_per_category])
    cells.sort(key=lambda c: (c.category, c.count, c.image_id))
    return tuple(cells), crops_out


def extract_needed_coco_images(
    image_ids: Set[int],
    instances: Mapping[str, Mapping[str, Any]],
    coco_dir: pathlib.Path,
    *,
    zips_by_split: Mapping[str, pathlib.Path] | None = None,
) -> int:
    """Extracts any missing COCO JPEG files in `image_ids` into `coco_dir`.

    Args:
        image_ids: Target COCO image IDs needed locally.
        instances: Parsed COCO instances mapping split -> table.
        coco_dir: Destination directory (`<image_id>.jpg`).
        zips_by_split: Optional pre-fetched `{split: zip_path}` map; fetches
            pinned COCO image zips via `phase5_data.DEFAULT_SOURCES` if None.

    Returns:
        Number of newly extracted image files.
    """
    coco_dir.mkdir(parents=True, exist_ok=True)
    missing = {
        img_id
        for img_id in image_ids
        if not (coco_dir / f"{img_id}.jpg").is_file()
    }
    if not missing:
        return 0
    extracted = 0
    for split, table in instances.items():
        wanted = {
            f"{split}/{im['file_name']}": int(im["id"])
            for im in table.get("images", ())
            if int(im["id"]) in missing
        }
        if not wanted:
            continue
        if zips_by_split is not None:
            zip_path = zips_by_split[split]
        else:
            zip_path = phase5_data.DEFAULT_SOURCES.fetch(p4.COCO_ZIPS[split])
        _LOG.info(
            "Extracting %d COCO %s images from %s...",
            len(wanted),
            split,
            zip_path.name,
        )
        with zipfile.ZipFile(zip_path) as archive:
            for member, img_id in wanted.items():
                phase4_run._write_bytes(
                    coco_dir / f"{img_id}.jpg", archive.read(member)
                )
                extracted += 1
    return extracted


def iter_coco_natural_captions(
    annotations_zip: pathlib.Path,
    *,
    allowed_image_ids: Set[int],
    read_coco: Callable[[int], bytes],
) -> Iterator[data6.RawNaturalRecord]:
    """Streams verified single-number COCO human captions for allowed images.

    Args:
        annotations_zip: Path to `annotations_trainval2017.zip`.
        allowed_image_ids: COCO image IDs passing E6 and D closures.
        read_coco: Returns encoded JPEG bytes for a COCO image ID.

    Yields:
        RawNaturalRecord for every unique verified count caption.
    """
    seen_pairs: set[tuple[int, str]] = set()
    by_image: dict[int, list[tuple[int, str]]] = defaultdict(list)
    with zipfile.ZipFile(annotations_zip) as archive:
        names = set(archive.namelist())
        for member in (
            "annotations/captions_train2017.json",
            "annotations/captions_val2017.json",
        ):
            if member not in names:
                continue
            table = json.loads(archive.read(member))
            for ann in table.get("annotations", ()):
                image_id = int(ann["image_id"])
                if image_id not in allowed_image_ids:
                    continue
                parsed = data6.extract_coco_natural_caption(
                    str(ann.get("caption", ""))
                )
                if parsed is None:
                    continue
                count, cands = parsed
                cleaned = cands[count - 2]
                pair = (image_id, cleaned)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                by_image[image_id].append((count, cleaned))

    for image_id in sorted(by_image):
        try:
            blob = read_coco(image_id)
        except OSError:
            continue
        for count, caption in by_image[image_id]:
            yield data6.RawNaturalRecord(
                image_bytes=blob,
                count=count,
                caption=caption,
                source="coco_caption",
            )


def transfer_caption_matcher() -> Callable[[str], bool]:
    """Returns a predicate matching the 5 unseen T3 transfer categories."""
    return p5_replay.caption_matcher(
        dec_b.TRANSFER_CATEGORIES, plurals=p5_reg.T3_PLURALS
    )


def filter_items_by_index(
    items: Sequence[data6.NaturalItem],
    exclude_index: near_index.NearIndex[str],
) -> tuple[data6.NaturalItem, ...]:
    """Drops `NaturalItem` entries within dhash distance of `exclude_index`."""
    return tuple(it for it in items if not exclude_index.near(it.dhash))


@dataclasses.dataclass(frozen=True)
class ReplayBuildSummary:
    """Counts recorded when building E6/D-closed `D_ret` and CC3M replay."""

    d_ret_count: int
    replay_count: int
    shards_read: tuple[str, ...]
    e6_removed: int
    dev_removed: int
    decode_failures: int
    caption_removed: int = 0


def load_d_ret(
    path: pathlib.Path,
) -> tuple[tuple[p5_replay.Sample, ...], dict[str, int]]:
    """Loads `D_ret` samples and their difference hashes from parquet."""
    table = pq.read_table(path)
    samples: list[p5_replay.Sample] = []
    hashes: dict[str, int] = {}
    for row in table.to_pylist():
        key = str(row["key"])
        samples.append(
            p5_replay.Sample(key, bytes(row["image"]), str(row["caption"]))
        )
        hashes[f"D_ret:{key}"] = int(str(row["dhash"]), 16)
    return tuple(samples), hashes


def build_phase6_replay_and_d_ret(
    *,
    shard_names: Sequence[str],
    open_shard: p5_replay.ShardOpener,
    e6_index: near_index.NearIndex[str],
    dev_index: near_index.NearIndex[str],
    out_dir: pathlib.Path,
    d_ret_size: int = DEFAULT_D_RET_SIZE,
    replay_size: int = DEFAULT_REPLAY_SIZE,
    exclude_replay_caption: Callable[[str], bool] | None = None,
) -> ReplayBuildSummary:
    """Builds E6/D-closed `D_ret` and CC3M replay pool from pinned shards.

    First collects `d_ret_size` distinct near-deduplicated samples into
    `<out_dir>/d_ret.parquet`, then collects `replay_size` additional samples
    strictly closed against `e6_index`, `dev_index`, and `D_ret` (and
    optionally filtered by `exclude_replay_caption`) into `<out_dir>/replay/`
    using the exact `phase5_step_b_run.ReplayPool` layout.
    """
    d_ret_path = out_dir / "d_ret.parquet"
    replay_dir = out_dir / "replay"
    audit_path = replay_dir / p5_replay.AUDIT_FILE
    if d_ret_path.is_file() and audit_path.is_file():
        d_ret_existing, _ = load_d_ret(d_ret_path)
        audit_existing = _read_json(audit_path)
        if (
            len(d_ret_existing) == d_ret_size
            and int(audit_existing.get("kept", 0)) == replay_size
        ):
            _LOG.info(
                "Keeping existing Phase 6B D_ret and replay at %s", out_dir
            )
            return ReplayBuildSummary(
                d_ret_count=len(d_ret_existing),
                replay_count=int(audit_existing["kept"]),
                shards_read=tuple(audit_existing["shards_read"]),
                e6_removed=int(audit_existing.get("e6_removed", 0)),
                dev_removed=int(audit_existing.get("dev_removed", 0)),
                decode_failures=int(audit_existing.get("decode_failures", 0)),
                caption_removed=int(audit_existing.get("caption_removed", 0)),
            )

    d_ret_samples: list[p5_replay.Sample] = []
    d_ret_dhashes: list[str] = []
    d_ret_index: near_index.NearIndex[str] = near_index.NearIndex()
    shards_read: list[str] = []
    replay_kept_total = 0
    e6_removed = 0
    dev_removed = 0
    decode_failures = 0
    caption_removed = 0

    for shard in shard_names:
        if (
            len(d_ret_samples) >= d_ret_size
            and replay_kept_total >= replay_size
        ):
            break
        shard_replay: list[p5_replay.Sample] = []
        with open_shard(shard) as stream:
            for sample in p5_replay.read_shard(stream):
                if (
                    len(d_ret_samples) >= d_ret_size
                    and replay_kept_total + len(shard_replay) >= replay_size
                ):
                    break
                try:
                    dhash = p4.difference_hash(p4.decode_rgb(sample.image))
                except p4.DecodeError:
                    decode_failures += 1
                    continue
                if e6_index.near(dhash):
                    e6_removed += 1
                    continue
                if dev_index.near(dhash) or d_ret_index.near(dhash):
                    dev_removed += 1
                    continue
                if len(d_ret_samples) < d_ret_size:
                    d_ret_samples.append(sample)
                    d_ret_dhashes.append(f"{dhash:016x}")
                    d_ret_index.add(dhash, sample.key)
                else:
                    if exclude_replay_caption is not None and (
                        exclude_replay_caption(sample.caption)
                    ):
                        caption_removed += 1
                        continue
                    shard_replay.append(sample)
        if shard_replay:
            p5_replay._write_store(
                p5_replay._store_path(replay_dir, shard), shard_replay
            )
            shards_read.append(shard)
            replay_kept_total += len(shard_replay)

    if len(d_ret_samples) < d_ret_size:
        raise ValueError(
            f"Only {len(d_ret_samples)} clean D_ret samples found, "
            f"needed {d_ret_size}"
        )
    if replay_kept_total < replay_size:
        raise ValueError(
            f"Only {replay_kept_total} clean replay samples found, "
            f"needed {replay_size}"
        )

    d_ret_table = pa.table(
        {
            "key": [s.key for s in d_ret_samples],
            "caption": [s.caption for s in d_ret_samples],
            "image": [s.image for s in d_ret_samples],
            "dhash": d_ret_dhashes,
        },
        schema=_D_RET_SCHEMA,
    )
    buf = io.BytesIO()
    pq.write_table(d_ret_table, buf)
    phase4_run._write_bytes(d_ret_path, buf.getvalue())

    audit = {
        "schema": p5_replay.AUDIT_SCHEMA,
        "source": {
            "repo_id": p5_replay.DEFAULT_PIN.repo_id,
            "revision": p5_replay.DEFAULT_PIN.revision,
        },
        "d_ret_count": len(d_ret_samples),
        "kept": replay_kept_total,
        "shards_read": shards_read,
        "kept_keys_sha256": p5_replay._kept_keys_sha256(
            replay_dir, shards_read
        ),
        "e6_removed": e6_removed,
        "dev_removed": dev_removed,
        "decode_failures": decode_failures,
        "caption_removed": caption_removed,
    }
    _write_json(audit_path, audit)
    return ReplayBuildSummary(
        d_ret_count=len(d_ret_samples),
        replay_count=replay_kept_total,
        shards_read=tuple(shards_read),
        e6_removed=e6_removed,
        dev_removed=dev_removed,
        decode_failures=decode_failures,
        caption_removed=caption_removed,
    )


class AutocastEncoder:
    """Wraps a `phase4_pipeline.Encoder` with CUDA bfloat16 autocast.

    Used strictly for Stage 6B teacher-cache generation and Dev Suite
    evaluation (never for Stage 6C confirmatory evaluation, which uses the
    exact Phase 5 / Stage 6A FP32 encoder path).
    """

    def __init__(self, inner: pipe.Encoder, device: torch.device) -> None:
        """Wraps `inner` under bf16 autocast when `device.type == 'cuda'`."""
        self._inner = inner
        self._device = device

    def _ctx(self) -> torch.autocast:
        return torch.autocast(
            self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        )

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Embeds images under bf16 autocast on CUDA."""
        with self._ctx():
            return self._inner.embed_images(images)

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Embeds texts under bf16 autocast on CUDA."""
        with self._ctx():
            return self._inner.embed_texts(texts)

    def logit_scale(self) -> float:
        """Returns the wrapped encoder's logit scale."""
        return self._inner.logit_scale()


def _replay_keys_sha256(replay_samples: Sequence[p5_replay.Sample]) -> str:
    return hashlib.sha256(
        "\n".join(s.key for s in replay_samples).encode("utf-8")
    ).hexdigest()


def load_teacher_replay_cache(
    cache_path: pathlib.Path,
    replay_samples: Sequence[p5_replay.Sample],
    *,
    checkpoint_pin: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loads and validates frozen-teacher `(f_0, g_0)` against replay order.

    Raises:
        IntegrityError: Cache missing or mismatched on `checkpoint_pin`,
            replay key digest, or row count.
    """
    if not cache_path.is_file():
        raise p4.IntegrityError(f"Missing teacher replay cache {cache_path}")
    saved = torch.load(cache_path, map_location="cpu", weights_only=True)
    keys_hash = _replay_keys_sha256(replay_samples)
    if saved.get("checkpoint_pin") != checkpoint_pin:
        raise p4.IntegrityError(
            f"Teacher cache checkpoint_pin mismatch at {cache_path}: "
            f"got {saved.get('checkpoint_pin')!r}, expected {checkpoint_pin!r}"
        )
    if saved.get("keys_sha256") != keys_hash:
        raise p4.IntegrityError(
            f"Teacher cache replay keys digest mismatch at {cache_path}"
        )
    f0: torch.Tensor = saved["f0"]
    g0: torch.Tensor = saved["g0"]
    if int(f0.shape[0]) != len(replay_samples) or int(g0.shape[0]) != len(
        replay_samples
    ):
        raise p4.IntegrityError(
            f"Teacher cache row mismatch at {cache_path}: "
            f"got ({f0.shape[0]}, {g0.shape[0]}), "
            f"expected {len(replay_samples)}"
        )
    return f0, g0


def build_teacher_replay_cache(
    towers: pipe.Encoder,
    replay_samples: Sequence[p5_replay.Sample],
    cache_path: pathlib.Path,
    *,
    checkpoint_pin: str,
    batch_size: int = 128,
    chunk_size: int = 20_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes or reloads unit-normalized fp16 teacher embeddings `(f_0, g_0)`.

    Args:
        towers: Frozen base encoder.
        replay_samples: Ordered CC3M replay samples.
        cache_path: Output `.pt` path.
        checkpoint_pin: Unique identifier of the frozen base weights.
        batch_size: Retained for backward compatibility; GPU batching lives
            inside `towers`.
        chunk_size: Samples embedded per progress-logged fp16 chunk.

    Returns:
        `(f_0, g_0)` float16 CPU tensors of shape `(N, D)`.
    """
    del batch_size
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    keys_hash = _replay_keys_sha256(replay_samples)
    if cache_path.is_file():
        try:
            f0_saved, g0_saved = load_teacher_replay_cache(
                cache_path, replay_samples, checkpoint_pin=checkpoint_pin
            )
            _LOG.info("Reusing frozen teacher cache %s", cache_path)
            return f0_saved, g0_saved
        except p4.IntegrityError:
            _LOG.info(
                "Rebuilding stale teacher cache %s for %s",
                cache_path,
                checkpoint_pin,
            )

    _LOG.info(
        "Encoding %d replay pairs for frozen teacher cache (%s)...",
        len(replay_samples),
        checkpoint_pin,
    )
    t0 = time.time()
    f0_chunks: list[torch.Tensor] = []
    for start in range(0, len(replay_samples), chunk_size):
        sub = replay_samples[start : start + chunk_size]
        raw_im = np.asarray(
            towers.embed_images(p4.decode_rgb(s.image) for s in sub),
            dtype=np.float64,
        )
        f0_chunks.append(
            torch.from_numpy(_arrays.unit_rows(raw_im).astype(np.float16))
        )
        _LOG.info(
            "Teacher image cache: %d/%d (%.1fs)",
            min(start + chunk_size, len(replay_samples)),
            len(replay_samples),
            time.time() - t0,
        )
    f0 = (
        torch.cat(f0_chunks, dim=0)
        if f0_chunks
        else torch.empty((0, 0), dtype=torch.float16)
    )
    del f0_chunks
    g0_chunks: list[torch.Tensor] = []
    for start in range(0, len(replay_samples), chunk_size):
        sub = replay_samples[start : start + chunk_size]
        raw_tx = np.asarray(
            towers.embed_texts([s.caption for s in sub]), dtype=np.float64
        )
        g0_chunks.append(
            torch.from_numpy(_arrays.unit_rows(raw_tx).astype(np.float16))
        )
    g0 = (
        torch.cat(g0_chunks, dim=0)
        if g0_chunks
        else torch.empty((0, 0), dtype=torch.float16)
    )
    del g0_chunks
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".partial")
    torch.save(
        {
            "checkpoint_pin": checkpoint_pin,
            "keys_sha256": keys_hash,
            "f0": f0,
            "g0": g0,
        },
        tmp,
    )
    tmp.replace(cache_path)
    return f0, g0


def cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    *,
    min_ratio: float = 0.05,
) -> float:
    """Computes linear-warmup plus cosine-decay learning-rate multiplier."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(
        1.0, max(0.0, float(step - warmup_steps) / float(decay_steps))
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@dataclasses.dataclass(frozen=True)
class DevSuiteMetrics:
    """Sealed Dev Suite `(D_nat, D_b, D_ret)` metrics at one checkpoint."""

    d_nat_top1: float
    d_nat_correct: int
    d_nat_items: int
    d_nat_per_count: dict[str, float]
    d_b_top1: float
    d_b_rho: float
    d_b_items: int
    d_ret_r1: float
    d_ret_hits: int
    d_ret_items: int

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-ready dict."""
        return dataclasses.asdict(self)

    def to_wise_ft_point(
        self, alpha_vis: float, alpha_text: float
    ) -> casp.WiseFtPoint:
        """Converts to a `WiseFtPoint` for Dev Suite selection."""
        return casp.WiseFtPoint(
            alpha_vis=alpha_vis,
            alpha_text=alpha_text,
            d_nat_top1=self.d_nat_top1,
            d_b_top1=self.d_b_top1,
            d_b_rho=self.d_b_rho,
            d_ret_r1=self.d_ret_r1,
        )


@dataclasses.dataclass(frozen=True, eq=False)
class DevImageEmbeddings:
    """Unit-normalized Dev Suite image embeddings reusable across alpha_text."""

    nat_im_x: npt.NDArray[np.float64]
    db_im_x: npt.NDArray[np.float64]
    ret_im_x: npt.NDArray[np.float64]


def precompute_dev_image_embeddings(
    towers: pipe.Encoder,
    *,
    d_nat: Sequence[data6.NaturalItem],
    d_b: p5_b.ScoringSet,
    d_ret_images: Sequence[Image.Image],
    d_nat_images: Sequence[Image.Image] | None = None,
    d_b_images: Sequence[Image.Image] | None = None,
) -> DevImageEmbeddings:
    """Computes unit-normalized image embeddings for `(D_nat, D_b, D_ret)`."""
    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    if d_nat_images is not None:
        nat_im_raw = np.asarray(
            towers.embed_images(d_nat_images), dtype=np.float64
        )
    else:
        first_blob: dict[str, bytes] = {}
        for it in d_nat:
            if it.image_sha256 not in first_blob:
                first_blob[it.image_sha256] = it.image_bytes
        nat_im_raw = np.asarray(
            towers.embed_images(
                p4.decode_rgb(first_blob[sha]) for sha in unique_nat_shas
            ),
            dtype=np.float64,
        )
    if d_b_images is not None:
        db_im_raw = np.asarray(
            towers.embed_images(d_b_images), dtype=np.float64
        )
    else:
        db_im_raw = np.asarray(
            towers.embed_images(d_b.images()), dtype=np.float64
        )
    ret_im_raw = np.asarray(towers.embed_images(d_ret_images), dtype=np.float64)
    return DevImageEmbeddings(
        nat_im_x=_arrays.unit_rows(nat_im_raw),
        db_im_x=_arrays.unit_rows(db_im_raw),
        ret_im_x=_arrays.unit_rows(ret_im_raw),
    )


def evaluate_dev_suite(
    towers: pipe.Encoder,
    *,
    d_nat: Sequence[data6.NaturalItem],
    d_b: p5_b.ScoringSet,
    d_ret_images: Sequence[Image.Image],
    d_ret_captions: Sequence[str],
    d_nat_images: Sequence[Image.Image] | None = None,
    d_b_images: Sequence[Image.Image] | None = None,
    precomputed_images: DevImageEmbeddings | None = None,
) -> DevSuiteMetrics:
    """Evaluates a dual encoder strictly on the sealed Dev Suite.

    Never reads T1, T2, T3, T4, ImageNet-1k val, or Flickr30k 1k.
    """
    im_emb = (
        precomputed_images
        if precomputed_images is not None
        else precompute_dev_image_embeddings(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_images,
            d_nat_images=d_nat_images,
            d_b_images=d_b_images,
        )
    )

    # 1. D_nat 9-way natural-caption count-swap accuracy (overall + per-count)
    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    sha_to_idx = {sha: i for i, sha in enumerate(unique_nat_shas)}
    nat_unique_caps = list(
        dict.fromkeys(c for it in d_nat for c in it.candidates)
    )
    cap_pos = {text: i for i, text in enumerate(nat_unique_caps)}
    nat_tx_x = _arrays.unit_rows(
        np.asarray(towers.embed_texts(nat_unique_caps), dtype=np.float64)
    )
    nat_im_rows = im_emb.nat_im_x[[sha_to_idx[it.image_sha256] for it in d_nat]]
    nat_cand_idx = np.array(
        [[cap_pos[c] for c in it.candidates] for it in d_nat], dtype=np.int64
    )
    nat_scores = np.einsum("id,ikd->ik", nat_im_rows, nat_tx_x[nat_cand_idx])
    nat_preds = np.argmax(nat_scores, axis=1) + 2
    nat_truth = np.array([it.count for it in d_nat], dtype=np.int64)
    nat_correct_mask = nat_preds == nat_truth
    per_count = {}
    for n in countbench.COUNTBENCH_COUNTS:
        mask = nat_truth == n
        per_count[str(n)] = (
            float(nat_correct_mask[mask].mean()) if bool(mask.any()) else 0.0
        )

    # 2. D_b readout s rho_wc and 9-way exact top-1
    db_readout = p5_b.readout(towers, d_b, im_emb.db_im_x)
    db_rho_val = ps.rho_wc(db_readout.items, d_b.quotas)
    db_rho = float(db_rho_val) if db_rho_val is not None else 0.0
    db_preds = np.argmax(db_readout.similarity, axis=1) + 2
    db_truth = np.asarray(d_b.count, dtype=np.int64)
    db_top1 = float((db_preds == db_truth).mean())

    # 3. D_ret 1k CC3M T2I R@1 retention proxy
    ret_tx_x = _arrays.unit_rows(
        np.asarray(towers.embed_texts(d_ret_captions), dtype=np.float64)
    )
    ret_hits_arr = guards.text_to_image_hits(
        im_emb.ret_im_x, ret_tx_x, np.arange(len(d_ret_captions))
    )
    ret_hits = int(ret_hits_arr.sum())
    ret_r1 = 100.0 * ret_hits / max(1, len(d_ret_captions))

    return DevSuiteMetrics(
        d_nat_top1=float(nat_correct_mask.mean()),
        d_nat_correct=int(nat_correct_mask.sum()),
        d_nat_items=len(d_nat),
        d_nat_per_count=per_count,
        d_b_top1=db_top1,
        d_b_rho=db_rho,
        d_b_items=len(d_b.count),
        d_ret_r1=ret_r1,
        d_ret_hits=ret_hits,
        d_ret_items=len(d_ret_captions),
    )


def build_casp_batch(
    *,
    slots: Sequence[data6.SampledSlot],
    grounded_by_key: Mapping[str, GroundedCell],
    natural_by_key: Mapping[str, data6.NaturalItem],
    crops_by_category: Mapping[str, Sequence[Image.Image]],
    read_coco: Callable[[int], bytes],
    replay_samples: Sequence[p5_replay.Sample],
    teacher_f0: torch.Tensor,
    teacher_g0: torch.Tensor,
    preprocess: Callable[[Image.Image], torch.Tensor],
    tokenize: Callable[[list[str]], torch.Tensor],
    grid: tuple[int, int],
    canvas_size: int,
    density_sigma: float,
    rng: np.random.Generator,
) -> casp.CaspBatch:
    """Assembles one full `CaspBatch` from sampled multi-source slots."""
    rows, cols = grid
    n_patches = rows * cols
    count_imgs: list[torch.Tensor] = []
    all_count_caps: list[str] = []
    count_targets: list[int] = []
    query_texts: list[str] = []
    density_list: list[npt.NDArray[np.float32]] = []
    has_density_list: list[bool] = []

    for slot in slots:
        if slot.source == "coco_grounded":
            cell = grounded_by_key[slot.item_id]
            img = p4.decode_rgb(read_coco(cell.image_id))
            tpl_idx = int(rng.integers(len(data6.NATURAL_TEMPLATES)))
            cands = data6.natural_count_captions(
                cell.category, cell.count, tpl_idx
            )
            density = data6.gaussian_density_map(
                cell.centers, grid=grid, sigma=density_sigma
            ).reshape(n_patches)
            has_dens = True
            q_text = f"a photo of {p5_reg.PLURALS[cell.category]}."
            target_idx = cell.count - 2
        elif slot.source == "composite":
            category = slot.item_id
            img, centers = data6.render_composite(
                crops_by_category[category],
                count=slot.count,
                canvas_size=canvas_size,
                rng=rng,
            )
            tpl_idx = int(rng.integers(len(data6.NATURAL_TEMPLATES)))
            cands = data6.natural_count_captions(category, slot.count, tpl_idx)
            density = data6.gaussian_density_map(
                centers, grid=grid, sigma=density_sigma
            ).reshape(n_patches)
            has_dens = True
            q_text = f"a photo of {p5_reg.PLURALS[category]}."
            target_idx = slot.count - 2
        elif slot.source == "natural":
            item = natural_by_key[slot.item_id]
            img = p4.decode_rgb(item.image_bytes)
            cands = item.candidates
            density = np.zeros(n_patches, dtype=np.float32)
            has_dens = False
            q_text = item.caption
            target_idx = item.count - 2
        else:
            raise ValueError(f"Unknown count slot source {slot.source!r}")

        count_imgs.append(preprocess(img))
        all_count_caps.extend(cands)
        count_targets.append(target_idx)
        query_texts.append(q_text)
        density_list.append(density)
        has_density_list.append(has_dens)

    b_count = len(slots)
    flat_tokens = tokenize(all_count_caps)
    count_tokens = flat_tokens.reshape(b_count, 9, -1)
    query_tokens = tokenize(query_texts)

    replay_imgs = torch.stack(
        [preprocess(p4.decode_rgb(s.image)) for s in replay_samples]
    )
    replay_tokens = tokenize([s.caption for s in replay_samples])

    return casp.CaspBatch(
        count_images=torch.stack(count_imgs),
        count_tokens=count_tokens,
        count_target=torch.tensor(count_targets, dtype=torch.long),
        query_tokens=query_tokens,
        density_targets=torch.from_numpy(np.stack(density_list)),
        has_density=torch.tensor(has_density_list, dtype=torch.bool),
        replay_images=replay_imgs,
        replay_tokens=replay_tokens,
        teacher_replay_images=teacher_f0.float(),
        teacher_replay_texts=teacher_g0.float(),
    )


@dataclasses.dataclass(frozen=True)
class CaspRunConfig:
    """Hyperparameters for one Stage 6B CASP training run."""

    base_name: str
    run_name: str
    steps: int = 1200
    eval_every: int = 200
    save_every: int = 200
    per_count: int = 4
    replay_batch: int = 128
    micro_count: int = 9
    micro_replay: int = 32
    rank: int = casp.DEFAULT_RANK
    alpha: float = casp.DEFAULT_ALPHA
    adapt_text: bool = True
    lr_lora: float = 1e-4
    lr_pool: float = 3e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    lambda_ord: float = 0.5
    lambda_sp: float = 0.25
    lambda_emb: float = 2.0
    lambda_sim: float = 1.0
    distill_temp: float = 20.0
    density_sigma: float = 1.0
    max_ret_drop: float = 1.0
    grad_checkpointing: bool = True
    seed: int = 0
    source_weights: tuple[tuple[str, float], ...] = (
        ("coco_grounded", 0.35),
        ("natural", 0.45),
        ("composite", 0.20),
    )
    alpha_vis_grid: tuple[float, ...] = DEFAULT_ALPHA_VIS_GRID
    alpha_text_grid: tuple[float, ...] = DEFAULT_ALPHA_TEXT_GRID

    def loss_weights(self) -> casp.CaspLossWeights:
        """Returns the `CaspLossWeights` instance."""
        return casp.CaspLossWeights(
            lambda_ord=self.lambda_ord,
            lambda_sp=self.lambda_sp,
            lambda_emb=self.lambda_emb,
            lambda_sim=self.lambda_sim,
            distill_temp=self.distill_temp,
        )

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-ready representation."""
        raw = dataclasses.asdict(self)
        raw["source_weights"] = dict(self.source_weights)
        raw["alpha_vis_grid"] = list(self.alpha_vis_grid)
        raw["alpha_text_grid"] = list(self.alpha_text_grid)
        return raw


def _build_optimizer(
    model: nn.Module,
    density_head: casp.SpatialDensityHead,
    config: CaspRunConfig,
) -> torch.optim.AdamW:
    pool_params = list(
        model.get_submodule("visual.trunk.attn_pool").parameters()
    )
    pool_ids = {id(p) for p in pool_params}
    lora_params = [
        p for p in casp.trainable_parameters(model) if id(p) not in pool_ids
    ]

    def split_decay(
        params: Sequence[nn.Parameter], lr: float
    ) -> list[dict[str, Any]]:
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        groups: list[dict[str, Any]] = []
        if decay:
            groups.append(
                {"params": decay, "lr": lr, "weight_decay": config.weight_decay}
            )
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return groups

    param_groups = (
        split_decay(lora_params, config.lr_lora)
        + split_decay(pool_params, config.lr_pool)
        + split_decay(list(density_head.parameters()), config.lr_head)
    )
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)


def _checkpoint_path(out_dir: pathlib.Path, step: int) -> pathlib.Path:
    return out_dir / f"checkpoint-step-{step:06d}.pt"


def _latest_checkpoint(
    out_dir: pathlib.Path,
) -> tuple[int, pathlib.Path] | None:
    if not out_dir.is_dir():
        return None
    found = sorted(out_dir.glob("checkpoint-step-*.pt"))
    if not found:
        return None
    path = found[-1]
    step = int(path.stem.removeprefix("checkpoint-step-"))
    return step, path


def run_wise_ft_sweep(
    *,
    model: nn.Module,
    handle: casp.CaspHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    eval_dev: Callable[[nn.Module], DevSuiteMetrics],
    eval_dev_reuse_images: Callable[[nn.Module], DevSuiteMetrics] | None = None,
    base_d_ret: float,
    max_ret_drop: float,
    alpha_vis_grid: Sequence[float],
    alpha_text_grid: Sequence[float],
) -> tuple[casp.WiseFtPoint, list[dict[str, Any]]]:
    """Sweeps `(alpha_vis, alpha_text)` strictly on the sealed Dev Suite."""
    points: list[casp.WiseFtPoint] = []
    records: list[dict[str, Any]] = []
    reuse_fn = eval_dev_reuse_images or eval_dev
    model.eval()
    for alpha_vis in alpha_vis_grid:
        for text_idx, alpha_text in enumerate(alpha_text_grid):
            casp.apply_wise_ft(
                model,
                handle,
                state,
                alpha_vis=alpha_vis,
                alpha_text=alpha_text,
            )
            metrics = eval_dev(model) if text_idx == 0 else reuse_fn(model)
            pt = metrics.to_wise_ft_point(alpha_vis, alpha_text)
            points.append(pt)
            records.append(
                {
                    "alpha_vis": alpha_vis,
                    "alpha_text": alpha_text,
                    "metrics": metrics.as_dict(),
                }
            )
    best = casp.select_wise_ft(
        points, base_d_ret=base_d_ret, max_ret_drop=max_ret_drop
    )
    casp.apply_wise_ft(
        model,
        handle,
        state,
        alpha_vis=best.alpha_vis,
        alpha_text=best.alpha_text,
    )
    return best, records


def train_casp_loop(
    *,
    model: nn.Module,
    handle: casp.CaspHandle,
    density_head: casp.SpatialDensityHead,
    batch_for_step: Callable[[int], casp.CaspBatch],
    eval_dev: Callable[[nn.Module], DevSuiteMetrics],
    eval_dev_reuse_images: Callable[[nn.Module], DevSuiteMetrics] | None = None,
    config: CaspRunConfig,
    out_dir: pathlib.Path,
    base_d_ret: float,
    device: torch.device,
) -> dict[str, Any]:
    """Executes resumable CASP training, dev checkpoints, and WiSE-FT sweep.

    Args:
        model: CASP-adapted dual encoder (`apply_casp_adapters` already called).
        handle: `CaspHandle` holding frozen `attn_pool` snapshot.
        density_head: Training-only `SpatialDensityHead` (discarded on export).
        batch_for_step: Deterministic batch builder for 0-based optimizer step.
        eval_dev: Sealed Dev Suite evaluator `(model) -> DevSuiteMetrics`.
        eval_dev_reuse_images: Optional fast evaluator reusing cached vision
            embeddings when `alpha_vis` is unchanged during WiSE-FT sweeps.
        config: Run configuration.
        out_dir: Run directory under `results/phase6-casp/<run_name>`.
        base_d_ret: Frozen base `D_ret` T2I R@1 for retention guard filtering.
        device: Training torch device.

    Returns:
        Summary dict recording dev history, selected checkpoint, and WiSE-FT.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "config.json", config.as_dict())
    optimizer = _build_optimizer(model, density_head, config)
    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    settings = casp.CaspTrainSettings(
        micro_count=config.micro_count,
        micro_replay=config.micro_replay,
        device=device,
    )
    weights = config.loss_weights()

    start_step = 0
    resumed_from = 0
    dev_history: list[dict[str, Any]] = []
    train_log: list[dict[str, Any]] = []

    latest = _latest_checkpoint(out_dir)
    if latest is not None:
        resumed_from, ckpt_path = latest
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        casp.apply_wise_ft(
            model, handle, ckpt["casp_state"], alpha_vis=1.0, alpha_text=1.0
        )
        density_head.load_state_dict(ckpt["density_head"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        dev_history = list(ckpt.get("dev_history", []))
        _LOG.info("Resumed %s from step %d", config.run_name, start_step)

    if start_step == 0:
        model.eval()
        m0 = eval_dev(model)
        dev_history.append({"step": 0, "metrics": m0.as_dict()})
        _LOG.info(
            "Step 0 dev: D_nat=%.4f D_b_top1=%.4f D_b_rho=%.4f D_ret=%.2f",
            m0.d_nat_top1,
            m0.d_b_top1,
            m0.d_b_rho,
            m0.d_ret_r1,
        )

    all_trainable = [
        *casp.trainable_parameters(model),
        *density_head.parameters(),
    ]
    t_start = time.time()
    for step in range(start_step, config.steps):
        mult = cosine_lr_multiplier(step, config.steps, config.warmup_steps)
        for group, base_lr in zip(
            optimizer.param_groups, base_lrs, strict=True
        ):
            group["lr"] = base_lr * mult

        model.train()
        density_head.train()
        optimizer.zero_grad(set_to_none=True)
        batch = batch_for_step(step).to(device)
        parts = casp.casp_gradient_cache_backward(
            model, density_head, batch, weights, settings
        )
        grad_norm = float(
            nn.utils.clip_grad_norm_(all_trainable, config.grad_clip).item()
        )
        optimizer.step()

        done_step = step + 1
        train_log.append(
            {
                "step": done_step,
                "lr_mult": mult,
                "grad_norm": grad_norm,
                "count_ce": float(parts.count_ce),
                "count_emd": float(parts.count_emd),
                "spatial": float(parts.spatial),
                "anchor": float(parts.anchor),
                "distill": float(parts.distill),
                "total": float(parts.total),
            }
        )
        if done_step % 25 == 0 or done_step == config.steps:
            _LOG.info(
                "Step %d/%d total=%.4f ce=%.4f emd=%.4f sp=%.4f "
                "anchor=%.4f kl=%.4f (%.1fs)",
                done_step,
                config.steps,
                float(parts.total),
                float(parts.count_ce),
                float(parts.count_emd),
                float(parts.spatial),
                float(parts.anchor),
                float(parts.distill),
                time.time() - t_start,
            )

        need_eval = (done_step % config.eval_every == 0) or (
            done_step == config.steps
        )
        need_save = (done_step % config.save_every == 0) or (
            done_step == config.steps
        )
        if need_eval:
            model.eval()
            metrics = eval_dev(model)
            dev_history.append(
                {"step": done_step, "metrics": metrics.as_dict()}
            )
            _LOG.info(
                "Step %d dev: D_nat=%.4f D_b_top1=%.4f D_b_rho=%.4f D_ret=%.2f",
                done_step,
                metrics.d_nat_top1,
                metrics.d_b_top1,
                metrics.d_b_rho,
                metrics.d_ret_r1,
            )
        if need_save:
            ckpt_file = _checkpoint_path(out_dir, done_step)
            tmp = ckpt_file.with_name(ckpt_file.name + ".partial")
            torch.save(
                {
                    "step": done_step,
                    "base_name": config.base_name,
                    "run_name": config.run_name,
                    "casp_state": casp.casp_state_dict(model, handle),
                    "density_head": {
                        k: v.detach().cpu().clone()
                        for k, v in density_head.state_dict().items()
                    },
                    "optimizer": optimizer.state_dict(),
                    "dev_history": dev_history,
                },
                tmp,
            )
            tmp.replace(ckpt_file)

    # Select top saved checkpoints strictly by Dev Suite performance.
    saved_ckpts = sorted(out_dir.glob("checkpoint-step-*.pt"))
    dev_by_step = {
        int(entry["step"]): entry["metrics"] for entry in dev_history
    }
    scored_steps: list[tuple[int, pathlib.Path, casp.WiseFtPoint]] = []
    for path in saved_ckpts:
        st = int(path.stem.removeprefix("checkpoint-step-"))
        m = dev_by_step.get(st)
        if m is None:
            continue
        pt = casp.WiseFtPoint(
            alpha_vis=1.0,
            alpha_text=1.0,
            d_nat_top1=float(m["d_nat_top1"]),
            d_b_top1=float(m["d_b_top1"]),
            d_b_rho=float(m["d_b_rho"]),
            d_ret_r1=float(m["d_ret_r1"]),
        )
        scored_steps.append((st, path, pt))

    candidate_paths: list[tuple[int, pathlib.Path]] = []
    if scored_steps:
        best_pt = casp.select_wise_ft(
            [p for _, _, p in scored_steps],
            base_d_ret=base_d_ret,
            max_ret_drop=config.max_ret_drop,
        )
        for st, path, pt in scored_steps:
            if pt == best_pt:
                candidate_paths.append((st, path))
                break
        best_raw_st, best_raw_path, _ = max(
            scored_steps,
            key=lambda row: (
                row[2].d_nat_top1,
                row[2].d_b_top1,
                row[2].d_b_rho,
            ),
        )
        if all(st != best_raw_st for st, _ in candidate_paths):
            candidate_paths.append((best_raw_st, best_raw_path))
        last_st, last_path, _ = scored_steps[-1]
        if all(st != last_st for st, _ in candidate_paths):
            candidate_paths.append((last_st, last_path))
    else:
        final_path = _checkpoint_path(out_dir, config.steps)
        candidate_paths.append((config.steps, final_path))

    sweep_all: list[dict[str, Any]] = []
    best_overall: (
        tuple[int, casp.WiseFtPoint, dict[str, dict[str, torch.Tensor]]] | None
    ) = None
    for st, path in candidate_paths:
        loaded_ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = loaded_ckpt["casp_state"]
        best_pt, records = run_wise_ft_sweep(
            model=model,
            handle=handle,
            state=state,
            eval_dev=eval_dev,
            eval_dev_reuse_images=eval_dev_reuse_images,
            base_d_ret=base_d_ret,
            max_ret_drop=config.max_ret_drop,
            alpha_vis_grid=config.alpha_vis_grid,
            alpha_text_grid=config.alpha_text_grid,
        )
        sweep_all.append(
            {
                "checkpoint_step": st,
                "selected": best_pt.as_dict(),
                "grid": records,
            }
        )
        if best_overall is None:
            best_overall = (st, best_pt, state)
        else:
            winner = casp.select_wise_ft(
                [best_overall[1], best_pt],
                base_d_ret=base_d_ret,
                max_ret_drop=config.max_ret_drop,
            )
            if winner == best_pt:
                best_overall = (st, best_pt, state)

    assert best_overall is not None
    win_step, win_pt, win_state = best_overall
    casp.apply_wise_ft(
        model,
        handle,
        win_state,
        alpha_vis=win_pt.alpha_vis,
        alpha_text=win_pt.alpha_text,
    )

    # Export pure dual-encoder inference artifact (zero auxiliary head weights).
    inf_path = out_dir / "selected_inference.pt"
    inf_tmp = inf_path.with_name(inf_path.name + ".partial")
    torch.save(
        {
            "base_name": config.base_name,
            "run_name": config.run_name,
            "checkpoint_step": win_step,
            "alpha_vis": win_pt.alpha_vis,
            "alpha_text": win_pt.alpha_text,
            "lora": win_state["lora"],
            "attn_pool": win_state["attn_pool"],
            "meta": win_state["meta"],
        },
        inf_tmp,
    )
    inf_tmp.replace(inf_path)

    wise_record = {
        "base_name": config.base_name,
        "run_name": config.run_name,
        "base_d_ret": base_d_ret,
        "max_ret_drop": config.max_ret_drop,
        "selected_checkpoint_step": win_step,
        "selected": win_pt.as_dict(),
        "sweeps": sweep_all,
    }
    _write_json(out_dir / "wise_ft.json", wise_record)

    summary = {
        "base_name": config.base_name,
        "run_name": config.run_name,
        "final_step": config.steps,
        "resumed_from_step": resumed_from,
        "dev_history": dev_history,
        "selected_checkpoint_step": win_step,
        "selected_wise_ft": win_pt.as_dict(),
        "train_log_tail": train_log[-20:],
    }
    _write_json(out_dir / "train_summary.json", summary)
    return summary


def _per_count_accuracy(
    correct: npt.NDArray[np.bool_], truth: npt.NDArray[np.int64]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for n in countbench.COUNTBENCH_COUNTS:
        mask = truth == n
        total = int(mask.sum())
        hits = int(correct[mask].sum())
        out[str(n)] = {
            "correct": hits,
            "items": total,
            "top1": float(hits / total) if total else 0.0,
        }
    return out


def _subset_items(items: ps.Items, categories: Set[str]) -> ps.Items:
    mask = np.isin(items.category, sorted(categories))
    return ps.Items(
        score=items.score[mask],
        count=items.count[mask],
        category=items.category[mask],
        image=items.image[mask],
        controls=None if items.controls is None else items.controls[mask],
    )


def compute_confirmatory_verdict(
    *,
    arm_name: str,
    base_name: str,
    c_star_name: str,
    t2_truth: Sequence[int] | npt.NDArray[np.int64],
    arm_t2_correct: npt.ArrayLike,
    base_t2_correct: npt.ArrayLike,
    c_star_t2_correct: npt.ArrayLike,
    t4_truth: Sequence[int] | npt.NDArray[np.int64],
    arm_t4_correct: npt.ArrayLike,
    base_t4_correct: npt.ArrayLike,
    c_star_t4_correct: npt.ArrayLike,
    t1_arm: ps.Items,
    t1_base: ps.Items,
    t1_base_probe: ps.Items,
    t1_quotas: Mapping[str, int],
    t3_arm: ps.Items,
    t3_base: ps.Items,
    t3_base_probe: ps.Items,
    t3_quotas: Mapping[str, int],
    base_guards: guards.GuardScores,
    arm_guards: guards.GuardScores,
    replicates: int = pm.PHASE5_RESAMPLES,
    level: float = _LEVEL,
) -> dict[str, Any]:
    """Evaluates all Phase 6 SOTA confirmatory criteria and guard verdicts."""
    t2_true = np.asarray(t2_truth, dtype=np.int64)
    t4_true = np.asarray(t4_truth, dtype=np.int64)
    arm_t2 = np.asarray(arm_t2_correct, dtype=np.bool_)
    base_t2 = np.asarray(base_t2_correct, dtype=np.bool_)
    cstar_t2 = np.asarray(c_star_t2_correct, dtype=np.bool_)
    arm_t4 = np.asarray(arm_t4_correct, dtype=np.bool_)
    base_t4 = np.asarray(base_t4_correct, dtype=np.bool_)
    cstar_t4 = np.asarray(c_star_t4_correct, dtype=np.bool_)

    # T2 (CountBench-491)
    t2_vs_base = dec_b.mcnemar(arm_t2, base_t2, other=base_name, level=level)
    t2_vs_cstar = dec_b.mcnemar(
        arm_t2, cstar_t2, other=c_star_name, level=level
    )
    paiss = dec_b.paiss_comparison(int(arm_t2.sum()), items=len(arm_t2))
    t2_lo, t2_hi = pm.wilson_interval(int(arm_t2.sum()), len(arm_t2))

    # T4 (Sealed natural-caption count-swap)
    t4_vs_base = dec_b.mcnemar(arm_t4, base_t4, other=base_name, level=level)
    t4_vs_cstar = dec_b.mcnemar(
        arm_t4, cstar_t4, other=c_star_name, level=level
    )
    t4_lo, t4_hi = pm.wilson_interval(int(arm_t4.sum()), len(arm_t4))

    # T1 (coco-fresh) paired image-bootstrap contrasts
    t1_draws = pm.set_draws(t1_arm.image, replicates=replicates)
    t1_deltas = dec_b.rho_wc_deltas(
        t1_arm, t1_base, t1_base_probe, t1_quotas, t1_draws, level=level
    )
    t1_test = dec_b.h3_test(t1_deltas)

    # T3 (pixmo-points, all 10 + 5 unseen transfer categories)
    t3_draws = pm.set_draws(t3_arm.image, replicates=replicates)
    t3_deltas = dec_b.rho_wc_deltas(
        t3_arm, t3_base, t3_base_probe, t3_quotas, t3_draws, level=level
    )
    t3_test = dec_b.h3_test(t3_deltas)

    transfer_set = set(dec_b.TRANSFER_CATEGORIES)
    transfer_quotas = {k: v for k, v in t3_quotas.items() if k in transfer_set}
    t3_tr_arm = _subset_items(t3_arm, transfer_set)
    t3_tr_base = _subset_items(t3_base, transfer_set)
    t3_tr_probe = _subset_items(t3_base_probe, transfer_set)
    t3_tr_draws = pm.set_draws(t3_tr_arm.image, replicates=replicates)
    t3_tr_deltas = dec_b.rho_wc_deltas(
        t3_tr_arm,
        t3_tr_base,
        t3_tr_probe,
        transfer_quotas,
        t3_tr_draws,
        level=level,
    )
    t3_tr_test = dec_b.h3_test(t3_tr_deltas)

    # Zero-shot retention guards
    guard_res = guards.guard_verdict(arm_name, base_guards, arm_guards)

    t2_beats_paiss_stat = bool(paiss.above_paiss)
    t2_beats_paiss_dom = bool(paiss.dominance)
    t2_beats_base = bool(t2_vs_base.passed)
    t2_beats_cstar = bool(t2_vs_cstar.passed)
    t4_beats_base = bool(t4_vs_base.passed)
    t4_beats_cstar = bool(t4_vs_cstar.passed)
    t1_passed = bool(t1_test.passed)
    t3_passed = bool(t3_test.passed)
    guards_hold = bool(guard_res.holds)

    all_passed = (
        t2_beats_paiss_stat
        and t2_beats_base
        and t2_beats_cstar
        and t4_beats_base
        and t4_beats_cstar
        and t1_passed
        and t3_passed
        and guards_hold
    )
    return {
        "arm_name": arm_name,
        "base_name": base_name,
        "c_star_name": c_star_name,
        "level": level,
        "replicates": replicates,
        "t2": {
            "correct": int(arm_t2.sum()),
            "items": len(arm_t2),
            "top1": float(arm_t2.mean()),
            "wilson_low": t2_lo,
            "wilson_high": t2_hi,
            "per_count": _per_count_accuracy(arm_t2, t2_true),
            "mcnemar_vs_base": t2_vs_base.as_dict(),
            "mcnemar_vs_c_star": t2_vs_cstar.as_dict(),
            "paiss": paiss.as_dict(),
        },
        "t4": {
            "correct": int(arm_t4.sum()),
            "items": len(arm_t4),
            "top1": float(arm_t4.mean()),
            "wilson_low": t4_lo,
            "wilson_high": t4_hi,
            "per_count": _per_count_accuracy(arm_t4, t4_true),
            "mcnemar_vs_base": t4_vs_base.as_dict(),
            "mcnemar_vs_c_star": t4_vs_cstar.as_dict(),
        },
        "t1": {
            "arm_rho_wc": ps.rho_wc(t1_arm, t1_quotas),
            "base_rho_wc": ps.rho_wc(t1_base, t1_quotas),
            "base_probe_rho_wc": ps.rho_wc(t1_base_probe, t1_quotas),
            "test": t1_test.as_dict(),
        },
        "t3": {
            "arm_rho_wc": ps.rho_wc(t3_arm, t3_quotas),
            "base_rho_wc": ps.rho_wc(t3_base, t3_quotas),
            "base_probe_rho_wc": ps.rho_wc(t3_base_probe, t3_quotas),
            "test": t3_test.as_dict(),
            "transfer_5cat": {
                "arm_rho_wc": ps.rho_wc(t3_tr_arm, transfer_quotas),
                "base_rho_wc": ps.rho_wc(t3_tr_base, transfer_quotas),
                "base_probe_rho_wc": ps.rho_wc(t3_tr_probe, transfer_quotas),
                "test": t3_tr_test.as_dict(),
            },
        },
        "guards": guard_res.as_dict(),
        "verdict": {
            "t2_beats_paiss_statistical": t2_beats_paiss_stat,
            "t2_beats_paiss_dominance": t2_beats_paiss_dom,
            "t2_beats_base": t2_beats_base,
            "t2_beats_c_star": t2_beats_cstar,
            "t4_beats_base": t4_beats_base,
            "t4_beats_c_star": t4_beats_cstar,
            "t1_beats_base_and_probe": t1_passed,
            "t3_beats_base_and_probe": t3_passed,
            "guards_hold": guards_hold,
            "all_sota_criteria_passed": all_passed,
            "all_including_dominance": all_passed and t2_beats_paiss_dom,
        },
    }


def inference_checkpoint_pin(
    inf_path: pathlib.Path, inf_ckpt: Mapping[str, Any]
) -> str:
    """Returns a content-addressed cache pin for `selected_inference.pt`."""
    digest = hashlib.sha256(inf_path.read_bytes()).hexdigest()[:16]
    return (
        f"{inf_ckpt['run_name']}:step{inf_ckpt['checkpoint_step']}:"
        f"av{inf_ckpt['alpha_vis']}:at{inf_ckpt['alpha_text']}:{digest}"
    )


def _require_open_clip_handle(
    loaded: phase5_run.LoadedEncoder, base_name: str
) -> models.ModelHandle:
    if loaded.handle is None:
        raise ValueError(
            f"Base encoder {base_name!r} uses a Hugging Face loader without "
            "an open_clip ModelHandle; add HF CASP adapter support before "
            "running Stage 6B on this base"
        )
    return p5_b._handle(loaded)


def load_phase6_base(
    base_name: str, *, device: str, batch_size: int
) -> tuple[phase5_run.LoadedEncoder, int]:
    """Loads a Phase 6B base encoder (`open_clip` or HF) and context length."""
    if base_name == audit6.ANCHOR_ENCODER:
        p5_enc = p5_reg.ENCODERS[base_name]
        loaded = phase5_run.load_encoder(
            p5_enc, 0, device=device, batch_size=batch_size
        )
        return loaded, p5_enc.text.context_length
    entry = reg6.BY_NAME[base_name]
    loaded = reg6.load_candidate(entry, device=device, batch_size=batch_size)
    return loaded, entry.context_length


def _resolve_base_and_c_star(
    base_override: str | None, audit_dir: pathlib.Path
) -> tuple[str, str]:
    summary = _read_json(audit_dir / audit6.SUMMARY_FILE)
    base_name = base_override or str(summary["recommended_base"])
    c_star_name = str(summary["c_star_frozen"]["name"])
    return base_name, c_star_name


def _vision_grid_and_size(model: nn.Module) -> tuple[tuple[int, int], int, int]:
    trunk: Any = model.get_submodule("visual.trunk")
    patch_embed = getattr(trunk, "patch_embed", None)
    grid_raw = getattr(patch_embed, "grid_size", (24, 24))
    grid = (int(grid_raw[0]), int(grid_raw[1]))
    img_raw = getattr(patch_embed, "img_size", (384, 384))
    canvas_size = (
        int(img_raw[0]) if isinstance(img_raw, tuple) else int(img_raw)
    )
    width = int(
        getattr(trunk, "num_features", getattr(trunk, "embed_dim", 1152))
    )
    return grid, canvas_size, width


def _save_natural_split(
    data_dir: pathlib.Path,
    d_nat: Sequence[data6.NaturalItem],
    train: Sequence[data6.NaturalItem],
) -> None:
    img_dir = data_dir / "nat_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()

    def serialize(items: Sequence[data6.NaturalItem]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for it in items:
            if it.image_sha256 not in written:
                blob_path = img_dir / f"{it.image_sha256}.bin"
                if not blob_path.is_file():
                    phase4_run._write_bytes(blob_path, it.image_bytes)
                written.add(it.image_sha256)
            rows.append(
                {
                    "key": it.key,
                    "image_sha256": it.image_sha256,
                    "dhash": f"{it.dhash:016x}",
                    "count": it.count,
                    "caption": it.caption,
                    "candidates": list(it.candidates),
                    "source": it.source,
                }
            )
        return rows

    _write_json(data_dir / "d_nat.json", {"items": serialize(d_nat)})
    _write_json(data_dir / "natural_train.json", {"items": serialize(train)})


def _load_natural_items(
    meta_path: pathlib.Path, img_dir: pathlib.Path
) -> tuple[data6.NaturalItem, ...]:
    raw = _read_json(meta_path)
    out: list[data6.NaturalItem] = []
    cache_bytes: dict[str, bytes] = {}
    for row in raw["items"]:
        sha = str(row["image_sha256"])
        if sha not in cache_bytes:
            cache_bytes[sha] = (img_dir / f"{sha}.bin").read_bytes()
        out.append(
            data6.NaturalItem(
                key=str(row["key"]),
                image_sha256=sha,
                dhash=int(str(row["dhash"]), 16),
                count=int(row["count"]),
                caption=str(row["caption"]),
                candidates=tuple(str(c) for c in row["candidates"]),
                source=str(row["source"]),
                image_bytes=cache_bytes[sha],
            )
        )
    return tuple(out)


def _load_natural_meta_lazy(
    meta_path: pathlib.Path, img_dir: pathlib.Path
) -> dict[str, tuple[dict[str, Any], pathlib.Path]]:
    raw = _read_json(meta_path)
    return {
        str(row["key"]): (row, img_dir / f"{row['image_sha256']}.bin")
        for row in raw["items"]
    }


def _materialized_natural(
    row: Mapping[str, Any], path: pathlib.Path
) -> data6.NaturalItem:
    return data6.NaturalItem(
        key=str(row["key"]),
        image_sha256=str(row["image_sha256"]),
        dhash=int(str(row["dhash"]), 16),
        count=int(row["count"]),
        caption=str(row["caption"]),
        candidates=tuple(str(c) for c in row["candidates"]),
        source=str(row["source"]),
        image_bytes=path.read_bytes(),
    )


def run_prepare(
    *,
    data_dir: pathlib.Path = PHASE6_DATA_DIR,
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    phase6_cache_dir: pathlib.Path = PHASE6_CACHE_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    d_ret_size: int = DEFAULT_D_RET_SIZE,
    replay_size: int = DEFAULT_REPLAY_SIZE,
    dev_per_count: int = DEFAULT_DEV_PER_COUNT,
    max_crops: int = DEFAULT_MAX_CROPS,
) -> dict[str, Any]:
    """Executes Stage 6B `prepare`: builds all E6/D-closed datasets."""
    summary_path = data_dir / "prepared_summary.json"
    if summary_path.is_file():
        _LOG.info("Keeping existing Phase 6B prepared data (%s)", summary_path)
        return _read_json(summary_path)

    _, base_hashes, _ = phase5_data.reference_sets(
        manifests_dir, phase5_data.DEFAULT_SOURCES
    )
    e6_idx = data6.build_e6_index(
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=phase6_cache_dir,
        base_hashes=base_hashes,
    )
    split = phase5_data.load_split(split_dir)
    coco_dhash_raw = _read_json(phase5_cache_dir / "dhash-coco.json")["hashes"]
    coco_hashes = {int(k): int(str(v), 16) for k, v in coco_dhash_raw.items()}

    dev_hashes: dict[str, int] = {
        f"D:{it.image_id}": coco_hashes[it.image_id] for it in split.dev.items
    }
    dev_idx = data6.index_from_hashes(dev_hashes)
    is_transfer = transfer_caption_matcher()

    # 1. Compute COCO image IDs surviving E6 + D and extract needed JPEGs
    ann_zip = phase5_data.DEFAULT_SOURCES.fetch(p4.COCO_FILES[0])
    instances = devsplit.read_instances(ann_zip)
    coco_fresh_ids = devsplit.manifest_ids(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    dev_ids = {it.image_id for it in split.dev.items}
    clean_coco_ids: set[int] = set()
    for img_id in devsplit.coco_images(instances):
        if img_id in coco_fresh_ids or img_id in dev_ids:
            continue
        dh = coco_hashes.get(img_id)
        if dh is None:
            continue
        if e6_idx.near(dh) or dev_idx.near(dh):
            continue
        clean_coco_ids.add(img_id)

    prelim_cells, prelim_crops = extract_coco_grounded_and_crops(
        instances,
        allowed_image_ids=clean_coco_ids,
        max_crops_per_category=max_crops,
    )
    needed_coco_ids: set[int] = (
        {it.image_id for it in split.dev.items}
        | {it.image_id for it in split.fitting}
        | {c.image_id for c in prelim_cells}
        | {cb.image_id for boxes in prelim_crops.values() for cb in boxes}
    )
    with zipfile.ZipFile(ann_zip) as archive:
        names = set(archive.namelist())
        for member in (
            "annotations/captions_train2017.json",
            "annotations/captions_val2017.json",
        ):
            if member not in names:
                continue
            table = json.loads(archive.read(member))
            for ann in table.get("annotations", ()):
                img_id = int(ann["image_id"])
                if img_id not in clean_coco_ids:
                    continue
                if (
                    data6.extract_coco_natural_caption(
                        str(ann.get("caption", ""))
                    )
                    is not None
                ):
                    needed_coco_ids.add(img_id)
    extract_needed_coco_images(
        needed_coco_ids, instances, phase5_data_dir / "coco"
    )

    # 2. Build D_nat + natural train closed against E6 + D, excluding the 5
    # unseen T3 transfer categories so T3 transfer_5cat stays strictly unseen.
    cauldron_paths = [
        pathlib.Path(
            hf_hub_download(
                repo_id=data6.CAULDRON_REPO,
                filename=shard,
                revision=data6.CAULDRON_REVISION,
                repo_type="dataset",
                token=False,
            )
        )
        for shard in data6.CAULDRON_TALLYQA_SHARDS
    ]
    read_coco = phase5_run.coco_reader(phase5_data_dir)

    def combined_natural() -> Iterator[data6.RawNaturalRecord]:
        for rec in data6.iter_cauldron_tallyqa(cauldron_paths):
            if not is_transfer(rec.caption):
                yield rec
        for rec in iter_coco_natural_captions(
            ann_zip, allowed_image_ids=clean_coco_ids, read_coco=read_coco
        ):
            if not is_transfer(rec.caption):
                yield rec

    d_nat, nat_train_raw = data6.split_natural_dev_and_train(
        combined_natural(),
        e6_index=e6_idx,
        extra_dev_index=dev_idx,
        dev_per_count=dev_per_count,
    )

    # 3. Build D_ret + CC3M replay closed against E6 + D + D_nat (+ D_ret),
    # and excluding the 5 unseen T3 transfer categories from replay captions.
    d_nat_hashes = {f"D_nat:{it.image_sha256}": it.dhash for it in d_nat}
    dev_and_nat_idx = data6.index_from_hashes({**dev_hashes, **d_nat_hashes})
    cc3m_shards = p5_replay.hub_shards()
    with p5_b.PrefetchOpener(p5_replay.hub_opener(), cc3m_shards) as opener:
        replay_summary = build_phase6_replay_and_d_ret(
            shard_names=cc3m_shards,
            open_shard=opener,
            e6_index=e6_idx,
            dev_index=dev_and_nat_idx,
            out_dir=data_dir,
            d_ret_size=d_ret_size,
            replay_size=replay_size,
            exclude_replay_caption=is_transfer,
        )

    # 4. Close natural_train and COCO grounded/crops against D_ret too.
    _, d_ret_hashes = load_d_ret(data_dir / "d_ret.parquet")
    d_ret_idx = data6.index_from_hashes(d_ret_hashes)
    nat_train = filter_items_by_index(nat_train_raw, d_ret_idx)
    _save_natural_split(data_dir, d_nat, nat_train)

    full_dev_idx = data6.index_from_hashes(
        {**dev_hashes, **d_nat_hashes, **d_ret_hashes}
    )
    final_coco_ids = {
        img_id
        for img_id in clean_coco_ids
        if not full_dev_idx.near(coco_hashes[img_id])
    }
    grounded_cells, crop_boxes = extract_coco_grounded_and_crops(
        instances,
        allowed_image_ids=final_coco_ids,
        max_crops_per_category=max_crops,
    )
    # Extract any shifted-in crop boxes whose IDs were outside prelim_crops.
    final_needed = {c.image_id for c in grounded_cells} | {
        cb.image_id for boxes in crop_boxes.values() for cb in boxes
    }
    extract_needed_coco_images(
        final_needed, instances, phase5_data_dir / "coco"
    )
    # Keep only cells whose image file is present in data/phase5/coco/
    coco_folder = phase5_data_dir / "coco"
    grounded_present = [
        c
        for c in grounded_cells
        if (coco_folder / f"{c.image_id}.jpg").is_file()
    ]
    _write_json(
        data_dir / "coco_grounded.json",
        {"cells": [c.as_dict() for c in grounded_present]},
    )

    crops_dir = data_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    saved_crops: dict[str, list[str]] = {}
    for cat, boxes in crop_boxes.items():
        cat_dir = crops_dir / cat.replace(" ", "_")
        cat_dir.mkdir(parents=True, exist_ok=True)
        paths_for_cat: list[str] = []
        for idx, cb in enumerate(boxes):
            src_path = coco_folder / f"{cb.image_id}.jpg"
            if not src_path.is_file():
                continue
            try:
                im = p4.decode_rgb(src_path.read_bytes())
            except p4.DecodeError:
                continue
            x, y, w, h = cb.bbox
            left = max(0, math.floor(x))
            top = max(0, math.floor(y))
            right = min(im.width, math.ceil(x + w))
            bottom = min(im.height, math.ceil(y + h))
            if right - left < 16 or bottom - top < 16:
                continue
            crop_im = im.crop((left, top, right, bottom))
            out_file = cat_dir / f"{idx:04d}.jpg"
            buf = io.BytesIO()
            crop_im.save(buf, format="JPEG", quality=92)
            phase4_run._write_bytes(out_file, buf.getvalue())
            paths_for_cat.append(out_file.relative_to(data_dir).as_posix())
        if paths_for_cat:
            saved_crops[cat] = paths_for_cat
    _write_json(data_dir / "crops_index.json", {"categories": saved_crops})

    prepared = {
        "d_ret_count": replay_summary.d_ret_count,
        "replay_count": replay_summary.replay_count,
        "d_nat_count": len(d_nat),
        "natural_train_count": len(nat_train),
        "coco_grounded_count": len(grounded_present),
        "crop_categories": len(saved_crops),
        "crop_total": sum(len(v) for v in saved_crops.values()),
        "clean_coco_ids": len(final_coco_ids),
    }
    _write_json(summary_path, prepared)
    return prepared


def _load_clean_d_b(
    *,
    split_dir: pathlib.Path,
    phase5_data_dir: pathlib.Path,
    phase5_cache_dir: pathlib.Path,
    phase6_cache_dir: pathlib.Path,
) -> p5_b.ScoringSet:
    """Loads Phase 5 `D_b`, excluding any image near sealed T4 if present."""
    split = phase5_data.load_split(split_dir)
    t4_raw = _read_json(phase6_cache_dir / "dhash-t4.json")["hashes"]
    t4_idx = data6.index_from_hashes(
        {k: int(str(v), 16) for k, v in t4_raw.items()}
    )
    coco_raw = _read_json(phase5_cache_dir / "dhash-coco.json")["hashes"]
    coco_hashes = {int(k): int(str(v), 16) for k, v in coco_raw.items()}
    read_coco = phase5_run.coco_reader(phase5_data_dir)
    rows = [
        it
        for it in split.dev.half("D_b")
        if not t4_idx.near(coco_hashes[it.image_id])
    ]
    return p5_b._coco_set(
        "D_b", rows, read_coco, pm.quota_map("D_b", split.dev.quotas)
    )


def run_teacher_cache(
    *,
    base_name: str,
    data_dir: pathlib.Path = PHASE6_DATA_DIR,
    cache_dir: pathlib.Path = PHASE6_CACHE_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Precomputes frozen-teacher `(f_0, g_0)` cache and base Dev metrics."""
    torch_device = torch.device(device)
    loaded, _ = load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    fast_towers = AutocastEncoder(loaded.towers, torch_device)
    pool = p5_b.ReplayPool(data_dir / "replay")
    all_replay = pool.pairs(0, len(pool))
    teacher_dir = cache_dir / "teacher" / base_name
    build_teacher_replay_cache(
        fast_towers,
        all_replay,
        teacher_dir / "replay_embeds.pt",
        checkpoint_pin=loaded.checkpoint_pin,
    )
    d_nat = _load_natural_items(
        data_dir / "d_nat.json", data_dir / "nat_images"
    )
    d_b = _load_clean_d_b(
        split_dir=split_dir,
        phase5_data_dir=phase5_data_dir,
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=cache_dir,
    )
    d_ret_samples, _ = load_d_ret(data_dir / "d_ret.parquet")
    d_ret_imgs = [p4.decode_rgb(s.image) for s in d_ret_samples]
    d_ret_caps = [s.caption for s in d_ret_samples]
    base_dev = evaluate_dev_suite(
        fast_towers,
        d_nat=d_nat,
        d_b=d_b,
        d_ret_images=d_ret_imgs,
        d_ret_captions=d_ret_caps,
    )
    record = {
        "base_name": base_name,
        "checkpoint_pin": loaded.checkpoint_pin,
        "precision": "bf16" if torch_device.type == "cuda" else "fp32",
        "replay_count": len(all_replay),
        "dev_suite": base_dev.as_dict(),
    }
    _write_json(teacher_dir / "base_dev.json", record)
    del loaded
    _free_memory()
    return record


def run_train(
    config: CaspRunConfig,
    *,
    data_dir: pathlib.Path = PHASE6_DATA_DIR,
    cache_dir: pathlib.Path = PHASE6_CACHE_DIR,
    out_root: pathlib.Path = PHASE6_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    eval_batch_size: int = 64,
) -> dict[str, Any]:
    """Runs full Stage 6B CASP training and decoupled WiSE-FT sweep."""
    torch_device = torch.device(device)
    loaded, _ = load_phase6_base(
        config.base_name, device=device, batch_size=eval_batch_size
    )
    handle_model = _require_open_clip_handle(loaded, config.base_name)
    model = cast(nn.Module, handle_model.model)
    if config.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        cast(Any, model).set_grad_checkpointing(True)

    casp_handle = casp.apply_casp_adapters(
        model,
        rank=config.rank,
        alpha=config.alpha,
        adapt_text=config.adapt_text,
        seed=config.seed,
    )
    grid, canvas_size, width = _vision_grid_and_size(model)
    density_head = casp.SpatialDensityHead(width=width).to(torch_device)

    pool = p5_b.ReplayPool(data_dir / "replay")
    all_replay = pool.pairs(0, len(pool))
    teacher_dir = cache_dir / "teacher" / config.base_name
    base_dev_rec = _read_json(teacher_dir / "base_dev.json")
    base_d_ret = float(base_dev_rec["dev_suite"]["d_ret_r1"])
    f0_all, g0_all = load_teacher_replay_cache(
        teacher_dir / "replay_embeds.pt",
        all_replay,
        checkpoint_pin=loaded.checkpoint_pin,
    )
    del all_replay
    read_coco = phase5_run.coco_reader(phase5_data_dir)
    grounded_raw = _read_json(data_dir / "coco_grounded.json")["cells"]
    grounded_by_key: dict[str, GroundedCell] = {}
    grounded_by_n: dict[int, list[str]] = defaultdict(list)
    for idx, row in enumerate(grounded_raw):
        cell = GroundedCell.from_dict(row)
        key = f"g:{idx}"
        grounded_by_key[key] = cell
        grounded_by_n[cell.count].append(key)

    nat_meta = _load_natural_meta_lazy(
        data_dir / "natural_train.json", data_dir / "nat_images"
    )
    nat_by_n: dict[int, list[str]] = defaultdict(list)
    for key, (row, _) in nat_meta.items():
        nat_by_n[int(row["count"])].append(key)

    crops_idx = _read_json(data_dir / "crops_index.json")["categories"]
    crops_by_cat: dict[str, tuple[Image.Image, ...]] = {
        cat: tuple(p4.decode_rgb((data_dir / rel).read_bytes()) for rel in rels)
        for cat, rels in crops_idx.items()
        if rels
    }
    comp_cats = tuple(sorted(crops_by_cat))
    comp_by_n: dict[int, tuple[str, ...]] = {
        n: comp_cats for n in countbench.COUNTBENCH_COUNTS
    }

    sampler = data6.UniformCountSampler(
        {
            "coco_grounded": grounded_by_n,
            "natural": nat_by_n,
            "composite": comp_by_n,
        },
        source_weights=dict(config.source_weights),
        per_count=config.per_count,
        seed=config.seed,
    )
    # Pre-draw deterministic slot schedule for all steps so resume is exact.
    slot_schedule = [sampler.draw() for _ in range(config.steps)]

    # Pre-decode and preprocess Dev Suite images once on CPU for fast eval.
    d_nat = _load_natural_items(
        data_dir / "d_nat.json", data_dir / "nat_images"
    )
    d_b = _load_clean_d_b(
        split_dir=split_dir,
        phase5_data_dir=phase5_data_dir,
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=cache_dir,
    )
    d_ret_samples, _ = load_d_ret(data_dir / "d_ret.parquet")
    d_ret_caps = [s.caption for s in d_ret_samples]

    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    first_nat_blob = {}
    for it in d_nat:
        if it.image_sha256 not in first_nat_blob:
            first_nat_blob[it.image_sha256] = it.image_bytes
    d_nat_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(first_nat_blob[s]))
            for s in unique_nat_shas
        ],
    )
    d_b_pre = cast(
        list[Image.Image],
        p5_b.preprocessed_images(
            handle_model.preprocess, d_b.read, d_b.image_ids
        ),
    )
    d_ret_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(s.image))
            for s in d_ret_samples
        ],
    )

    locked_tok = p5_b.LockedTokenizer(handle_model.tokenizer)
    cached_dev_images: list[DevImageEmbeddings | None] = [None]

    def _make_eval_towers(m: nn.Module) -> pipe.Encoder:
        eval_handle = dataclasses.replace(
            handle_model,
            model=cast(models.ClipTower, m),
            preprocess=p5_b._already_preprocessed,
            tokenizer=cast(models.ClipTokenizer, locked_tok),
        )
        return AutocastEncoder(
            phase5_run.HandleEncoder(
                eval_handle, eval_batch_size, phase5_run.TEXT_BATCH
            ),
            torch_device,
        )

    def eval_dev(m: nn.Module) -> DevSuiteMetrics:
        towers = _make_eval_towers(m)
        pre = precompute_dev_image_embeddings(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
        )
        cached_dev_images[0] = pre
        return evaluate_dev_suite(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    def eval_dev_reuse(m: nn.Module) -> DevSuiteMetrics:
        pre = cached_dev_images[0]
        if pre is None:
            return eval_dev(m)
        return evaluate_dev_suite(
            _make_eval_towers(m),
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    n_replay = len(pool)

    def batch_for_step(step: int) -> casp.CaspBatch:
        slots = slot_schedule[step]
        step_rng = np.random.default_rng(config.seed * 1_000_003 + step)
        nat_lookup = {
            sl.item_id: _materialized_natural(*nat_meta[sl.item_id])
            for sl in slots
            if sl.source == "natural"
        }
        r_start = (step * config.replay_batch) % n_replay
        r_indices = [
            (r_start + i) % n_replay for i in range(config.replay_batch)
        ]
        r_samples = pool.pairs(r_start, config.replay_batch)
        return build_casp_batch(
            slots=slots,
            grounded_by_key=grounded_by_key,
            natural_by_key=nat_lookup,
            crops_by_category=crops_by_cat,
            read_coco=read_coco,
            replay_samples=r_samples,
            teacher_f0=f0_all[r_indices],
            teacher_g0=g0_all[r_indices],
            preprocess=handle_model.preprocess,
            tokenize=locked_tok,
            grid=grid,
            canvas_size=canvas_size,
            density_sigma=config.density_sigma,
            rng=step_rng,
        )

    out_dir = out_root / config.run_name
    result = train_casp_loop(
        model=model,
        handle=casp_handle,
        density_head=density_head,
        batch_for_step=batch_for_step,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev_reuse,
        config=config,
        out_dir=out_dir,
        base_d_ret=base_d_ret,
        device=torch_device,
    )
    del loaded, model, density_head
    _free_memory()
    return result


def _score_base_confirmatory_refs(
    *,
    base_name: str,
    audit_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    phase4_data_dir: pathlib.Path,
    phase5_data_dir: pathlib.Path,
    manifests_dir: pathlib.Path,
    split_dir: pathlib.Path,
    device: str,
    batch_size: int,
) -> tuple[dict[str, Any], p5_b.ScoringSet, p5_b.ScoringSet]:
    """Loads or computes base T1/T3 readouts, linear probe, and guards."""
    t1_manifest = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3_manifest = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    read_p4 = phase4_run.ImageStore(phase4_data_dir).read
    t1_set = p5_b.manifest_set("T1", t1_manifest, read_p4, controls=True)
    t3_set = p5_b.manifest_set("T3", t3_manifest, read_p4)

    ref_path = cache_dir / "confirmatory_refs" / f"{base_name}.json"
    if ref_path.is_file():
        return _read_json(ref_path), t1_set, t3_set

    split = phase5_data.load_split(split_dir)
    read_coco = phase5_run.coco_reader(phase5_data_dir)
    d_a_set = p5_b.dev_set(split.dev, "D_a", read_coco)
    fit_set = p5_b.fit_set(split.fitting, read_coco)

    loaded, _ = load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    emb_dir = cache_dir / "embeddings" / base_name
    x_map = {
        name: p5_b.embed_set(
            loaded.towers,
            sc,
            cache=emb_dir / f"{name}.npz",
            checkpoint_pin=loaded.checkpoint_pin,
            preprocess=loaded.preprocess,
        )
        for name, sc in (
            ("fit", fit_set),
            ("D_a", d_a_set),
            ("T1", t1_set),
            ("T3", t3_set),
        )
    }
    t1_rd = p5_b.readout(loaded.towers, t1_set, x_map["T1"])
    t3_rd = p5_b.readout(loaded.towers, t3_set, x_map["T3"])
    probe = phase5_s2.fit_ridge(
        "lin",
        p5_b._features(fit_set, x_map["fit"]),
        p5_b._features(d_a_set, x_map["D_a"]),
        d_a_set.quotas,
    )
    t1_probe_scores = probe.scores(p5_b._features(t1_set, x_map["T1"]))
    t3_probe_scores = probe.scores(p5_b._features(t3_set, x_map["T3"]))

    audit_rec = _read_json(audit_dir / f"{base_name}.json")
    in50k_path = audit_dir / "imagenet-50k.json"
    in50k_all = _read_json(in50k_path) if in50k_path.is_file() else {}
    if base_name in in50k_all:
        in_rec = in50k_all[base_name]
    else:
        in_rec = guards.imagenet_top1(loaded.towers).as_dict()

    ref_rec = {
        "base_name": base_name,
        "t2_predictions": audit_rec["t2"]["predictions"],
        "t4_predictions": audit_rec["t4"]["predictions"],
        "t1_s_scores": t1_rd.items.score.tolist(),
        "t1_probe_scores": t1_probe_scores.tolist(),
        "t3_s_scores": t3_rd.items.score.tolist(),
        "t3_probe_scores": t3_probe_scores.tolist(),
        "probe_alpha": probe.alpha,
        "imagenet_50k": in_rec,
        "flickr_1k": audit_rec["flickr_1k"],
    }
    _write_json(ref_path, ref_rec)
    del loaded
    _free_memory()
    return ref_rec, t1_set, t3_set


def run_eval_confirmatory(
    *,
    run_name: str,
    audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    out_root: pathlib.Path = PHASE6_DIR,
    cache_dir: pathlib.Path = PHASE6_CACHE_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    batch_size: int = 64,
    replicates: int = pm.PHASE5_RESAMPLES,
) -> dict[str, Any]:
    """Runs Stage 6C full confirmatory eval on the locked CASP + WiSE-FT run."""
    run_dir = out_root / run_name
    inf_path = run_dir / "selected_inference.pt"
    inf_ckpt = torch.load(inf_path, map_location="cpu", weights_only=True)
    base_name = str(inf_ckpt["base_name"])
    _, c_star_name = _resolve_base_and_c_star(base_name, audit_dir)

    base_ref, t1_set, t3_set = _score_base_confirmatory_refs(
        base_name=base_name,
        audit_dir=audit_dir,
        cache_dir=cache_dir,
        phase4_data_dir=phase4_data_dir,
        phase5_data_dir=phase5_data_dir,
        manifests_dir=manifests_dir,
        split_dir=split_dir,
        device=device,
        batch_size=batch_size,
    )
    c_star_audit = _read_json(audit_dir / f"{c_star_name}.json")

    loaded, context_len = load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    handle_model = _require_open_clip_handle(loaded, base_name)
    model = cast(nn.Module, handle_model.model)
    rank = int(inf_ckpt["meta"]["rank"].item())
    alpha = float(inf_ckpt["meta"]["alpha"].item())
    adapt_text = any(k.startswith("text.") for k in inf_ckpt["lora"])
    casp_handle = casp.apply_casp_adapters(
        model, rank=rank, alpha=alpha, adapt_text=adapt_text
    )
    casp.apply_wise_ft(
        model,
        casp_handle,
        {"lora": inf_ckpt["lora"], "attn_pool": inf_ckpt["attn_pool"]},
        alpha_vis=float(inf_ckpt["alpha_vis"]),
        alpha_text=float(inf_ckpt["alpha_text"]),
    )
    model.eval()
    arm_pin = inference_checkpoint_pin(inf_path, inf_ckpt)
    arm_loaded = dataclasses.replace(loaded, checkpoint_pin=arm_pin)

    # T2 (CountBench-491)
    cb_shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    cb_data = phase5_run.countbench_rows((cb_shard,))
    arm_cache = cache_dir / "embeddings" / f"arm-{run_name}"
    arm_t2_rec = audit6._t2_record_for_loaded(
        arm_loaded,
        context_length=context_len,
        cb_data=cb_data,
        cache_path=arm_cache / "t2.npz",
    )

    # T4 (Sealed TallyQA-VG 450)
    t4_manifest = t4.load_t4_manifest(audit_dir / audit6.T4_MANIFEST_FILE)
    arm_t4_rec = t4.score_t4(
        towers=arm_loaded.towers,
        token_counts=arm_loaded.token_counts,
        context_length=context_len,
        manifest=t4_manifest,
        read_image=lambda sha: (t4_images_dir / f"{sha}.bin").read_bytes(),
        cache_path=arm_cache / "t4.npz",
        checkpoint_pin=arm_pin,
        preprocess=arm_loaded.preprocess,
    )

    # T1 & T3 readouts
    t1_x = p5_b.embed_set(
        arm_loaded.towers,
        t1_set,
        cache=arm_cache / "t1.npz",
        checkpoint_pin=arm_pin,
        preprocess=arm_loaded.preprocess,
    )
    t3_x = p5_b.embed_set(
        arm_loaded.towers,
        t3_set,
        cache=arm_cache / "t3.npz",
        checkpoint_pin=arm_pin,
        preprocess=arm_loaded.preprocess,
    )
    arm_t1_rd = p5_b.readout(arm_loaded.towers, t1_set, t1_x)
    arm_t3_rd = p5_b.readout(arm_loaded.towers, t3_set, t3_x)
    arm_t1_acc = float(
        (
            np.argmax(arm_t1_rd.similarity, axis=1) + 2
            == np.asarray(t1_set.count)
        ).mean()
    )
    arm_t3_acc = float(
        (
            np.argmax(arm_t3_rd.similarity, axis=1) + 2
            == np.asarray(t3_set.count)
        ).mean()
    )
    arm_t1_mrr = dec_b.count_aware_mrr(
        arm_t1_rd.similarity, t1_set.count, t1_set.category
    )

    # Full 50k ImageNet-1k + Flickr30k 1k guards
    flickr_zip, flickr_csv = (
        phase5_data.DEFAULT_SOURCES.fetch(pin)
        for pin in phase5_data.FLICKR_FILES
    )
    arm_flickr = guards.flickr_text_to_image_r1(
        arm_loaded.towers, flickr_zip, flickr_csv
    )
    arm_imagenet = guards.imagenet_top1(arm_loaded.towers)
    base_guards = guards.GuardScores(
        imagenet=guards.ImageNetScore(
            n_correct=int(base_ref["imagenet_50k"]["n_correct"]),
            n_images=int(base_ref["imagenet_50k"]["n_images"]),
        ),
        flickr=guards.FlickrScore(
            n_hits=int(base_ref["flickr_1k"]["n_hits"]),
            n_captions=int(base_ref["flickr_1k"]["n_captions"]),
            n_images=int(base_ref["flickr_1k"]["n_images"]),
        ),
    )
    arm_guards = guards.GuardScores(imagenet=arm_imagenet, flickr=arm_flickr)

    t2_truth = np.asarray(cb_data.counts, dtype=np.int64)
    t4_truth = np.asarray(
        [it.count for it in t4_manifest.items], dtype=np.int64
    )
    verdict = compute_confirmatory_verdict(
        arm_name=run_name,
        base_name=base_name,
        c_star_name=c_star_name,
        t2_truth=t2_truth,
        arm_t2_correct=np.asarray(arm_t2_rec["predictions"]) == t2_truth,
        base_t2_correct=np.asarray(base_ref["t2_predictions"]) == t2_truth,
        c_star_t2_correct=np.asarray(c_star_audit["t2"]["predictions"])
        == t2_truth,
        t4_truth=t4_truth,
        arm_t4_correct=np.asarray(arm_t4_rec["predictions"]) == t4_truth,
        base_t4_correct=np.asarray(base_ref["t4_predictions"]) == t4_truth,
        c_star_t4_correct=np.asarray(c_star_audit["t4"]["predictions"])
        == t4_truth,
        t1_arm=arm_t1_rd.items,
        t1_base=p5_b._items(t1_set, base_ref["t1_s_scores"]),
        t1_base_probe=p5_b._items(t1_set, base_ref["t1_probe_scores"]),
        t1_quotas=t1_set.quotas,
        t3_arm=arm_t3_rd.items,
        t3_base=p5_b._items(t3_set, base_ref["t3_s_scores"]),
        t3_base_probe=p5_b._items(t3_set, base_ref["t3_probe_scores"]),
        t3_quotas=t3_set.quotas,
        base_guards=base_guards,
        arm_guards=arm_guards,
        replicates=replicates,
    )
    verdict["t1"]["arm_exact_acc"] = arm_t1_acc
    verdict["t1"]["arm_count_aware_mrr"] = arm_t1_mrr
    verdict["t3"]["arm_exact_acc"] = arm_t3_acc
    verdict["t2"]["predictions"] = arm_t2_rec["predictions"]
    verdict["t4"]["predictions"] = arm_t4_rec["predictions"]
    verdict["wise_ft"] = {
        "checkpoint_step": int(inf_ckpt["checkpoint_step"]),
        "alpha_vis": float(inf_ckpt["alpha_vis"]),
        "alpha_text": float(inf_ckpt["alpha_text"]),
    }

    _write_json(run_dir / "confirmatory.json", verdict)
    del loaded, model
    _free_memory()
    return verdict


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for Stage 6B and Stage 6C."""
    parser = argparse.ArgumentParser(
        prog="phase6_train_run",
        description="Run Phase 6B CASP training and Stage 6C eval.",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "teacher-cache", "train", "eval-confirmatory"),
        required=True,
    )
    parser.add_argument("--base", default=None)
    parser.add_argument("--run-name", default="casp-r1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--per-count", type=int, default=4)
    parser.add_argument("--replay-batch", type=int, default=128)
    parser.add_argument("--micro-count", type=int, default=9)
    parser.add_argument("--micro-replay", type=int, default=32)
    parser.add_argument("--rank", type=int, default=casp.DEFAULT_RANK)
    parser.add_argument("--alpha", type=float, default=casp.DEFAULT_ALPHA)
    parser.add_argument("--no-adapt-text", action="store_true")
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--lr-pool", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lambda-ord", type=float, default=0.5)
    parser.add_argument("--lambda-sp", type=float, default=0.25)
    parser.add_argument("--lambda-emb", type=float, default=2.0)
    parser.add_argument("--lambda-sim", type=float, default=1.0)
    parser.add_argument("--distill-temp", type=float, default=20.0)
    parser.add_argument("--max-ret-drop", type=float, default=1.0)
    parser.add_argument("--replay-size", type=int, default=DEFAULT_REPLAY_SIZE)
    parser.add_argument("--d-ret-size", type=int, default=DEFAULT_D_RET_SIZE)
    parser.add_argument(
        "--dev-per-count", type=int, default=DEFAULT_DEV_PER_COUNT
    )
    parser.add_argument("--replicates", type=int, default=pm.PHASE5_RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 6B and Stage 6C."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.stage == "prepare":
        run_prepare(
            d_ret_size=args.d_ret_size,
            replay_size=args.replay_size,
            dev_per_count=args.dev_per_count,
        )
        return 0
    if args.stage == "teacher-cache":
        base_name, _ = _resolve_base_and_c_star(args.base, audit6.AUDIT_DIR)
        run_teacher_cache(
            base_name=base_name,
            device=args.device,
            batch_size=args.batch_size,
        )
        return 0
    if args.stage == "train":
        base_name, _ = _resolve_base_and_c_star(args.base, audit6.AUDIT_DIR)
        cfg = CaspRunConfig(
            base_name=base_name,
            run_name=args.run_name,
            steps=args.steps,
            eval_every=args.eval_every,
            save_every=args.save_every,
            per_count=args.per_count,
            replay_batch=args.replay_batch,
            micro_count=args.micro_count,
            micro_replay=args.micro_replay,
            rank=args.rank,
            alpha=args.alpha,
            adapt_text=not args.no_adapt_text,
            lr_lora=args.lr_lora,
            lr_pool=args.lr_pool,
            lr_head=args.lr_head,
            warmup_steps=args.warmup_steps,
            lambda_ord=args.lambda_ord,
            lambda_sp=args.lambda_sp,
            lambda_emb=args.lambda_emb,
            lambda_sim=args.lambda_sim,
            distill_temp=args.distill_temp,
            max_ret_drop=args.max_ret_drop,
            seed=args.seed,
        )
        run_train(cfg, device=args.device, eval_batch_size=args.batch_size)
        return 0
    if args.stage == "eval-confirmatory":
        run_eval_confirmatory(
            run_name=args.run_name,
            device=args.device,
            batch_size=args.batch_size,
            replicates=args.replicates,
        )
        return 0
    raise ValueError(f"Unknown stage: {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
