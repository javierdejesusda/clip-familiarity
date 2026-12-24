"""Phase 7 Stage 7C runner: base Dev record, controls, overlap, decisions.

Executable via `python -m clipfam.phase7c_run --stage <stage>`:
  - `base-dev`: Scores the frozen base on the Dev suite and writes only that
    record. The standard-LoRA arms need it and no teacher embeddings.
  - `pixmo-overlap`: Lists the PixMo-Count images near a training or Dev image,
    which are removed for every model alike.
  - `controls`: Scores one model (`--model`) on the GPU and saves cosines, so
    that every statistic can run later without the model. It also takes the
    natural-count arms of Stage 7D, whose files go to the Stage 7D directory.
  - `summary`: Computes the control table and `decision.json` from the saved
    files, on a CPU.

The arms are trained and evaluated by `phase7_run` (`train-arm`, `eval-arm`),
and `eval-arm` must run before `controls` of the same arm. Stage 7C is post
hoc: its rules are in `analysis/phase7c_decision.py`, committed before the
first run. The sealed set T4 gives aggregates only: no cosine, prediction or
caption of it leaves this module.
"""

import argparse
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import functools
import gc
import json
import logging
import os
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch

from clipfam import countbench
from clipfam import near_index
from clipfam import phase3_pipeline
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_replay
from clipfam import phase5_run
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_audit_run as audit6
from clipfam import phase6_t4 as t4
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_casp as casp7
from clipfam import phase7_run as run7
from clipfam import realbench
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_step_b_decision as dec_b
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7c_decision as rules

_LOG = logging.getLogger(__name__)

STAGE7C_DIR = pathlib.Path("results/phase7-stage7c")
STAGE7D_DIR = pathlib.Path("results/phase7-stage7d")
OVERLAP_FILE = "pixmo-overlap.json"
CONTROLS_FILE = "controls.json"
DECISION_FILE = "decision.json"
RULES_COMMIT = "f827bdc"
"""Commit of the decision rules, pushed before any run code existed."""
BASE = "siglip2-gopt-384"
CASP_R1 = "casp-r1"
CASP_R1_ADAPTER = pathlib.Path(
    "results/phase6-casp/casp-r1/selected_inference.pt"
)
STD_LORA_ARMS = tuple(f"p7c-std-lora-seed{seed}" for seed in rules.SEEDS)
SINGLE_NEGATIVE_ARMS = tuple(
    f"p7c-single-neg-seed{seed}" for seed in rules.SEEDS
)
MODELS = (BASE, CASP_R1, *STD_LORA_ARMS, *SINGLE_NEGATIVE_ARMS)
NATURAL_COUNT_ARMS = tuple(arm.run_name for arm in casp7.STAGE7D_ARMS)
"""Stage 7D arms: `controls` scores them, the Stage 7C summary does not."""
SECONDARY_STEP = 200
D_NAT = "D_nat"
PIXMO = "PixMo-Count"
PIXMO_SPLITS = ("pixmo-test", "pixmo-val")
BASE_DEV_REFERENCE = {"d_nat_correct": 130, "d_ret_r1": 73.4}
"""Phase 6 Dev values of the frozen base, checked after a new measurement."""
MAX_REPLAY_DIFFERENCE = 2
"""Items by which a repeated score may differ from its registered count."""

FloatArray = npt.NDArray[np.float64]


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(phase4_run._read(path))
    return loaded


def _write_arrays(
    path: pathlib.Path, arrays: Mapping[str, npt.NDArray[Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    save: Any = np.savez_compressed
    save(partial, **arrays)
    partial.replace(path)


def _read_arrays(path: pathlib.Path) -> dict[str, npt.NDArray[Any]]:
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_base_dev(
    base_name: str = BASE,
    *,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    cache_dir: pathlib.Path = p6_train.PHASE6_CACHE_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Writes the Dev record of a frozen base without teacher embeddings.

    The measurement is the one of `phase6_train_run.run_teacher_cache`, which
    also embeds 200,000 replay pairs that standard LoRA never reads.

    Args:
        base_name: The base.
        data_dir: Prepared Phase 6 data.
        cache_dir: Phase 6 cache directory, which receives the record.
        phase5_data_dir: Phase 5 data directory with the COCO images.
        phase5_cache_dir: Phase 5 cache directory with the COCO hashes.
        split_dir: The Phase 5 Dev split.
        device: Torch device.
        batch_size: Images per forward pass.

    Returns:
        The record, an existing one unchanged.
    """
    path = cache_dir / "teacher" / base_name / "base_dev.json"
    if path.is_file():
        _LOG.info("Keeping existing Dev record %s", path)
        return _read_json(path)
    torch_device = torch.device(device)
    loaded, _ = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    d_ret, _ = p6_train.load_d_ret(data_dir / "d_ret.parquet")
    metrics = p6_train.evaluate_dev_suite(
        p6_train.AutocastEncoder(loaded.towers, torch_device),
        d_nat=p6_train._load_natural_items(
            data_dir / "d_nat.json", data_dir / "nat_images"
        ),
        d_b=p6_train._load_clean_d_b(
            split_dir=split_dir,
            phase5_data_dir=phase5_data_dir,
            phase5_cache_dir=phase5_cache_dir,
            phase6_cache_dir=cache_dir,
        ),
        d_ret_images=[p4.decode_rgb(sample.image) for sample in d_ret],
        d_ret_captions=[sample.caption for sample in d_ret],
    ).as_dict()
    for key, expected in BASE_DEV_REFERENCE.items():
        if base_name == BASE and abs(metrics[key] - expected) > 1e-6:
            _LOG.warning("Dev %s is %s, not %s", key, metrics[key], expected)
    record = {
        "base_name": base_name,
        "checkpoint_pin": loaded.checkpoint_pin,
        "precision": "bf16" if torch_device.type == "cuda" else "fp32",
        "replay_count": None,
        "dev_suite": metrics,
    }
    _write_json(path, record)
    del loaded
    _free_memory()
    return record


def fetch_pixmo() -> tuple[
    dict[str, tuple[pathlib.Path, ...]], tuple[phase3_registry.CountItem, ...]
]:
    """Fetches both PixMo-Count splits and checks them against their table.

    The mirror's image bytes do not have the hash stored in their row (see
    `docs/reference.md`), so items are keyed by the hash of the bytes, as in
    Phase 3.

    Returns:
        The shards per split, and the items of the test and then the
        validation split.

    Raises:
        ValueError: A shard fails its pin, or a row does not match the
            official table.
    """
    official = phase3_registry.fetch_dataset_files("pixmo-official")
    shards: dict[str, tuple[pathlib.Path, ...]] = {}
    items: list[phase3_registry.CountItem] = []
    for split, table in zip(PIXMO_SPLITS, official, strict=True):
        shards[split] = phase3_registry.fetch_dataset_files(split)
        phase3_pipeline.verify_pixmo_rows(
            shards[split],
            table,
            expected_rows=phase3_pipeline.PIXMO_EXPECTED_ROWS[split],
            split=split,
        )
        items.extend(realbench.scan_pixmo(shards[split], split).items)
    return shards, tuple(items)


def pixmo_images(
    shards: Mapping[str, Sequence[pathlib.Path]],
    items: Sequence[phase3_registry.CountItem],
) -> Iterator[tuple[str, bytes]]:
    """Yields each distinct PixMo-Count image once.

    Args:
        shards: The shards per split.
        items: The items of all splits.

    Yields:
        The hash and bytes of each image, in the order of first use.
    """
    pending = {item.image_sha256 for item in items}
    for split in PIXMO_SPLITS:
        wanted = frozenset(pending)
        for digest, data in realbench.iter_images(
            shards[split], split, wanted=wanted
        ):
            pending.discard(digest)
            yield digest, data


def overlap_by_pool(
    images: Mapping[str, int], pools: Mapping[str, Iterable[int]]
) -> dict[str, list[str]]:
    """Finds the images that lie near an image of each pool.

    Args:
        images: Difference hash of each image, by identifier.
        pools: Difference hashes of the images of each pool.

    Returns:
        For each pool, the sorted identifiers with a pool image within
        `DHASH_MAX_DISTANCE`.
    """
    index: near_index.NearIndex[str] = near_index.NearIndex()
    for name, value in images.items():
        index.add(value, name)
    return {
        pool: sorted({name for value in hashes for name in index.near(value)})
        for pool, hashes in pools.items()
    }


def _hash(data: bytes) -> int:
    return p4.difference_hash(p4.decode_rgb(data))


def _hashes(images: Iterable[bytes]) -> Iterator[int]:
    return phase5_data.read_ahead(
        (functools.partial(_hash, data) for data in images),
        os.cpu_count() or 1,
    )


def _hex_hashes(items: Iterable[Mapping[str, Any]]) -> Iterator[int]:
    return (int(str(item["dhash"]), 16) for item in items)


def _replay_images(replay_dir: pathlib.Path) -> Iterator[bytes]:
    for path in p5_b.ReplayPool(replay_dir)._paths:
        for sample in phase5_replay._read_store(path):
            yield sample.image


def run_pixmo_overlap(
    *,
    out_dir: pathlib.Path = STAGE7C_DIR,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
) -> dict[str, Any]:
    """Lists the PixMo-Count images near any training or Dev image.

    Args:
        out_dir: Stage 7C results directory.
        data_dir: Prepared Phase 6 data.
        phase5_cache_dir: Phase 5 cache directory with the COCO hashes.
        split_dir: The Phase 5 Dev split.

    Returns:
        The images removed, in total and by pool, and the items kept.
    """
    path = out_dir / OVERLAP_FILE
    if path.is_file():
        _LOG.info("Keeping existing overlap record %s", path)
        return _read_json(path)
    shards, items = fetch_pixmo()
    images = {
        digest: _hash(data) for digest, data in pixmo_images(shards, items)
    }
    coco = {
        int(key): int(str(value), 16)
        for key, value in _read_json(phase5_cache_dir / "dhash-coco.json")[
            "hashes"
        ].items()
    }
    grounded = _read_json(data_dir / "coco_grounded.json")["cells"]
    crops = _read_json(data_dir / "crops_index.json")["categories"]
    d_b = phase5_data.load_split(split_dir).dev.half("D_b")
    _, d_ret = p6_train.load_d_ret(data_dir / "d_ret.parquet")
    pools: dict[str, Iterable[int]] = {
        "natural": _hex_hashes(
            _read_json(data_dir / "natural_train.json")["items"]
        ),
        "coco_grounded": (
            coco[image] for image in {int(row["image_id"]) for row in grounded}
        ),
        "crops": _hashes(
            (data_dir / name).read_bytes()
            for names in crops.values()
            for name in names
        ),
        "cc3m_replay": _hashes(_replay_images(data_dir / "replay")),
        "d_nat": _hex_hashes(_read_json(data_dir / "d_nat.json")["items"]),
        "d_b": (coco[image] for image in {row.image_id for row in d_b}),
        "d_ret": iter(d_ret.values()),
    }
    near = overlap_by_pool(images, pools)
    removed = sorted({name for names in near.values() for name in names})
    record = {
        "post_hoc": True,
        "max_distance": p4.DHASH_MAX_DISTANCE,
        "items": len(items),
        "images": len(images),
        "removed_images_by_pool": {k: len(v) for k, v in near.items()},
        "removed_image_sha256": removed,
        "kept_items": sum(
            item.image_sha256 not in set(removed) for item in items
        ),
    }
    _write_json(path, record)
    return record


@dataclasses.dataclass(frozen=True, eq=False)
class ControlSet:
    """One set of images with its caption-swap items under each wording.

    Attributes:
        name: Set name, part of the image cache key.
        identity: Image or file hashes, part of the image cache key.
        rows: Number of images.
        images: Returns the decoded images in order.
        variants: The items per caption wording.
    """

    name: str
    identity: tuple[str, ...]
    rows: int
    images: Callable[[], Iterable[Image.Image]]
    variants: Mapping[str, ctl.SwapSet]


def _swap_variants(
    phrases: Sequence[str], counts: Sequence[int], image_row: Sequence[int]
) -> dict[str, ctl.SwapSet]:
    return {
        name: ctl.swap_set(grid, counts=counts, image_row=image_row)
        for name, grid in ctl.template_grids(phrases).items()
    }


def ranking_sets(
    manifests_dir: pathlib.Path, phase4_data_dir: pathlib.Path
) -> dict[str, p5_b.ScoringSet]:
    """Returns T1 and T3 as `phase7_run` scores them.

    Args:
        manifests_dir: Directory of the Phase 4 manifests.
        phase4_data_dir: Phase 4 image store, read only for the images.

    Returns:
        The sets by name.
    """
    read = phase4_run.ImageStore(phase4_data_dir).read
    t1 = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3 = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    return {
        phase5_run.T1_SET: p5_b.manifest_set(phase5_run.T1_SET, t1, read),
        phase5_run.T3_SET: p5_b.manifest_set(phase5_run.T3_SET, t3, read),
    }


def _ranking_control(scoring: p5_b.ScoringSet) -> ControlSet:
    row = {image: i for i, image in enumerate(scoring.image_ids)}
    return ControlSet(
        name=scoring.name,
        identity=scoring.image_sha256,
        rows=len(scoring.image_ids),
        images=scoring.images,
        variants=_swap_variants(
            [scoring.plurals[name] for name in scoring.category],
            scoring.count,
            [row[image] for image in scoring.image],
        ),
    )


def _t2_control() -> ControlSet:
    shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    data = phase5_run.countbench_rows((shard,))
    return ControlSet(
        name=phase5_run.T2_SET,
        identity=data.identity,
        rows=len(data.texts),
        images=data.images,
        variants={
            ctl.READOUT: ctl.swap_set(
                [
                    countbench.candidate_captions(text, count)
                    for text, count in zip(data.texts, data.counts, strict=True)
                ],
                counts=data.counts,
                image_row=range(len(data.texts)),
            )
        },
    )


def _t4_control(
    manifest_path: pathlib.Path, images_dir: pathlib.Path
) -> ControlSet:
    items = t4.load_t4_manifest(manifest_path).items
    return ControlSet(
        name=t4.T4_SET,
        identity=tuple(item.image_sha256 for item in items),
        rows=len(items),
        images=lambda: (
            p4.decode_rgb(
                (images_dir / f"{item.image_sha256}.bin").read_bytes()
            )
            for item in items
        ),
        variants={
            ctl.READOUT: ctl.swap_set(
                [
                    countbench.candidate_captions(item.caption, item.count)
                    for item in items
                ],
                counts=[item.count for item in items],
                image_row=range(len(items)),
            )
        },
    )


def _d_nat_control(data_dir: pathlib.Path) -> ControlSet:
    items = p6_train._load_natural_items(
        data_dir / "d_nat.json", data_dir / "nat_images"
    )
    images = {item.image_sha256: item.image_bytes for item in items}
    row = {digest: i for i, digest in enumerate(images)}
    return ControlSet(
        name=D_NAT,
        identity=tuple(images),
        rows=len(images),
        images=lambda: map(p4.decode_rgb, images.values()),
        variants={
            ctl.READOUT: ctl.swap_set(
                [item.candidates for item in items],
                counts=[item.count for item in items],
                image_row=[row[item.image_sha256] for item in items],
            )
        },
    )


def _pixmo_control(
    shards: Mapping[str, Sequence[pathlib.Path]],
    items: Sequence[phase3_registry.CountItem],
) -> ControlSet:
    order = tuple(dict.fromkeys(item.image_sha256 for item in items))
    row = {digest: i for i, digest in enumerate(order)}

    def images() -> Iterator[Image.Image]:
        for position, (digest, data) in enumerate(pixmo_images(shards, items)):
            if order[position] != digest:
                raise p4.IntegrityError("PixMo images are out of item order")
            yield p4.decode_rgb(data)

    return ControlSet(
        name=PIXMO,
        identity=order,
        rows=len(order),
        images=images,
        variants=_swap_variants(
            [item.noun_phrase for item in items],
            [item.count for item in items],
            [row[item.image_sha256] for item in items],
        ),
    )


@dataclasses.dataclass(frozen=True, eq=False)
class SetEmbeddings:
    """Unit embeddings of the images and captions of one set.

    Attributes:
        image_x: One row per image.
        text_x: One row per caption of `texts`.
        texts: Every caption of the set's wordings, once.
    """

    image_x: FloatArray
    text_x: FloatArray
    texts: tuple[str, ...]

    def similarity(self, swap: ctl.SwapSet) -> FloatArray:
        """Returns the cosine of every image to every caption of `swap`."""
        position = {text: i for i, text in enumerate(self.texts)}
        rows = [position[text] for text in swap.texts]
        table: FloatArray = self.image_x @ self.text_x[rows].T
        return table

    def cosines(self, swap: ctl.SwapSet) -> FloatArray:
        """Returns the cosine of every item to its nine captions."""
        return ctl.item_cosines(swap, self.similarity(swap))


def embed_control_set(
    loaded: phase5_run.LoadedEncoder,
    control: ControlSet,
    cache: pathlib.Path,
) -> SetEmbeddings:
    """Embeds one set, its images through the validated image cache.

    Args:
        loaded: The model.
        control: The set.
        cache: Image cache file, which `phase7_run` may have written.

    Returns:
        The embeddings.
    """
    texts = tuple(
        dict.fromkeys(
            text for swap in control.variants.values() for text in swap.texts
        )
    )
    return SetEmbeddings(
        image_x=phase5_run.cached_images(
            loaded.towers,
            control.images,
            count=control.rows,
            path=cache,
            key=phase5_run.embedding_key(
                control.name,
                control.identity,
                loaded.checkpoint_pin,
                loaded.preprocess,
            ),
        ),
        text_x=phase5_run._unit_texts(loaded.towers, texts),
        texts=texts,
    )


def split_towers(
    base: SetEmbeddings, adapted: SetEmbeddings
) -> dict[str, SetEmbeddings]:
    """Pairs each adapted tower with the other tower of the frozen base.

    Args:
        base: Embeddings of a set under the frozen base.
        adapted: Embeddings of the same set under the adapted model.

    Returns:
        `vision_only` and `text_only`, named after the adapted tower.

    Raises:
        ValueError: The two do not hold the same captions and images.
    """
    if base.texts != adapted.texts or len(base.image_x) != len(adapted.image_x):
        raise ValueError("the towers were scored on different items")
    return {
        "vision_only": SetEmbeddings(adapted.image_x, base.text_x, base.texts),
        "text_only": SetEmbeddings(base.image_x, adapted.text_x, base.texts),
    }


def _save_embeddings(path: pathlib.Path, x: SetEmbeddings) -> None:
    _write_arrays(
        path,
        {
            "image_x": x.image_x,
            "text_x": x.text_x,
            "texts": np.array(x.texts, dtype=np.str_),
        },
    )


def _load_embeddings(path: pathlib.Path) -> SetEmbeddings:
    stored = _read_arrays(path)
    return SetEmbeddings(
        image_x=stored["image_x"],
        text_x=stored["text_x"],
        texts=tuple(str(text) for text in stored["texts"]),
    )


SPLIT_SETS = (phase5_run.T2_SET, PIXMO)
"""Sets of the tower split and of the secondary step-200 weights."""


def _primary(control: ControlSet) -> str:
    return ctl.PRIMARY_TEMPLATE if control.name == PIXMO else ctl.READOUT


@dataclasses.dataclass(frozen=True, eq=False)
class ModelScores:
    """What the GPU stage keeps of one model.

    Attributes:
        arrays: Cosines of each item to its captions, by set and wording, and
            the true counts. No array comes from T4.
        blind: `phase7c_controls.blind_record` of T2 and T4.
        split_x: Embeddings of `SPLIT_SETS`, for the tower split.
    """

    arrays: dict[str, npt.NDArray[Any]]
    blind: dict[str, dict[str, Any]]
    split_x: dict[str, SetEmbeddings]


def score_model(
    loaded: phase5_run.LoadedEncoder,
    controls: Iterable[ControlSet],
    cache_of: Callable[[str], pathlib.Path],
) -> ModelScores:
    """Scores one model on every set.

    Args:
        loaded: The model.
        controls: The sets.
        cache_of: Image cache file of a set, by set name.

    Returns:
        The cosines, the image-blind aggregates and the embeddings that the
        tower split needs.
    """
    arrays: dict[str, npt.NDArray[Any]] = {}
    blind: dict[str, dict[str, Any]] = {}
    split_x: dict[str, SetEmbeddings] = {}
    for control in controls:
        x = embed_control_set(loaded, control, cache_of(control.name))
        if control.name in (phase5_run.T2_SET, t4.T4_SET):
            swap = control.variants[ctl.READOUT]
            blind[control.name] = ctl.blind_record(swap, x.similarity(swap))
        if control.name in SPLIT_SETS:
            split_x[control.name] = x
        if control.name == t4.T4_SET:
            continue
        for variant, swap in control.variants.items():
            arrays[f"{control.name}.{variant}"] = x.cosines(swap)
            arrays[f"{control.name}.truth"] = swap.truth
    return ModelScores(arrays, blind, split_x)


def adapter_path(model: str, casp_dir: pathlib.Path) -> pathlib.Path | None:
    """Returns the selected adapter of a model, or None for the frozen base.

    Args:
        model: One of `MODELS` or `NATURAL_COUNT_ARMS`.
        casp_dir: Directory of the trained arms.

    Raises:
        ValueError: The model is not part of Stage 7C or 7D.
    """
    if model not in (*MODELS, *NATURAL_COUNT_ARMS):
        raise ValueError(f"unknown Stage 7C model {model!r}")
    if model == BASE:
        return None
    if model == CASP_R1:
        return CASP_R1_ADAPTER
    return casp_dir / model / "selected_inference.pt"


def registered_correct(model: str, casp_dir: pathlib.Path) -> dict[str, int]:
    """Returns the T2 and T4 items a model is recorded to get right.

    Args:
        model: One of `MODELS` or `NATURAL_COUNT_ARMS`.
        casp_dir: Directory of the trained arms, with their evaluations.

    Returns:
        The correct items by set name.
    """
    if model == BASE:
        pair = (rules.BASE_T2_CORRECT, rules.BASE_T4_CORRECT)
    elif model == CASP_R1:
        pair = (rules.CASP_T2_CORRECT[0], rules.CASP_T4_CORRECT[0])
    else:
        scores = _read_json(casp_dir / model / "eval_merged.json")["scores"]
        pair = (int(scores["t2"]["correct"]), int(scores["t4"]["correct"]))
    return dict(zip((phase5_run.T2_SET, t4.T4_SET), pair, strict=True))


def check_replay(
    blind: Mapping[str, Mapping[str, Any]], registered: Mapping[str, int]
) -> None:
    """Checks that a model repeats its registered T2 and T4 counts.

    Args:
        blind: The image-blind records, which hold the real-image counts.
        registered: The registered counts by set name.

    Raises:
        ValueError: A count is off by more than `MAX_REPLAY_DIFFERENCE`.
    """
    for name, expected in registered.items():
        seen = int(blind[name]["seen_correct"])
        if abs(seen - expected) > MAX_REPLAY_DIFFERENCE:
            raise ValueError(f"{name}: {seen} correct, registered {expected}")


def run_controls(
    model: str,
    *,
    out_dir: pathlib.Path | None = None,
    casp_dir: pathlib.Path = run7.CASP7_DIR,
    cache_dir: pathlib.Path = run7.CACHE7_DIR,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores one model for every control and saves what the summary needs.

    Args:
        model: One of `MODELS` or `NATURAL_COUNT_ARMS`; the frozen base must
            come first.
        out_dir: Results directory, by default the one of the model's stage.
        casp_dir: Directory of the trained arms and their evaluations.
        cache_dir: Phase 7 embedding cache directory.
        data_dir: Prepared Phase 6 data.
        p6_audit_dir: Directory of the sealed T4 manifest.
        t4_images_dir: Directory of the sealed T4 images.
        phase4_data_dir: Phase 4 image store.
        manifests_dir: Directory of the Phase 4 manifests.
        device: Torch device.
        batch_size: Images per forward pass.

    Returns:
        The aggregate record written to `controls/<model>.json`.

    Raises:
        ValueError: The model is unknown or does not repeat its registered T2
            or T4 count.
        FileNotFoundError: The base has not been scored yet.
    """
    if out_dir is None:
        out_dir = STAGE7D_DIR if model in NATURAL_COUNT_ARMS else STAGE7C_DIR
    record_path = out_dir / "controls" / f"{model}.json"
    base_x_paths = {
        name: cache_dir / "controls" / BASE / f"split-{name.lower()}.npz"
        for name in SPLIT_SETS
    }
    # A later runtime gets the results back but not the cache.
    missing = [str(p) for p in base_x_paths.values() if not p.is_file()]
    if record_path.is_file() and not (model == BASE and missing):
        _LOG.info("Keeping existing controls %s", record_path)
        return _read_json(record_path)
    if model != BASE and missing:
        raise FileNotFoundError(f"run the controls of {BASE} first: {missing}")
    adapter = adapter_path(model, casp_dir)
    registered = registered_correct(model, casp_dir)
    own_cache = cache_dir / "controls" / model
    if model in casp7.ARMS_BY_NAME:
        shared_cache = cache_dir / "eval_arm" / model
    else:
        shared_cache = own_cache
    shards, pixmo_items = fetch_pixmo()
    ranking = ranking_sets(manifests_dir, phase4_data_dir)
    controls = {
        control.name: control
        for control in (
            _t2_control(),
            _t4_control(p6_audit_dir / audit6.T4_MANIFEST_FILE, t4_images_dir),
            _d_nat_control(data_dir),
            _pixmo_control(shards, pixmo_items),
            *(_ranking_control(scoring) for scoring in ranking.values()),
        )
    }

    def cache_of(name: str) -> pathlib.Path:
        shared = name in (
            phase5_run.T1_SET,
            phase5_run.T2_SET,
            phase5_run.T3_SET,
            t4.T4_SET,
        )
        return (shared_cache if shared else own_cache) / f"{name.lower()}.npz"

    meta: dict[str, Any] | None = None
    if adapter is None:
        loaded, _ = p6_train.load_phase6_base(
            BASE, device=device, batch_size=batch_size
        )
    else:
        loaded, meta, _ = run7._load_merged_casp_encoder(
            adapter, device=device, batch_size=batch_size
        )
    scores = score_model(loaded, controls.values(), cache_of)
    check_replay(scores.blind, registered)
    arrays = scores.arrays
    arrays[f"{PIXMO}.image_sha256"] = np.array(
        [item.image_sha256 for item in pixmo_items], dtype=np.str_
    )
    logit_scale = loaded.towers.logit_scale()
    checkpoint_pin = loaded.checkpoint_pin
    del loaded
    _free_memory()

    for name, x in scores.split_x.items():
        swap = controls[name].variants[_primary(controls[name])]
        if model == BASE:
            _save_embeddings(base_x_paths[name], x)
            continue
        base_x = _load_embeddings(base_x_paths[name])
        for tower, mixed in split_towers(base_x, x).items():
            arrays[f"{name}.{tower}"] = mixed.cosines(swap)
    if model in casp7.ARMS_BY_NAME:
        loaded, _, _ = run7._load_merged_casp_encoder(
            casp_dir / model / f"adapter-step-{SECONDARY_STEP:05d}.pt",
            device=device,
            batch_size=batch_size,
        )
        for name in SPLIT_SETS:
            control = controls[name]
            x = embed_control_set(
                loaded,
                control,
                own_cache / f"step{SECONDARY_STEP}-{name.lower()}.npz",
            )
            arrays[f"{name}.step{SECONDARY_STEP}"] = x.cosines(
                control.variants[_primary(control)]
            )
        del loaded
        _free_memory()

    _write_arrays(out_dir / "scores" / f"{model}.npz", arrays)
    record = {
        "post_hoc": True,
        "model": model,
        "adapter": meta,
        "checkpoint_pin": checkpoint_pin,
        "logit_scale": logit_scale,
        "registered_correct": registered,
        "image_blind": scores.blind,
    }
    _write_json(record_path, record)
    return record


def _replicates(
    task: tuple[ps.Items, Mapping[str, int], int],
) -> ctl.RhoReplicates:
    items, quotas, replicates = task
    return ctl.rho_replicates(
        items, quotas, ps.image_draws(items.image, replicates)
    )


def ranking_controls(
    scores: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    logit_scales: Mapping[str, float],
    ranking: Mapping[str, p5_b.ScoringSet],
    *,
    replicates: int = ps.BOOTSTRAP,
    workers: int = 1,
) -> dict[str, dict[str, Any]]:
    """Scores T1 and T3 under every wording, with the gain over the base.

    Args:
        scores: The saved arrays of each model, the base included.
        logit_scales: The logit scale of each model.
        ranking: T1 and T3.
        replicates: Image-bootstrap replicates.
        workers: Processes that share the bootstrap.

    Returns:
        For each model and set, the exact accuracy and the count-aware MRR
        with the readout wording and, for each wording, the within-category
        Spearman and its gain over the base with the paired 95% interval.

    Raises:
        ValueError: A saved array does not follow the items of its set.
    """
    wordings = tuple(ctl.template_grids([]))
    tasks: dict[tuple[str, str, str], Any] = {}
    out: dict[str, dict[str, Any]] = {model: {} for model in scores}
    for model, arrays in scores.items():
        for name, scoring in ranking.items():
            count = np.asarray(scoring.count)
            if not np.array_equal(arrays[f"{name}.truth"], count):
                raise ValueError(f"{model}: {name} items differ from the set")
            readout = arrays[f"{name}.{ctl.READOUT}"]
            out[model][name] = {
                "items": len(count),
                "exact_acc": ctl.correct_count(readout, count) / len(count),
                "count_aware_mrr": dec_b.count_aware_mrr(
                    readout, count, np.asarray(scoring.category)
                ),
                "rho_wc": {},
                "gain_over_base": {},
            }
            for wording in wordings:
                items = p5_b._items(
                    scoring,
                    ctl.log2_expectation(
                        arrays[f"{name}.{wording}"], logit_scales[model]
                    ),
                )
                tasks[model, name, wording] = (
                    items,
                    scoring.quotas,
                    replicates,
                )
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_replicates, tasks.values()))
    else:
        results = list(map(_replicates, tasks.values()))
    rho = dict(zip(tasks, results, strict=True))
    for (model, name, wording), value in rho.items():
        out[model][name]["rho_wc"][wording] = value.value
        if model != BASE:
            out[model][name]["gain_over_base"][wording] = ctl.paired_gain(
                rho[BASE, name, wording], value
            )
    return out


def counting_controls(
    arrays: Mapping[str, npt.NDArray[Any]],
    logit_scale: float,
    removed: frozenset[str],
) -> dict[str, Any]:
    """Scores the caption-swap controls of one model from its saved cosines.

    Args:
        arrays: The saved arrays of the model.
        logit_scale: Its logit scale.
        removed: Hashes of the PixMo-Count images near a training or Dev
            image.

    Returns:
        Correct T2 items as they are, after number offsets fitted on the
        natural Dev items, with one adapted tower and at the secondary step;
        and the same for the kept PixMo-Count items, for every wording.
    """
    t2 = phase5_run.T2_SET
    truth = arrays[f"{t2}.truth"]
    offsets = ctl.fit_offsets(
        arrays[f"{D_NAT}.{ctl.READOUT}"], arrays[f"{D_NAT}.truth"], logit_scale
    )
    kept = ~np.isin(arrays[f"{PIXMO}.image_sha256"], sorted(removed))
    pixmo_truth = arrays[f"{PIXMO}.truth"][kept]
    extra = ("vision_only", "text_only", f"step{SECONDARY_STEP}")

    def t2_correct(name: str) -> int:
        return ctl.correct_count(arrays[f"{t2}.{name}"], truth)

    def pixmo_correct(name: str) -> int:
        return ctl.correct_count(arrays[f"{PIXMO}.{name}"][kept], pixmo_truth)

    return {
        "t2": {
            "items": len(truth),
            "correct": t2_correct(ctl.READOUT),
            "with_offsets": ctl.correct_count(
                logit_scale * arrays[f"{t2}.{ctl.READOUT}"] + offsets, truth
            ),
            "offsets": offsets.tolist(),
            **{k: t2_correct(k) for k in extra if f"{t2}.{k}" in arrays},
        },
        "pixmo_count": {
            "items": int(kept.sum()),
            "primary_wording": ctl.PRIMARY_TEMPLATE,
            "correct": {k: pixmo_correct(k) for k in ctl.template_grids([])},
            **{k: pixmo_correct(k) for k in extra if f"{PIXMO}.{k}" in arrays},
        },
    }


def _when_complete(
    names: Sequence[str], present: Iterable[str], decide: Callable[[], Any]
) -> Any:
    return decide() if set(names) <= set(present) else None


def decide_all(
    table: Mapping[str, Mapping[str, Any]],
    evaluations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Applies the committed rules, leaving a rule empty until its runs exist.

    Args:
        table: The control table of each scored model.
        evaluations: The `scores` of `eval_merged.json` of each trained arm.

    Returns:
        One entry per rule, None where a run is missing.
    """

    def t2(names: Sequence[str]) -> list[int]:
        return [int(evaluations[name]["t2"]["correct"]) for name in names]

    def gain() -> dict[str, Any]:
        return rules.decide_gain(
            [
                rules.SeedResult(
                    t2_correct=int(evaluations[name]["t2"]["correct"]),
                    in10k_pct=float(evaluations[name]["imagenet_10k"]["top1"]),
                    flickr_pct=float(evaluations[name]["flickr_1k"]["r1"]),
                )
                for name in STD_LORA_ARMS
            ],
            seed1_in50k_pct=float(
                evaluations[STD_LORA_ARMS[0]]["imagenet_50k"]["top1"]
            ),
        )

    def recipes() -> dict[str, Any]:
        std_lora = t2(STD_LORA_ARMS)
        pairs = {
            "std_lora_minus_casp": (std_lora, list(rules.CASP_T2_CORRECT)),
            "std_lora_minus_single_negative": (
                std_lora,
                t2(SINGLE_NEGATIVE_ARMS),
            ),
        }
        adjusted = rules.holm([rules.welch_p(*pair) for pair in pairs.values()])
        return {
            name: rules.compare_recipes(*pair, p_holm=p)
            for (name, pair), p in zip(pairs.items(), adjusted, strict=True)
        }

    def calibration() -> dict[str, Any]:
        return rules.decide_calibration(
            table[BASE]["t2"]["with_offsets"], t2(STD_LORA_ARMS)
        )

    def outside() -> dict[str, Any]:
        def correct(name: str) -> int:
            by_wording = table[name]["pixmo_count"]["correct"]
            return int(by_wording[ctl.PRIMARY_TEMPLATE])

        return rules.decide_outside_set(
            correct(BASE), [correct(name) for name in STD_LORA_ARMS]
        )

    def t4_headline(name: str) -> dict[str, Any]:
        base, model = (
            table[key]["image_blind"][t4.T4_SET] for key in (BASE, name)
        )
        return rules.decide_t4_headline(
            blind_base=base["mean_image_correct"],
            blind_model=model["mean_image_correct"],
            seen_base=base["seen_correct"],
            seen_model=model["seen_correct"],
        )

    def wordings(name: str, set_name: str) -> dict[str, Any]:
        gains = table[name]["ranking"][set_name]["gain_over_base"]
        digits = rules.decide_templates(
            {ctl.DIGITS: _interval(gains[ctl.DIGITS])}
        )
        return {
            **rules.decide_templates(
                {key: _interval(gains[key]) for key in ctl.UNSEEN_TEMPLATES}
            ),
            "digits_verdict": digits["verdict"],
        }

    adapted = [name for name in table if name != BASE]
    headline = {name: t4_headline(name) for name in adapted}
    by_wording = {
        name: {key: wordings(name, key) for key in table[name]["ranking"]}
        for name in adapted
    }
    return {
        "primary_gain": _when_complete(STD_LORA_ARMS, evaluations, gain),
        "recipes": _when_complete(
            (*STD_LORA_ARMS, *SINGLE_NEGATIVE_ARMS), evaluations, recipes
        ),
        "calibration": _when_complete(STD_LORA_ARMS, evaluations, calibration),
        "outside_set": _when_complete(STD_LORA_ARMS, table, outside),
        "t4_headline": headline,
        "t4_headline_std_lora": _when_complete(
            STD_LORA_ARMS,
            table,
            lambda: _shared_verdict(
                [headline[name]["verdict"] for name in STD_LORA_ARMS],
                "t4_stays",
                "t4_leaves_abstract",
            ),
        ),
        "wordings": by_wording,
        "wordings_std_lora": _when_complete(
            STD_LORA_ARMS,
            table,
            lambda: {
                key: _shared_verdict(
                    [
                        by_wording[name][key]["verdict"]
                        for name in STD_LORA_ARMS
                    ],
                    "robust",
                    "template_dependent",
                )
                for key in by_wording[STD_LORA_ARMS[0]]
            },
        ),
    }


def _interval(gain: Mapping[str, Any]) -> tuple[float, float]:
    """Returns the interval of a gain; an undefined one fails every rule."""
    if gain["low"] is None or gain["high"] is None:
        return (float("-inf"), float("inf"))
    return (float(gain["low"]), float(gain["high"]))


def _shared_verdict(verdicts: Sequence[str], good: str, bad: str) -> str:
    """A recipe holds a verdict only when each of its seeds does."""
    return good if all(verdict == good for verdict in verdicts) else bad


def run_summary(
    *,
    out_dir: pathlib.Path = STAGE7C_DIR,
    casp_dir: pathlib.Path = run7.CASP7_DIR,
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    replicates: int = ps.BOOTSTRAP,
    workers: int = 1,
) -> dict[str, Any]:
    """Writes the control table and the decisions from the saved files.

    Args:
        out_dir: Stage 7C results directory.
        casp_dir: Directory of the arm evaluations.
        manifests_dir: Directory of the Phase 4 manifests.
        phase4_data_dir: Phase 4 image store; no image is read.
        replicates: Image-bootstrap replicates.
        workers: Processes that share the bootstrap.

    Returns:
        The decisions.

    Raises:
        FileNotFoundError: The base or the overlap record is missing.
    """
    removed = frozenset(
        _read_json(out_dir / OVERLAP_FILE)["removed_image_sha256"]
    )
    names = [
        name
        for name in MODELS
        if (out_dir / "controls" / f"{name}.json").is_file()
    ]
    if BASE not in names:
        raise FileNotFoundError(f"no controls of {BASE} in {out_dir}")
    records = {
        name: _read_json(out_dir / "controls" / f"{name}.json")
        for name in names
    }
    arrays = {
        name: _read_arrays(out_dir / "scores" / f"{name}.npz") for name in names
    }
    scales = {name: float(records[name]["logit_scale"]) for name in names}
    ranking = ranking_controls(
        arrays,
        scales,
        ranking_sets(manifests_dir, phase4_data_dir),
        replicates=replicates,
        workers=workers,
    )
    table = {
        name: {
            "adapter": records[name]["adapter"],
            "image_blind": records[name]["image_blind"],
            **counting_controls(arrays[name], scales[name], removed),
            "ranking": ranking[name],
        }
        for name in names
    }
    evaluations = {
        name: _read_json(casp_dir / name / "eval_merged.json")["scores"]
        for name in (*STD_LORA_ARMS, *SINGLE_NEGATIVE_ARMS)
        if (casp_dir / name / "eval_merged.json").is_file()
    }
    _write_json(
        out_dir / CONTROLS_FILE,
        {"post_hoc": True, "replicates": replicates, "models": table},
    )
    decisions = {
        "post_hoc": True,
        "rules": "src/clipfam/analysis/phase7c_decision.py",
        "rules_commit": RULES_COMMIT,
        **decide_all(table, evaluations),
    }
    _write_json(out_dir / DECISION_FILE, decisions)
    return decisions


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for `python -m clipfam.phase7c_run`."""
    parser = argparse.ArgumentParser(description="Phase 7 Stage 7C runner.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("base-dev", "pixmo-overlap", "controls", "summary"),
    )
    parser.add_argument("--model", choices=(*MODELS, *NATURAL_COUNT_ARMS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the Stage 7C stages."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "base-dev":
        run_base_dev(device=args.device, batch_size=args.batch_size)
    elif args.stage == "pixmo-overlap":
        run_pixmo_overlap()
    elif args.stage == "controls":
        if args.model is None:
            parser.error("--model is required for --stage controls")
        run_controls(args.model, device=args.device, batch_size=args.batch_size)
    else:
        run_summary(workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
