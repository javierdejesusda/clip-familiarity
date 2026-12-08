"""Runs Phase 5 step A, the step-A decisions and gate S2.

Protocol sections 2 to 4 as four stages: `smoke` (the throughput smoke test
and the step-A projection with its drop clause), `step-a` (per-encoder T2,
T1, T3, the D probe and the initial loader parity), `decide` (the
near-threshold fixed point, the kill rule, C*, the parity-failed labels and
the base) and `s2` (gate S2 on the chosen base). Results are written
atomically under `results/phase5-step-a/` and `results/phase5-s2/`; Phase 4
results are only read.
"""

import argparse
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import gc
import hashlib
import importlib.metadata
import itertools
import json
import logging
import operator
import pathlib
import time
from types import MappingProxyType
from typing import Any
from typing import Protocol
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch

from clipfam import countbench
from clipfam import covariates
from clipfam import embed
from clipfam import fetch
from clipfam import models
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_devsplit
from clipfam import phase5_parity
from clipfam import phase5_registry as reg
from clipfam import phase5_s2
from clipfam import phase5_tokens
from clipfam.analysis import _arrays
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_decision as dec
from clipfam.analysis import phase5_metrics as pm

type IntArray = npt.NDArray[np.int64]
type FloatArray = npt.NDArray[np.float64]

_LOG = logging.getLogger(__name__)

STEP_A_RUN = "phase5-step-a"
"""Results directory of step A and the decisions."""
STAGES = ("smoke", "step-a", "decide", "s2")
LOADER_FIX_EXIT = 3
"""Exit code of a decide stage stopped for an owed loader fix."""
S2_RUN = "phase5-s2"
"""Results directory of gate S2."""
SPLIT_RUN = phase5_data.SPLIT_RUN
"""Results directory `phase5_data.load_split` reads the split from."""
DREF_CHUNK = 128
"""D items decoded and detected per D_ref batch."""
DECISION = "decision.json"
DECIDE_STATE = "decide-state.json"
"""State of a decide stage stopped for a loader fix."""
SMOKE = "smoke.json"
PROJECTION = "projection.json"
SMOKE_SECONDS = 300.0
"""The 5-minute throughput smoke test, shared equally by the encoders."""
SMOKE_IMAGES = 32
"""Images of the fixed smoke sample: the first D images by id."""
SMOKE_IMAGE_SHARE = 0.8
"""Share of an encoder's smoke time spent on images; texts get the rest."""
TEXT_BATCH = 256
PROJECTION_METHOD = (
    "Each encoder is loaded once (load time measured) and, after one untimed "
    "warm-up image and text, embeds a fixed sample of the first 32 D images "
    "(JPEG decoding included on every pass) for 80% of its equal share of "
    "the 300-second smoke test and the readout captions of the D categories "
    "for the other 20%. One D probe fit (probe_scores: 5 folds, RidgeCV over "
    "PROBE_ALPHAS) on a seeded synthetic unit-normalized float32 matrix with "
    "the counts and image ids of every D item is timed once per embedding "
    "width, outside the smoke shares. Projected seconds per encoder = images "
    "/ images per second + texts / texts per second + loads x load seconds "
    "+ probe fits x probe fit seconds, summed over every stage: T2 (images "
    "and candidate captions, one load), T1 and T3 (ranking images, readout "
    "s and Q4 prompts), the D probe (images and one probe fit, not run when "
    "the drop clause reduces the encoder to T2 and parity), the "
    "initial parity subset with its classifier prompts (templates x 1,000 "
    "classes) and, as the worst case, a 10,000-image near-threshold check "
    "with one more load for every G-frozen encoder whose initial check is "
    "the 1,000-image one. Throughput is measured per encoder at its own "
    "input resolution, so no extrapolation by resolution is needed; disk "
    "reads and bookkeeping between stages are not timed."
)
T2_SET = "T2"
T1_SET = "T1"
T3_SET = "T3"
D_SET = "D"
T3_UNAVAILABLE_IMAGES = (
    "1252115f208b37f8e9aeb1ecc3399c40882c68d6c2b552b2623b60408cacbb0a",
    "1a80153a3361f254897cbefd0cf5454a0188ce523f3bad0093ae4c02dcf4dd0b",
    "1eb54a58310c87ba0d478f4453f5ed4fd9f3a18a8b827c835b85554872d86782",
    "28a87ff2724342d4bd1deb48a832fad23c65f548c0340ddcdc341f9ac91dd8ce",
    "28f857b2dc6ff16cc212161097e598c6d1eb76189add46f3ac9fb2ee5e06e476",
    "44ad961f07cc7005d83834c7bcd3b2d45d93a224b7a86098a13d0c037d2e71ea",
    "45952814b2a572b97d411ba1b4333ecbdfb3c5145c0560bb5840b4cdb27d67c0",
    "5c61f8d734257e52b0834987c79bfde7d62afa07785d9a833bcca8146ee42ad7",
    "7c3f3ac1c1ce7996083ecf5a4ac871b5c93d0e803edd081613f29ea23d914a9b",
    "7cdaebb84e7c0bcbc6d6bed27c6d6f0c4510ab8bbceef41cbab09236ed45aa71",
    "88f510eca499703a772cd3ae440d77279f0149c6140324c92cc3a2e8ee90305e",
    "9030e968039d0a86d205821d65bfd185ae7b85df04d30c7e01f80d5320256bfc",
    "913d2eeef2cd04a59a6f6bbae9c2e183f2d3d69de9d47dca99e77da158df743a",
    "9b9a9fa56f3bf2588bb1bc03b5c44d4b97f167b0d2dbdddcc65dfe018c121c0d",
    "c4c443b7447d17a1accbd3fb384051d6da81ddec7c967ae716c6c7f8188cb8ac",
    "e066e22fcf469a48a39e146f3ec47c8a00a6d0c30f12b8fb5e9307d95f23c219",
    "e4435fa6d103adb41deda15c2fdd138cf9a7ca261724625ad9c223916aeb7673",
)
"""PixMo-Points ranking images no source serves with their manifest bytes.

Deviation from the protocol's T3 (owner decision of 2026-12-08), recorded
as `t3_excluded` in the step-A and S2 records: step A and S2 score T3 on its
other ranking items with the manifest quotas unchanged, so the `rho_wc`
weights stay fixed. Only these images are left out; any other missing T3
image still fails gate G2.
"""
DROP_REASON = (
    "dropped to T2 and loader parity only: the step-A projection exceeds "
    "4 L4 hours (protocol line 52)"
)

STEP_A_BUDGET_HOURS = 4.0
"""Step-A budget in L4 hours (protocol line 52)."""
DROP_STEPS: tuple[tuple[str, ...], ...] = (
    ("PE-Core-G14-448", "metaclip2-h14-worldwide"),
    ("dfn5b-h14-378",),
)
"""Encoders that drop to T2 and loader parity only, in drop order."""
FULL_CHECK = 10_000
SUBSET_CHECK = 1_000


def special_token_counts(
    tokenizer: models.ClipTokenizer, texts: Sequence[str]
) -> IntArray:
    """Counts the tokens of each text with the tokenizer's special tokens.

    The truncation rule compares these counts with the context length, so
    the start, end or other markers the tokenizer adds are included
    (`embed.token_counts` excludes them).

    Args:
        tokenizer: The encoder's tokenizer.
        texts: Texts to count, used verbatim.

    Returns:
        One count per text.
    """
    return np.fromiter(
        (
            len(tokenizer.encode(text, add_special_tokens=True))
            for text in texts
        ),
        dtype=np.int64,
        count=len(texts),
    )


@dataclasses.dataclass(frozen=True)
class LoadedEncoder:
    """One loaded encoder, as the stages use it.

    Attributes:
        towers: Text and image towers.
        token_counts: Token count of each text with special tokens.
        params: Vision tower, text side and total parameters.
        checkpoint_pin: Identifier of the pinned checkpoint files and of the
            loader fixes applied, bound into every cache key.
        preprocess: Identifier of the image preprocessing.
        handle: The open_clip model, for block-token extraction; None for
            stubs that do not extract tokens.
    """

    towers: pipe.Encoder
    token_counts: Callable[[Sequence[str]], IntArray]
    params: tuple[int, int, int]
    checkpoint_pin: str
    preprocess: str
    handle: models.ModelHandle | None = None


def could_be_base(encoder: reg.Phase5Encoder, vision_params: int) -> bool:
    """Returns whether an encoder could pass the base eligibility rule.

    Every condition of protocol line 58 except loader parity and the D probe
    is known before scoring: G-frozen, a base candidate, an Apache-2.0 or
    MIT license with evidence covering the weights, a corpus of
    `BASE_CORPORA` and a vision tower of at most MAX_VISION_PARAMS.

    Args:
        encoder: Registry entry.
        vision_params: Measured vision tower parameters.
    """
    return (
        encoder.group == reg.G_FROZEN_GROUP
        and encoder.name in reg.BASE_CANDIDATES
        and encoder.license.license_id.lower() in dec.BASE_LICENSES
        and encoder.license.evidence is not None
        and encoder.corpus in dec.BASE_CORPORA
        and vision_params <= dec.MAX_VISION_PARAMS
    )


def initial_parity_size(
    encoder: reg.Phase5Encoder, vision_params: int
) -> int | None:
    """Returns the subset size of an encoder's initial loader parity check.

    Args:
        encoder: Registry entry.
        vision_params: Measured vision tower parameters.

    Returns:
        10,000 for an encoder that could be base-eligible, 1,000 for every
        other G-frozen encoder with a published number, None when no check
        runs (G-tuned, or no published number).
    """
    if encoder.group != reg.G_FROZEN_GROUP or encoder.imagenet is None:
        return None
    return FULL_CHECK if could_be_base(encoder, vision_params) else SUBSET_CHECK


def parity_templates(
    encoder: reg.Phase5Encoder,
) -> phase5_parity.TemplateChoice:
    """Applies the template rule to an encoder's lock-file record.

    The registry records a template set only as OPENAI_TEMPLATES and records
    no card templates, so the recorded set is the 80 OpenAI templates as
    format strings, else open_clip's 80 OpenAI templates by fallback.

    Args:
        encoder: Registry entry with a published number.

    Returns:
        The templates and the rule that chose them.

    Raises:
        ValueError: The encoder has no published number, or its recorded
            template set is unknown.
    """
    if encoder.imagenet is None:
        raise ValueError(f"{encoder.name} has no published number")
    recorded = encoder.imagenet.template_set
    if recorded is None:
        return phase5_parity.choose_templates(None, None)
    if recorded != reg.OPENAI_TEMPLATES:
        raise ValueError(f"{encoder.name}: unknown template set {recorded}")
    return phase5_parity.choose_templates(
        [template("{}") for template in embed.ENSEMBLE_TEMPLATES], None
    )


@dataclasses.dataclass(frozen=True)
class DropDecision:
    """The step-A drop clause of protocol line 52.

    Attributes:
        dropped: Encoders reduced to T2 and loader parity only.
        steps: Each projection evaluated, as (dropped encoders, hours).
        excess_hours: Hours above the budget charged against the 45-hour
            cap, 0 when the projection fits.
        charged_to_cap: Whether step A runs in full with the excess charged.
    """

    dropped: frozenset[str]
    steps: tuple[tuple[frozenset[str], float], ...]
    excess_hours: float
    charged_to_cap: bool

    def as_dict(self) -> dict[str, Any]:
        """Returns the decision with JSON types only."""
        return {
            "dropped": sorted(self.dropped),
            "steps": [
                {"dropped": sorted(names), "hours": hours}
                for names, hours in self.steps
            ],
            "excess_hours": self.excess_hours,
            "charged_to_cap": self.charged_to_cap,
        }


def drop_clause(
    hours: Callable[[frozenset[str]], float],
    budget: float = STEP_A_BUDGET_HOURS,
) -> DropDecision:
    """Applies the drop clause to a projection.

    If the projection exceeds the budget, PE-G and MetaCLIP 2 H drop to T2
    and loader parity only, then DFN5B H; if it still exceeds the budget,
    step A runs in full (nothing dropped) and the excess of the full
    projection over the budget is charged against the 45-hour cap. Parity
    runs and near-threshold checks are never dropped; `hours` keeps them.

    Args:
        hours: Projected L4 hours of step A with the given encoders dropped.
        budget: Step-A budget in L4 hours.

    Returns:
        The drop decision.
    """
    dropped: frozenset[str] = frozenset()
    full = hours(dropped)
    steps = [(dropped, full)]
    if full <= budget:
        return DropDecision(dropped, tuple(steps), 0.0, False)
    for names in DROP_STEPS:
        dropped = dropped | frozenset(names)
        projected = hours(dropped)
        steps.append((dropped, projected))
        if projected <= budget:
            return DropDecision(dropped, tuple(steps), 0.0, False)
    return DropDecision(frozenset(), tuple(steps), full - budget, True)


def ensure_lock(
    path: pathlib.Path,
    imagenet_revision: str,
    *,
    package_versions: Mapping[str, str] | None = None,
) -> None:
    """Writes the lock file once, before any loader parity run.

    Args:
        path: Lock file location.
        imagenet_revision: Revision of the ImageNet-1k validation split the
            parity subsets were read from.
        package_versions: Versions to record; the installed ones when None.

    Raises:
        IntegrityError: An existing lock file records another revision or
            other package versions.
    """
    lock = reg.build_lock(
        package_versions=package_versions, imagenet_revision=imagenet_revision
    )
    if not path.is_file():
        reg.write_lock_file(path, lock)
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    recorded = existing["datasets"]["imagenet_1k"]["revision"]
    if recorded != imagenet_revision:
        raise p4.IntegrityError(
            f"{path} records ImageNet-1k revision {recorded}, the parity "
            f"images are from {imagenet_revision}"
        )
    if existing["package_versions"] != lock["package_versions"]:
        raise p4.IntegrityError(
            f"{path} records package versions {existing['package_versions']}, "
            f"this environment has {lock['package_versions']}: reinstall the "
            "recorded versions (uv sync --locked) rather than rewrite the "
            "lock, which holds the parity results"
        )


class ParityImages(Protocol):
    """The ImageNet-1k parity subsets, read from disk."""

    @property
    def revision(self) -> str:
        """Hub revision of the validation split."""
        ...

    def rows(self, size: int) -> Sequence[phase5_parity.ValidationRow]:
        """Returns the 1,000- or 10,000-image subset in dataset order."""
        ...


@dataclasses.dataclass(frozen=True)
class CountBenchData:
    """The pinned CountBench rows of T2.

    Attributes:
        texts: Caption of each item, in shard row order.
        counts: True count of each item.
        identity: SHA-256 of each shard file, the identity of the images.
        images: Returns the decoded images in item order.
    """

    texts: tuple[str, ...]
    counts: tuple[int, ...]
    identity: tuple[str, ...]
    images: Callable[[], Iterable[Image.Image]]


@dataclasses.dataclass(frozen=True)
class StepAData:
    """Everything step A reads besides the encoders.

    Attributes:
        countbench: The T2 rows.
        t1: The `coco-fresh` manifest, ranking items only.
        t3: The `pixmo-points` manifest, ranking items only.
        read_phase4: Bytes of a Phase 4 image by set name and identifier.
        dev: The dev set D with its halves.
        read_coco: Bytes of a COCO image of `data/phase5/coco/`.
        imagenet: The parity subsets.
    """

    countbench: CountBenchData
    t1: pipe.Manifest
    t3: pipe.Manifest
    read_phase4: Callable[[str, str], bytes]
    dev: phase5_devsplit.DevSplit
    read_coco: Callable[[int], bytes]
    imagenet: ParityImages


type EncoderLoader = Callable[[reg.Phase5Encoder, int], LoadedEncoder]
"""Loads an encoder with the given number of loader fixes applied."""
type ParityCheck = Callable[..., phase5_parity.ParityResult]
"""`phase5_parity.check_parity` or a stand-in with its signature."""


def ranking_manifest(manifest: pipe.Manifest) -> pipe.Manifest:
    """Keeps the ranking items of a manifest (T1 and T3 read only these).

    Args:
        manifest: A loaded Phase 4 manifest.

    Returns:
        The manifest with its ranking items; its hash still names the file.
    """
    return dataclasses.replace(
        manifest, items=tuple(i for i in manifest.items if i["ranking"])
    )


def without_images(
    manifest: pipe.Manifest, image_ids: Iterable[str]
) -> pipe.Manifest:
    """Leaves the items of some images out of a manifest.

    Args:
        manifest: A loaded Phase 4 manifest.
        image_ids: Identifiers of the images to leave out.

    Returns:
        The manifest without their items, its quotas and hash unchanged, so
        the `rho_wc` weights stay fixed.
    """
    drop = set(image_ids)
    return dataclasses.replace(
        manifest,
        items=tuple(
            i for i in manifest.items if str(i["image_id"]) not in drop
        ),
    )


def item_images(manifest: pipe.Manifest) -> list[str]:
    """Returns the sorted distinct image ids of a manifest's items."""
    return sorted({str(item["image_id"]) for item in manifest.items})


def embedding_key(
    set_name: str,
    image_sha256: Sequence[str],
    checkpoint_pin: str,
    preprocess: str,
) -> str:
    """Returns the cache key of one image embedding set.

    Args:
        set_name: Name of the image set.
        image_sha256: Byte hashes of its images (or files), in cache order.
        checkpoint_pin: Identifier of the pinned checkpoint and loader.
        preprocess: Identifier of the image preprocessing.

    Returns:
        SHA-256 of the canonical JSON of the parts, as Phase 4 builds it.
    """
    parts = {
        "set": set_name,
        "image_sha256": list(image_sha256),
        "checkpoint": checkpoint_pin,
        "preprocess": preprocess,
    }
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()


def cached_images(
    towers: pipe.Encoder,
    images: Callable[[], Iterable[Image.Image]],
    *,
    count: int,
    path: pathlib.Path,
    key: str,
) -> FloatArray:
    """Embeds an image set once and reuses the cache under its key.

    Args:
        towers: The encoder.
        images: Returns the decoded images in cache order.
        count: Number of images.
        path: Cache file.
        key: `embedding_key` of the set.

    Returns:
        Unit embeddings, one row per image.

    Raises:
        IntegrityError: The cache lacks its arrays or was built for another
            image set, checkpoint or preprocessing, or the embeddings are
            not one finite row per image.
    """
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            missing = sorted({"key", "raw"} - set(cached.files))
            if missing:
                raise p4.IntegrityError(f"{path} has no array {missing}")
            stored, raw = str(cached["key"]), np.asarray(cached["raw"])
        if stored != key:
            raise p4.IntegrityError(
                f"{path} was built for another image set, checkpoint or "
                "preprocessing"
            )
        pipe._check_raw(str(path), raw, count)
    else:
        raw = np.asarray(towers.embed_images(images()), dtype=np.float32)
        pipe._check_raw("the encoder", raw, count)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial.npz")
        np.savez(partial, raw=raw, key=np.array(key))
        partial.replace(path)
    return _arrays.unit_rows(raw.astype(np.float64))


def _unit_texts(towers: pipe.Encoder, texts: Sequence[str]) -> FloatArray:
    return _arrays.unit_rows(
        np.asarray(towers.embed_texts(list(texts)), dtype=np.float64)
    )


def _rho(value: pm.RhoWc) -> dict[str, float | None]:
    return dataclasses.asdict(value)


def t2_record(
    encoder: reg.Phase5Encoder,
    loaded: LoadedEncoder,
    data: CountBenchData,
    cache_path: pathlib.Path,
) -> dict[str, Any]:
    """Scores T2 with the Paiss caption swap (`baseline` variant).

    Args:
        encoder: Registry entry; its context length decides truncation.
        loaded: The loaded encoder.
        data: The CountBench rows.
        cache_path: Image embedding cache of the rows.

    Returns:
        Top-1, the Wilson 95% interval, per-item predictions, the
        truncated items and captions, and the untruncated top-1.
    """
    grid = [
        countbench.candidate_captions(text, count)
        for text, count in zip(data.texts, data.counts, strict=True)
    ]
    unique = list(dict.fromkeys(text for row in grid for text in row))
    position = {text: index for index, text in enumerate(unique)}
    index = np.array([[position[t] for t in row] for row in grid])
    key = embedding_key(
        T2_SET, data.identity, loaded.checkpoint_pin, loaded.preprocess
    )
    image_x = cached_images(
        loaded.towers,
        data.images,
        count=len(data.texts),
        path=cache_path,
        key=key,
    )
    text_x = _unit_texts(loaded.towers, unique)
    tokens = loaded.token_counts(unique)
    context = encoder.text.context_length
    metrics = pm.t2_metrics(
        image_x, text_x[index], data.counts, tokens[index], context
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
        "context_length": context,
        "candidates": len(unique),
    }


def readout_record(
    loaded: LoadedEncoder,
    manifest: pipe.Manifest,
    *,
    named_set: str,
    plurals: Mapping[str, str],
    read_image: Callable[[str], bytes],
    cache_path: pathlib.Path,
) -> dict[str, Any]:
    """Scores T1 or T3 with readout s and the Phase 4 Q4 readout.

    Args:
        loaded: The loaded encoder.
        manifest: The set's manifest, ranking items only.
        named_set: "T1" or "T3", which selects the quota map.
        plurals: The plural table of the set's categories.
        read_image: Bytes of an image by its manifest identifier.
        cache_path: Image embedding cache of the set.

    Returns:
        `rho_wc` (weighted with the manifest quotas, and unweighted) of both
        readouts, with the item and image counts.
    """
    towers = loaded.towers
    images = pipe.embed_set(
        towers,
        manifest,
        read_image=read_image,
        cache_path=cache_path,
        checkpoint_pin=loaded.checkpoint_pin,
        preprocess=loaded.preprocess,
    )
    row = {image: i for i, image in enumerate(images.ids.tolist())}
    items = manifest.items
    image_x = images.x[[row[item["image_id"]] for item in items]]
    category = [item["category"] for item in items]
    count = [item["count"] for item in items]
    names = sorted(set(category))
    captions = _unit_texts(
        towers,
        [c for name in names for c in pm.readout_captions(plurals[name])],
    ).reshape(len(names), len(ps.RANKING_COUNTS), -1)
    by_name = dict(zip(names, captions, strict=True))
    q4_prompts = pipe._prompt_x(towers, names)
    scale = towers.logit_scale()
    scores = {
        "s": pm.readout_s(
            image_x, np.stack([by_name[c] for c in category]), scale
        ),
        "q4": pm.readout_q4(
            image_x, np.stack([q4_prompts[c] for c in category]), scale
        ),
    }
    quotas = pm.quota_map(named_set, manifest.quotas)
    record: dict[str, Any] = {"items": len(items), "images": len(images.ids)}
    for name, score in scores.items():
        record[name] = _rho(
            pm.rho_wc_report(
                ps.Items(
                    score=score,
                    count=np.asarray(count),
                    category=np.asarray(category),
                    image=np.asarray([item["image_id"] for item in items]),
                ),
                quotas,
            )
        )
    return record


def _coco_images(
    ids: Sequence[int], read_coco: Callable[[int], bytes]
) -> tuple[tuple[str, ...], Callable[[], Iterator[Image.Image]]]:
    hashes = tuple(hashlib.sha256(read_coco(i)).hexdigest() for i in ids)

    def images() -> Iterator[Image.Image]:
        for image_id in ids:
            yield p4.decode_rgb(read_coco(image_id))

    return hashes, images


def d_probe_record(
    loaded: LoadedEncoder,
    dev: phase5_devsplit.DevSplit,
    read_coco: Callable[[int], bytes],
    cache_path: pathlib.Path,
) -> dict[str, Any]:
    """Computes the D probe `rho_wc` on every D item, the selection metric.

    Args:
        loaded: The loaded encoder.
        dev: The dev set D.
        read_coco: Bytes of a COCO image.
        cache_path: Image embedding cache of D.

    Returns:
        `rho_wc` with quotas q_c (and unweighted) of the out-of-fold probe.
    """
    ids = sorted(dev.images)
    hashes, images = _coco_images(ids, read_coco)
    x = cached_images(
        loaded.towers,
        images,
        count=len(ids),
        path=cache_path,
        key=embedding_key(
            D_SET, hashes, loaded.checkpoint_pin, loaded.preprocess
        ),
    )
    row = {image: i for i, image in enumerate(ids)}
    items = dev.items
    report = pm.d_probe_rho_wc(
        x[[row[item.image_id] for item in items]],
        [item.count for item in items],
        [item.category for item in items],
        [item.image_id for item in items],
        dev.quotas,
    )
    return {"items": len(items), "images": len(ids), **_rho(report)}


def inputs_fingerprint(data: StepAData, dropped: bool) -> str:
    """Returns the identity of the inputs an encoder result was measured on.

    Args:
        data: The step-A inputs.
        dropped: Whether the encoder was reduced to T2 and parity.

    Returns:
        SHA-256 of the manifests, the T3 images scored, D, the CountBench
        files, the ImageNet revision and the drop status.
    """
    parts = {
        "t1": data.t1.sha256,
        "t3": data.t3.sha256,
        "t3_images": item_images(data.t3),
        "dev": [dataclasses.astuple(item) for item in data.dev.items],
        "countbench": list(data.countbench.identity),
        "imagenet": data.imagenet.revision,
        "dropped": dropped,
    }
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()


_CHECK_KEYS = MappingProxyType(
    {SUBSET_CHECK: "parity_1k", FULL_CHECK: "parity_10k"}
)


def _check(entry: Mapping[str, Any]) -> dec.ParityCheck:
    return dec.ParityCheck(dec.ParityState(entry["state"]), entry["fix_used"])


def owed_reruns(result: Mapping[str, Any]) -> tuple[int, ...]:
    """Returns the subset sizes whose parity check owes a rerun.

    Args:
        result: A per-encoder step-A record.

    Returns:
        1,000 and/or 10,000 for each check that failed once without the
        loader fix.

    Raises:
        ValueError: No check owes a rerun, or the encoder already used its
            one loader fix.
    """
    if result["loader_fixes"] > 0:
        raise ValueError(
            f"{result['encoder']}: the encoder already used its one loader fix"
        )
    owed = tuple(
        n for n, key in _CHECK_KEYS.items() if _check(result[key]).rerun_owed
    )
    if not owed:
        raise ValueError(
            f"{result['encoder']}: no parity check is owed a rerun after a "
            "loader fix"
        )
    return owed


def _parity_section(
    encoder: reg.Phase5Encoder,
    loaded: LoadedEncoder,
    imagenet: ParityImages,
    *,
    lock_path: pathlib.Path,
    loader_fixes: int,
    previous: Mapping[str, Any] | None,
    parity: ParityCheck,
) -> dict[str, Any]:
    size = initial_parity_size(encoder, loaded.params[0])
    checks = {key: dec.ParityCheck() for key in _CHECK_KEYS.values()}
    results: list[dict[str, Any]] = []
    runs: list[tuple[int, bool]] = []
    if previous is not None:
        checks = {key: _check(previous[key]) for key in _CHECK_KEYS.values()}
        results = list(previous["parity_results"])
        runs = [(n, True) for n in owed_reruns(previous)]
    elif size is not None:
        runs = [(size, False)]
    reference = encoder.imagenet
    if runs and reference is None:
        raise ValueError(f"{encoder.name} has no published number to check")
    for n, rerun in runs:
        assert reference is not None
        result = parity(
            loaded.towers,
            encoder.name,
            imagenet.rows(n),
            published=reference.top1,
            templates=parity_templates(encoder),
            revision=imagenet.revision,
        )
        entry = {
            **result.as_dict(),
            "loader_fixes": loader_fixes,
            "rerun": rerun,
        }
        reg.append_parity_result(lock_path, entry)
        results.append(entry)
        state = (
            dec.ParityState.PASSED if result.passed else dec.ParityState.FAILED
        )
        checks[_CHECK_KEYS[n]] = dec.ParityCheck(state, rerun)
    return {
        "initial_parity_size": size,
        **{key: check.as_dict() for key, check in checks.items()},
        "parity_results": results,
    }


def run_encoder(
    encoder: reg.Phase5Encoder,
    loaded: LoadedEncoder,
    data: StepAData,
    *,
    cache_dir: pathlib.Path,
    lock_path: pathlib.Path,
    dropped: bool = False,
    loader_fixes: int = 0,
    previous: Mapping[str, Any] | None = None,
    parity: ParityCheck = phase5_parity.check_parity,
) -> dict[str, Any]:
    """Measures one encoder for step A (protocol line 50).

    Args:
        encoder: Registry entry.
        loaded: The loaded encoder.
        data: The step-A inputs.
        cache_dir: The encoder's embedding cache directory.
        lock_path: Lock file every parity result is appended to.
        dropped: Reduce the encoder to T2 and loader parity (drop clause).
        loader_fixes: Loader fixes applied to `loaded`.
        previous: The earlier result when this is the rerun after a loader
            fix; the parity checks it owes are rerun.
        parity: The parity check.

    Returns:
        The JSON-ready per-encoder record.

    Raises:
        ValueError: A rerun owes no parity check.
        FileNotFoundError: The lock file does not exist.
    """
    vision, text, total = loaded.params
    record: dict[str, Any] = {
        "encoder": encoder.name,
        "protocol_id": encoder.protocol_id,
        "group": encoder.group,
        "corpus": encoder.corpus,
        "contamination": encoder.contamination,
        "seed": 0,
        "inputs_sha256": inputs_fingerprint(data, dropped),
        "t3_excluded": list(T3_UNAVAILABLE_IMAGES),
        "dropped": dropped,
        "drop_reason": DROP_REASON if dropped else None,
        "loader_fixes": loader_fixes,
        "checkpoint_pin": loaded.checkpoint_pin,
        "preprocess": loaded.preprocess,
        "params": {"vision": vision, "text": text, "total": total},
        "t2": t2_record(encoder, loaded, data.countbench, cache_dir / "T2.npz"),
        "t1": None,
        "t3": None,
        "d_probe": None,
    }
    if not dropped:
        for key, manifest, plurals in (
            (T1_SET, data.t1, reg.PLURALS),
            (T3_SET, data.t3, reg.T3_PLURALS),
        ):
            record[key.lower()] = readout_record(
                loaded,
                manifest,
                named_set=key,
                plurals=plurals,
                read_image=functools.partial(
                    data.read_phase4, manifest.set_name
                ),
                cache_path=cache_dir / f"{key}.npz",
            )
        record["d_probe"] = d_probe_record(
            loaded, data.dev, data.read_coco, cache_dir / f"{D_SET}.npz"
        )
    record.update(
        _parity_section(
            encoder,
            loaded,
            data.imagenet,
            lock_path=lock_path,
            loader_fixes=loader_fixes,
            previous=previous,
            parity=parity,
        )
    )
    return record


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encoder_cache(name: str, loader_fixes: int) -> str:
    """Returns the cache directory name of an encoder and its loader fixes.

    A loader fix changes the embeddings, so each fixed loader caches apart.
    """
    return name if loader_fixes == 0 else f"{name}.loader-fix-{loader_fixes}"


def run_step_a(
    names: Sequence[str],
    *,
    data: StepAData,
    load: EncoderLoader,
    step_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    lock_path: pathlib.Path,
    dropped: frozenset[str] = frozenset(),
    loader_fix: bool = False,
    parity: ParityCheck = phase5_parity.check_parity,
) -> tuple[str, ...]:
    """Measures each encoder once, loading it once, and writes its record.

    A valid existing record is skipped. With `loader_fix`, the encoder is
    reloaded with one more loader fix, rescored in full (its T2 included)
    and its owed parity check is rerun.

    Args:
        names: Encoders in run order.
        data: The step-A inputs.
        load: The encoder loader.
        step_dir: `results/phase5-step-a/`.
        cache_dir: Embedding cache root; one directory per encoder.
        lock_path: The lock file, which must already exist.
        dropped: Encoders reduced to T2 and loader parity.
        loader_fix: Rerun after a manual loader fix.
        parity: The parity check.

    Returns:
        The encoders measured in this call.

    Raises:
        IntegrityError: A record or cache was made from other inputs.
        ValueError: A loader fix has no earlier record or owes no check.
        FileNotFoundError: The lock file does not exist.
    """
    if not lock_path.is_file():
        raise FileNotFoundError(f"Write the lock file first: {lock_path}")
    measured = []
    for name in names:
        encoder = reg.ENCODERS[name]
        path = step_dir / f"{name}.json"
        is_dropped = name in dropped
        previous = _read_json(path) if path.is_file() else None
        if loader_fix:
            if previous is None:
                raise ValueError(f"{name}: no earlier result to rerun")
            owed_reruns(previous)
        if previous is not None and not loader_fix:
            if previous.get("encoder") != name or previous.get(
                "inputs_sha256"
            ) != inputs_fingerprint(data, is_dropped):
                raise p4.IntegrityError(
                    f"{path} was measured on other inputs; remove it to "
                    "measure again"
                )
            _LOG.info("Keeping %s", path)
            continue
        fixes = previous["loader_fixes"] + 1 if previous is not None else 0
        loaded = load(encoder, fixes)
        _LOG.info("Measuring %s", name)
        record = run_encoder(
            encoder,
            loaded,
            data,
            cache_dir=cache_dir / encoder_cache(name, fixes),
            lock_path=lock_path,
            dropped=is_dropped,
            loader_fixes=fixes,
            previous=previous,
            parity=parity,
        )
        _write_json(path, record)
        del loaded
        _free_memory()
        measured.append(name)
    return tuple(measured)


class ImageNetSubsets:
    """The parity subsets of `data/phase5/imagenet/`, read once per process.

    `labels.json` holds the revision, the label of each row and the row
    indices of each subset in dataset order; `<row_index>.bin` holds the
    image bytes. A subset is read from disk on first use and kept, so every
    encoder of a run reuses it.
    """

    def __init__(self, root: pathlib.Path) -> None:
        """Keeps the folder; nothing is read until first use."""
        self._root = root
        self._meta: dict[str, Any] | None = None
        self._rows: dict[int, tuple[phase5_parity.ValidationRow, ...]] = {}

    def _labels(self) -> dict[str, Any]:
        if self._meta is None:
            self._meta = _read_json(self._root / "labels.json")
        return self._meta

    @property
    def revision(self) -> str:
        """Hub revision of the validation split the rows come from."""
        return str(self._labels()["revision"])

    def rows(self, size: int) -> tuple[phase5_parity.ValidationRow, ...]:
        """Returns one subset in dataset order.

        Args:
            size: 1,000 or 10,000.

        Returns:
            The subset's rows with their labels and image bytes.

        Raises:
            ValueError: The subset does not hold `size` rows.
            OSError: An image file is missing.
        """
        if size not in self._rows:
            meta = self._labels()
            indices = meta[f"subset_{size}"]
            if len(indices) != size:
                raise ValueError(
                    f"subset_{size} holds {len(indices)} rows, expected {size}"
                )
            self._rows[size] = tuple(
                phase5_parity.ValidationRow(
                    int(index),
                    int(meta["rows"][str(index)]),
                    (self._root / f"{index}.bin").read_bytes(),
                )
                for index in indices
            )
        return self._rows[size]


def countbench_rows(paths: Sequence[pathlib.Path]) -> CountBenchData:
    """Reads the pinned CountBench shards as T2 rows.

    Args:
        paths: Local shard files in order (`fetch.fetch_image_shards`).

    Returns:
        Captions and counts in row order, the shard hashes and a reader of
        the decoded images.
    """
    meta = [
        row
        for path in paths
        for row in countbench.read_countbench_metadata(path)
    ]

    def images() -> Iterator[Image.Image]:
        for path in paths:
            for row in countbench.iter_countbench_rows(path):
                yield row.image

    return CountBenchData(
        texts=tuple(text for text, _ in meta),
        counts=tuple(count for _, count in meta),
        identity=tuple(
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        ),
        images=images,
    )


def loader_pin(spec: models.ModelSpec, loader_fixes: int) -> str:
    """Returns the checkpoint pin of a loader with its fixes.

    Args:
        spec: The pinned checkpoint.
        loader_fixes: Manual loader fixes applied since the first run.

    Returns:
        The Phase 4 checkpoint pin, suffixed with the fix count when a fix
        was applied, so caches made before a fix are never reused.
    """
    pin = phase4_run.checkpoint_pin(spec)
    return pin if loader_fixes == 0 else f"{pin}:loader-fix-{loader_fixes}"


class HandleEncoder:
    """Serves a loaded model as a `phase4_pipeline.Encoder`."""

    def __init__(
        self, handle: models.ModelHandle, image_batch: int, text_batch: int
    ) -> None:
        """Wraps the handle with its batch sizes."""
        self._handle = handle
        self._image_batch = image_batch
        self._text_batch = text_batch

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Returns raw embeddings of texts used verbatim."""
        return embed.embed_texts(self._handle, texts, "raw", self._text_batch)

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Returns raw embeddings of RGB images, in order."""
        return embed.embed_images(self._handle, images, self._image_batch)

    def logit_scale(self) -> float:
        """Returns the exponentiated logit scale."""
        return float(self._handle.logit_scale)


def load_encoder(
    encoder: reg.Phase5Encoder,
    loader_fixes: int,
    *,
    device: str,
    batch_size: int,
) -> LoadedEncoder:
    """Loads an encoder through the registry, its text preprocessing checked.

    Args:
        encoder: Registry entry.
        loader_fixes: Manual loader fixes applied since the first run.
        device: Torch device.
        batch_size: Images per forward pass.

    Returns:
        The towers, token counter, parameter counts and pins.
    """
    handle = reg.load_encoder(encoder, device)
    model = cast(torch.nn.Module, handle.model)
    return LoadedEncoder(
        towers=HandleEncoder(handle, batch_size, TEXT_BATCH),
        token_counts=functools.partial(special_token_counts, handle.tokenizer),
        params=reg.tower_parameter_counts(model),
        checkpoint_pin=loader_pin(encoder.spec, loader_fixes),
        preprocess=phase4_run.preprocess_id(
            importlib.metadata.version("open-clip-torch")
        ),
        handle=handle,
    )


@dataclasses.dataclass(frozen=True)
class Throughput:
    """Measured throughput of one encoder in the smoke test.

    Attributes:
        images: Images embedded in the timed passes.
        image_seconds: Seconds of the timed image passes.
        texts: Texts embedded in the timed passes.
        text_seconds: Seconds of the timed text passes.
        load_seconds: Seconds to load the encoder.
        params: Vision tower, text side and total parameters.
        embedding_width: Width of the final image embedding.
        fit_seconds: Seconds of one D probe fit at `embedding_width`
            (`probe_fit_seconds`).
    """

    images: int
    image_seconds: float
    texts: int
    text_seconds: float
    load_seconds: float = 0.0
    params: tuple[int, int, int] = (0, 0, 0)
    embedding_width: int = 0
    fit_seconds: float = 0.0

    @property
    def images_per_second(self) -> float:
        """Images embedded per second, JPEG decoding included."""
        return self.images / self.image_seconds

    @property
    def texts_per_second(self) -> float:
        """Texts embedded per second."""
        return self.texts / self.text_seconds

    def hours(self, work: "Work") -> float:
        """Projects the hours of some work at this throughput."""
        seconds = (
            work.images / self.images_per_second
            + work.texts / self.texts_per_second
            + work.loads * self.load_seconds
            + work.probe_fits * self.fit_seconds
        )
        return seconds / 3600.0

    def as_dict(self) -> dict[str, Any]:
        """Returns the measurement with JSON types only."""
        record = dataclasses.asdict(self)
        record["params"] = list(self.params)
        record["images_per_second"] = self.images_per_second
        record["texts_per_second"] = self.texts_per_second
        return record

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Throughput":
        """Reads a measurement written by `as_dict`."""
        vision, text, total = record["params"]
        return cls(
            images=int(record["images"]),
            image_seconds=float(record["image_seconds"]),
            texts=int(record["texts"]),
            text_seconds=float(record["text_seconds"]),
            load_seconds=float(record["load_seconds"]),
            params=(int(vision), int(text), int(total)),
            embedding_width=int(record["embedding_width"]),
            fit_seconds=float(record["fit_seconds"]),
        )


def measure_throughput(
    towers: pipe.Encoder,
    sample: Sequence[bytes],
    texts: Sequence[str],
    *,
    seconds: float,
    clock: Callable[[], float] = time.perf_counter,
) -> Throughput:
    """Times image and text embedding on a fixed sample.

    After one untimed warm-up image and text, the image sample is embedded
    (decoded on every pass) in whole passes until SMOKE_IMAGE_SHARE of
    `seconds` has elapsed, then the texts until the rest has.

    Args:
        towers: The loaded encoder.
        sample: Encoded images.
        texts: Texts used verbatim.
        seconds: Time budget of this encoder.
        clock: Monotonic clock in seconds.

    Returns:
        The images, texts and timed seconds, at least one pass of each, and
        the image embedding width.
    """
    warm_up = towers.embed_images([p4.decode_rgb(sample[0])])
    towers.embed_texts(list(texts[:1]))

    def timed(budget: float, step: Callable[[], int]) -> tuple[int, float]:
        done, start = 0, clock()
        while True:
            done += step()
            elapsed = clock() - start
            if elapsed >= budget:
                return done, elapsed

    def images() -> int:
        towers.embed_images(p4.decode_rgb(data) for data in sample)
        return len(sample)

    def text_pass() -> int:
        towers.embed_texts(list(texts))
        return len(texts)

    image_count, image_seconds = timed(seconds * SMOKE_IMAGE_SHARE, images)
    text_count, text_seconds = timed(
        seconds * (1.0 - SMOKE_IMAGE_SHARE), text_pass
    )
    return Throughput(
        image_count,
        image_seconds,
        text_count,
        text_seconds,
        embedding_width=int(np.shape(warm_up)[1]),
    )


def probe_fit_seconds(
    dev: phase5_devsplit.DevSplit,
    width: int,
    *,
    probe: Callable[..., Any] = ps.probe_scores,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Times one D probe fit (`probe_scores`) at an embedding width.

    The embeddings are synthetic (seeded, unit-normalized float32) with the
    counts and image ids of the D items, so the fit does the work of the
    real D probe: 5 folds of RidgeCV over PROBE_ALPHAS on every D item.

    Args:
        dev: The dev set D.
        width: The encoder's image embedding width.
        probe: The probe fit.
        clock: Monotonic clock in seconds.

    Returns:
        Seconds of the probe fit.
    """
    items = dev.items
    rng = np.random.default_rng(0)
    x = rng.standard_normal((len(items), width), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    count = [item.count for item in items]
    ids = [item.image_id for item in items]
    start = clock()
    probe(x, count, ids)
    return clock() - start


@dataclasses.dataclass(frozen=True)
class Work:
    """Images and texts to embed, model loads and probe fits of some work.

    Attributes:
        images: Images to embed.
        texts: Texts to embed.
        loads: Model loads.
        probe_fits: D probe fits.
    """

    images: int
    texts: int
    loads: int
    probe_fits: int = 0

    def __add__(self, other: "Work") -> "Work":
        """Adds two pieces of work."""
        return Work(
            self.images + other.images,
            self.texts + other.texts,
            self.loads + other.loads,
            self.probe_fits + other.probe_fits,
        )


def _readout_texts(manifest: pipe.Manifest) -> int:
    categories = {item["category"] for item in manifest.items}
    return 2 * len(ps.RANKING_COUNTS) * len(categories)


def stage_work(
    encoder: reg.Phase5Encoder,
    data: StepAData,
    vision_params: int,
    *,
    dropped: bool,
) -> dict[str, Work]:
    """Counts the work of every step-A stage of one encoder.

    Args:
        encoder: Registry entry.
        data: The step-A inputs.
        vision_params: Vision tower parameters from the smoke test.
        dropped: Whether the drop clause reduces the encoder to T2 and
            parity.

    Returns:
        Work per stage: T2, T1 and T3 (readout s and Q4 prompts), the D
        probe (its images and one probe fit), the initial parity check and,
        as the worst case, a 10,000-image near-threshold check with its own
        load for a G-frozen encoder whose initial check is the 1,000-image
        one. The encoder's one load is counted with T2.
    """
    cb = data.countbench
    candidates = {
        caption
        for text, count in zip(cb.texts, cb.counts, strict=True)
        for caption in countbench.candidate_captions(text, count)
    }
    stages = {T2_SET: Work(len(cb.texts), len(candidates), 1)}
    if not dropped:
        for name, manifest in ((T1_SET, data.t1), (T3_SET, data.t3)):
            images = {item["image_id"] for item in manifest.items}
            stages[name] = Work(len(images), _readout_texts(manifest), 0)
        stages[D_SET] = Work(len(data.dev.images), 0, 0, probe_fits=1)
    size = initial_parity_size(encoder, vision_params)
    if size is not None:
        prompts = len(parity_templates(encoder).templates) * (
            phase5_parity.IMAGENET_CLASSES
        )
        stages["parity"] = Work(size, prompts, 0)
        if size == SUBSET_CHECK:
            stages["near_threshold"] = Work(FULL_CHECK, prompts, 1)
    return stages


def encoder_work(
    encoder: reg.Phase5Encoder,
    data: StepAData,
    vision_params: int,
    *,
    dropped: bool,
) -> Work:
    """Sums the step-A work of one encoder over its stages (`stage_work`)."""
    return functools.reduce(
        operator.add,
        stage_work(encoder, data, vision_params, dropped=dropped).values(),
    )


def build_projection(
    speeds: Mapping[str, Throughput], data: StepAData
) -> dict[str, Any]:
    """Projects the step-A hours and applies the drop clause.

    Args:
        speeds: Smoke-test throughput of every Phase 5 encoder.
        data: The step-A inputs.

    Returns:
        The JSON-ready projection: per encoder its stage work and hours with
        and without the drop, the drop decision and the projected hours of
        the step A that runs.

    Raises:
        KeyError: An encoder has no smoke measurement.
    """

    def hours(name: str, dropped: bool) -> float:
        speed = speeds[name]
        return speed.hours(
            encoder_work(
                reg.ENCODERS[name], data, speed.params[0], dropped=dropped
            )
        )

    def total(dropped: frozenset[str]) -> float:
        return sum(hours(name, name in dropped) for name in reg.ENCODERS)

    decision = drop_clause(total)
    encoders = {}
    for name, encoder in reg.ENCODERS.items():
        speed = speeds[name]
        encoders[name] = {
            "stages": {
                stage: dataclasses.asdict(work)
                for stage, work in stage_work(
                    encoder, data, speed.params[0], dropped=False
                ).items()
            },
            "hours_full": hours(name, False),
            "hours_dropped": hours(name, True),
            "throughput": speed.as_dict(),
        }
    return {
        "budget_hours": STEP_A_BUDGET_HOURS,
        "smoke_seconds": SMOKE_SECONDS,
        "method": PROJECTION_METHOD,
        "encoders": encoders,
        "drop": decision.as_dict(),
        "hours": total(decision.dropped),
    }


def run_smoke(
    names: Sequence[str],
    *,
    data: StepAData,
    load: EncoderLoader,
    step_dir: pathlib.Path,
    clock: Callable[[], float] = time.perf_counter,
    seconds: float = SMOKE_SECONDS,
    probe: Callable[..., Any] = ps.probe_scores,
) -> dict[str, Any] | None:
    """Runs the throughput smoke test and, once complete, the projection.

    Each encoder is loaded once and gets an equal share of `seconds`; its
    measurement is written to `smoke.json` at once, so a stopped smoke test
    resumes with the encoders not yet timed. The D probe fit is timed once
    per embedding width (`probe_fit_seconds`), outside the shares.

    Args:
        names: Encoders to time in this call.
        data: The step-A inputs; the sample is the first SMOKE_IMAGES D
            images by id and the readout captions of the D categories.
        load: The encoder loader.
        step_dir: `results/phase5-step-a/`.
        clock: Monotonic clock in seconds.
        seconds: Smoke-test budget over every Phase 5 encoder.
        probe: The D probe fit that is timed.

    Returns:
        The projection written to `projection.json`, or None while an
        encoder has no measurement.

    Raises:
        IntegrityError: `smoke.json` was measured with other seconds or
            sample images.
    """
    path = step_dir / SMOKE
    sample_ids = sorted(data.dev.images)[:SMOKE_IMAGES]
    entries: dict[str, Any] = {}
    if path.is_file():
        stored = _read_json(path)
        for field, value in (
            ("seconds", seconds),
            ("sample_images", sample_ids),
        ):
            if stored[field] != value:
                raise p4.IntegrityError(
                    f"{path} was measured with other {field}"
                )
        entries = stored["encoders"]
    sample = [data.read_coco(image_id) for image_id in sample_ids]
    texts = [
        caption
        for name in sorted(data.dev.quotas)
        for caption in pm.readout_captions(reg.PLURALS[name])
    ]
    share = seconds / len(reg.ENCODERS)
    fits = {e["embedding_width"]: e["fit_seconds"] for e in entries.values()}
    for name in names:
        if name in entries:
            continue
        start = clock()
        loaded = load(reg.ENCODERS[name], 0)
        load_seconds = clock() - start
        speed = measure_throughput(
            loaded.towers, sample, texts, seconds=share, clock=clock
        )
        width = speed.embedding_width
        if width not in fits:
            fits[width] = probe_fit_seconds(
                data.dev, width, probe=probe, clock=clock
            )
        entries[name] = dataclasses.replace(
            speed,
            load_seconds=load_seconds,
            params=loaded.params,
            fit_seconds=fits[width],
        ).as_dict()
        _write_json(
            path,
            {
                "seconds": seconds,
                "seconds_per_encoder": share,
                "sample_images": sample_ids,
                "encoders": entries,
            },
        )
        del loaded
        _free_memory()
    if set(entries) != set(reg.ENCODERS):
        return None
    projection = build_projection(
        {name: Throughput.from_dict(e) for name, e in entries.items()}, data
    )
    _write_json(step_dir / PROJECTION, projection)
    return projection


def encoder_record_of(result: Mapping[str, Any]) -> dec.EncoderRecord:
    """Builds the decision record of one per-encoder step-A result.

    Args:
        result: A record written by `run_step_a`.

    Returns:
        The record the step-A decisions read.
    """
    probe = result["d_probe"]
    return dec.encoder_record(
        result["encoder"],
        t2_correct=int(result["t2"]["correct"]),
        vision_params=int(result["params"]["vision"]),
        total_params=int(result["params"]["total"]),
        parity_1k=_check(result["parity_1k"]),
        parity_10k=_check(result["parity_10k"]),
        d_probe_rho_wc=None if probe is None else probe["weighted"],
    )


def loader_fix_message(name: str, size: int) -> str:
    """Explains the owed loader fix and how the loop resumes after it."""
    return (
        f"Loader parity failed for {name} on the {size:,}-image subset: one "
        f"loader fix is owed for {name}. Fix its loader by hand, then run "
        f"`clipfam phase5 --stage step-a --model {name} --loader-fix` (it "
        f"reruns {name} with the fixed loader, rescores its T2 and reruns "
        "the failed check), then `clipfam phase5 --stage decide` to resume "
        "the near-threshold loop."
    )


class LoaderFixOwedError(RuntimeError):
    """A parity check failed once; the manual loader fix comes next."""

    def __init__(self, name: str, size: int) -> None:
        """Names the encoder and the subset size of the failed check."""
        super().__init__(loader_fix_message(name, size))
        self.name = name
        self.size = size


@dataclasses.dataclass(frozen=True)
class DecideOutcome:
    """The end of one `decide` call.

    Attributes:
        decision: The decision written to `decision.json`, or None when a
            loader fix is owed.
        owed: The encoder and subset size owed a loader fix, or None.
        message: What to do next when a loader fix is owed.
    """

    decision: dict[str, Any] | None
    owed: tuple[str, int] | None = None
    message: str | None = None


def _owed_before_checks(
    records: Sequence[dec.EncoderRecord],
) -> tuple[str, int] | None:
    for record in records:
        for size, check in (
            (SUBSET_CHECK, record.parity_1k),
            (FULL_CHECK, record.parity_10k),
        ):
            if record.frozen and check.rerun_owed:
                return record.name, size
    return None


def decide(step_dir: pathlib.Path, run_check: dec.CheckRunner) -> DecideOutcome:
    """Runs the near-threshold fixed point, then the step-A decisions.

    Reads every per-encoder record, stops at once when a parity check owes
    its rerun after a loader fix, else runs `resolve_g_checked` with
    `run_check`, storing each check's state in the encoder's record as it
    finishes. A first failure inside the loop stops it the same way: the
    state goes to `decide-state.json` and the outcome names the encoder.
    When the loop ends, the kill rule, C*, the parity-failed labels and the
    base are written to `decision.json`.

    Args:
        step_dir: `results/phase5-step-a/`.
        run_check: Runs one 10,000-image check (`check_runner`).

    Returns:
        The decision, or the owed loader fix and its message.

    Raises:
        ValueError: An encoder has no record, or as `resolve_g_checked`.
    """
    missing = [
        name
        for name in reg.ENCODERS
        if not (step_dir / f"{name}.json").is_file()
    ]
    if missing:
        raise ValueError(f"No step-A record for {', '.join(missing)}")
    records = [
        encoder_record_of(_read_json(step_dir / f"{name}.json"))
        for name in reg.ENCODERS
    ]
    state_path = step_dir / DECIDE_STATE
    history: list[dict[str, Any]] = (
        list(_read_json(state_path)["history"]) if state_path.is_file() else []
    )
    done: list[dict[str, Any]] = []

    def guarded(before: dec.EncoderRecord) -> dec.EncoderRecord:
        if before.parity_10k.rerun_owed:
            raise LoaderFixOwedError(before.name, FULL_CHECK)
        after = run_check(before)
        path = step_dir / f"{before.name}.json"
        stored = _read_json(path)
        stored["parity_10k"] = after.parity_10k.as_dict()
        _write_json(path, stored)
        done.append(
            {
                "encoder": before.name,
                "t2_correct": before.t2_correct,
                "state_before": before.parity_10k.as_dict(),
                "state_after": after.parity_10k.as_dict(),
            }
        )
        return after

    try:
        owed = _owed_before_checks(records)
        if owed is not None:
            raise LoaderFixOwedError(*owed)
        final, audit = dec.resolve_g_checked(records, guarded)
    except LoaderFixOwedError as error:
        message = str(error)
        _write_json(
            state_path,
            {
                "status": "loader_fix_owed",
                "encoder": error.name,
                "subset_size": error.size,
                "message": message,
                "history": history + done,
            },
        )
        return DecideOutcome(None, (error.name, error.size), message)
    labels = dec.parity_labels(final)
    decision = {
        "kill_rule": dec.kill_rule(final).as_dict(),
        "c_star": dec.c_star(final).as_dict(),
        "parity_labels": {
            **labels.as_dict(),
            "sentences": list(labels.sentences()),
        },
        "base": dec.select_base(final).as_dict(),
        "g_checked": list(dec.g_checked(final)),
        "audit": [entry.as_dict() for entry in audit],
        "earlier_runs": history,
        "records": [record.as_dict() for record in final],
    }
    _write_json(step_dir / DECISION, decision)
    state_path.unlink(missing_ok=True)
    return DecideOutcome(_read_json(step_dir / DECISION))


def check_runner(
    load: EncoderLoader,
    imagenet: ParityImages,
    *,
    step_dir: pathlib.Path,
    lock_path: pathlib.Path,
    parity: ParityCheck = phase5_parity.check_parity,
) -> dec.CheckRunner:
    """Builds the near-threshold check of the decide stage.

    Args:
        load: The encoder loader.
        imagenet: The parity subsets.
        step_dir: `results/phase5-step-a/`.
        lock_path: The lock file each result is appended to.
        parity: The parity check.

    Returns:
        A runner that loads the encoder with its current loader fixes, runs
        the 10,000-image check, appends the result to the lock file and the
        encoder's record, and returns the record with the check's state. An
        encoder already running with its one loader fix has used it, so a
        failure of this check is final.
    """

    def run_check(record: dec.EncoderRecord) -> dec.EncoderRecord:
        encoder = reg.ENCODERS[record.name]
        if encoder.imagenet is None:
            raise ValueError(f"{record.name} has no published number")
        path = step_dir / f"{record.name}.json"
        stored = _read_json(path)
        loaded = load(encoder, stored["loader_fixes"])
        result = parity(
            loaded.towers,
            record.name,
            imagenet.rows(FULL_CHECK),
            published=encoder.imagenet.top1,
            templates=parity_templates(encoder),
            revision=imagenet.revision,
        )
        del loaded
        _free_memory()
        entry = {
            **result.as_dict(),
            "loader_fixes": stored["loader_fixes"],
            "rerun": False,
            "near_threshold": True,
        }
        reg.append_parity_result(lock_path, entry)
        state = (
            dec.ParityState.PASSED if result.passed else dec.ParityState.FAILED
        )
        check = dec.ParityCheck(state, stored["loader_fixes"] > 0)
        stored["parity_results"].append(entry)
        stored["parity_10k"] = check.as_dict()
        _write_json(path, stored)
        return dataclasses.replace(record, parity_10k=check)

    return run_check


@dataclasses.dataclass(frozen=True)
class S2Inputs:
    """Everything gate S2 reads besides the base encoder.

    Attributes:
        dev: The dev set D with its halves.
        fitting: The S2 fitting set.
        t1: The `coco-fresh` manifest, ranking items only.
        t3: The `pixmo-points` manifest, ranking items only.
        read_phase4: Bytes of a Phase 4 image by set name and identifier.
        read_coco: Bytes of a COCO image of `data/phase5/coco/`.
    """

    dev: phase5_devsplit.DevSplit
    fitting: tuple[phase5_devsplit.CellItem, ...]
    t1: pipe.Manifest
    t3: pipe.Manifest
    read_phase4: Callable[[str, str], bytes]
    read_coco: Callable[[int], bytes]


type Detect = Callable[[Sequence[Image.Image], Sequence[str]], list[FloatArray]]
"""Runs OWLv2 on items and returns their kept scores (`detect_kept`)."""


def _features(cache: phase5_tokens.TokenCache) -> phase5_s2.Features:
    return phase5_s2.Features(
        tokens=cache.tokens,
        block_means=cache.block_means,
        final=cache.final,
        image_ids=cache.image_ids,
    )


def _manifest_cells(manifest: pipe.Manifest) -> phase5_s2.CellTable:
    items = manifest.items
    return phase5_s2.CellTable(
        category=np.array([i["category"] for i in items], dtype=np.str_),
        count=np.array([i["count"] for i in items], dtype=np.int64),
        image_id=np.array([i["image_id"] for i in items]),
    )


def _manifest_images(
    manifest: pipe.Manifest, read_image: Callable[[str], bytes]
) -> tuple[
    npt.NDArray[Any], tuple[str, ...], Callable[[], Iterator[Image.Image]]
]:
    ids, hashes, sizes = pipe.manifest_images(manifest)

    def images() -> Iterator[Image.Image]:
        for image_id, sha256, size in zip(
            ids.tolist(), hashes, sizes, strict=True
        ):
            data = pipe._verified(manifest, read_image, image_id, sha256, size)
            yield p4.decode_rgb(data)

    return ids, hashes, images


def cached_kept(
    detect: Detect,
    items: Sequence[phase5_devsplit.DevItem],
    read_coco: Callable[[int], bytes],
    path: pathlib.Path,
) -> list[FloatArray]:
    """Runs the D_ref detector once per D item and caches the kept scores.

    Args:
        detect: The detector step (`phase5_s2.detect_kept` on OWLv2).
        items: The D items, in order.
        read_coco: Bytes of a COCO image.
        path: Cache file; its key binds the items, their image bytes and
            the pinned detector files.

    Returns:
        The kept scores of each item.

    Raises:
        IntegrityError: The cache lacks its arrays or was made for other
            items or another detector.
    """
    parts = {
        "items": [
            [
                i.category,
                i.count,
                i.image_id,
                hashlib.sha256(read_coco(i.image_id)).hexdigest(),
            ]
            for i in items
        ],
        "detector": [
            dataclasses.asdict(f) for f in phase3_registry.DETECTOR_FILES
        ],
    }
    key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            missing = sorted({"key", "values", "offsets"} - set(cached.files))
            if missing:
                raise p4.IntegrityError(f"{path} has no array {missing}")
            if str(cached["key"]) != key:
                raise p4.IntegrityError(
                    f"{path} was made for other D items or another detector"
                )
            values, offsets = cached["values"], cached["offsets"]
        return [
            np.asarray(values[start:stop], dtype=np.float64)
            for start, stop in itertools.pairwise(offsets.tolist())
        ]
    kept: list[FloatArray] = []
    for chunk in itertools.batched(items, DREF_CHUNK):
        images = [p4.decode_rgb(read_coco(item.image_id)) for item in chunk]
        kept.extend(detect(images, [item.category for item in chunk]))
    offsets = np.cumsum([0, *(len(k) for k in kept)])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    values = np.concatenate([*kept, np.empty(0)]).astype(np.float64)
    np.savez(partial, values=values, offsets=offsets, key=np.array(key))
    partial.replace(path)
    return kept


def s2_inputs_fingerprint(
    base: str,
    base_record: Mapping[str, Any],
    inputs: S2Inputs,
    replicates: int,
) -> str:
    """Returns the identity of the inputs an S2 result was measured on.

    Args:
        base: The chosen base encoder.
        base_record: The base's step-A record.
        inputs: The S2 inputs.
        replicates: Bootstrap replicates of the D_b contrast.

    Returns:
        SHA-256 of the base with its step-A loader fixes and inputs, the
        fitting cells, the D items with their halves, the T1 and T3
        manifests, the T3 images scored and the replicates; cached tokens
        are checked apart.
    """
    parts = {
        "base": base,
        "loader_fixes": base_record["loader_fixes"],
        "step_a_inputs_sha256": base_record["inputs_sha256"],
        "fitting": [dataclasses.astuple(cell) for cell in inputs.fitting],
        "dev": [dataclasses.astuple(item) for item in inputs.dev.items],
        "t1": inputs.t1.sha256,
        "t3": inputs.t3.sha256,
        "t3_images": item_images(inputs.t3),
        "replicates": replicates,
    }
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()


def run_s2(
    *,
    step_dir: pathlib.Path,
    s2_dir: pathlib.Path,
    cache_dir: pathlib.Path,
    inputs: S2Inputs,
    load: EncoderLoader,
    device: str,
    batch_size: int,
    extract: Callable[..., phase5_tokens.TokenCache] = phase5_tokens.extract,
    fit: Callable[..., phase5_s2.FittedHeads] = phase5_s2.fit_heads,
    score: Callable[..., Mapping[str, FloatArray]] = phase5_s2.head_scores,
    detect: Detect | None = None,
    replicates: int = pm.PHASE5_RESAMPLES,
) -> dict[str, Any]:
    """Runs gate S2 on the base chosen by the decide stage (section 4).

    The base's block tokens are extracted for the distinct images of the
    fitting set, D, T1 and T3 (cached under `tokens/<base>/<set>/`), the
    category text queries come from the base's text tower, the three heads
    are fitted on the fitting set with their settings chosen on D_a, the
    contrast and gate are read on D_b, H_lin, H_mid and H_nl are scored
    descriptively on T1 and T3, and D_ref (OWLv2, cached kept scores) is
    tuned on D_a and scored on D_b. An existing result measured on the
    same inputs (`s2_inputs_fingerprint`) is kept.

    Args:
        step_dir: `results/phase5-step-a/`, holding `decision.json`.
        s2_dir: `results/phase5-s2/`.
        cache_dir: Cache root of Phase 5.
        inputs: The S2 inputs.
        load: The encoder loader.
        device: Torch device of the base and the heads.
        batch_size: Images per forward pass.
        extract: The block-token extraction.
        fit: Fits the three heads (`phase5_s2.fit_heads`).
        score: Scores cells with the heads (`phase5_s2.head_scores`).
        detect: The D_ref detector step; OWLv2 on `device` when None.
        replicates: Bootstrap replicates of the D_b contrast.

    Returns:
        The JSON-ready S2 record with the gate decision.

    Raises:
        ValueError: The decision chose no base.
        IntegrityError: An existing result was measured on other inputs.
    """
    base = _read_json(step_dir / DECISION)["base"]["choice"]
    if base is None:
        raise ValueError("The decide stage chose no base; S2 cannot run")
    base_record = _read_json(step_dir / f"{base}.json")
    fingerprint = s2_inputs_fingerprint(base, base_record, inputs, replicates)
    out = s2_dir / f"{base}.json"
    if out.is_file():
        existing = _read_json(out)
        if existing.get("inputs_sha256") != fingerprint:
            raise p4.IntegrityError(
                f"{out} was measured on other inputs; remove it to measure "
                "again"
            )
        _LOG.info("Keeping %s", out)
        return existing
    loaded = load(reg.ENCODERS[base], base_record["loader_fixes"])
    dev = inputs.dev
    fit_ids = sorted({cell.image_id for cell in inputs.fitting})
    dev_ids = sorted(dev.images)
    sources: list[
        tuple[str, Any, Sequence[str], Callable[[], Iterator[Image.Image]]]
    ] = []
    for name, coco_ids in (("fit", fit_ids), (D_SET, dev_ids)):
        sources.append(
            (
                name,
                np.asarray(coco_ids, dtype=np.int64),
                *_coco_images(coco_ids, inputs.read_coco),
            )
        )
    for name, manifest in ((T1_SET, inputs.t1), (T3_SET, inputs.t3)):
        read = functools.partial(inputs.read_phase4, manifest.set_name)
        sources.append((name, *_manifest_images(manifest, read)))
    features = {}
    for name, ids, hashes, images in sources:
        _LOG.info("Extracting %s block tokens of %s", name, base)
        features[name] = _features(
            extract(
                loaded.handle,
                images(),
                path=cache_dir / "tokens" / base / name,
                set_name=name,
                image_ids=ids,
                image_sha256=hashes,
                checkpoint_pin=loaded.checkpoint_pin,
                preprocess=loaded.preprocess,
                batch_size=batch_size,
            )
        )
    coco_names = sorted(
        {cell.category for cell in inputs.fitting}
        | {item.category for item in dev.items}
        | {item["category"] for item in inputs.t1.items}
    )
    t3_names = sorted({item["category"] for item in inputs.t3.items})
    text = {}
    for key, names, plurals in (
        ("coco", coco_names, reg.PLURALS),
        (T3_SET, t3_names, reg.T3_PLURALS),
    ):
        queries = phase5_s2.text_queries(names, plurals)
        vectors = loaded.towers.embed_texts(list(queries.values()))
        text[key] = dict(zip(queries, np.asarray(vectors), strict=True))
    del loaded
    _free_memory()
    cells = {
        half: phase5_s2.CellSet(
            features[D_SET], phase5_s2.CellTable.of(dev.half(half))
        )
        for half in phase5_devsplit.HALVES
    }
    quotas = {
        half: pm.quota_map(half, dev.quotas) for half in phase5_devsplit.HALVES
    }
    d_a, d_b = phase5_devsplit.HALVES
    heads = fit(
        phase5_s2.CellSet(
            features["fit"], phase5_s2.CellTable.of(inputs.fitting)
        ),
        cells[d_a],
        text["coco"],
        quotas[d_a],
        device=device,
    )
    contrast = phase5_s2.s2_contrast(
        score(heads, cells[d_b], text["coco"], device=device),
        cells[d_b].cells,
        quotas[d_b],
        replicates,
    )
    gate = dec.s2_gate(contrast.contrast)
    descriptive = {}
    for name, manifest, words in (
        (T1_SET, inputs.t1, text["coco"]),
        (T3_SET, inputs.t3, text[T3_SET]),
    ):
        cell_set = phase5_s2.CellSet(features[name], _manifest_cells(manifest))
        set_quotas = pm.quota_map(name, manifest.quotas)
        descriptive[name] = {
            head: pm.rho_wc_report(cell_set.items(values), set_quotas)
            for head, values in score(
                heads, cell_set, words, device=device
            ).items()
        }
    if detect is None:
        detect = functools.partial(
            phase5_s2.detect_kept, covariates.OwlDetector(device)
        )
    kept = cached_kept(
        detect, dev.items, inputs.read_coco, cache_dir / "dref" / "kept.npz"
    )
    kept_by_half = {
        half: [
            k
            for k, item in zip(kept, dev.items, strict=True)
            if item.half == half
        ]
        for half in phase5_devsplit.HALVES
    }
    dref = phase5_s2.tune_dref(kept_by_half[d_a], cells[d_a].cells, quotas[d_a])
    dref_b = phase5_s2.dref_rho(
        kept_by_half[d_b], cells[d_b].cells, quotas[d_b], dref.threshold
    )
    record = phase5_s2.s2_record(heads, contrast, descriptive, dref, dref_b)
    record.update(
        {
            "base": base,
            "inputs_sha256": fingerprint,
            "gate": gate.as_dict(),
            "sets": {
                "fit_cells": len(inputs.fitting),
                "fit_images": len(fit_ids),
                "d_a": len(cells[d_a].rows),
                "d_b": len(cells[d_b].rows),
                "t1_items": len(inputs.t1.items),
                "t3_items": len(inputs.t3.items),
                "t3_excluded": list(T3_UNAVAILABLE_IMAGES),
            },
        }
    )
    _write_json(out, record)
    return _read_json(out)


class LoadedSplit(Protocol):
    """What the stages read from `phase5_data.load_split`."""

    @property
    def dev(self) -> phase5_devsplit.DevSplit:
        """The dev set D with its halves."""
        ...

    @property
    def fitting(self) -> tuple[phase5_devsplit.CellItem, ...]:
        """The S2 fitting set."""
        ...


type SplitLoader = Callable[[pathlib.Path], LoadedSplit]


def _model_name(value: str) -> str:
    if value != "all" and value not in reg.ENCODERS:
        raise argparse.ArgumentTypeError(
            f"unknown encoder {value!r}; use 'all' or one of "
            f"{', '.join(reg.ENCODERS)}"
        )
    return value


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Adds the options of the `clipfam phase5` subcommand.

    Args:
        parser: The subcommand's parser.
    """
    parser.add_argument(
        "--stage",
        required=True,
        choices=STAGES,
        help=(
            "smoke: throughput smoke test and step-A projection; step-a: "
            "per-encoder metrics and initial loader parity; decide: "
            "near-threshold checks, kill rule, C* and base; s2: gate S2 on "
            "the chosen base"
        ),
    )
    parser.add_argument(
        "--model",
        default="all",
        type=_model_name,
        help="one Phase 5 encoder name, or 'all' (smoke and step-a)",
    )
    parser.add_argument("--device", default="cuda", help="torch device")
    parser.add_argument(
        "--batch-size",
        type=_positive,
        default=64,
        help="images per forward pass",
    )
    parser.add_argument(
        "--loader-fix",
        action="store_true",
        help=(
            "with --stage step-a and one --model: rerun the encoder after "
            "its manual loader fix (rescores T2, reruns the failed check)"
        ),
    )
    paths = (
        (
            "--results-dir",
            pathlib.Path("results"),
            "results root (the CLI default is CLIPFAM_RESULTS_DIR, else "
            "results)",
        ),
        ("--data-dir", pathlib.Path("data/phase5"), "Phase 5 images"),
        ("--phase4-data-dir", pathlib.Path("data/phase4"), "Phase 4 images"),
        ("--cache-dir", pathlib.Path("cache/phase5"), "Phase 5 caches"),
        ("--lock-file", reg.DEFAULT_LOCK_PATH, "lock file (private notes)"),
    )
    for flag, default, text in paths:
        parser.add_argument(flag, type=pathlib.Path, default=default, help=text)


def _split_loader() -> SplitLoader:
    return cast(SplitLoader, phase5_data.load_split)


def primary_manifests(
    results_dir: pathlib.Path,
) -> tuple[pipe.Manifest, pipe.Manifest]:
    """Loads T1 and T3: the ranking items of the Phase 4 primary manifests.

    Args:
        results_dir: Results root holding `phase4-fetch/`.

    Returns:
        The `coco-fresh` and `pixmo-points` manifests, ranking items only,
        T3 without `T3_UNAVAILABLE_IMAGES`.

    Raises:
        IntegrityError: A manifest fails gate G1, or T3 does not hold every
            image of `T3_UNAVAILABLE_IMAGES`.
    """
    fetch_dir = results_dir / phase4_run.FETCH_RUN
    t1, t3 = (
        ranking_manifest(
            pipe.load_manifest(fetch_dir / f"manifest-{name}.json")
        )
        for name in (p4.COCO_FRESH, p4.PIXMO_POINTS)
    )
    lacking = set(T3_UNAVAILABLE_IMAGES) - set(item_images(t3))
    if lacking:
        raise p4.IntegrityError(
            f"T3 lacks {len(lacking)} of the {len(T3_UNAVAILABLE_IMAGES)} "
            "pinned unavailable images; the deviation names all of them"
        )
    return t1, without_images(t3, T3_UNAVAILABLE_IMAGES)


def coco_reader(data_dir: pathlib.Path) -> Callable[[int], bytes]:
    """Returns a reader of the COCO images under `<data_dir>/coco/`."""
    folder = data_dir / "coco"

    def read(image_id: int) -> bytes:
        return (folder / f"{image_id}.jpg").read_bytes()

    return read


def step_a_data(
    args: argparse.Namespace,
    dev: phase5_devsplit.DevSplit,
    imagenet: ParityImages,
) -> StepAData:
    """Reads the step-A inputs from the pinned files.

    Args:
        args: Parsed `clipfam phase5` options.
        dev: The dev set D.
        imagenet: The parity subsets.

    Returns:
        The inputs; T1 and T3 keep their ranking items.

    Raises:
        IntegrityError: A Phase 4 manifest fails gate G1.
        ValueError: CountBench does not hold the 491 T2 items.
    """
    t1, t3 = primary_manifests(args.results_dir)
    rows = countbench_rows(fetch.fetch_image_shards("countbench"))
    if len(rows.texts) != dec.T2_ITEMS:
        raise ValueError(
            f"CountBench holds {len(rows.texts)} items, expected {dec.T2_ITEMS}"
        )
    return StepAData(
        countbench=rows,
        t1=t1,
        t3=t3,
        read_phase4=phase4_run.ImageStore(args.phase4_data_dir).read,
        dev=dev,
        read_coco=coco_reader(args.data_dir),
        imagenet=imagenet,
    )


def run(
    args: argparse.Namespace,
    *,
    load_split: SplitLoader | None = None,
    load: EncoderLoader | None = None,
) -> int:
    """Runs one stage of `clipfam phase5`.

    Args:
        args: Options from `configure_parser`.
        load_split: Loads the dev split and fitting set from
            `<results-dir>/phase5-split`; `phase5_data.load_split` when None.
        load: The encoder loader; `load_encoder` on `args.device` when None.

    Returns:
        0 when the stage finished, LOADER_FIX_EXIT when the decide stage
        stopped for an owed loader fix.

    Raises:
        ValueError: `--loader-fix` is used outside step A or with every
            encoder, step A runs before the smoke projection, or S2 has no
            base.
    """
    if args.loader_fix and (args.stage != "step-a" or args.model == "all"):
        raise ValueError(
            "--loader-fix reruns one encoder: use it with --stage step-a and "
            "--model <name>"
        )
    step_dir = args.results_dir / STEP_A_RUN
    loader = load or functools.partial(
        load_encoder, device=args.device, batch_size=args.batch_size
    )
    imagenet = ImageNetSubsets(args.data_dir / "imagenet")
    names = tuple(reg.ENCODERS) if args.model == "all" else (args.model,)
    if args.stage == "decide":
        ensure_lock(args.lock_file, imagenet.revision)
        outcome = decide(
            step_dir,
            check_runner(
                loader, imagenet, step_dir=step_dir, lock_path=args.lock_file
            ),
        )
        if outcome.owed is not None:
            _LOG.error("%s", outcome.message)
            return LOADER_FIX_EXIT
        _LOG.info("Wrote %s", step_dir / DECISION)
        return 0
    projection_path = step_dir / PROJECTION
    if args.stage == "step-a" and not projection_path.is_file():
        raise ValueError(
            f"No projection at {projection_path}: run --stage smoke first"
        )
    split = (load_split or _split_loader())(args.results_dir / SPLIT_RUN)
    if args.stage == "s2":
        t1, t3 = primary_manifests(args.results_dir)
        record = run_s2(
            step_dir=step_dir,
            s2_dir=args.results_dir / S2_RUN,
            cache_dir=args.cache_dir,
            inputs=S2Inputs(
                dev=split.dev,
                fitting=split.fitting,
                t1=t1,
                t3=t3,
                read_phase4=phase4_run.ImageStore(args.phase4_data_dir).read,
                read_coco=coco_reader(args.data_dir),
            ),
            load=loader,
            device=args.device,
            batch_size=args.batch_size,
        )
        _LOG.info("Gate S2 on %s: %s", record["base"], record["gate"])
        return 0
    data = step_a_data(args, split.dev, imagenet)
    if args.stage == "smoke":
        projection = run_smoke(names, data=data, load=loader, step_dir=step_dir)
        if projection is None:
            _LOG.info("Smoke test incomplete; rerun it for the other encoders")
        else:
            _LOG.info("Wrote %s: %s", projection_path, projection["drop"])
        return 0
    dropped = frozenset(_read_json(projection_path)["drop"]["dropped"])
    ensure_lock(args.lock_file, imagenet.revision)
    run_step_a(
        names,
        data=data,
        load=loader,
        step_dir=step_dir,
        cache_dir=args.cache_dir / "embeddings",
        lock_path=args.lock_file,
        dropped=dropped,
        loader_fix=args.loader_fix,
    )
    return 0
