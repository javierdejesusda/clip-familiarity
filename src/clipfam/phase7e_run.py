"""Phase 7 Stage 7E runner: CLIP ViT-L/14 transfer, ablations, and decisions.

Executable via `python -m clipfam.phase7e_run --stage <stage>`:
  - `base-eval`: Scores a frozen native CLIP ViT-L/14 base (`--base`) on the
    Dev Suite, T1, T2, T3, T3-5cat, sealed T4 (aggregates only), ImageNet-1k
    10k and 50k, and Flickr30k 1k.
  - `train-arm`: Trains one pre-registered Stage 7E arm (`--arm`) with native
    `open_clip.CLIP` LoRA and Dev WiSE-FT selection.
  - `eval-arm`: Physically merges `selected_inference.pt` into the frozen base
    and scores T1, T2, T3, T3-5cat, sealed T4 (aggregates only), Flickr30k 1k,
    ImageNet-1k 10k, and optional 50k with retention guard verdicts.
  - `controls`: Scores a frozen base or trained arm (`--model`) on all control
    sets (`T2`, sealed `T4` image-blind aggregates, `D_nat`, `PixMo-Count`,
    `T1`, `T3`), tower splits, and unscaled step-200 and step-400 weights.
  - `gate`: Applies the pre-launch seed-1 stop rule (`> 201` on T2 and caps)
    to `p7e-l14-core-seed1` and writes `gate.json`.
  - `summary`: Computes the full Stage 7E control table (including MAE,
    within-1, count bins, Dev offsets, and 10-fold CV offsets) and
    `decision.json` on CPU.

Stage 7E is post hoc; its rules live in `analysis/phase7e_decision.py`, first
committed at `6b1e709` before this runner existed and amended pre-launch at
`RULES_COMMIT` before any GPU run. Sealed T4 yields aggregates only: no T4
prediction array or cosine table is ever saved.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import gc
import json
import logging
import pathlib
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn

from clipfam import countbench
from clipfam import models
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_data
from clipfam import phase5_guards as guards
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_replay
from clipfam import phase5_run
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_audit_run as audit6
from clipfam import phase6_data as data6
from clipfam import phase6_t4 as t4
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_run as run7
from clipfam import phase7c_run as run7c
from clipfam import phase7e_lora as lora7e
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_step_b_decision as dec_b
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7c_decision as rules_c
from clipfam.analysis import phase7e_decision as rules_e

_LOG = logging.getLogger(__name__)

STAGE7E_DIR = pathlib.Path("results/phase7-stage7e")
CACHE7E_DIR = pathlib.Path("cache/phase7e")
GATE_FILE = "gate.json"
CONTROLS_FILE = run7c.CONTROLS_FILE
DECISION_FILE = run7c.DECISION_FILE
RULES_COMMIT = "feb5898"
"""Pre-launch commit of `phase7e_decision.py`, recorded before any run."""
SEED1_ARM = "p7e-l14-core-seed1"
"""Representative seed-1 arm that gates all follow-on Stage 7E arms."""
SUPPORTED_BASES = lora7e.SUPPORTED_BASES
ALL_MODELS: tuple[str, ...] = (
    *SUPPORTED_BASES,
    *(arm.run_name for arm in lora7e.STAGE7E_ARMS),
)
SECONDARY_STEPS: tuple[int, ...] = (200, 400)
"""Unscaled checkpoints scored on T2 and PixMo-Count alongside selected."""
CV_FOLDS = 10
CV_SEED = 0
PHASE5A_T2_ANCHORS: Mapping[str, int] = {
    rules_e.L14_OPENAI: rules_e.L14_OPENAI_BASE_T2_CORRECT,
    rules_e.DFN_L14: rules_e.DFN_L14_BASE_T2_CORRECT,
}
_COUNT_BINS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("2_4", (2, 3, 4)),
    ("5_7", (5, 6, 7)),
    ("8_10", (8, 9, 10)),
)


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_stage7e_base(
    base_name: str, *, device: str, batch_size: int
) -> tuple[phase5_run.LoadedEncoder, int]:
    """Loads a frozen Stage 7E native CLIP encoder from Phase 5 registry.

    Args:
        base_name: One of `SUPPORTED_BASES`.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        `(LoadedEncoder, context_length)`.

    Raises:
        ValueError: `base_name` is not a supported Stage 7E base.
    """
    if base_name not in SUPPORTED_BASES:
        raise ValueError(
            f"unsupported Stage 7E base {base_name!r}; use {SUPPORTED_BASES}"
        )
    p5_enc = p5_reg.ENCODERS[base_name]
    loaded = phase5_run.load_encoder(
        p5_enc, 0, device=device, batch_size=batch_size
    )
    return loaded, p5_enc.text.context_length


def load_merged_stage7e_encoder(
    inf_path: pathlib.Path,
    *,
    device: str,
    batch_size: int,
    override_alpha_vis: float | None = None,
    override_alpha_text: float | None = None,
) -> tuple[phase5_run.LoadedEncoder, dict[str, Any], int]:
    """Loads a native CLIP base and physically merges Stage 7E LoRA deltas.

    Args:
        inf_path: Path to `selected_inference.pt` or `adapter-step-*.pt`.
        device: Torch device string.
        batch_size: Images per forward pass.
        override_alpha_vis: Optional override for vision WiSE-FT scale.
        override_alpha_text: Optional override for text WiSE-FT scale.

    Returns:
        `(merged LoadedEncoder, metadata dict, context_length)`.

    Raises:
        ValueError: Merged parameter count diverges from frozen base count.
    """
    inf_ckpt = torch.load(inf_path, map_location="cpu", weights_only=True)
    base_name = str(inf_ckpt["base_name"])
    loaded, context_len = load_stage7e_base(
        base_name, device=device, batch_size=batch_size
    )
    handle_model = p6_train._require_open_clip_handle(loaded, base_name)
    model = cast(nn.Module, handle_model.model)
    base_param_count = sum(p.numel() for p in model.parameters())

    rank = int(inf_ckpt["meta"]["rank"].item())
    alpha = float(inf_ckpt["meta"]["alpha"].item())
    adapt_text = lora7e.has_text_lora(inf_ckpt)
    lora_handle = lora7e.apply_native_clip_lora(
        model, rank=rank, alpha=alpha, adapt_text=adapt_text
    )
    av = (
        float(override_alpha_vis)
        if override_alpha_vis is not None
        else float(inf_ckpt["alpha_vis"])
    )
    at = (
        float(override_alpha_text)
        if override_alpha_text is not None
        else float(inf_ckpt["alpha_text"])
    )
    removed = lora7e.merge_native_clip_lora(
        model,
        lora_handle,
        {"lora": inf_ckpt["lora"]},
        alpha_vis=av,
        alpha_text=at,
    )
    merged_param_count = sum(p.numel() for p in model.parameters())
    if merged_param_count != base_param_count:
        raise ValueError(
            f"merged param count {merged_param_count} != base "
            f"{base_param_count}"
        )
    model.eval()
    pin = (
        f"{p6_train.inference_checkpoint_pin(inf_path, inf_ckpt)}:"
        f"merged:av{av}:at{at}"
    )
    return (
        dataclasses.replace(loaded, checkpoint_pin=pin),
        {
            "base_name": base_name,
            "run_name": str(inf_ckpt["run_name"]),
            "checkpoint_step": int(inf_ckpt["checkpoint_step"]),
            "alpha_vis": av,
            "alpha_text": at,
            "adapt_text": adapt_text,
            "context_length": context_len,
            "removed_parametrizations": removed,
            "base_param_count": base_param_count,
            "merged_param_count": merged_param_count,
            "inf_ckpt_sha256": run7._file_sha256(inf_path),
        },
        context_len,
    )


def build_stage7e_batch(
    *,
    slots: Sequence[data6.SampledSlot],
    grounded_by_key: Mapping[str, p6_train.GroundedCell],
    natural_by_key: Mapping[str, data6.NaturalItem],
    read_coco: Callable[[int], bytes],
    replay_samples: Sequence[phase5_replay.Sample],
    preprocess: Callable[[Image.Image], torch.Tensor],
    tokenize: Callable[[list[str]], torch.Tensor],
    rng: np.random.Generator,
) -> lora7e.NativeClipBatch:
    """Assembles one Stage 7E standard-LoRA batch without density maps.

    Args:
        slots: Count slots drawn for this step.
        grounded_by_key: COCO grounded cells indexed by key.
        natural_by_key: Materialized natural items for the step's slots.
        read_coco: Returns raw JPEG bytes for a COCO image ID.
        replay_samples: CC3M replay samples (empty when `lambda_rep == 0`).
        preprocess: Image transform returning a tensor.
        tokenize: Batch text tokenizer.
        rng: Per-step NumPy RNG for COCO caption template draws.

    Returns:
        `NativeClipBatch` ready for `native_std_lora_gradient_cache_backward`.

    Raises:
        ValueError: Unknown count slot source.
    """
    count_imgs: list[torch.Tensor] = []
    all_count_caps: list[str] = []
    count_targets: list[int] = []
    for slot in slots:
        if slot.source == "coco_grounded":
            cell = grounded_by_key[slot.item_id]
            img = p4.decode_rgb(read_coco(cell.image_id))
            tpl_idx = int(rng.integers(len(data6.NATURAL_TEMPLATES)))
            cands = data6.natural_count_captions(
                cell.category, cell.count, tpl_idx
            )
            target_idx = cell.count - 2
        elif slot.source == "natural":
            item = natural_by_key[slot.item_id]
            img = p4.decode_rgb(item.image_bytes)
            cands = item.candidates
            target_idx = item.count - 2
        else:
            raise ValueError(f"Unsupported Stage 7E slot source {slot.source}")
        count_imgs.append(preprocess(img))
        all_count_caps.extend(cands)
        count_targets.append(target_idx)

    b_count = len(slots)
    count_tokens = tokenize(all_count_caps).reshape(b_count, 9, -1)
    if replay_samples:
        replay_imgs = torch.stack(
            [preprocess(p4.decode_rgb(s.image)) for s in replay_samples]
        )
        replay_tokens = tokenize([s.caption for s in replay_samples])
    else:
        replay_imgs = torch.empty((0, *count_imgs[0].shape))
        replay_tokens = torch.empty(
            (0, count_tokens.shape[-1]), dtype=count_tokens.dtype
        )
    return lora7e.NativeClipBatch(
        count_images=torch.stack(count_imgs),
        count_tokens=count_tokens,
        count_target=torch.tensor(count_targets, dtype=torch.long),
        replay_images=replay_imgs,
        replay_tokens=replay_tokens,
    )


def error_metrics(
    scores: npt.ArrayLike, truth: npt.ArrayLike
) -> dict[str, Any]:
    """Computes exact accuracy, MAE, within-1, per-count, and count-bin stats.

    Args:
        scores: Per-item scores over the 9 candidate counts (`N = 2..10`),
            shape `(items, 9)`.
        truth: Ground-truth counts (`2..10`), shape `(items,)`.

    Returns:
        JSON-serializable metrics dictionary.
    """
    arr = np.asarray(scores, dtype=np.float64)
    y = np.asarray(truth, dtype=np.int64)
    preds = arr.argmax(axis=1) + int(ctl.COUNTS[0])
    err = np.abs(preds - y)
    ok = preds == y
    per_count = {
        str(n): (float(ok[y == n].mean()) if int((y == n).sum()) > 0 else None)
        for n in countbench.COUNTBENCH_COUNTS
    }
    bin_correct = {
        label: int(ok[np.isin(y, list(vals))].sum())
        for label, vals in _COUNT_BINS
    }
    bin_items = {
        label: int(np.isin(y, list(vals)).sum()) for label, vals in _COUNT_BINS
    }
    return {
        "items": int(y.size),
        "correct": int(ok.sum()),
        "top1": float(ok.mean()) if y.size else 0.0,
        "mae": float(err.mean()) if y.size else 0.0,
        "within_1": float((err <= 1).mean()) if y.size else 0.0,
        "per_count": per_count,
        "bin_correct": bin_correct,
        "bin_items": bin_items,
    }


def cv_offset_correct(
    cosines: npt.ArrayLike,
    truth: npt.ArrayLike,
    logit_scale: float,
    *,
    folds: int = CV_FOLDS,
    seed: int = CV_SEED,
) -> int:
    """Computes exact matches after stratified K-fold out-of-fold offsets.

    Args:
        cosines: Per-item cosines over the 9 candidate counts, shape `(n, 9)`.
        truth: Ground-truth counts (`2..10`), shape `(n,)`.
        logit_scale: Model exponentiated logit scale.
        folds: Number of stratified CV folds (default 10).
        seed: Fixed shuffle seed (default 0).

    Returns:
        Total out-of-fold exact correct items.
    """
    cos = np.asarray(cosines, dtype=np.float64)
    y = np.asarray(truth, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    correct = 0
    for train_idx, val_idx in splitter.split(cos, y):
        offsets = ctl.fit_offsets(cos[train_idx], y[train_idx], logit_scale)
        shifted = float(logit_scale) * cos[val_idx] + offsets
        correct += ctl.correct_count(shifted, y[val_idx])
    return correct


def counting_controls_7e(
    arrays: Mapping[str, npt.NDArray[Any]],
    logit_scale: float,
    removed: frozenset[str],
    *,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Scores Stage 7E caption-swap controls from saved cosine arrays.

    Args:
        arrays: Saved `.npz` arrays of one model.
        logit_scale: Exponentiated logit scale of the model.
        removed: Hashes of PixMo-Count images near any training or Dev image.
        cv_folds: Stratified CV folds for out-of-fold number-offset control.

    Returns:
        T2 and PixMo-Count control metrics including MAE, within-1, Dev
        offsets, 10-fold CV offsets, tower splits, and unscaled step 200 and
        step 400 scores.
    """
    t2 = phase5_run.T2_SET
    truth = arrays[f"{t2}.truth"]
    t2_cos = arrays[f"{t2}.{ctl.READOUT}"]
    dev_offsets = ctl.fit_offsets(
        arrays[f"{run7c.D_NAT}.{ctl.READOUT}"],
        arrays[f"{run7c.D_NAT}.truth"],
        logit_scale,
    )
    kept = ~np.isin(arrays[f"{run7c.PIXMO}.image_sha256"], sorted(removed))
    pixmo_truth = arrays[f"{run7c.PIXMO}.truth"][kept]
    pixmo_primary_cos = arrays[f"{run7c.PIXMO}.{ctl.PRIMARY_TEMPLATE}"][kept]
    extra = (
        "vision_only",
        "text_only",
        *(f"step{st}" for st in SECONDARY_STEPS),
    )

    def t2_correct(name: str) -> int:
        return ctl.correct_count(arrays[f"{t2}.{name}"], truth)

    def pixmo_correct(name: str) -> int:
        return ctl.correct_count(
            arrays[f"{run7c.PIXMO}.{name}"][kept], pixmo_truth
        )

    return {
        "t2": {
            **error_metrics(t2_cos, truth),
            "with_dev_offsets": ctl.correct_count(
                logit_scale * t2_cos + dev_offsets, truth
            ),
            "with_cv_offsets": cv_offset_correct(
                t2_cos, truth, logit_scale, folds=cv_folds
            ),
            "dev_offsets": dev_offsets.tolist(),
            **{k: t2_correct(k) for k in extra if f"{t2}.{k}" in arrays},
        },
        "pixmo_count": {
            "items": int(kept.sum()),
            "primary_wording": ctl.PRIMARY_TEMPLATE,
            "primary_metrics": error_metrics(pixmo_primary_cos, pixmo_truth),
            "with_dev_offsets": ctl.correct_count(
                logit_scale * pixmo_primary_cos + dev_offsets, pixmo_truth
            ),
            "with_cv_offsets": cv_offset_correct(
                pixmo_primary_cos, pixmo_truth, logit_scale, folds=cv_folds
            ),
            "correct": {k: pixmo_correct(k) for k in ctl.template_grids([])},
            **{
                k: pixmo_correct(k)
                for k in extra
                if f"{run7c.PIXMO}.{k}" in arrays
            },
        },
    }


def _strip_t4_predictions(scores: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = dict(scores)
    if "t4" in cleaned and isinstance(cleaned["t4"], Mapping):
        cleaned["t4"] = run7._aggregates_only(cleaned["t4"])
    return cleaned


def run_base_eval(
    base_name: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    p6_cache_dir: pathlib.Path = p6_train.PHASE6_CACHE_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    cache_dir: pathlib.Path = CACHE7E_DIR,
    device: str = "cuda",
    batch_size: int = 64,
    run_full_in50k: bool = True,
) -> dict[str, Any]:
    """Evaluates a frozen Stage 7E base on Dev Suite and all endpoints.

    Writes both `results/phase7-stage7e/base/<base_name>-dev.json` (plus the
    shared `cache/phase6/teacher/<base_name>/base_dev.json`) and
    `results/phase7-stage7e/base/<base_name>.json` (with sealed T4 aggregates
    only).

    Args:
        base_name: One of `SUPPORTED_BASES`.
        out_dir: Stage 7E results directory.
        data_dir: Prepared Phase 6 data directory.
        p6_cache_dir: Phase 6 cache directory.
        p6_audit_dir: Stage 6A audit directory for sealed T4 manifest.
        p5_step_a_dir: Phase 5 Step A directory for canonical T2 anchors.
        t4_images_dir: Sealed T4 image directory.
        phase4_data_dir: Phase 4 image cache directory.
        phase5_data_dir: Phase 5 COCO data directory.
        phase5_cache_dir: Phase 5 cache directory.
        phase5_imagenet_dir: Phase 5 ImageNet-1k 10k subset directory.
        manifests_dir: Phase 4 manifest directory.
        split_dir: Phase 5 Dev split directory.
        cache_dir: Stage 7E embedding cache directory.
        device: Torch device string.
        batch_size: Images per forward pass.
        run_full_in50k: Whether to score full 50k ImageNet-1k (default True).

    Returns:
        The frozen-base record written to `base/<base_name>.json`.

    Raises:
        ValueError: Measured T2 diverges from committed Phase 5A anchor.
    """
    base_path = out_dir / "base" / f"{base_name}.json"
    dev_path = out_dir / "base" / f"{base_name}-dev.json"
    teacher_dev = p6_cache_dir / "teacher" / base_name / "base_dev.json"
    if base_path.is_file() and dev_path.is_file():
        cached = run7c._read_json(base_path)
        if not run_full_in50k or cached["scores"].get("imagenet_50k"):
            _LOG.info("Keeping existing Stage 7E base eval %s", base_path)
            if not teacher_dev.is_file():
                run7c._write_json(teacher_dev, run7c._read_json(dev_path))
            return cached

    torch_device = torch.device(device)
    loaded, context_len = load_stage7e_base(
        base_name, device=device, batch_size=batch_size
    )
    d_ret, _ = p6_train.load_d_ret(data_dir / "d_ret.parquet")
    dev_metrics = p6_train.evaluate_dev_suite(
        p6_train.AutocastEncoder(loaded.towers, torch_device),
        d_nat=p6_train._load_natural_items(
            data_dir / "d_nat.json", data_dir / "nat_images"
        ),
        d_b=p6_train._load_clean_d_b(
            split_dir=split_dir,
            phase5_data_dir=phase5_data_dir,
            phase5_cache_dir=phase5_cache_dir,
            phase6_cache_dir=p6_cache_dir,
        ),
        d_ret_images=[p4.decode_rgb(sample.image) for sample in d_ret],
        d_ret_captions=[sample.caption for sample in d_ret],
    ).as_dict()
    dev_record = {
        "base_name": base_name,
        "checkpoint_pin": loaded.checkpoint_pin,
        "precision": "bf16" if torch_device.type == "cuda" else "fp32",
        "replay_count": None,
        "dev_suite": dev_metrics,
    }
    run7c._write_json(dev_path, dev_record)
    run7c._write_json(teacher_dev, dev_record)

    scores = run7._score_endpoints_fast(
        loaded,
        context_len=context_len,
        cache_dir=cache_dir / "base_eval" / base_name,
        p6_audit_dir=p6_audit_dir,
        t4_images_dir=t4_images_dir,
        phase4_data_dir=phase4_data_dir,
        phase5_imagenet_dir=phase5_imagenet_dir,
        manifests_dir=manifests_dir,
        run_full_in50k=run_full_in50k,
        base_name=base_name,
        p5_step_a_dir=p5_step_a_dir,
    )
    anchor_t2 = PHASE5A_T2_ANCHORS[base_name]
    got_t2 = int(scores["t2"]["correct"])
    if abs(got_t2 - anchor_t2) > run7c.MAX_REPLAY_DIFFERENCE:
        raise ValueError(
            f"{base_name} T2={got_t2}, expected Phase 5A anchor {anchor_t2}"
        )

    handle_model = p6_train._require_open_clip_handle(loaded, base_name)
    model = cast(nn.Module, handle_model.model)
    lora_handle = lora7e.apply_native_clip_lora(model, seed=0)
    param_accounting = lora7e.count_native_clip_parameters(model, lora_handle)

    record = {
        "post_hoc": True,
        "base_name": base_name,
        "checkpoint_pin": loaded.checkpoint_pin,
        "preprocess": loaded.preprocess,
        "context_length": context_len,
        "param_accounting": param_accounting,
        "dev_suite": dev_metrics,
        "scores": _strip_t4_predictions(scores),
    }
    run7c._write_json(base_path, record)
    del loaded, model
    _free_memory()
    return record


def run_train_arm(
    arm_name: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    p6_cache_dir: pathlib.Path = p6_train.PHASE6_CACHE_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    eval_batch_size: int = 64,
) -> dict[str, Any]:
    """Trains one pre-registered Stage 7E ViT-L/14 arm.

    Args:
        arm_name: Key in `phase7e_lora.ARMS_BY_NAME`.
        out_dir: Stage 7E results directory.
        data_dir: Prepared Phase 6 data directory.
        p6_cache_dir: Phase 6 cache directory.
        phase5_data_dir: Phase 5 COCO data directory.
        phase5_cache_dir: Phase 5 cache directory.
        split_dir: Phase 5 Dev split directory.
        device: Torch device string.
        eval_batch_size: Dev Suite evaluation batch size.

    Returns:
        Training summary written to `arms/<arm_name>/train_summary.json`.

    Raises:
        RuntimeError: A follow-on arm is launched without a passing `gate.json`.
        FileNotFoundError: Frozen-base Dev record is missing for the backbone.
    """
    arm = lora7e.ARMS_BY_NAME[arm_name]
    arm_dir = out_dir / "arms" / arm.run_name
    if (arm_dir / "selected_inference.pt").is_file() and (
        arm_dir / "train_summary.json"
    ).is_file():
        _LOG.info("Keeping completed Stage 7E arm %s", arm.run_name)
        return run7c._read_json(arm_dir / "train_summary.json")

    if arm.run_name != SEED1_ARM:
        gate_path = out_dir / GATE_FILE
        if not gate_path.is_file():
            raise RuntimeError(
                f"follow-on arm {arm.run_name} requires {gate_path} from "
                f"{SEED1_ARM}"
            )
        gate_doc = run7c._read_json(gate_path)
        if not bool(gate_doc.get("check", {}).get("go_on", False)):
            raise RuntimeError(
                f"seed-1 gate in {gate_path} did not pass (advice="
                f"{gate_doc.get('advice')!r}); refusing to train {arm.run_name}"
            )

    dev_candidates = (
        out_dir / "base" / f"{arm.base_name}-dev.json",
        p6_cache_dir / "teacher" / arm.base_name / "base_dev.json",
    )
    dev_path = next((p for p in dev_candidates if p.is_file()), None)
    if dev_path is None:
        raise FileNotFoundError(
            f"run base-eval for {arm.base_name} first; missing {dev_candidates}"
        )
    base_d_ret = float(run7c._read_json(dev_path)["dev_suite"]["d_ret_r1"])

    torch_device = torch.device(device)
    loaded, _ = load_stage7e_base(
        arm.base_name, device=device, batch_size=eval_batch_size
    )
    handle_model = p6_train._require_open_clip_handle(loaded, arm.base_name)
    model = cast(nn.Module, handle_model.model)
    if arm.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        cast(Any, model).set_grad_checkpointing(True)

    lora_handle = lora7e.apply_native_clip_lora(
        model,
        rank=arm.rank,
        alpha=arm.alpha,
        adapt_text=arm.adapt_text,
        adapt_vision=arm.adapt_vision,
        seed=arm.seed,
    )

    replay_pool = (
        p5_b.ReplayPool(data_dir / "replay") if arm.lambda_rep > 0.0 else None
    )
    read_coco = phase5_run.coco_reader(phase5_data_dir)
    grounded_raw = run7c._read_json(data_dir / "coco_grounded.json")["cells"]
    grounded_by_key: dict[str, p6_train.GroundedCell] = {}
    grounded_by_n: dict[int, list[str]] = defaultdict(list)
    for idx, row in enumerate(grounded_raw):
        cell = p6_train.GroundedCell.from_dict(row)
        key = f"g:{idx}"
        grounded_by_key[key] = cell
        grounded_by_n[cell.count].append(key)

    nat_meta = p6_train._load_natural_meta_lazy(
        data_dir / "natural_train.json", data_dir / "nat_images"
    )
    nat_by_n: dict[int, list[str]] = defaultdict(list)
    for key, (row, _) in nat_meta.items():
        nat_by_n[int(row["count"])].append(key)

    pools = {"coco_grounded": grounded_by_n, "natural": nat_by_n}
    sampler = lora7e.count_sampler(arm, pools)
    slot_schedule = [sampler.draw() for _ in range(arm.steps)]
    arm_dir.mkdir(parents=True, exist_ok=True)
    run7c._write_json(
        arm_dir / "sampling.json",
        lora7e.sampling_record(arm, pools, slot_schedule),
    )

    d_nat = p6_train._load_natural_items(
        data_dir / "d_nat.json", data_dir / "nat_images"
    )
    d_b = p6_train._load_clean_d_b(
        split_dir=split_dir,
        phase5_data_dir=phase5_data_dir,
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=p6_cache_dir,
    )
    d_ret_samples, _ = p6_train.load_d_ret(data_dir / "d_ret.parquet")
    d_ret_caps = [s.caption for s in d_ret_samples]

    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    first_nat_blob: dict[str, bytes] = {}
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
    cached_dev_images: list[p6_train.DevImageEmbeddings | None] = [None]

    def _make_eval_towers(m: nn.Module) -> pipe.Encoder:
        eval_handle = dataclasses.replace(
            handle_model,
            model=cast(models.ClipTower, m),
            preprocess=p5_b._already_preprocessed,
            tokenizer=cast(models.ClipTokenizer, locked_tok),
        )
        return p6_train.AutocastEncoder(
            phase5_run.HandleEncoder(
                eval_handle, eval_batch_size, phase5_run.TEXT_BATCH
            ),
            torch_device,
        )

    def eval_dev(m: nn.Module) -> p6_train.DevSuiteMetrics:
        towers = _make_eval_towers(m)
        pre = p6_train.precompute_dev_image_embeddings(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
        )
        cached_dev_images[0] = pre
        return p6_train.evaluate_dev_suite(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    def eval_dev_reuse(m: nn.Module) -> p6_train.DevSuiteMetrics:
        pre = cached_dev_images[0]
        if pre is None:
            return eval_dev(m)
        return p6_train.evaluate_dev_suite(
            _make_eval_towers(m),
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    def batch_for_step(step: int) -> lora7e.NativeClipBatch:
        slots = slot_schedule[step]
        step_rng = np.random.default_rng(arm.seed * 1_000_003 + step)
        nat_lookup = {
            sl.item_id: p6_train._materialized_natural(*nat_meta[sl.item_id])
            for sl in slots
            if sl.source == "natural"
        }
        r_samples: list[phase5_replay.Sample] = []
        if replay_pool is not None:
            start = lora7e.replay_start(arm, step, len(replay_pool))
            r_samples = replay_pool.pairs(start, arm.replay_batch)
        return build_stage7e_batch(
            slots=slots,
            grounded_by_key=grounded_by_key,
            natural_by_key=nat_lookup,
            read_coco=read_coco,
            replay_samples=r_samples,
            preprocess=handle_model.preprocess,
            tokenize=locked_tok,
            rng=step_rng,
        )

    result = lora7e.train_stage7e_loop(
        model=model,
        handle=lora_handle,
        batch_for_step=batch_for_step,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev_reuse,
        arm=arm,
        out_dir=arm_dir,
        base_d_ret=base_d_ret,
        device=torch_device,
    )
    del loaded, model
    _free_memory()
    return result


def _retention_guards_10k(
    base_scores: Mapping[str, Any],
    arm_scores: Mapping[str, Any],
) -> dict[str, Any]:
    base_in10k = float(base_scores["imagenet_10k"]["top1"])
    arm_in10k = float(arm_scores["imagenet_10k"]["top1"])
    base_fl = float(base_scores["flickr_1k"]["r1"])
    arm_fl = float(arm_scores["flickr_1k"]["r1"])
    in10k_drop = base_in10k - arm_in10k
    fl_drop = base_fl - arm_fl
    pass_10k = in10k_drop <= guards.IMAGENET_MAX_DROP + 1e-12
    pass_fl = fl_drop <= guards.FLICKR_MAX_DROP + 1e-12
    return {
        "base_in10k_top1": base_in10k,
        "arm_in10k_top1": arm_in10k,
        "in10k_drop": in10k_drop,
        "max_in10k_drop": float(guards.IMAGENET_MAX_DROP),
        "passes_in10k_guard": pass_10k,
        "base_flickr_r1": base_fl,
        "arm_flickr_r1": arm_fl,
        "flickr_drop": fl_drop,
        "max_flickr_drop": float(guards.FLICKR_MAX_DROP),
        "passes_flickr_guard": pass_fl,
        "passes_10k_and_flickr": pass_10k and pass_fl,
    }


def _retention_guards_50k(
    base_scores: Mapping[str, Any],
    arm_scores: Mapping[str, Any],
) -> dict[str, Any] | None:
    if (
        base_scores.get("imagenet_50k") is None
        or arm_scores.get("imagenet_50k") is None
    ):
        return None
    return run7.compute_retention_guard_verdicts(
        base_in50k_top1=float(base_scores["imagenet_50k"]["top1"]),
        base_flickr_r1=float(base_scores["flickr_1k"]["r1"]),
        arm_in50k_top1=float(arm_scores["imagenet_50k"]["top1"]),
        arm_flickr_r1=float(arm_scores["flickr_1k"]["r1"]),
    )


def run_eval_arm(
    arm_name: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    cache_dir: pathlib.Path = CACHE7E_DIR,
    device: str = "cuda",
    batch_size: int = 64,
    full_in50k: bool | None = None,
) -> dict[str, Any]:
    """Evaluates one trained Stage 7E arm with physically merged weights.

    Args:
        arm_name: Key in `phase7e_lora.ARMS_BY_NAME`.
        out_dir: Stage 7E results directory.
        p6_audit_dir: Stage 6A audit directory for sealed T4 manifest.
        p5_step_a_dir: Phase 5 Step A directory for T2 paired McNemar.
        t4_images_dir: Sealed T4 image directory.
        phase4_data_dir: Phase 4 image cache directory.
        phase5_imagenet_dir: Phase 5 ImageNet-1k 10k subset directory.
        manifests_dir: Phase 4 manifest directory.
        cache_dir: Stage 7E embedding cache directory.
        device: Torch device string.
        batch_size: Images per forward pass.
        full_in50k: Optional override forcing or skipping 50k ImageNet-1k.

    Returns:
        Evaluation summary written to `arms/<arm_name>/eval_merged.json`.
    """
    arm = lora7e.ARMS_BY_NAME[arm_name]
    arm_dir = out_dir / "arms" / arm.run_name
    eval_path = arm_dir / "eval_merged.json"
    inf_path = arm_dir / "selected_inference.pt"
    do_50k = arm.full_imagenet_50k if full_in50k is None else full_in50k
    inf_sha = run7._file_sha256(inf_path)
    if eval_path.is_file():
        cached = run7c._read_json(eval_path)
        if run7.eval_arm_cache_valid(
            cached,
            inf_sha256=inf_sha,
            require_in50k=do_50k,
            require_phase5a_t2_mcnemar=run7.has_phase5a_t2_anchor(
                arm.base_name, p5_step_a_dir
            ),
        ):
            _LOG.info("Keeping existing Stage 7E eval %s", eval_path)
            return cached

    loaded, meta, context_len = load_merged_stage7e_encoder(
        inf_path, device=device, batch_size=batch_size
    )
    scores = run7._score_endpoints_fast(
        loaded,
        context_len=context_len,
        cache_dir=cache_dir / "eval_arm" / arm.run_name,
        p6_audit_dir=p6_audit_dir,
        t4_images_dir=t4_images_dir,
        phase4_data_dir=phase4_data_dir,
        phase5_imagenet_dir=phase5_imagenet_dir,
        manifests_dir=manifests_dir,
        run_full_in50k=do_50k,
        base_name=arm.base_name,
        p5_step_a_dir=p5_step_a_dir,
    )
    base_path = out_dir / "base" / f"{arm.base_name}.json"
    retention_guards: dict[str, Any] | None = None
    retention_guards_10k: dict[str, Any] | None = None
    if base_path.is_file():
        base_scores = run7c._read_json(base_path)["scores"]
        retention_guards_10k = _retention_guards_10k(base_scores, scores)
        retention_guards = _retention_guards_50k(base_scores, scores)
    record = {
        "post_hoc": True,
        "arm": arm.as_dict(),
        "meta": meta,
        "scores": _strip_t4_predictions(scores),
        "retention_guards": retention_guards,
        "retention_guards_10k": retention_guards_10k,
    }
    run7c._write_json(eval_path, record)
    del loaded
    _free_memory()
    return record


def _model_base_name(model: str) -> str:
    if model in SUPPORTED_BASES:
        return model
    return lora7e.ARMS_BY_NAME[model].base_name


def _registered_correct_7e(model: str, out_dir: pathlib.Path) -> dict[str, int]:
    if model in SUPPORTED_BASES:
        scores = run7c._read_json(out_dir / "base" / f"{model}.json")["scores"]
    else:
        scores = run7c._read_json(
            out_dir / "arms" / model / "eval_merged.json"
        )["scores"]
    return {
        phase5_run.T2_SET: int(scores["t2"]["correct"]),
        t4.T4_SET: int(scores["t4"]["correct"]),
    }


def run_controls(
    model: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    cache_dir: pathlib.Path = CACHE7E_DIR,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores one Stage 7E frozen base or trained arm on all control sets.

    Saves split embeddings for frozen bases; for trained arms also scores
    tower splits (`vision_only`, `text_only`) and unscaled `adapter-step-00200`
    and `adapter-step-00400` weights on T2 and PixMo-Count.

    Args:
        model: One of `ALL_MODELS`; the model's frozen base must run first.
        out_dir: Stage 7E results directory.
        cache_dir: Stage 7E embedding cache directory.
        data_dir: Prepared Phase 6 data directory.
        p6_audit_dir: Stage 6A audit directory.
        t4_images_dir: Sealed T4 image directory.
        phase4_data_dir: Phase 4 image store.
        manifests_dir: Phase 4 manifest directory.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        Aggregate record written to `controls/<model>.json`.

    Raises:
        ValueError: Unknown model or T2/T4 replay mismatch.
        FileNotFoundError: Base split embeddings are missing for a trained arm.
    """
    if model not in ALL_MODELS:
        raise ValueError(f"unknown Stage 7E model {model!r}")
    base_name = _model_base_name(model)
    is_base = model in SUPPORTED_BASES
    record_path = out_dir / "controls" / f"{model}.json"
    base_x_paths = {
        name: cache_dir / "controls" / base_name / f"split-{name.lower()}.npz"
        for name in run7c.SPLIT_SETS
    }
    missing = [str(p) for p in base_x_paths.values() if not p.is_file()]
    if record_path.is_file() and not (is_base and missing):
        _LOG.info("Keeping existing Stage 7E controls %s", record_path)
        return run7c._read_json(record_path)
    if not is_base and missing:
        raise FileNotFoundError(f"run controls of {base_name} first: {missing}")

    registered = _registered_correct_7e(model, out_dir)
    own_cache = cache_dir / "controls" / model
    shared_cache = (
        cache_dir / "base_eval" / model
        if is_base
        else cache_dir / "eval_arm" / model
    )
    shards, pixmo_items = run7c.fetch_pixmo()
    ranking = run7c.ranking_sets(manifests_dir, phase4_data_dir)
    controls = {
        control.name: control
        for control in (
            run7c._t2_control(),
            run7c._t4_control(
                p6_audit_dir / audit6.T4_MANIFEST_FILE, t4_images_dir
            ),
            run7c._d_nat_control(data_dir),
            run7c._pixmo_control(shards, pixmo_items),
            *(run7c._ranking_control(scoring) for scoring in ranking.values()),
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
    if is_base:
        loaded, _ = load_stage7e_base(
            base_name, device=device, batch_size=batch_size
        )
    else:
        loaded, meta, _ = load_merged_stage7e_encoder(
            out_dir / "arms" / model / "selected_inference.pt",
            device=device,
            batch_size=batch_size,
        )
    scores = run7c.score_model(loaded, controls.values(), cache_of)
    run7c.check_replay(scores.blind, registered)
    arrays = scores.arrays
    arrays[f"{run7c.PIXMO}.image_sha256"] = np.array(
        [item.image_sha256 for item in pixmo_items], dtype=np.str_
    )
    logit_scale = loaded.towers.logit_scale()
    checkpoint_pin = loaded.checkpoint_pin
    del loaded
    _free_memory()

    for name, x in scores.split_x.items():
        swap = controls[name].variants[run7c._primary(controls[name])]
        if is_base:
            run7c._save_embeddings(base_x_paths[name], x)
            continue
        base_x = run7c._load_embeddings(base_x_paths[name])
        for tower, mixed in run7c.split_towers(base_x, x).items():
            arrays[f"{name}.{tower}"] = mixed.cosines(swap)

    if not is_base:
        for step in SECONDARY_STEPS:
            step_path = out_dir / "arms" / model / f"adapter-step-{step:05d}.pt"
            if not step_path.is_file():
                continue
            loaded_step, _, _ = load_merged_stage7e_encoder(
                step_path, device=device, batch_size=batch_size
            )
            for name in run7c.SPLIT_SETS:
                control = controls[name]
                x = run7c.embed_control_set(
                    loaded_step,
                    control,
                    own_cache / f"step{step}-{name.lower()}.npz",
                )
                arrays[f"{name}.step{step}"] = x.cosines(
                    control.variants[run7c._primary(control)]
                )
            del loaded_step
            _free_memory()

    run7c._write_arrays(out_dir / "scores" / f"{model}.npz", arrays)
    record = {
        "post_hoc": True,
        "model": model,
        "base_name": base_name,
        "adapter": meta,
        "checkpoint_pin": checkpoint_pin,
        "logit_scale": logit_scale,
        "registered_correct": registered,
        "image_blind": scores.blind,
    }
    run7c._write_json(record_path, record)
    return record


def load_base_anchors(
    base_name: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
) -> rules_e.BaseAnchors:
    """Loads measured frozen-base anchors from `base/<base>.json` + controls.

    Args:
        base_name: One of `SUPPORTED_BASES`.
        out_dir: Stage 7E results directory.
        stage7c_dir: Stage 7C results directory holding `pixmo-overlap.json`.

    Returns:
        `BaseAnchors` for decision rules.
    """
    base_scores = run7c._read_json(out_dir / "base" / f"{base_name}.json")[
        "scores"
    ]
    ctrl_rec = run7c._read_json(out_dir / "controls" / f"{base_name}.json")
    overlap = run7c._read_json(stage7c_dir / run7c.OVERLAP_FILE)
    table = counting_controls_7e(
        run7c._read_arrays(out_dir / "scores" / f"{base_name}.npz"),
        float(ctrl_rec["logit_scale"]),
        frozenset(overlap["removed_image_sha256"]),
    )
    return rules_e.BaseAnchors(
        base_name=base_name,
        t2_correct=int(base_scores["t2"]["correct"]),
        in10k_pct=float(base_scores["imagenet_10k"]["top1"]),
        in50k_pct=float(base_scores["imagenet_50k"]["top1"]),
        flickr_pct=float(base_scores["flickr_1k"]["r1"]),
        pixmo_correct=int(
            table["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE]
        ),
        t4_correct=int(base_scores["t4"]["correct"]),
    )


def load_seed_endpoints(
    arm_name: str,
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
) -> tuple[rules_e.SeedEndpoints, dict[str, Any], float | None]:
    """Loads endpoints, control table, and optional 50k top-1 of one arm.

    Args:
        arm_name: Key in `phase7e_lora.ARMS_BY_NAME`.
        out_dir: Stage 7E results directory.
        stage7c_dir: Stage 7C results directory holding `pixmo-overlap.json`.

    Returns:
        `(SeedEndpoints, counting_table, in50k_pct_or_None)`.

    Raises:
        ValueError: T2 or PixMo-Count item count differs from registered size.
    """
    ctrl_rec = run7c._read_json(out_dir / "controls" / f"{arm_name}.json")
    eval_scores = run7c._read_json(
        out_dir / "arms" / arm_name / "eval_merged.json"
    )["scores"]
    overlap = run7c._read_json(stage7c_dir / run7c.OVERLAP_FILE)
    table = counting_controls_7e(
        run7c._read_arrays(out_dir / "scores" / f"{arm_name}.npz"),
        float(ctrl_rec["logit_scale"]),
        frozenset(overlap["removed_image_sha256"]),
    )
    if table["t2"]["items"] != rules_e.T2_ITEMS:
        raise ValueError(
            f"{arm_name}: {table['t2']['items']} T2 items, not "
            f"{rules_e.T2_ITEMS}"
        )
    if table["pixmo_count"]["items"] != rules_e.PIXMO_ITEMS:
        raise ValueError(
            f"{arm_name}: {table['pixmo_count']['items']} PixMo items, not "
            f"{rules_e.PIXMO_ITEMS}"
        )
    endpoints = rules_e.SeedEndpoints(
        t2_correct=int(eval_scores["t2"]["correct"]),
        t2_with_dev_offsets=int(table["t2"]["with_dev_offsets"]),
        t2_with_cv_offsets=int(table["t2"]["with_cv_offsets"]),
        pixmo_correct=int(
            table["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE]
        ),
        pixmo_with_cv_offsets=int(table["pixmo_count"]["with_cv_offsets"]),
        in10k_pct=float(eval_scores["imagenet_10k"]["top1"]),
        flickr_pct=float(eval_scores["flickr_1k"]["r1"]),
    )
    in50k_rec = eval_scores.get("imagenet_50k")
    in50k_pct = float(in50k_rec["top1"]) if in50k_rec is not None else None
    return endpoints, table, in50k_pct


def run_gate(
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
) -> dict[str, Any]:
    """Evaluates the pre-launch seed-1 gate on `p7e-l14-core-seed1`.

    Args:
        out_dir: Stage 7E results directory.
        stage7c_dir: Stage 7C results directory holding `pixmo-overlap.json`.

    Returns:
        Gate record written to `gate.json`.

    Raises:
        ValueError: Full 50k ImageNet-1k was not evaluated for seed 1.
    """
    base = load_base_anchors(
        rules_e.L14_OPENAI, out_dir=out_dir, stage7c_dir=stage7c_dir
    )
    arm = "p7e-l14-core-seed1"
    endpoints, _, in50k_pct = load_seed_endpoints(
        arm, out_dir=out_dir, stage7c_dir=stage7c_dir
    )
    if in50k_pct is None:
        raise ValueError(f"{arm} is missing full 50k ImageNet-1k evaluation")
    check = rules_e.check_seed1_gate(
        endpoints, base=base, seed1_in50k_pct=in50k_pct
    )
    record = {
        "post_hoc": True,
        "rules": "src/clipfam/analysis/phase7e_decision.py",
        "rules_commit": RULES_COMMIT,
        "arm": arm,
        "base": dataclasses.asdict(base),
        "seed1": {
            **dataclasses.asdict(endpoints),
            "in50k_pct": in50k_pct,
        },
        "check": check,
        "advice": check["advice"],
    }
    run7c._write_json(out_dir / GATE_FILE, record)
    return record


def _wordings_for(
    model_table: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for set_name, rec in model_table["ranking"].items():
        gains = rec["gain_over_base"]
        digits = rules_c.decide_templates(
            {ctl.DIGITS: run7c._interval(gains[ctl.DIGITS])}
        )
        out[set_name] = {
            **rules_c.decide_templates(
                {
                    key: run7c._interval(gains[key])
                    for key in ctl.UNSEEN_TEMPLATES
                }
            ),
            "digits_verdict": digits["verdict"],
        }
    return out


def _decide_backbone_group(
    *,
    base_name: str,
    core_arms: Sequence[str],
    base_anchors: rules_e.BaseAnchors | None,
    endpoints_by_arm: Mapping[str, rules_e.SeedEndpoints],
    in50k_by_arm: Mapping[str, float | None],
    table: Mapping[str, Mapping[str, Any]],
    comparator_t2: int | None,
) -> dict[str, Any] | None:
    if base_anchors is None or base_name not in table:
        return None
    if not all(arm in endpoints_by_arm and arm in table for arm in core_arms):
        return None
    seed1_in50k = in50k_by_arm.get(core_arms[0])
    if seed1_in50k is None:
        return None
    core_eps = [endpoints_by_arm[a] for a in core_arms]
    core_t2 = [ep.t2_correct for ep in core_eps]
    core_px = [ep.pixmo_correct for ep in core_eps]

    t4_headline = {
        arm: rules_c.decide_t4_headline(
            blind_base=table[base_name]["image_blind"][t4.T4_SET][
                "mean_image_correct"
            ],
            blind_model=table[arm]["image_blind"][t4.T4_SET][
                "mean_image_correct"
            ],
            seen_base=table[base_name]["image_blind"][t4.T4_SET][
                "seen_correct"
            ],
            seen_model=table[arm]["image_blind"][t4.T4_SET]["seen_correct"],
        )
        for arm in core_arms
    }
    wordings = {arm: _wordings_for(table[arm]) for arm in core_arms}
    return {
        "transfer_gain": rules_e.decide_transfer_gain(
            core_eps,
            base=base_anchors,
            seed1_in50k_pct=seed1_in50k,
            comparator_t2_correct=comparator_t2,
        ),
        "calibration_dev_offsets": rules_e.decide_calibration(
            int(table[base_name]["t2"]["with_dev_offsets"]),
            core_t2,
            base_t2_correct=base_anchors.t2_correct,
        ),
        "calibration_cv_offsets": rules_e.decide_calibration(
            int(table[base_name]["t2"]["with_cv_offsets"]),
            core_t2,
            base_t2_correct=base_anchors.t2_correct,
        ),
        "outside_set": rules_c.decide_outside_set(
            base_anchors.pixmo_correct, core_px
        ),
        "t4_headline": t4_headline,
        "t4_headline_shared": run7c._shared_verdict(
            [t4_headline[arm]["verdict"] for arm in core_arms],
            "t4_stays",
            "t4_leaves_abstract",
        ),
        "wordings": wordings,
        "wordings_shared": {
            key: run7c._shared_verdict(
                [wordings[arm][key]["verdict"] for arm in core_arms],
                "robust",
                "template_dependent",
            )
            for key in wordings[core_arms[0]]
        },
    }


def _ranking_controls_for_base(
    base_name: str,
    model_names: Sequence[str],
    arrays: Mapping[str, Mapping[str, npt.NDArray[Any]]],
    scales: Mapping[str, float],
    ranking: Mapping[str, p5_b.ScoringSet],
    *,
    replicates: int,
    workers: int,
) -> dict[str, dict[str, Any]]:
    """Computes ranking controls with gains referenced to `base_name`."""
    subset_arrays = {m: arrays[m] for m in model_names}
    subset_scales = {m: scales[m] for m in model_names}
    # Temporarily compute replicates directly against `base_name`.
    wordings = tuple(ctl.template_grids([]))
    tasks: dict[tuple[str, str, str], Any] = {}
    out: dict[str, dict[str, Any]] = {m: {} for m in model_names}
    for model, arrs in subset_arrays.items():
        for name, scoring in ranking.items():
            count = np.asarray(scoring.count)
            if not np.array_equal(arrs[f"{name}.truth"], count):
                raise ValueError(f"{model}: {name} items differ from the set")
            readout = arrs[f"{name}.{ctl.READOUT}"]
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
                        arrs[f"{name}.{wording}"], subset_scales[model]
                    ),
                )
                tasks[model, name, wording] = (
                    items,
                    scoring.quotas,
                    replicates,
                )
    if workers > 1:
        import concurrent.futures

        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(run7c._replicates, tasks.values()))
    else:
        results = list(map(run7c._replicates, tasks.values()))
    rho = dict(zip(tasks, results, strict=True))
    for (model, name, wording), value in rho.items():
        out[model][name]["rho_wc"][wording] = value.value
        if model != base_name:
            out[model][name]["gain_over_base"][wording] = ctl.paired_gain(
                rho[base_name, name, wording], value
            )
    return out


def _base_anchors_from_table(
    base_name: str,
    base_scores: Mapping[str, Any],
    table: Mapping[str, Any],
) -> rules_e.BaseAnchors:
    return rules_e.BaseAnchors(
        base_name=base_name,
        t2_correct=int(base_scores["t2"]["correct"]),
        in10k_pct=float(base_scores["imagenet_10k"]["top1"]),
        in50k_pct=float(base_scores["imagenet_50k"]["top1"]),
        flickr_pct=float(base_scores["flickr_1k"]["r1"]),
        pixmo_correct=int(
            table["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE]
        ),
        t4_correct=int(base_scores["t4"]["correct"]),
    )


def _seed_endpoints_from_table(
    arm_name: str,
    eval_scores: Mapping[str, Any],
    table: Mapping[str, Any],
) -> tuple[rules_e.SeedEndpoints, float | None]:
    if table["t2"]["items"] != rules_e.T2_ITEMS:
        raise ValueError(
            f"{arm_name}: {table['t2']['items']} T2 items, not "
            f"{rules_e.T2_ITEMS}"
        )
    if table["pixmo_count"]["items"] != rules_e.PIXMO_ITEMS:
        raise ValueError(
            f"{arm_name}: {table['pixmo_count']['items']} PixMo items, not "
            f"{rules_e.PIXMO_ITEMS}"
        )
    endpoints = rules_e.SeedEndpoints(
        t2_correct=int(eval_scores["t2"]["correct"]),
        t2_with_dev_offsets=int(table["t2"]["with_dev_offsets"]),
        t2_with_cv_offsets=int(table["t2"]["with_cv_offsets"]),
        pixmo_correct=int(
            table["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE]
        ),
        pixmo_with_cv_offsets=int(table["pixmo_count"]["with_cv_offsets"]),
        in10k_pct=float(eval_scores["imagenet_10k"]["top1"]),
        flickr_pct=float(eval_scores["flickr_1k"]["r1"]),
    )
    in50k_rec = eval_scores.get("imagenet_50k")
    in50k_pct = float(in50k_rec["top1"]) if in50k_rec is not None else None
    return endpoints, in50k_pct


def run_summary(
    *,
    out_dir: pathlib.Path = STAGE7E_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    replicates: int = ps.BOOTSTRAP,
    workers: int = 1,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Writes Stage 7E `controls.json` and `decision.json` on CPU.

    Args:
        out_dir: Stage 7E results directory.
        stage7c_dir: Stage 7C results directory holding `pixmo-overlap.json`.
        manifests_dir: Phase 4 manifest directory.
        phase4_data_dir: Phase 4 image store (no images decoded).
        replicates: Image-bootstrap replicates.
        workers: Worker processes for ranking bootstrap.
        cv_folds: Stratified CV folds for out-of-fold number-offset control.

    Returns:
        Decision dictionary written to `decision.json`.

    Raises:
        FileNotFoundError: No scored Stage 7E models or overlap record missing.
    """
    removed = frozenset(
        run7c._read_json(stage7c_dir / run7c.OVERLAP_FILE)[
            "removed_image_sha256"
        ]
    )
    present = [
        name
        for name in ALL_MODELS
        if (out_dir / "controls" / f"{name}.json").is_file()
    ]
    if not present:
        raise FileNotFoundError(f"no Stage 7E controls found in {out_dir}")

    records = {
        name: run7c._read_json(out_dir / "controls" / f"{name}.json")
        for name in present
    }
    arrays = {
        name: run7c._read_arrays(out_dir / "scores" / f"{name}.npz")
        for name in present
    }
    scales = {name: float(records[name]["logit_scale"]) for name in present}
    ranking = run7c.ranking_sets(manifests_dir, phase4_data_dir)

    ranking_by_model: dict[str, dict[str, Any]] = {}
    for base_name in SUPPORTED_BASES:
        group_models = [m for m in present if _model_base_name(m) == base_name]
        if base_name in group_models:
            ranking_by_model.update(
                _ranking_controls_for_base(
                    base_name,
                    group_models,
                    arrays,
                    scales,
                    ranking,
                    replicates=replicates,
                    workers=workers,
                )
            )

    table: dict[str, dict[str, Any]] = {}
    for name in present:
        entry: dict[str, Any] = {
            "base_name": records[name]["base_name"],
            "adapter": records[name]["adapter"],
            "image_blind": records[name]["image_blind"],
            **counting_controls_7e(
                arrays[name], scales[name], removed, cv_folds=cv_folds
            ),
        }
        if name in ranking_by_model:
            entry["ranking"] = ranking_by_model[name]
        table[name] = entry

    run7c._write_json(
        out_dir / CONTROLS_FILE,
        {"post_hoc": True, "replicates": replicates, "models": table},
    )

    bases: dict[str, rules_e.BaseAnchors | None] = {}
    for base_name in SUPPORTED_BASES:
        base_file = out_dir / "base" / f"{base_name}.json"
        if base_name in present and base_file.is_file():
            bases[base_name] = _base_anchors_from_table(
                base_name,
                run7c._read_json(base_file)["scores"],
                table[base_name],
            )
        else:
            bases[base_name] = None

    endpoints_by_arm: dict[str, rules_e.SeedEndpoints] = {}
    in50k_by_arm: dict[str, float | None] = {}
    for arm in lora7e.STAGE7E_ARMS:
        name = arm.run_name
        eval_file = out_dir / "arms" / name / "eval_merged.json"
        if name in present and eval_file.is_file():
            ep, in50k = _seed_endpoints_from_table(
                name,
                run7c._read_json(eval_file)["scores"],
                table[name],
            )
            endpoints_by_arm[name] = ep
            in50k_by_arm[name] = in50k

    l14_base = bases[rules_e.L14_OPENAI]
    dfn_base = bases[rules_e.DFN_L14]
    l14_core = tuple(f"p7e-l14-core-seed{s}" for s in rules_e.SEEDS)
    l14_nat = tuple(f"p7e-l14-nat-seed{s}" for s in rules_e.SEEDS)
    l14_norep = tuple(f"p7e-l14-norep-seed{s}" for s in rules_e.SEEDS)
    dfn_core = tuple(f"p7e-dfn-core-seed{s}" for s in rules_e.SEEDS)

    seed1_gate: dict[str, Any] | None = None
    if (
        l14_base is not None
        and l14_core[0] in endpoints_by_arm
        and in50k_by_arm.get(l14_core[0]) is not None
    ):
        seed1_gate = rules_e.check_seed1_gate(
            endpoints_by_arm[l14_core[0]],
            base=l14_base,
            seed1_in50k_pct=cast(float, in50k_by_arm[l14_core[0]]),
        )

    balance_ablation: dict[str, Any] | None = None
    if l14_base is not None and all(
        a in endpoints_by_arm for a in (*l14_core, *l14_nat)
    ):
        balance_ablation = rules_e.decide_balance_ablation(
            [endpoints_by_arm[a] for a in l14_core],
            [endpoints_by_arm[a] for a in l14_nat],
            base=l14_base,
        )

    replay_ablation: dict[str, Any] | None = None
    if l14_base is not None and all(
        a in endpoints_by_arm for a in (*l14_core, *l14_norep)
    ):
        replay_ablation = rules_e.decide_replay_ablation(
            [endpoints_by_arm[a] for a in l14_core],
            [endpoints_by_arm[a] for a in l14_norep],
            base=l14_base,
            core_seed1_in50k_pct=in50k_by_arm.get(l14_core[0]),
            norep_seed1_in50k_pct=in50k_by_arm.get(l14_norep[0]),
        )

    decision = {
        "post_hoc": True,
        "rules": "src/clipfam/analysis/phase7e_decision.py",
        "rules_commit": RULES_COMMIT,
        "present_models": present,
        "seed1_gate": seed1_gate,
        "l14_openai": _decide_backbone_group(
            base_name=rules_e.L14_OPENAI,
            core_arms=l14_core,
            base_anchors=l14_base,
            endpoints_by_arm=endpoints_by_arm,
            in50k_by_arm=in50k_by_arm,
            table=table,
            comparator_t2=rules_e.VISMIN_L14_T2_CORRECT,
        ),
        "l14_openai_balance": balance_ablation,
        "l14_openai_replay": replay_ablation,
        "dfn_l14": _decide_backbone_group(
            base_name=rules_e.DFN_L14,
            core_arms=dfn_core,
            base_anchors=dfn_base,
            endpoints_by_arm=endpoints_by_arm,
            in50k_by_arm=in50k_by_arm,
            table=table,
            comparator_t2=None,
        ),
    }
    run7c._write_json(out_dir / DECISION_FILE, decision)
    return decision


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for `python -m clipfam.phase7e_run`."""
    parser = argparse.ArgumentParser(description="Phase 7 Stage 7E runner.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "base-eval",
            "train-arm",
            "eval-arm",
            "controls",
            "gate",
            "summary",
        ),
    )
    parser.add_argument("--base", choices=SUPPORTED_BASES, default=None)
    parser.add_argument(
        "--arm", choices=tuple(lora7e.ARMS_BY_NAME), default=None
    )
    parser.add_argument("--model", choices=ALL_MODELS, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--full-in50k", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Stage 7E stages."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    stage = str(args.stage)
    if stage == "base-eval":
        if not args.base:
            parser.error("--base is required for --stage base-eval")
        run_base_eval(
            args.base,
            device=args.device,
            batch_size=args.batch_size,
        )
    elif stage == "train-arm":
        if not args.arm:
            parser.error("--arm is required for --stage train-arm")
        run_train_arm(
            args.arm, device=args.device, eval_batch_size=args.batch_size
        )
    elif stage == "eval-arm":
        if not args.arm:
            parser.error("--arm is required for --stage eval-arm")
        run_eval_arm(
            args.arm,
            device=args.device,
            batch_size=args.batch_size,
            full_in50k=True if args.full_in50k else None,
        )
    elif stage == "controls":
        if not args.model:
            parser.error("--model is required for --stage controls")
        run_controls(args.model, device=args.device, batch_size=args.batch_size)
    elif stage == "gate":
        print("GATE", json.dumps(run_gate()))
    else:
        run_summary(workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
