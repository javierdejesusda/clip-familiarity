"""Native `open_clip.CLIP` ViT-L/14 LoRA adapters, registry, and trainer.

Implements Stage 7E without modifying any Phase 1 to 6 module:
  - Attaches zero-init LoRA (`phase6_casp.CaspLoraDelta`) directly to native
    `open_clip.CLIP` residual blocks (`visual.transformer.resblocks` and
    root `transformer.resblocks`), using `attn.in_proj_weight` (`parts=3`),
    `attn.out_proj.weight`, `mlp.c_fc.weight`, and `mlp.c_proj.weight` on
    both towers (no `visual.trunk`, no `attn_pool`, no `text` submodule).
  - Pre-registers all 12 Stage 7E arms across `l14-openai` (`core`, `nat`,
    `norep`, 3 seeds each) and `dfn-l14-dfn2b` (`core`, 3 seeds).
  - Implements exact full-batch gradient-cached standard LoRA using
    `model.encode_image` and `model.encode_text`, skipping replay passes when
    `lambda_rep == 0.0`.
  - Saves unscaled inference adapters at both step 200 and step 400 alongside
    the Dev-selected WiSE-FT adapter (`selected_inference.pt`).
"""

import collections
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import pathlib
import time
from types import MappingProxyType
from typing import Any
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils import parametrize

from clipfam import countbench
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_train as p5_train
from clipfam import phase6_casp as casp
from clipfam import phase6_data as data6
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_casp as casp7
from clipfam.analysis import phase7e_decision as rules_e

_LOG = logging.getLogger(__name__)

RECIPE_STEPS = 400
"""Training steps of the recipe; also spaces the replay parts of the seeds."""
SAMPLING_BALANCED = "balanced"
SAMPLING_NATURAL = "natural"
_CANDIDATES = 9
_NO_COMP_SOURCES: Mapping[str, float] = MappingProxyType(
    {"coco_grounded": 0.4375, "natural": 0.5625, "composite": 0.0}
)
_RESBLOCK_TARGETS: tuple[tuple[str, str, int], ...] = (
    ("attn", "in_proj_weight", 3),
    ("attn.out_proj", "weight", 1),
    ("mlp.c_fc", "weight", 1),
    ("mlp.c_proj", "weight", 1),
)
VISION_BLOCKS_PATH = "visual.transformer.resblocks"
TEXT_BLOCKS_PATH = "transformer.resblocks"
SUPPORTED_BASES: tuple[str, ...] = (rules_e.L14_OPENAI, rules_e.DFN_L14)


@dataclasses.dataclass(frozen=True)
class Stage7EArmSpec:
    """Pre-registered configuration for one Stage 7E ViT-L/14 arm.

    Attributes:
        run_name: Unique arm identifier.
        base_name: Native CLIP base key in `phase5_registry.ENCODERS`.
        arm_family: One of `core`, `nat`, or `norep`.
        seed: Deterministic training seed (1, 2, or 3).
        count_sampling: `balanced` or `natural`.
        lambda_rep: Weight of the symmetric InfoNCE CC3M replay loss (`0.0`
            for `norep`).
        lambda_count: Weight of the counting loss (`0.0` for `reponly`).
        steps: Optimizer steps to execute.
        lr_schedule_steps: Total cosine decay horizon (matches Stage 7C).
        eval_every: Dev Suite evaluation interval in steps.
        save_every: Checkpoint and unscaled adapter save interval in steps.
        per_count: Slots per count (36 count slots per batch).
        replay_batch: CC3M replay pairs per step when `lambda_rep > 0`.
        micro_count: Count items per gradient-cache micro-batch.
        micro_replay: Replay pairs per gradient-cache micro-batch.
        rank: LoRA rank.
        alpha: LoRA alpha.
        adapt_text: Whether to attach LoRA to `transformer.resblocks`.
        adapt_vision: Whether the image adapters are trained.
        lr_lora: Peak AdamW learning rate for LoRA parameters.
        weight_decay: AdamW weight decay on 2D+ parameters.
        warmup_steps: Linear LR warmup steps.
        grad_clip: Global gradient norm clip.
        source_weights: Sampling share across count training sources.
        max_ret_drop: Dev `D_ret` R@1 drop cap for WiSE-FT selection.
        alpha_vis_grid: Vision WiSE-FT grid.
        alpha_text_grid: Text WiSE-FT grid.
        grad_checkpointing: Whether to enable activation checkpointing.
        seeded_replay: Whether seeds read disjoint replay offsets.
        full_imagenet_50k: Whether evaluation runs full 50k ImageNet-1k.
    """

    run_name: str
    base_name: str
    arm_family: str
    seed: int
    count_sampling: str = SAMPLING_BALANCED
    lambda_rep: float = 1.0
    lambda_count: float = 1.0
    steps: int = RECIPE_STEPS
    lr_schedule_steps: int = 1200
    eval_every: int = 200
    save_every: int = 200
    per_count: int = 4
    replay_batch: int = 128
    micro_count: int = 9
    micro_replay: int = 32
    rank: int = casp.DEFAULT_RANK
    alpha: float = casp.DEFAULT_ALPHA
    adapt_text: bool = True
    adapt_vision: bool = True
    lr_lora: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    source_weights: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: dict(_NO_COMP_SOURCES)
    )
    max_ret_drop: float = 1.0
    alpha_vis_grid: tuple[float, ...] = casp7.PHASE7_ALPHA_VIS_GRID
    alpha_text_grid: tuple[float, ...] = casp7.PHASE7_ALPHA_TEXT_GRID
    grad_checkpointing: bool = True
    seeded_replay: bool = True
    full_imagenet_50k: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable configuration dictionary."""
        raw = dataclasses.asdict(self)
        raw["source_weights"] = dict(self.source_weights)
        raw["alpha_vis_grid"] = list(self.alpha_vis_grid)
        raw["alpha_text_grid"] = list(self.alpha_text_grid)
        return raw


STAGE7E_ARMS: tuple[Stage7EArmSpec, ...] = (
    *(
        Stage7EArmSpec(
            run_name=f"p7e-l14-core-seed{seed}",
            base_name=rules_e.L14_OPENAI,
            arm_family="core",
            seed=seed,
            full_imagenet_50k=seed == 1,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7e-l14-nat-seed{seed}",
            base_name=rules_e.L14_OPENAI,
            arm_family="nat",
            seed=seed,
            count_sampling=SAMPLING_NATURAL,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7e-l14-norep-seed{seed}",
            base_name=rules_e.L14_OPENAI,
            arm_family="norep",
            seed=seed,
            lambda_rep=0.0,
            full_imagenet_50k=seed == 1,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7e-dfn-core-seed{seed}",
            base_name=rules_e.DFN_L14,
            arm_family="core",
            seed=seed,
            full_imagenet_50k=seed == 1,
        )
        for seed in rules_e.SEEDS
    ),
)
"""All 12 pre-registered Stage 7E ViT-L/14 training arms."""

STAGE7F_ARMS: tuple[Stage7EArmSpec, ...] = (
    *(
        Stage7EArmSpec(
            run_name=f"p7f-dfn-reponly-seed{seed}",
            base_name=rules_e.DFN_L14,
            arm_family="reponly",
            seed=seed,
            lambda_count=0.0,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7f-dfn-norep-seed{seed}",
            base_name=rules_e.DFN_L14,
            arm_family="norep",
            seed=seed,
            lambda_rep=0.0,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7f-l14-long-seed{seed}",
            base_name=rules_e.L14_OPENAI,
            arm_family="long",
            seed=seed,
            steps=1200,
        )
        for seed in rules_e.SEEDS
    ),
    *(
        Stage7EArmSpec(
            run_name=f"p7f-l14-text-seed{seed}",
            base_name=rules_e.L14_OPENAI,
            arm_family="text",
            seed=seed,
            adapt_vision=False,
            alpha_vis_grid=(0.0,),
        )
        for seed in rules_e.SEEDS
    ),
)
"""Post hoc Stage 7F arms: one change each from the recipe of Stage 7E."""

ARMS_BY_NAME: MappingProxyType[str, Stage7EArmSpec] = MappingProxyType(
    {arm.run_name: arm for arm in (*STAGE7E_ARMS, *STAGE7F_ARMS)}
)


@dataclasses.dataclass(frozen=True)
class NativeClipLoraHandle:
    """Metadata for LoRA adapters attached to a native `open_clip.CLIP` model.

    Attributes:
        rank: LoRA rank.
        alpha: LoRA alpha.
        adapt_text: Whether text blocks carry adapters.
        vision_blocks: Number of adapted vision residual blocks.
        text_blocks: Number of adapted text residual blocks.
        lora_towers: Map from parametrized delta module name to `vision` or
            `text`.
    """

    rank: int
    alpha: float
    adapt_text: bool
    vision_blocks: int
    text_blocks: int
    lora_towers: dict[str, str]


@dataclasses.dataclass(frozen=True)
class NativeClipBatch:
    """One full optimizer step batch for Stage 7E standard LoRA.

    Attributes:
        count_images: Count-item images, shape `(B_c, 3, H, W)`.
        count_tokens: 9 candidate caption token rows per item, `(B_c, 9, L)`.
        count_target: Index of true count caption per item, `(B_c,)`.
        replay_images: Replay images `(B_r, 3, H, W)` (empty when no replay).
        replay_tokens: Replay caption tokens `(B_r, L)` (empty when no replay).
    """

    count_images: torch.Tensor
    count_tokens: torch.Tensor
    count_target: torch.Tensor
    replay_images: torch.Tensor
    replay_tokens: torch.Tensor

    def to(self, device: torch.device) -> "NativeClipBatch":
        """Moves every tensor to `device`."""
        return NativeClipBatch(
            count_images=self.count_images.to(device),
            count_tokens=self.count_tokens.to(device),
            count_target=self.count_target.to(device),
            replay_images=self.replay_images.to(device),
            replay_tokens=self.replay_tokens.to(device),
        )


def _deltas(model: nn.Module) -> Iterator[tuple[str, casp.CaspLoraDelta]]:
    for name, module in model.named_modules():
        if isinstance(module, casp.CaspLoraDelta):
            yield name, module


def apply_native_clip_lora(
    model: nn.Module,
    *,
    rank: int = casp.DEFAULT_RANK,
    alpha: float = casp.DEFAULT_ALPHA,
    adapt_text: bool = True,
    adapt_vision: bool = True,
    seed: int = 0,
) -> NativeClipLoraHandle:
    """Freezes a native `open_clip.CLIP` model and attaches LoRA to blocks.

    Args:
        model: Native `open_clip.CLIP` with `visual.transformer.resblocks` and
            root `transformer.resblocks`.
        rank: LoRA rank.
        alpha: LoRA alpha.
        adapt_text: Whether to adapt `transformer.resblocks`.
        adapt_vision: Whether the image adapters are trainable. They are
            attached either way, so saved states always have both towers.
        seed: CPU RNG seed for Kaiming initialization of A matrices.

    Returns:
        `NativeClipLoraHandle` recording adapted block counts and tower map.

    Raises:
        ValueError: The model already carries LoRA adapters, or a required
            residual block list is empty.
    """
    if next(_deltas(model), None) is not None:
        raise ValueError("Model already carries LoRA adapters")
    model.requires_grad_(False)

    vision_blocks: Any = model.get_submodule(VISION_BLOCKS_PATH)
    vision_list = list(vision_blocks)
    if not vision_list:
        raise ValueError(f"{VISION_BLOCKS_PATH} has no blocks")
    for block in vision_list:
        for path, attr, parts in _RESBLOCK_TARGETS:
            mod = block.get_submodule(path)
            weight = getattr(mod, attr)
            parametrize.register_parametrization(
                mod,
                attr,
                casp.CaspLoraDelta(weight, parts, rank=rank, alpha=alpha),
            )

    text_count = 0
    if adapt_text:
        text_blocks: Any = model.get_submodule(TEXT_BLOCKS_PATH)
        text_list = list(text_blocks)
        if not text_list:
            raise ValueError(f"{TEXT_BLOCKS_PATH} has no blocks")
        for block in text_list:
            for path, attr, parts in _RESBLOCK_TARGETS:
                mod = block.get_submodule(path)
                weight = getattr(mod, attr)
                parametrize.register_parametrization(
                    mod,
                    attr,
                    casp.CaspLoraDelta(weight, parts, rank=rank, alpha=alpha),
                )
        text_count = len(text_list)

    gen = torch.Generator().manual_seed(seed)
    lora_towers: dict[str, str] = {}
    for name, delta in _deltas(model):
        delta.reset(gen)
        lora_towers[name] = "vision" if name.startswith("visual.") else "text"
        if lora_towers[name] == "vision":
            delta.requires_grad_(adapt_vision)

    return NativeClipLoraHandle(
        rank=rank,
        alpha=alpha,
        adapt_text=adapt_text,
        vision_blocks=len(vision_list),
        text_blocks=text_count,
        lora_towers=lora_towers,
    )


def has_text_lora(checkpoint: Mapping[str, Any]) -> bool:
    """Determines whether a saved adapter checkpoint contains text LoRA.

    Checks `meta["adapt_text"]` first and falls back to inspecting LoRA state
    keys for either `"transformer."` (native CLIP) or `"text."` (SigLIP).

    Args:
        checkpoint: Loaded inference checkpoint dictionary.

    Returns:
        True iff the checkpoint includes text-tower LoRA adapters.
    """
    meta = checkpoint.get("meta")
    if isinstance(meta, Mapping) and "adapt_text" in meta:
        val = meta["adapt_text"]
        if isinstance(val, torch.Tensor):
            return bool(val.item())
        return bool(val)
    lora_state = checkpoint.get("lora", {})
    return any(str(k).startswith(("text.", "transformer.")) for k in lora_state)


def native_clip_state_dict(
    model: nn.Module, handle: NativeClipLoraHandle
) -> dict[str, dict[str, torch.Tensor]]:
    """Extracts detached CPU copies of native CLIP LoRA parameters.

    Args:
        model: Native CLIP model with LoRA attached.
        handle: `NativeClipLoraHandle` from `apply_native_clip_lora`.

    Returns:
        Dictionary with `lora` tensor map and `meta` scalar tensors.
    """
    return {
        "lora": {
            f"{name}.{key}": val.detach().cpu().clone()
            for name, delta in _deltas(model)
            for key, val in delta.state_dict().items()
        },
        "meta": {
            "rank": torch.tensor(handle.rank, dtype=torch.int64),
            "alpha": torch.tensor(handle.alpha, dtype=torch.float32),
            "adapt_text": torch.tensor(handle.adapt_text, dtype=torch.bool),
        },
    }


def apply_native_wise_ft(
    model: nn.Module,
    handle: NativeClipLoraHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    alpha_vis: float,
    alpha_text: float,
) -> None:
    """Loads saved LoRA weights and applies decoupled `(alpha_vis, alpha_text)`.

    Args:
        model: Native CLIP model with LoRA attached.
        handle: `NativeClipLoraHandle` returned by `apply_native_clip_lora`.
        state: Saved adapter state containing `"lora"`.
        alpha_vis: Vision LoRA interpolation scale.
        alpha_text: Text LoRA interpolation scale.

    Raises:
        ValueError: Saved LoRA keys do not exactly match the model's deltas.
    """
    lora_state = state["lora"]
    expected = {
        f"{name}.{key}"
        for name, delta in _deltas(model)
        for key, _ in delta.named_parameters()
    }
    if set(lora_state.keys()) != expected:
        raise ValueError(
            "Saved LoRA keys do not match attached native CLIP adapters"
        )
    with torch.no_grad():
        for name, delta in _deltas(model):
            for key, param in delta.named_parameters():
                param.copy_(
                    lora_state[f"{name}.{key}"].to(
                        device=param.device, dtype=param.dtype
                    )
                )
            tower = handle.lora_towers[name]
            delta.wise_scale = (
                float(alpha_vis) if tower == "vision" else float(alpha_text)
            )


def merge_native_clip_lora(
    model: nn.Module,
    handle: NativeClipLoraHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    alpha_vis: float,
    alpha_text: float,
) -> int:
    """Folds WiSE-FT-scaled LoRA deltas physically into base CLIP weights.

    Args:
        model: Native CLIP model with LoRA attached.
        handle: `NativeClipLoraHandle` returned by `apply_native_clip_lora`.
        state: Saved adapter state containing `"lora"`.
        alpha_vis: Vision LoRA scale.
        alpha_text: Text LoRA scale.

    Returns:
        Number of `CaspLoraDelta` parametrizations physically removed.
    """
    apply_native_wise_ft(
        model, handle, state, alpha_vis=alpha_vis, alpha_text=alpha_text
    )
    removed = 0
    for module in list(model.modules()):
        if not parametrize.is_parametrized(module):
            continue
        p_dict: Any = getattr(module, "parametrizations", None)
        if p_dict is None:
            continue
        for attr in list(p_dict.keys()):
            p_list = p_dict[attr]
            if any(isinstance(p, casp.CaspLoraDelta) for p in p_list):
                parametrize.remove_parametrizations(
                    module, attr, leave_parametrized=True
                )
                removed += 1
    return removed


def count_native_clip_parameters(
    model: nn.Module, handle: NativeClipLoraHandle
) -> dict[str, int]:
    """Counts base and LoRA parameters of a native `open_clip.CLIP` model.

    Args:
        model: Native CLIP model with LoRA attached (before merging).
        handle: `NativeClipLoraHandle` attached to `model`.

    Returns:
        Exact integer parameter counts by component.
    """
    vision_lora = 0
    text_lora = 0
    lora_param_ids: set[int] = set()
    for name, module in model.named_modules():
        if isinstance(module, casp.CaspLoraDelta):
            n_params = sum(p.numel() for p in module.parameters())
            for p in module.parameters():
                lora_param_ids.add(id(p))
            if handle.lora_towers.get(name) == "vision":
                vision_lora += n_params
            else:
                text_lora += n_params

    total_with_lora = sum(p.numel() for p in model.parameters())
    base_total = total_with_lora - (vision_lora + text_lora)
    vision_base = sum(
        p.numel()
        for p in model.get_submodule("visual").parameters()
        if id(p) not in lora_param_ids
    )
    text_base = base_total - vision_base
    return {
        "base_total": base_total,
        "vision_base": vision_base,
        "text_base": text_base,
        "vision_lora": vision_lora,
        "text_lora": text_lora,
        "trainable_total": vision_lora + text_lora,
        "merged_inference_total": base_total,
    }


def _has_trainable(model: nn.Module, tower: str) -> bool:
    return any(p.requires_grad for p in model.get_submodule(tower).parameters())


def native_std_lora_full_backward(
    model: nn.Module,
    batch: NativeClipBatch,
    *,
    lambda_rep: float = 1.0,
    lambda_count: float = 1.0,
) -> casp.CaspLossParts:
    """Reference single-pass standard LoRA backward for native CLIP.

    Args:
        model: LoRA-parametrized native `open_clip.CLIP` model.
        batch: Full batch of count items and optional replay pairs.
        lambda_rep: Weight of the CC3M InfoNCE replay loss.
        lambda_count: Weight of the counting loss.

    Returns:
        Detached loss breakdown matching `native_std_lora_gradient_cache`.
    """
    scale, _ = p5_train.frozen_logits(model)
    handle: Any = model
    count_im: torch.Tensor = handle.encode_image(batch.count_images)
    count_tx = casp._encode_unique_texts(model, batch.count_tokens)
    logits = casp._count_logits(count_im, count_tx, scale)
    l_ce = functional.cross_entropy(logits, batch.count_target)

    zero = l_ce.new_zeros(())
    if lambda_rep > 0.0:
        rep_im: torch.Tensor = handle.encode_image(batch.replay_images)
        rep_tx: torch.Tensor = handle.encode_text(batch.replay_tokens)
        l_rep = p5_train.contrastive_loss(
            rep_im.float(),
            rep_tx.float(),
            scale.float(),
            None,
            p5_reg.INFONCE,
        )
        total = float(lambda_count) * l_ce + float(lambda_rep) * l_rep
    else:
        l_rep = zero
        total = float(lambda_count) * l_ce

    torch.autograd.backward(total)
    return casp.CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=zero,
        spatial=zero,
        anchor=zero,
        distill=l_rep.detach(),
        total=total.detach(),
    )


def native_std_lora_gradient_cache_backward(
    model: nn.Module,
    batch: NativeClipBatch,
    *,
    lambda_rep: float = 1.0,
    lambda_count: float = 1.0,
    settings: casp.CaspTrainSettings,
) -> casp.CaspLossParts:
    """Exact full-batch gradient-cached backward for native CLIP LoRA.

    Uses `model.encode_image` and checks text trainability on `transformer`
    (never `visual.trunk` or `text`). Skips replay passes when
    `lambda_rep == 0.0`.

    Args:
        model: LoRA-parametrized native `open_clip.CLIP` model.
        batch: Full batch of count items and optional replay pairs.
        lambda_rep: Weight of the CC3M InfoNCE replay loss.
        lambda_count: Weight of the counting loss.
        settings: Micro-batch sizes and device.

    Returns:
        Detached loss breakdown equal to `native_std_lora_full_backward`.
    """
    dev = settings.device
    scale, _ = p5_train.frozen_logits(model)
    n_count = batch.count_images.shape[0]
    c_slices = [
        slice(i, min(i + settings.micro_count, n_count))
        for i in range(0, n_count, settings.micro_count)
    ]
    use_replay = lambda_rep > 0.0
    r_slices = (
        [
            slice(
                i,
                min(i + settings.micro_replay, batch.replay_images.shape[0]),
            )
            for i in range(
                0, batch.replay_images.shape[0], settings.micro_replay
            )
        ]
        if use_replay
        else []
    )

    c_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    c_im_list: list[torch.Tensor] = []
    c_tx_list: list[torch.Tensor] = []
    r_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    r_im_list: list[torch.Tensor] = []
    r_tx_list: list[torch.Tensor] = []
    handle: Any = model

    with torch.no_grad(), parametrize.cached(), casp._autocast(dev):
        for sl in c_slices:
            c_states.append(p5_train.rng_state(dev))
            c_im_list.append(handle.encode_image(batch.count_images[sl]))
            c_tx_list.append(
                casp._encode_unique_texts(model, batch.count_tokens[sl])
            )
        for sl in r_slices:
            r_states.append(p5_train.rng_state(dev))
            r_im_list.append(handle.encode_image(batch.replay_images[sl]))
            r_tx_list.append(handle.encode_text(batch.replay_tokens[sl]))
    after = p5_train.rng_state(dev)

    c_im_leaves = [t.detach().float().requires_grad_(True) for t in c_im_list]
    c_tx_leaves = [t.detach().float().requires_grad_(True) for t in c_tx_list]
    r_im_leaves = [t.detach().float().requires_grad_(True) for t in r_im_list]
    r_tx_leaves = [t.detach().float().requires_grad_(True) for t in r_tx_list]

    logits = casp._count_logits(
        torch.cat(c_im_leaves), torch.cat(c_tx_leaves), scale
    )
    l_ce = functional.cross_entropy(logits, batch.count_target)
    zero = l_ce.new_zeros(())
    if use_replay:
        l_rep = p5_train.contrastive_loss(
            torch.cat(r_im_leaves),
            torch.cat(r_tx_leaves),
            scale.float(),
            None,
            p5_reg.INFONCE,
        )
        total = float(lambda_count) * l_ce + float(lambda_rep) * l_rep
    else:
        l_rep = zero
        total = float(lambda_count) * l_ce

    all_leaves = [*c_im_leaves, *c_tx_leaves, *r_im_leaves, *r_tx_leaves]
    all_grads = list(torch.autograd.grad(total, all_leaves, allow_unused=True))
    nc = len(c_slices)
    nr = len(r_slices)
    c_im_grads = all_grads[0:nc]
    c_tx_grads = all_grads[nc : 2 * nc]
    r_im_grads = all_grads[2 * nc : 2 * nc + nr]
    r_tx_grads = all_grads[2 * nc + nr :]

    text_trainable = _has_trainable(model, "transformer")
    vision_trainable = _has_trainable(model, "visual")

    count_pass = zip(c_slices, c_states, c_im_grads, c_tx_grads, strict=True)
    for sl, state, g_im, g_tx in count_pass if lambda_count > 0.0 else ():
        p5_train.set_rng_state(dev, state)
        with casp._autocast(dev):
            tensors: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            if vision_trainable and g_im is not None:
                im_emb = handle.encode_image(batch.count_images[sl])
                if im_emb.requires_grad:
                    tensors.append(im_emb)
                    grads.append(g_im.to(im_emb.dtype))
            if text_trainable and g_tx is not None:
                tx_emb = casp._encode_unique_texts(
                    model, batch.count_tokens[sl]
                )
                if tx_emb.requires_grad:
                    tensors.append(tx_emb)
                    grads.append(g_tx.to(tx_emb.dtype))
        if tensors:
            torch.autograd.backward(tensors, grads)

    for sl, state, g_im, g_tx in zip(
        r_slices, r_states, r_im_grads, r_tx_grads, strict=True
    ):
        p5_train.set_rng_state(dev, state)
        with casp._autocast(dev):
            tensors = []
            grads = []
            if vision_trainable and g_im is not None:
                im_emb = handle.encode_image(batch.replay_images[sl])
                if im_emb.requires_grad:
                    tensors.append(im_emb)
                    grads.append(g_im.to(im_emb.dtype))
            if text_trainable and g_tx is not None:
                tx_emb = handle.encode_text(batch.replay_tokens[sl])
                if tx_emb.requires_grad:
                    tensors.append(tx_emb)
                    grads.append(g_tx.to(tx_emb.dtype))
        if tensors:
            torch.autograd.backward(tensors, grads)

    p5_train.set_rng_state(dev, after)
    return casp.CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=zero,
        spatial=zero,
        anchor=zero,
        distill=l_rep.detach(),
        total=total.detach(),
    )


class CountSampler(Protocol):
    """Draws the count items of one training step."""

    def draw(self) -> tuple[data6.SampledSlot, ...]:
        """Returns the slots of the next batch."""


class NaturalCountSampler:
    """Draws count batches following each training source's natural frequency.

    Each slot picks a source according to `source_weights` and then samples one
    item uniformly from all items of that source, preserving its empirical
    count distribution.
    """

    def __init__(
        self,
        pools: Mapping[str, Mapping[int, Sequence[str]]],
        *,
        source_weights: Mapping[str, float],
        slots: int,
        seed: int,
    ) -> None:
        """Initializes the natural-count sampler.

        Args:
            pools: Item IDs per source and count.
            source_weights: Sampling weight per source (non-positive omitted).
            slots: Count items drawn per step.
            seed: RNG seed.

        Raises:
            ValueError: A weighted source contains no items.
        """
        self._sources = tuple(
            name for name in pools if source_weights.get(name, 0.0) > 0.0
        )
        self._items = [
            [(n, item) for n, items in pools[name].items() for item in items]
            for name in self._sources
        ]
        for name, items in zip(self._sources, self._items, strict=True):
            if not items:
                raise ValueError(f"count source {name} has no items")
        weights = np.array(
            [source_weights[name] for name in self._sources], dtype=np.float64
        )
        self._share = weights / weights.sum()
        self._slots = slots
        self._rng = np.random.default_rng(seed)

    def draw(self) -> tuple[data6.SampledSlot, ...]:
        """Returns the slots of the next batch."""
        batch: list[data6.SampledSlot] = []
        for index in self._rng.choice(
            len(self._sources), size=self._slots, p=self._share
        ):
            items = self._items[int(index)]
            count, item_id = items[int(self._rng.integers(len(items)))]
            batch.append(
                data6.SampledSlot(self._sources[int(index)], count, item_id)
            )
        return tuple(batch)


def count_sampler(
    arm: Stage7EArmSpec, pools: Mapping[str, Mapping[int, Sequence[str]]]
) -> CountSampler:
    """Returns the count sampler matching `arm.count_sampling`.

    Args:
        arm: Stage 7E arm specification.
        pools: Item IDs per source and count.

    Returns:
        `UniformCountSampler` for balanced arms or `NaturalCountSampler` for
        natural-count arms.

    Raises:
        ValueError: Unknown `count_sampling` value.
    """
    if arm.count_sampling == SAMPLING_BALANCED:
        return data6.UniformCountSampler(
            pools,
            source_weights=dict(arm.source_weights),
            per_count=arm.per_count,
            seed=arm.seed,
        )
    if arm.count_sampling == SAMPLING_NATURAL:
        return NaturalCountSampler(
            pools,
            source_weights=arm.source_weights,
            slots=_CANDIDATES * arm.per_count,
            seed=arm.seed,
        )
    raise ValueError(f"unknown count sampling {arm.count_sampling!r}")


def _per_count(counts: Mapping[int, int]) -> dict[str, int]:
    return {str(n): counts.get(n, 0) for n in countbench.COUNTBENCH_COUNTS}


def sampling_record(
    arm: Stage7EArmSpec,
    pools: Mapping[str, Mapping[int, Sequence[str]]],
    schedule: Sequence[Sequence[data6.SampledSlot]],
) -> dict[str, Any]:
    """Summarizes pool sizes and realized per-count slot draws of an arm.

    Args:
        arm: Stage 7E arm specification.
        pools: Item IDs per source and count.
        schedule: Precomputed slots for every training step.

    Returns:
        JSON-serializable record of pool counts and drawn slot counts.
    """
    slots = [slot for batch in schedule for slot in batch]
    sources = [
        name for name in pools if arm.source_weights.get(name, 0.0) > 0.0
    ]
    return {
        "run_name": arm.run_name,
        "count_sampling": arm.count_sampling,
        "source_weights": dict(arm.source_weights),
        "seed": arm.seed,
        "steps": len(schedule),
        "slots": len(slots),
        "pool_items": {
            name: _per_count({n: len(ids) for n, ids in pools[name].items()})
            for name in sources
        },
        "slots_by_source": {
            name: _per_count(
                collections.Counter(
                    slot.count for slot in slots if slot.source == name
                )
            )
            for name in sources
        },
        "slots_total": _per_count(
            collections.Counter(slot.count for slot in slots)
        ),
    }


def replay_start(arm: Stage7EArmSpec, step: int, n_replay: int) -> int:
    """Returns the first CC3M replay index for `step`.

    The offset of a seed does not depend on `arm.steps`, so a longer run reads
    the pairs of the recipe first and then the ones that follow.
    """
    offset = (
        arm.seed * RECIPE_STEPS * arm.replay_batch if arm.seeded_replay else 0
    )
    return (offset + step * arm.replay_batch) % n_replay


def build_stage7e_optimizer(
    model: nn.Module, arm: Stage7EArmSpec
) -> torch.optim.AdamW:
    """Builds AdamW for LoRA parameters matching Stage 7C decay split."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append(
            {
                "params": decay,
                "lr": arm.lr_lora,
                "base_lr": arm.lr_lora,
                "weight_decay": arm.weight_decay,
            }
        )
    if no_decay:
        groups.append(
            {
                "params": no_decay,
                "lr": arm.lr_lora,
                "base_lr": arm.lr_lora,
                "weight_decay": 0.0,
            }
        )
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)


def run_native_wise_ft_sweep(
    *,
    model: nn.Module,
    handle: NativeClipLoraHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    eval_dev: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    eval_dev_reuse_images: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    base_d_ret: float,
    max_ret_drop: float,
    alpha_vis_grid: Sequence[float],
    alpha_text_grid: Sequence[float],
) -> tuple[casp.WiseFtPoint, list[dict[str, Any]]]:
    """Sweeps decoupled `(alpha_vis, alpha_text)` on the sealed Dev Suite.

    Args:
        model: Native CLIP model with LoRA attached.
        handle: `NativeClipLoraHandle` returned by `apply_native_clip_lora`.
        state: Saved adapter state for one checkpoint.
        eval_dev: Full Dev Suite evaluator computing fresh image embeddings.
        eval_dev_reuse_images: Fast Dev evaluator reusing image embeddings.
        base_d_ret: Frozen base `D_ret` T2I R@1 (%).
        max_ret_drop: Allowed `D_ret` drop (pp).
        alpha_vis_grid: Vision interpolation values.
        alpha_text_grid: Text interpolation values.

    Returns:
        Selected `WiseFtPoint` and full per-grid-point evaluation records.
    """
    points: list[casp.WiseFtPoint] = []
    records: list[dict[str, Any]] = []
    model.eval()
    for alpha_vis in alpha_vis_grid:
        for text_idx, alpha_text in enumerate(alpha_text_grid):
            apply_native_wise_ft(
                model,
                handle,
                state,
                alpha_vis=alpha_vis,
                alpha_text=alpha_text,
            )
            metrics = (
                eval_dev(model)
                if text_idx == 0
                else eval_dev_reuse_images(model)
            )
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
    apply_native_wise_ft(
        model,
        handle,
        state,
        alpha_vis=best.alpha_vis,
        alpha_text=best.alpha_text,
    )
    return best, records


def _compatible_arm_config(arm: Stage7EArmSpec) -> dict[str, Any]:
    cfg = arm.as_dict()
    cfg.pop("steps", None)
    return cfg


def _save_native_inference(
    path: pathlib.Path,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    arm: Stage7EArmSpec,
    *,
    step: int,
    alpha_vis: float,
    alpha_text: float,
) -> None:
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {
            "base_name": arm.base_name,
            "run_name": arm.run_name,
            "checkpoint_step": step,
            "alpha_vis": alpha_vis,
            "alpha_text": alpha_text,
            "lora": state["lora"],
            "meta": state["meta"],
        },
        partial,
    )
    partial.replace(path)


def train_stage7e_loop(
    *,
    model: nn.Module,
    handle: NativeClipLoraHandle,
    batch_for_step: Callable[[int], NativeClipBatch],
    eval_dev: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    eval_dev_reuse_images: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    arm: Stage7EArmSpec,
    out_dir: pathlib.Path,
    base_d_ret: float,
    device: torch.device,
) -> dict[str, Any]:
    """Runs one Stage 7E training arm with resumable checkpoints and WiSE-FT.

    Args:
        model: Native CLIP model with LoRA attached.
        handle: `NativeClipLoraHandle` from `apply_native_clip_lora`.
        batch_for_step: Deterministic batch builder for 0-based step.
        eval_dev: Full Dev Suite evaluator.
        eval_dev_reuse_images: Dev Suite evaluator reusing cached image embeds.
        arm: Pre-registered Stage 7E arm configuration.
        out_dir: Run directory receiving checkpoints and JSON records.
        base_d_ret: Frozen base `D_ret` T2I R@1 (%).
        device: Torch training device.

    Returns:
        Training summary written to `train_summary.json`.

    Raises:
        ValueError: An existing checkpoint has an incompatible `arm_config`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    p6_train._write_json(out_dir / "config.json", arm.as_dict())

    optimizer = build_stage7e_optimizer(model, arm)
    base_lrs = [float(g["base_lr"]) for g in optimizer.param_groups]
    all_trainable = [p for g in optimizer.param_groups for p in g["params"]]

    start_step = 0
    dev_history: list[dict[str, Any]] = []
    train_log: list[dict[str, Any]] = []
    expected_cfg = _compatible_arm_config(arm)
    ckpts = sorted(out_dir.glob("checkpoint-step-*.pt"))
    if ckpts:
        latest = ckpts[-1]
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        saved_cfg = saved.get("arm_config")
        if saved_cfg is not None:
            saved_compat = dict(saved_cfg)
            saved_compat.pop("steps", None)
            saved_compat.setdefault("lambda_count", 1.0)
            saved_compat.setdefault("adapt_vision", True)
            if saved_compat != expected_cfg:
                raise ValueError(
                    f"Checkpoint {latest} has incompatible arm_config for "
                    f"{arm.run_name}"
                )
        start_step = int(saved["step"])
        apply_native_wise_ft(
            model, handle, saved["lora_state"], alpha_vis=1.0, alpha_text=1.0
        )
        optimizer.load_state_dict(saved["optimizer"])
        dev_history = list(saved.get("dev_history", []))
        train_log = list(saved.get("train_log", []))
        cpu_rng = saved.get("cpu_rng_state")
        if isinstance(cpu_rng, torch.Tensor):
            torch.set_rng_state(cpu_rng)
        cuda_rng = saved.get("cuda_rng_state")
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
        _LOG.info(
            "Resumed %s from checkpoint step %d", arm.run_name, start_step
        )
    else:
        model.eval()
        m0 = eval_dev(model)
        dev_history.append({"step": 0, "metrics": m0.as_dict()})
        _LOG.info(
            "[%s] Step 0 dev: D_nat=%.4f D_b_top1=%.4f D_b_rho=%.4f D_ret=%.2f",
            arm.run_name,
            m0.d_nat_top1,
            m0.d_b_top1,
            m0.d_b_rho,
            m0.d_ret_r1,
        )

    settings = casp.CaspTrainSettings(
        micro_count=arm.micro_count,
        micro_replay=arm.micro_replay,
        device=device,
    )

    t_start = time.time()
    for step in range(start_step, arm.steps):
        mult = p6_train.cosine_lr_multiplier(
            step, arm.lr_schedule_steps, arm.warmup_steps
        )
        for group, base_lr in zip(
            optimizer.param_groups, base_lrs, strict=True
        ):
            group["lr"] = base_lr * mult

        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = batch_for_step(step).to(device)
        parts = native_std_lora_gradient_cache_backward(
            model,
            batch,
            lambda_rep=arm.lambda_rep,
            lambda_count=arm.lambda_count,
            settings=settings,
        )
        grad_norm = float(
            nn.utils.clip_grad_norm_(all_trainable, arm.grad_clip).item()
        )
        optimizer.step()
        done_step = step + 1
        train_log.append(
            {
                "step": done_step,
                "lr_mult": mult,
                "total": float(parts.total),
                "count_ce": float(parts.count_ce),
                "replay_infonce": float(parts.distill),
                "grad_norm": grad_norm,
            }
        )
        if done_step % 25 == 0 or done_step == arm.steps:
            _LOG.info(
                "[%s] Step %d/%d total=%.4f ce=%.4f rep=%.4f (%.1fs)",
                arm.run_name,
                done_step,
                arm.steps,
                float(parts.total),
                float(parts.count_ce),
                float(parts.distill),
                time.time() - t_start,
            )

        need_eval = (done_step % arm.eval_every == 0) or (
            done_step == arm.steps
        )
        need_save = (done_step % arm.save_every == 0) or (
            done_step == arm.steps
        )
        if need_eval:
            model.eval()
            metrics = eval_dev(model)
            dev_history.append(
                {"step": done_step, "metrics": metrics.as_dict()}
            )
            _LOG.info(
                "[%s] Step %d dev: D_nat=%.4f D_b_top1=%.4f D_b_rho=%.4f "
                "D_ret=%.2f",
                arm.run_name,
                done_step,
                metrics.d_nat_top1,
                metrics.d_b_top1,
                metrics.d_b_rho,
                metrics.d_ret_r1,
            )
        if need_save:
            step_state = native_clip_state_dict(model, handle)
            _save_native_inference(
                out_dir / f"adapter-step-{done_step:05d}.pt",
                step_state,
                arm,
                step=done_step,
                alpha_vis=1.0,
                alpha_text=1.0,
            )
            ckpt_file = out_dir / f"checkpoint-step-{done_step:05d}.pt"
            tmp = ckpt_file.with_name(ckpt_file.name + ".partial")
            torch.save(
                {
                    "step": done_step,
                    "base_name": arm.base_name,
                    "run_name": arm.run_name,
                    "arm_config": arm.as_dict(),
                    "lora_state": step_state,
                    "optimizer": optimizer.state_dict(),
                    "dev_history": dev_history,
                    "train_log": train_log,
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                },
                tmp,
            )
            tmp.replace(ckpt_file)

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
            max_ret_drop=arm.max_ret_drop,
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
        candidate_paths.append(
            (arm.steps, out_dir / f"checkpoint-step-{arm.steps:05d}.pt")
        )

    sweep_all: list[dict[str, Any]] = []
    best_overall: (
        tuple[int, casp.WiseFtPoint, dict[str, dict[str, torch.Tensor]]] | None
    ) = None
    for st, path in candidate_paths:
        loaded_ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = loaded_ckpt["lora_state"]
        best_pt, records = run_native_wise_ft_sweep(
            model=model,
            handle=handle,
            state=state,
            eval_dev=eval_dev,
            eval_dev_reuse_images=eval_dev_reuse_images,
            base_d_ret=base_d_ret,
            max_ret_drop=arm.max_ret_drop,
            alpha_vis_grid=arm.alpha_vis_grid,
            alpha_text_grid=arm.alpha_text_grid,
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
                max_ret_drop=arm.max_ret_drop,
            )
            if winner == best_pt:
                best_overall = (st, best_pt, state)

    assert best_overall is not None
    win_step, win_pt, win_state = best_overall
    apply_native_wise_ft(
        model,
        handle,
        win_state,
        alpha_vis=win_pt.alpha_vis,
        alpha_text=win_pt.alpha_text,
    )
    _save_native_inference(
        out_dir / "selected_inference.pt",
        win_state,
        arm,
        step=win_step,
        alpha_vis=win_pt.alpha_vis,
        alpha_text=win_pt.alpha_text,
    )
    p6_train._write_json(
        out_dir / "wise_ft.json",
        {
            "base_name": arm.base_name,
            "run_name": arm.run_name,
            "base_d_ret": base_d_ret,
            "max_ret_drop": arm.max_ret_drop,
            "selected_checkpoint_step": win_step,
            "selected": win_pt.as_dict(),
            "sweeps": sweep_all,
        },
    )
    summary = {
        "base_name": arm.base_name,
        "run_name": arm.run_name,
        "arm_family": arm.arm_family,
        "count_sampling": arm.count_sampling,
        "lambda_rep": arm.lambda_rep,
        "seed": arm.seed,
        "seeded_replay": arm.seeded_replay,
        "final_step": arm.steps,
        "lr_schedule_steps": arm.lr_schedule_steps,
        "resumed_from_step": start_step,
        "dev_history": dev_history,
        "selected_checkpoint_step": win_step,
        "selected_wise_ft": win_pt.as_dict(),
        "train_log_tail": train_log[-20:],
    }
    p6_train._write_json(out_dir / "train_summary.json", summary)
    return summary
