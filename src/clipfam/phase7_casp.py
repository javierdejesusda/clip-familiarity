"""Phase 7 arm registry, seeded head, std-LoRA, and training loop.

Extends Phase 6B CASP without mutating any Phase 6 module or constant:
  - Pre-registers all 9 Stage 7B arms (6 controlled leave-one-out ablations on
    `siglip2-gopt-384`, 2 extra seeds on `siglip2-gopt-384`, and 1 full 1,200-
    step CASP run on second backbone `siglip2-so400m-384`).
  - Fixes `JD-S18` by initializing `SpatialDensityHead` under a forked local
    torch RNG seeded by `seed`.
  - Fixes `JD-S19` by including `alpha_text = 0.9` in the WiSE-FT sweep grid
    so tied scalar `(0.9, 0.9)` is directly evaluated.
  - Supports decoupled `steps` vs `lr_schedule_steps` so 400-step ablations
    follow `casp-r1`'s exact `total_steps = 1200` cosine LR curve step-for-step.
  - Implements exact gradient-cached standard LoRA (`std_lora`) with 9-way
    count cross-entropy and symmetric InfoNCE replay (no `attn_pool`
    unfreezing, no density head, no composites, no EMD, no distillation).
  - Registers the six Stage 7C arms: the standard-LoRA recipe with seeds 1 to
    3, and the same recipe with one wrong number per item in the count loss
    (Paiss et al. style) in place of all eight.
  - Registers the three Stage 7D arms: the same recipe again, on batches that
    follow the count frequencies of the training pools instead of holding
    every count equally often.
"""

import collections
from collections.abc import Callable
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

_LOG = logging.getLogger(__name__)

MODE_CASP = "casp"
MODE_STD_LORA = "std_lora"
LOSS_NINE_WAY = "nine_way"
LOSS_SINGLE_NEGATIVE = "single_negative"
SAMPLING_BALANCED = "balanced"
SAMPLING_NATURAL = "natural"
_CANDIDATES = 9
PHASE7_ALPHA_VIS_GRID: tuple[float, ...] = p6_train.DEFAULT_ALPHA_VIS_GRID
PHASE7_ALPHA_TEXT_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
_DEFAULT_SOURCES: Mapping[str, float] = MappingProxyType(
    {"coco_grounded": 0.35, "natural": 0.45, "composite": 0.20}
)
_NO_COMP_SOURCES: Mapping[str, float] = MappingProxyType(
    {"coco_grounded": 0.4375, "natural": 0.5625, "composite": 0.0}
)


@dataclasses.dataclass(frozen=True)
class Phase7ArmSpec:
    """Pre-registered configuration for one Phase 7 training arm.

    `count_loss` selects the candidates of the count cross-entropy: all nine
    captions, or the true one and a single wrong one. `seeded_replay` starts
    the replay stream at a seed-dependent offset; Stage 7B arms read the same
    replay order whatever their seed. `count_sampling` selects how a batch
    gets its count items (`count_sampler`).
    """

    run_name: str
    base_name: str
    mode: str = MODE_CASP
    unfreeze_attn_pool: bool = True
    steps: int = 400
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
    lambda_rep: float = 1.0
    distill_temp: float = 20.0
    density_sigma: float = 1.0
    source_weights: Mapping[str, float] = dataclasses.field(
        default_factory=lambda: dict(_DEFAULT_SOURCES)
    )
    max_ret_drop: float = 1.0
    alpha_vis_grid: tuple[float, ...] = PHASE7_ALPHA_VIS_GRID
    alpha_text_grid: tuple[float, ...] = PHASE7_ALPHA_TEXT_GRID
    seed: int = 0
    grad_checkpointing: bool = True
    full_imagenet_50k: bool = False
    count_loss: str = LOSS_NINE_WAY
    seeded_replay: bool = False
    count_sampling: str = SAMPLING_BALANCED

    def as_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable config dict."""
        raw = dataclasses.asdict(self)
        raw["source_weights"] = dict(self.source_weights)
        raw["alpha_vis_grid"] = list(self.alpha_vis_grid)
        raw["alpha_text_grid"] = list(self.alpha_text_grid)
        return raw


STAGE7B_ARMS: tuple[Phase7ArmSpec, ...] = (
    Phase7ArmSpec(
        run_name="p7-abl-std-lora",
        base_name="siglip2-gopt-384",
        mode=MODE_STD_LORA,
        unfreeze_attn_pool=False,
        lambda_ord=0.0,
        lambda_sp=0.0,
        lambda_emb=0.0,
        lambda_sim=0.0,
        lambda_rep=1.0,
        source_weights=dict(_NO_COMP_SOURCES),
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-abl-no-spatial",
        base_name="siglip2-gopt-384",
        lambda_sp=0.0,
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-abl-no-composites",
        base_name="siglip2-gopt-384",
        source_weights=dict(_NO_COMP_SOURCES),
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-abl-frozen-pool",
        base_name="siglip2-gopt-384",
        unfreeze_attn_pool=False,
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-abl-no-emd",
        base_name="siglip2-gopt-384",
        lambda_ord=0.0,
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-abl-no-distill",
        base_name="siglip2-gopt-384",
        lambda_emb=0.0,
        lambda_sim=0.0,
        steps=400,
        lr_schedule_steps=1200,
        seed=0,
    ),
    Phase7ArmSpec(
        run_name="p7-casp-gopt-seed1",
        base_name="siglip2-gopt-384",
        steps=400,
        lr_schedule_steps=1200,
        seed=1,
    ),
    Phase7ArmSpec(
        run_name="p7-casp-gopt-seed2",
        base_name="siglip2-gopt-384",
        steps=400,
        lr_schedule_steps=1200,
        seed=2,
    ),
    Phase7ArmSpec(
        run_name="p7-casp-so400m-seed0",
        base_name="siglip2-so400m-384",
        steps=1200,
        lr_schedule_steps=1200,
        seed=0,
        full_imagenet_50k=True,
    ),
)
"""All nine pre-registered Stage 7B runs."""

_STD_LORA = next(arm for arm in STAGE7B_ARMS if arm.mode == MODE_STD_LORA)
STAGE7C_ARMS: tuple[Phase7ArmSpec, ...] = (
    *(
        dataclasses.replace(
            _STD_LORA,
            run_name=f"p7c-std-lora-seed{seed}",
            seed=seed,
            seeded_replay=True,
            full_imagenet_50k=seed == 1,
        )
        for seed in (1, 2, 3)
    ),
    *(
        dataclasses.replace(
            _STD_LORA,
            run_name=f"p7c-single-neg-seed{seed}",
            seed=seed,
            seeded_replay=True,
            count_loss=LOSS_SINGLE_NEGATIVE,
        )
        for seed in (1, 2, 3)
    ),
)
"""The six post hoc Stage 7C runs; no name repeats a Stage 7B one."""

STAGE7D_ARMS: tuple[Phase7ArmSpec, ...] = tuple(
    dataclasses.replace(
        arm,
        run_name=f"p7d-natural-count-seed{arm.seed}",
        count_sampling=SAMPLING_NATURAL,
        full_imagenet_50k=False,
    )
    for arm in STAGE7C_ARMS
    if arm.count_loss == LOSS_NINE_WAY
)
"""The three post hoc Stage 7D runs, one per standard-LoRA seed of Stage 7C."""

ARMS_BY_NAME: MappingProxyType[str, Phase7ArmSpec] = MappingProxyType(
    {arm.run_name: arm for arm in (*STAGE7B_ARMS, *STAGE7C_ARMS, *STAGE7D_ARMS)}
)


class CountSampler(Protocol):
    """Draws the count items of one training step."""

    def draw(self) -> tuple[data6.SampledSlot, ...]:
        """Returns the slots of the next batch."""


class NaturalCountSampler:
    """Draws batches whose counts follow the training pools.

    Each slot takes its source with the fixed source weights and then one item
    uniformly from all items of that source. The balanced sampler of Phase 6
    fixes the count first instead.
    """

    def __init__(
        self,
        pools: Mapping[str, Mapping[int, Sequence[str]]],
        *,
        source_weights: Mapping[str, float],
        slots: int,
        seed: int,
    ) -> None:
        """Initializes the sampler.

        Args:
            pools: Item IDs per source and count.
            source_weights: Sampling weight per source; a source without a
                positive weight is left out.
            slots: Items per batch.
            seed: Seed of the generator.

        Raises:
            ValueError: A weighted source has no item.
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
        weights = np.array([source_weights[name] for name in self._sources])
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
    arm: Phase7ArmSpec, pools: Mapping[str, Mapping[int, Sequence[str]]]
) -> CountSampler:
    """Returns the sampler of an arm's count items.

    Args:
        arm: The arm. Both kinds of sampling use its source weights, seed and
            batch size of nine times `per_count`.
        pools: Item IDs per source and count.

    Returns:
        The sampler.

    Raises:
        ValueError: The arm names an unknown kind of sampling.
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
    arm: Phase7ArmSpec,
    pools: Mapping[str, Mapping[int, Sequence[str]]],
    schedule: Sequence[Sequence[data6.SampledSlot]],
) -> dict[str, Any]:
    """Counts what an arm can draw and what it draws.

    Args:
        arm: The arm.
        pools: Item IDs per source and count.
        schedule: The slots of every step.

    Returns:
        The items per count in the pool of each weighted source, and the slots
        per count, by source and in total. Counts are string keys, as in JSON.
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
        "slots_by_count": _per_count(
            collections.Counter(slot.count for slot in slots)
        ),
    }


def replay_start(arm: Phase7ArmSpec, step: int, n_replay: int) -> int:
    """Returns the first replay position of a training step.

    Args:
        arm: The arm; with `seeded_replay` its seed shifts the stream by one
            full run, so seeds read disjoint pairs while the pool is larger.
        step: 0-based training step.
        n_replay: Number of replay pairs in the pool.

    Returns:
        A position in `range(n_replay)`.
    """
    offset = arm.seed * arm.steps * arm.replay_batch if arm.seeded_replay else 0
    return (offset + step * arm.replay_batch) % n_replay


def single_negatives(
    target: torch.Tensor, *, seed: int, step: int
) -> torch.Tensor:
    """Draws one wrong candidate per count item, uniform over the other eight.

    Args:
        target: Index of the true candidate of each item, 0 to 8.
        seed: Training seed.
        step: 0-based training step; `(seed, step)` keys the draw, so a
            resumed run repeats it.

    Returns:
        Index of the wrong candidate of each item, on the device of `target`.
    """
    rng = np.random.default_rng((seed, step))
    draw = torch.from_numpy(
        rng.integers(_CANDIDATES - 1, size=int(target.numel()), dtype=np.int64)
    ).to(target.device)
    return draw + (draw >= target).long()


def count_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    negatives: torch.Tensor | None,
) -> torch.Tensor:
    """Count cross-entropy over all candidates or over two of them.

    Args:
        logits: Score of each candidate caption, shape (items, candidates).
        target: Index of the true candidate of each item.
        negatives: Index of the one wrong candidate each item keeps, or None
            to keep all of them.

    Returns:
        The mean loss.
    """
    if negatives is not None:
        logits = logits.gather(1, torch.stack([target, negatives], dim=1))
        target = torch.zeros_like(target)
    return functional.cross_entropy(logits, target)


def make_seeded_density_head(
    width: int, *, seed: int, hidden: int = 256
) -> casp.SpatialDensityHead:
    """Initializes `SpatialDensityHead` deterministically without mutating RNG.

    Args:
        width: Vision patch token dimension.
        seed: Deterministic CPU RNG seed (resolves `JD-S18`).
        hidden: Hidden projection dimension.

    Returns:
        Deterministically initialized `SpatialDensityHead`.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return casp.SpatialDensityHead(width=width, hidden=hidden)


def set_attn_pool_trainable(model: nn.Module, trainable: bool) -> None:
    """Sets `requires_grad` on `visual.trunk.attn_pool`."""
    model.get_submodule("visual.trunk.attn_pool").requires_grad_(trainable)


def std_lora_full_backward(
    model: nn.Module,
    batch: casp.CaspBatch,
    *,
    lambda_rep: float = 1.0,
    negatives: torch.Tensor | None = None,
) -> casp.CaspLossParts:
    """Reference single-pass standard LoRA backward (count CE + InfoNCE).

    Args:
        model: CASP-parametrized dual encoder.
        batch: Full batch of count items and replay pairs.
        lambda_rep: Weight of the replay loss.
        negatives: The one wrong candidate per item (`single_negatives`), or
            None for the 9-way loss.

    Returns:
        The detached loss parts.
    """
    scale, _ = p5_train.frozen_logits(model)
    _, count_im = casp._vision_patches_and_embed(model, batch.count_images)
    count_tx = casp._encode_unique_texts(model, batch.count_tokens)
    logits = casp._count_logits(count_im, count_tx, scale)
    l_ce = count_cross_entropy(logits, batch.count_target, negatives)

    handle: Any = model
    rep_im: torch.Tensor = handle.encode_image(batch.replay_images)
    rep_tx: torch.Tensor = handle.encode_text(batch.replay_tokens)
    l_rep = p5_train.contrastive_loss(
        rep_im.float(),
        rep_tx.float(),
        scale.float(),
        None,
        p5_reg.INFONCE,
    )
    total = l_ce + float(lambda_rep) * l_rep
    torch.autograd.backward(total)
    zero = l_ce.new_zeros(())
    return casp.CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=zero,
        spatial=zero,
        anchor=zero,
        distill=l_rep.detach(),
        total=total.detach(),
    )


def std_lora_gradient_cache_backward(
    model: nn.Module,
    batch: casp.CaspBatch,
    *,
    lambda_rep: float = 1.0,
    settings: casp.CaspTrainSettings,
    negatives: torch.Tensor | None = None,
) -> casp.CaspLossParts:
    """Exact full-batch gradient-cached backward for standard LoRA + InfoNCE.

    Args:
        model: CASP-parametrized dual encoder.
        batch: Full batch of count items and replay pairs.
        lambda_rep: Weight of the replay loss.
        settings: Micro-batch sizes and device.
        negatives: The one wrong candidate per item (`single_negatives`), or
            None for the 9-way loss.

    Returns:
        The detached loss parts, equal to `std_lora_full_backward`.
    """
    dev = settings.device
    scale, _ = p5_train.frozen_logits(model)
    n_count = batch.count_images.shape[0]
    n_replay = batch.replay_images.shape[0]
    c_slices = [
        slice(i, min(i + settings.micro_count, n_count))
        for i in range(0, n_count, settings.micro_count)
    ]
    r_slices = [
        slice(i, min(i + settings.micro_replay, n_replay))
        for i in range(0, n_replay, settings.micro_replay)
    ]

    c_states, c_im_list, c_tx_list = [], [], []
    r_states, r_im_list, r_tx_list = [], [], []
    handle: Any = model

    with torch.no_grad(), parametrize.cached(), casp._autocast(dev):
        for sl in c_slices:
            c_states.append(p5_train.rng_state(dev))
            _, im_emb = casp._vision_patches_and_embed(
                model, batch.count_images[sl]
            )
            c_im_list.append(im_emb)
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
    l_ce = count_cross_entropy(logits, batch.count_target, negatives)
    l_rep = p5_train.contrastive_loss(
        torch.cat(r_im_leaves),
        torch.cat(r_tx_leaves),
        scale.float(),
        None,
        p5_reg.INFONCE,
    )
    total = l_ce + float(lambda_rep) * l_rep

    all_leaves = [*c_im_leaves, *c_tx_leaves, *r_im_leaves, *r_tx_leaves]
    all_grads = list(torch.autograd.grad(total, all_leaves, allow_unused=True))
    nc, nr = len(c_slices), len(r_slices)
    c_im_grads = all_grads[0:nc]
    c_tx_grads = all_grads[nc : 2 * nc]
    r_im_grads = all_grads[2 * nc : 2 * nc + nr]
    r_tx_grads = all_grads[2 * nc + nr :]

    text_trainable = any(
        p.requires_grad for p in model.get_submodule("text").parameters()
    )

    for sl, state, g_im, g_tx in zip(
        c_slices, c_states, c_im_grads, c_tx_grads, strict=True
    ):
        p5_train.set_rng_state(dev, state)
        with casp._autocast(dev):
            tensors: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            _, im_emb = casp._vision_patches_and_embed(
                model, batch.count_images[sl]
            )
            if im_emb.requires_grad and g_im is not None:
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
            im_emb = handle.encode_image(batch.replay_images[sl])
            if im_emb.requires_grad and g_im is not None:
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
    zero = l_ce.new_zeros(())
    return casp.CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=zero,
        spatial=zero,
        anchor=zero,
        distill=l_rep.detach(),
        total=total.detach(),
    )


def _optimizer_groups(
    model: nn.Module,
    density_head: casp.SpatialDensityHead,
    arm: Phase7ArmSpec,
) -> list[dict[str, Any]]:
    attn_pool = model.get_submodule("visual.trunk.attn_pool")
    pool_ids = {id(p) for p in attn_pool.parameters()}
    pool_params = [p for p in attn_pool.parameters() if p.requires_grad]
    lora_params = [
        p
        for p in model.parameters()
        if p.requires_grad and id(p) not in pool_ids
    ]

    def _split_decay(
        params: list[nn.Parameter], lr: float
    ) -> list[dict[str, Any]]:
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        out: list[dict[str, Any]] = []
        if decay:
            out.append(
                {
                    "params": decay,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": arm.weight_decay,
                }
            )
        if no_decay:
            out.append(
                {
                    "params": no_decay,
                    "lr": lr,
                    "base_lr": lr,
                    "weight_decay": 0.0,
                }
            )
        return out

    groups: list[dict[str, Any]] = []
    groups.extend(_split_decay(lora_params, arm.lr_lora))
    groups.extend(_split_decay(pool_params, arm.lr_pool))
    if arm.mode == MODE_CASP and arm.lambda_sp > 0.0:
        head_params = [p for p in density_head.parameters() if p.requires_grad]
        groups.extend(_split_decay(head_params, arm.lr_head))
    return groups


def build_phase7_optimizer(
    model: nn.Module,
    density_head: casp.SpatialDensityHead,
    arm: Phase7ArmSpec,
) -> torch.optim.AdamW:
    """Builds AdamW matching Phase 6B `casp-r1` decay split, betas, and eps."""
    groups = _optimizer_groups(model, density_head, arm)
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)


def _compatible_arm_config(arm: Phase7ArmSpec) -> dict[str, Any]:
    """Returns config identity fields that must match when resuming a run."""
    cfg = arm.as_dict()
    cfg.pop("steps", None)
    return cfg


def _save_inference(
    path: pathlib.Path,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    arm: Phase7ArmSpec,
    *,
    step: int,
    alpha_vis: float,
    alpha_text: float,
) -> None:
    """Writes an adapter without optimizer state, atomically."""
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {
            "base_name": arm.base_name,
            "run_name": arm.run_name,
            "checkpoint_step": step,
            "alpha_vis": alpha_vis,
            "alpha_text": alpha_text,
            "lora": state["lora"],
            "attn_pool": state["attn_pool"],
            "meta": state["meta"],
        },
        partial,
    )
    partial.replace(path)


def train_phase7_loop(
    *,
    model: nn.Module,
    handle: casp.CaspHandle,
    density_head: casp.SpatialDensityHead,
    batch_for_step: Callable[[int], casp.CaspBatch],
    eval_dev: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    eval_dev_reuse_images: Callable[[nn.Module], p6_train.DevSuiteMetrics],
    arm: Phase7ArmSpec,
    out_dir: pathlib.Path,
    base_d_ret: float,
    device: torch.device,
) -> dict[str, Any]:
    """Runs one Stage 7B training arm with resumable checkpoints and WiSE-FT.

    Args:
        model: CASP-parametrized dual encoder.
        handle: `CaspHandle` returned by `apply_casp_adapters`.
        density_head: Deterministically seeded training-only density head.
        batch_for_step: Deterministic batch builder indexed by 0-based step.
        eval_dev: Full Dev Suite evaluator computing fresh image embeddings.
        eval_dev_reuse_images: Dev Suite evaluator reusing cached vision embeds.
        arm: Pre-registered Stage 7B arm configuration.
        out_dir: Output directory for checkpoints and JSON logs.
        base_d_ret: Frozen base model `D_ret` R@1 used for retention guard.
        device: Torch training device.

    Returns:
        Training summary dict written to `train_summary.json`.

    Raises:
        ValueError: Existing checkpoint configuration is incompatible with
            `arm`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    p6_train._write_json(out_dir / "config.json", arm.as_dict())
    set_attn_pool_trainable(model, arm.unfreeze_attn_pool)

    optimizer = build_phase7_optimizer(model, density_head, arm)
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
            if saved_compat != expected_cfg:
                raise ValueError(
                    f"Checkpoint {latest} has incompatible arm_config for "
                    f"{arm.run_name}"
                )
        start_step = int(saved["step"])
        casp.apply_wise_ft(
            model, handle, saved["casp_state"], alpha_vis=1.0, alpha_text=1.0
        )
        density_head.load_state_dict(saved["density_head"])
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

    weights = casp.CaspLossWeights(
        lambda_ord=arm.lambda_ord,
        lambda_sp=arm.lambda_sp,
        lambda_emb=arm.lambda_emb,
        lambda_sim=arm.lambda_sim,
        distill_temp=arm.distill_temp,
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
        density_head.train()
        optimizer.zero_grad(set_to_none=True)
        batch = batch_for_step(step).to(device)

        if arm.mode == MODE_STD_LORA:
            parts = std_lora_gradient_cache_backward(
                model,
                batch,
                lambda_rep=arm.lambda_rep,
                settings=settings,
                negatives=(
                    single_negatives(
                        batch.count_target, seed=arm.seed, step=step
                    )
                    if arm.count_loss == LOSS_SINGLE_NEGATIVE
                    else None
                ),
            )
        else:
            parts = casp.casp_gradient_cache_backward(
                model, density_head, batch, weights, settings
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
                "count_emd": float(parts.count_emd),
                "spatial": float(parts.spatial),
                "anchor": float(parts.anchor),
                "distill": float(parts.distill),
                "grad_norm": grad_norm,
            }
        )
        if done_step % 25 == 0 or done_step == arm.steps:
            _LOG.info(
                "[%s] Step %d/%d total=%.4f ce=%.4f emd=%.4f sp=%.4f "
                "anchor=%.4f distill=%.4f (%.1fs)",
                arm.run_name,
                done_step,
                arm.steps,
                float(parts.total),
                float(parts.count_ce),
                float(parts.count_emd),
                float(parts.spatial),
                float(parts.anchor),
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
            step_state = casp.casp_state_dict(model, handle)
            _save_inference(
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
                    "casp_state": step_state,
                    "density_head": {
                        k: v.detach().cpu().clone()
                        for k, v in density_head.state_dict().items()
                    },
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

    # Pre-screen top saved checkpoints strictly on Dev Suite.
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
        final_path = out_dir / f"checkpoint-step-{arm.steps:05d}.pt"
        candidate_paths.append((arm.steps, final_path))

    sweep_all: list[dict[str, Any]] = []
    best_overall: (
        tuple[int, casp.WiseFtPoint, dict[str, dict[str, torch.Tensor]]] | None
    ) = None
    for st, path in candidate_paths:
        loaded_ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = loaded_ckpt["casp_state"]
        best_pt, records = p6_train.run_wise_ft_sweep(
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
    casp.apply_wise_ft(
        model,
        handle,
        win_state,
        alpha_vis=win_pt.alpha_vis,
        alpha_text=win_pt.alpha_text,
    )

    _save_inference(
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
        "mode": arm.mode,
        "unfreeze_attn_pool": arm.unfreeze_attn_pool,
        "seed": arm.seed,
        "count_loss": arm.count_loss,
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
