"""Phase 6B CASP: Count-Anchored Spatial Pooling and Distillation.

Implements the CASP adaptation architecture and training loop on top of a
frozen single-embedding open_clip SigLIP 2 dual encoder:
  - Unfreezes `visual.trunk.attn_pool` plus zero-init LoRA on vision and text
    transformer blocks while freezing base weights, logit scale and bias.
  - Training-only category-conditioned `SpatialDensityHead` supervising final
    ViT patch tokens against Gaussian object-center density targets (discarded
    completely at inference time).
  - 9-way count-swap cross-entropy plus squared Earth Mover's Distance ordinal
    loss (`count_emd_loss`) targeting off-by-1 errors.
  - Frozen-teacher cosine embedding anchor (`anchor_loss`) and symmetric KL
    similarity distillation (`similarity_distill_loss`), both strictly zero at
    initialization.
  - Exact full-batch gradient caching across micro-batches.
  - Post-training decoupled WiSE-FT `(alpha_vis, alpha_text)` interpolation
    and sealed Dev Suite selector.
"""

from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils import parametrize

from clipfam import phase5_train as p5_train

DEFAULT_RANK = 16
DEFAULT_ALPHA = 32.0
SEED = 0
_CPU = torch.device("cpu")

_VISION_TARGETS = (
    ("attn.qkv", "weight", 3),
    ("attn.proj", "weight", 1),
    ("mlp.fc1", "weight", 1),
    ("mlp.fc2", "weight", 1),
)
_TEXT_TARGETS = (
    ("attn", "in_proj_weight", 3),
    ("attn.out_proj", "weight", 1),
    ("mlp.c_fc", "weight", 1),
    ("mlp.c_proj", "weight", 1),
)


class CaspLoraDelta(nn.Module):
    """Zero-initialized low-rank weight parametrization with WiSE-FT scale.

    Computes `W + wise_scale * (alpha / rank) * B @ A` per fused row block.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        parts: int,
        *,
        rank: int = DEFAULT_RANK,
        alpha: float = DEFAULT_ALPHA,
    ) -> None:
        """Creates low-rank adapters shaped for `weight`."""
        super().__init__()
        rows, cols = weight.shape
        if rows % parts:
            raise ValueError(f"{rows} rows do not split into {parts} parts")
        self.parts = parts
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.wise_scale = 1.0
        opts: dict[str, Any] = {"dtype": weight.dtype, "device": weight.device}
        self.lora_a = nn.Parameter(torch.zeros(parts, rank, cols, **opts))
        self.lora_b = nn.Parameter(
            torch.zeros(parts, rows // parts, rank, **opts)
        )

    def reset(self, generator: torch.Generator) -> None:
        """Draws A with Kaiming uniform and sets B to zero."""
        with torch.no_grad():
            for part in self.lora_a:
                draw = torch.empty(part.shape)
                nn.init.kaiming_uniform_(
                    draw, a=math.sqrt(5), generator=generator
                )
                part.copy_(draw)
            self.lora_b.zero_()
        self.wise_scale = 1.0

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Returns adapted weight `W + wise_scale * scale * B @ A`."""
        if self.wise_scale == 0.0:
            return weight
        delta = torch.bmm(self.lora_b, self.lora_a).reshape(weight.shape)
        return weight + (self.wise_scale * self.scale) * delta


@dataclasses.dataclass(frozen=True)
class CaspHandle:
    """Metadata and frozen `attn_pool` snapshot for a CASP-adapted model."""

    rank: int
    alpha: float
    vision_blocks: int
    text_blocks: int
    base_attn_pool: dict[str, torch.Tensor]
    lora_towers: dict[str, str]


def _deltas(model: nn.Module) -> Iterator[tuple[str, CaspLoraDelta]]:
    for name, module in model.named_modules():
        if isinstance(module, CaspLoraDelta):
            yield name, module


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Returns trainable model parameters in module order."""
    return [p for p in model.parameters() if p.requires_grad]


def apply_casp_adapters(
    model: nn.Module,
    *,
    rank: int = DEFAULT_RANK,
    alpha: float = DEFAULT_ALPHA,
    adapt_text: bool = True,
    seed: int = SEED,
) -> CaspHandle:
    """Freezes `model`, unfreezes `visual.trunk.attn_pool`, and adds LoRA.

    Args:
        model: open_clip SigLIP 2 model with `visual.trunk.blocks`,
            `visual.trunk.attn_pool`, and `text.transformer.resblocks`.
        rank: LoRA rank.
        alpha: LoRA alpha.
        adapt_text: Whether to attach LoRA to text transformer blocks.
        seed: CPU RNG seed for Kaiming initialization of A.

    Returns:
        CaspHandle containing the frozen `attn_pool` snapshot and metadata.

    Raises:
        ValueError: Model already carries CASP LoRA adapters.
    """
    if next(_deltas(model), None) is not None:
        raise ValueError("Model already carries CASP LoRA adapters")
    model.requires_grad_(False)

    attn_pool = model.get_submodule("visual.trunk.attn_pool")
    base_attn_pool = {
        k: v.detach().cpu().clone() for k, v in attn_pool.state_dict().items()
    }
    attn_pool.requires_grad_(True)

    vision_blocks: Any = model.get_submodule("visual.trunk.blocks")
    for block in vision_blocks:
        for path, attr, parts in _VISION_TARGETS:
            mod = block.get_submodule(path)
            weight = getattr(mod, attr)
            parametrize.register_parametrization(
                mod, attr, CaspLoraDelta(weight, parts, rank=rank, alpha=alpha)
            )

    text_count = 0
    if adapt_text:
        text_blocks: Any = model.get_submodule("text.transformer.resblocks")
        for block in text_blocks:
            for path, attr, parts in _TEXT_TARGETS:
                mod = block.get_submodule(path)
                weight = getattr(mod, attr)
                parametrize.register_parametrization(
                    mod,
                    attr,
                    CaspLoraDelta(weight, parts, rank=rank, alpha=alpha),
                )
        text_count = len(list(text_blocks))

    gen = torch.Generator().manual_seed(seed)
    lora_towers: dict[str, str] = {}
    for name, delta in _deltas(model):
        delta.reset(gen)
        lora_towers[name] = "vision" if name.startswith("visual.") else "text"

    return CaspHandle(
        rank=rank,
        alpha=alpha,
        vision_blocks=len(list(vision_blocks)),
        text_blocks=text_count,
        base_attn_pool=base_attn_pool,
        lora_towers=lora_towers,
    )


def casp_state_dict(
    model: nn.Module, handle: CaspHandle
) -> dict[str, dict[str, torch.Tensor]]:
    """Extracts detached CPU copies of inference-time CASP parameters.

    Excludes any training-only auxiliary head.
    """
    attn_pool = model.get_submodule("visual.trunk.attn_pool")
    return {
        "lora": {
            f"{name}.{key}": val.detach().cpu().clone()
            for name, delta in _deltas(model)
            for key, val in delta.state_dict().items()
        },
        "attn_pool": {
            key: val.detach().cpu().clone()
            for key, val in attn_pool.state_dict().items()
        },
        "meta": {
            "rank": torch.tensor(handle.rank, dtype=torch.int64),
            "alpha": torch.tensor(handle.alpha, dtype=torch.float32),
        },
    }


def apply_wise_ft(
    model: nn.Module,
    handle: CaspHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    alpha_vis: float,
    alpha_text: float,
) -> None:
    """Applies decoupled WiSE-FT interpolation `(alpha_vis, alpha_text)`.

    Loads the saved LoRA weights, scales vision LoRA by `alpha_vis` and text
    LoRA by `alpha_text`, and interpolates `visual.trunk.attn_pool` between
    `handle.base_attn_pool` and `state["attn_pool"]` by `alpha_vis`.
    """
    lora_state = state["lora"]
    pool_state = state["attn_pool"]
    with torch.no_grad():
        for name, delta in _deltas(model):
            for key, param in delta.named_parameters():
                param.copy_(lora_state[f"{name}.{key}"].to(param.device))
            tower = handle.lora_towers[name]
            delta.wise_scale = (
                float(alpha_vis) if tower == "vision" else float(alpha_text)
            )
        attn_pool = model.get_submodule("visual.trunk.attn_pool")
        for key, param in attn_pool.named_parameters():
            base_w = handle.base_attn_pool[key].to(
                device=param.device, dtype=param.dtype
            )
            trained_w = pool_state[key].to(
                device=param.device, dtype=param.dtype
            )
            param.copy_((1.0 - alpha_vis) * base_w + alpha_vis * trained_w)


class SpatialDensityHead(nn.Module):
    """Training-only category-conditioned spatial patch density head.

    Takes final ViT patch tokens `(B, P, D)` and unit-normalized category
    query embeddings `(B, D)` and outputs a non-negative per-patch density map
    `(B, P)`. Completely discarded at inference time.
    """

    def __init__(self, width: int, hidden: int = 256) -> None:
        """Initializes the auxiliary density predictor."""
        super().__init__()
        self.patch_proj = nn.Linear(width, hidden)
        self.query_proj = nn.Linear(width, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, -4.5)

    def forward(
        self, patch_tokens: torch.Tensor, query_embed: torch.Tensor
    ) -> torch.Tensor:
        """Predicts non-negative per-patch density `(B, P)`."""
        q = functional.normalize(query_embed, dim=-1)
        p_feat = self.patch_proj(patch_tokens)
        q_feat = torch.tanh(self.query_proj(q)).unsqueeze(1)
        fused = self.norm(p_feat * q_feat)
        return functional.softplus(self.out(fused)).squeeze(-1)


def spatial_density_loss(
    pred_map: torch.Tensor,
    target_map: torch.Tensor,
    has_density: torch.Tensor,
) -> torch.Tensor:
    """Computes spatial map MSE + total-count Smooth-L1 over masked items."""
    mask = has_density.bool()
    if not bool(mask.any()):
        return pred_map.new_zeros(())
    p = pred_map[mask].float()
    t = target_map[mask].float()
    map_mse = ((p - t) ** 2).sum(dim=-1).mean()
    total_l1 = functional.smooth_l1_loss(p.sum(dim=-1), t.sum(dim=-1))
    return map_mse + 0.5 * total_l1


def count_emd_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Computes squared Earth Mover's Distance over 9-way count logits."""
    probs = torch.softmax(logits.float(), dim=-1)
    cdf_pred = torch.cumsum(probs, dim=-1)
    grid = torch.arange(logits.shape[-1], device=logits.device)
    cdf_true = (grid[None, :] >= target[:, None]).to(probs.dtype)
    return ((cdf_pred - cdf_true) ** 2).sum(dim=-1).mean()


def anchor_loss(
    f_theta: torch.Tensor,
    g_theta: torch.Tensor,
    f_0: torch.Tensor,
    g_0: torch.Tensor,
) -> torch.Tensor:
    """Frozen-teacher cosine embedding anchor loss (strictly zero at init)."""
    ft = functional.normalize(f_theta.float(), dim=-1)
    gt = functional.normalize(g_theta.float(), dim=-1)
    f0 = functional.normalize(f_0.detach().float(), dim=-1)
    g0 = functional.normalize(g_0.detach().float(), dim=-1)
    return (1.0 - (ft * f0).sum(dim=-1)).mean() + (
        1.0 - (gt * g0).sum(dim=-1)
    ).mean()


def similarity_distill_loss(
    f_theta: torch.Tensor,
    g_theta: torch.Tensor,
    f_0: torch.Tensor,
    g_0: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Symmetric KL divergence between adapted and teacher similarity matrices.

    Strictly zero at initialization when `(f_theta, g_theta) == (f_0, g_0)`.
    """
    ft = functional.normalize(f_theta.float(), dim=-1)
    gt = functional.normalize(g_theta.float(), dim=-1)
    f0 = functional.normalize(f_0.detach().float(), dim=-1)
    g0 = functional.normalize(g_0.detach().float(), dim=-1)
    s_theta = float(temperature) * (ft @ gt.T)
    s_0 = float(temperature) * (f0 @ g0.T)
    kl_i2t = functional.kl_div(
        functional.log_softmax(s_theta, dim=1),
        functional.softmax(s_0, dim=1),
        reduction="batchmean",
    )
    kl_t2i = functional.kl_div(
        functional.log_softmax(s_theta.T, dim=1),
        functional.softmax(s_0.T, dim=1),
        reduction="batchmean",
    )
    return 0.5 * (kl_i2t + kl_t2i)


@dataclasses.dataclass(frozen=True)
class CaspBatch:
    """One full CASP optimizer step batch."""

    count_images: torch.Tensor
    count_tokens: torch.Tensor
    count_target: torch.Tensor
    query_tokens: torch.Tensor
    density_targets: torch.Tensor
    has_density: torch.Tensor
    replay_images: torch.Tensor
    replay_tokens: torch.Tensor
    teacher_replay_images: torch.Tensor
    teacher_replay_texts: torch.Tensor

    def to(self, device: torch.device) -> "CaspBatch":
        """Moves every tensor to `device`."""
        return CaspBatch(
            **{
                f.name: getattr(self, f.name).to(device)
                for f in dataclasses.fields(self)
            }
        )


@dataclasses.dataclass(frozen=True)
class CaspLossWeights:
    """Scalar weights for the five CASP loss terms."""

    lambda_ord: float = 0.5
    lambda_sp: float = 0.25
    lambda_emb: float = 2.0
    lambda_sim: float = 1.0
    distill_temp: float = 20.0


@dataclasses.dataclass(frozen=True)
class CaspTrainSettings:
    """Micro-batching and device settings for exact gradient caching."""

    micro_count: int = 9
    micro_replay: int = 32
    device: torch.device = _CPU


@dataclasses.dataclass(frozen=True)
class CaspLossParts:
    """Detached scalar loss breakdown of one CASP step."""

    count_ce: torch.Tensor
    count_emd: torch.Tensor
    spatial: torch.Tensor
    anchor: torch.Tensor
    distill: torch.Tensor
    total: torch.Tensor


def _autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def _encode_unique_texts(model: Any, tokens: torch.Tensor) -> torch.Tensor:
    orig_shape = tokens.shape[:-1]
    flat = tokens.reshape(-1, tokens.shape[-1])
    unique, inverse = torch.unique(flat, dim=0, return_inverse=True)
    emb: torch.Tensor = model.encode_text(unique)[inverse]
    return emb.reshape(*orig_shape, -1)


def _vision_patches_and_embed(
    model: Any, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    trunk = model.visual.trunk
    patches: torch.Tensor = trunk.forward_features(images)
    embed: torch.Tensor = trunk.forward_head(patches)
    return patches, embed


def _count_logits(
    image_emb: torch.Tensor, cap_emb: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    cos = torch.einsum(
        "id,ikd->ik",
        functional.normalize(image_emb.float(), dim=-1),
        functional.normalize(cap_emb.float(), dim=-1),
    )
    return scale.float() * cos


def casp_full_backward(
    model: nn.Module,
    density_head: SpatialDensityHead,
    batch: CaspBatch,
    weights: CaspLossWeights,
) -> CaspLossParts:
    """Reference single-pass full-batch CASP forward and backward."""
    scale, _ = p5_train.frozen_logits(model)
    patches, count_im = _vision_patches_and_embed(model, batch.count_images)
    count_tx = _encode_unique_texts(model, batch.count_tokens)
    query_tx = _encode_unique_texts(model, batch.query_tokens)

    logits = _count_logits(count_im, count_tx, scale)
    l_ce = functional.cross_entropy(logits, batch.count_target)
    l_emd = count_emd_loss(logits, batch.count_target)
    if weights.lambda_sp > 0.0 and bool(batch.has_density.any()):
        pred_map = density_head(patches, query_tx.detach())
        l_sp = spatial_density_loss(
            pred_map, batch.density_targets, batch.has_density
        )
    else:
        l_sp = l_ce.new_zeros(())

    handle: Any = model
    rep_im: torch.Tensor = handle.encode_image(batch.replay_images)
    rep_tx: torch.Tensor = handle.encode_text(batch.replay_tokens)
    l_anc = anchor_loss(
        rep_im,
        rep_tx,
        batch.teacher_replay_images,
        batch.teacher_replay_texts,
    )
    l_kl = similarity_distill_loss(
        rep_im,
        rep_tx,
        batch.teacher_replay_images,
        batch.teacher_replay_texts,
        temperature=weights.distill_temp,
    )
    total = (
        l_ce
        + weights.lambda_ord * l_emd
        + weights.lambda_sp * l_sp
        + weights.lambda_emb * l_anc
        + weights.lambda_sim * l_kl
    )
    torch.autograd.backward(total)
    return CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=l_emd.detach(),
        spatial=l_sp.detach(),
        anchor=l_anc.detach(),
        distill=l_kl.detach(),
        total=total.detach(),
    )


def casp_gradient_cache_backward(
    model: nn.Module,
    density_head: SpatialDensityHead,
    batch: CaspBatch,
    weights: CaspLossWeights,
    settings: CaspTrainSettings,
) -> CaspLossParts:
    """Accumulates exact full-batch CASP gradients via micro-batch caching.

    Pass 1 caches embeddings without gradients; global losses compute exact
    gradients w.r.t. the cached embeddings; Pass 2 re-encodes each micro-batch
    with gradients under its saved RNG state and combines the separable
    `L_spatial` term in the same vision backward pass (zero patch-tensor cache).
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

    c_states, c_im_list, c_tx_list, q_tx_list = [], [], [], []
    r_states, r_im_list, r_tx_list = [], [], []
    handle: Any = model

    with torch.no_grad(), parametrize.cached(), _autocast(dev):
        for sl in c_slices:
            c_states.append(p5_train.rng_state(dev))
            _, im_emb = _vision_patches_and_embed(model, batch.count_images[sl])
            c_im_list.append(im_emb)
            c_tx_list.append(
                _encode_unique_texts(model, batch.count_tokens[sl])
            )
            q_tx_list.append(
                _encode_unique_texts(model, batch.query_tokens[sl])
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

    logits = _count_logits(
        torch.cat(c_im_leaves), torch.cat(c_tx_leaves), scale
    )
    l_ce = functional.cross_entropy(logits, batch.count_target)
    l_emd = count_emd_loss(logits, batch.count_target)
    l_anc = anchor_loss(
        torch.cat(r_im_leaves),
        torch.cat(r_tx_leaves),
        batch.teacher_replay_images,
        batch.teacher_replay_texts,
    )
    l_kl = similarity_distill_loss(
        torch.cat(r_im_leaves),
        torch.cat(r_tx_leaves),
        batch.teacher_replay_images,
        batch.teacher_replay_texts,
        temperature=weights.distill_temp,
    )
    global_loss = (
        l_ce
        + weights.lambda_ord * l_emd
        + weights.lambda_emb * l_anc
        + weights.lambda_sim * l_kl
    )

    all_leaves = [*c_im_leaves, *c_tx_leaves, *r_im_leaves, *r_tx_leaves]
    all_grads = list(
        torch.autograd.grad(global_loss, all_leaves, allow_unused=True)
    )
    nc, nr = len(c_slices), len(r_slices)
    c_im_grads = all_grads[0:nc]
    c_tx_grads = all_grads[nc : 2 * nc]
    r_im_grads = all_grads[2 * nc : 2 * nc + nr]
    r_tx_grads = all_grads[2 * nc + nr :]

    text_trainable = any(
        p.requires_grad for p in model.get_submodule("text").parameters()
    )
    n_valid_sp = int(batch.has_density.sum().item())
    spatial_accum = l_ce.new_zeros(())

    for sl, state, g_im, g_tx, q_emb in zip(
        c_slices, c_states, c_im_grads, c_tx_grads, q_tx_list, strict=True
    ):
        p5_train.set_rng_state(dev, state)
        with _autocast(dev):
            patches, im_emb = _vision_patches_and_embed(
                model, batch.count_images[sl]
            )
            sp_term: torch.Tensor | None = None
            mask_sl = batch.has_density[sl]
            n_sl = int(mask_sl.sum().item())
            if weights.lambda_sp > 0.0 and n_valid_sp > 0 and n_sl > 0:
                pred_map = density_head(patches, q_emb.detach())
                sp_sl = spatial_density_loss(
                    pred_map, batch.density_targets[sl], mask_sl
                )
                frac = float(n_sl) / float(n_valid_sp)
                spatial_accum = spatial_accum + frac * sp_sl.detach()
                sp_term = (weights.lambda_sp * frac) * sp_sl
            tensors: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            if im_emb.requires_grad and g_im is not None:
                tensors.append(im_emb)
                grads.append(g_im.to(im_emb.dtype))
            if sp_term is not None and sp_term.requires_grad:
                tensors.append(sp_term)
                grads.append(torch.ones_like(sp_term))
            if text_trainable and g_tx is not None:
                tx_emb = _encode_unique_texts(model, batch.count_tokens[sl])
                if tx_emb.requires_grad:
                    tensors.append(tx_emb)
                    grads.append(g_tx.to(tx_emb.dtype))
        if tensors:
            torch.autograd.backward(tensors, grads)

    for sl, state, g_im, g_tx in zip(
        r_slices, r_states, r_im_grads, r_tx_grads, strict=True
    ):
        p5_train.set_rng_state(dev, state)
        with _autocast(dev):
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
    total = global_loss.detach() + weights.lambda_sp * spatial_accum
    return CaspLossParts(
        count_ce=l_ce.detach(),
        count_emd=l_emd.detach(),
        spatial=spatial_accum,
        anchor=l_anc.detach(),
        distill=l_kl.detach(),
        total=total,
    )


@dataclasses.dataclass(frozen=True)
class WiseFtPoint:
    """Dev Suite evaluation at one `(alpha_vis, alpha_text)` point."""

    alpha_vis: float
    alpha_text: float
    d_nat_top1: float
    d_b_top1: float
    d_b_rho: float
    d_ret_r1: float

    def as_dict(self) -> dict[str, float]:
        """Returns a JSON-ready dict."""
        return dataclasses.asdict(self)


def select_wise_ft(
    points: Sequence[WiseFtPoint],
    *,
    base_d_ret: float,
    max_ret_drop: float = 1.0,
) -> WiseFtPoint:
    """Selects the optimal WiSE-FT point strictly on the sealed Dev Suite.

    Requires `base_d_ret - point.d_ret_r1 <= max_ret_drop` (plus floating-point
    tolerance 1e-9), then maximizes `(d_nat_top1, d_b_top1, d_b_rho,
    -(alpha_vis + alpha_text))`.
    """
    if not points:
        raise ValueError("points must be non-empty")
    eligible = [
        pt
        for pt in points
        if (base_d_ret - pt.d_ret_r1) <= (max_ret_drop + 1e-9)
    ]
    pool = eligible if eligible else list(points)
    return max(
        pool,
        key=lambda pt: (
            pt.d_nat_top1,
            pt.d_b_top1,
            pt.d_b_rho,
            -(pt.alpha_vis + pt.alpha_text),
        ),
    )
