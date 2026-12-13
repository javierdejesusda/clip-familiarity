"""Unit tests for Phase 6B CASP architecture, losses, grad cache and WiSE-FT."""

import copy

import pytest
import torch
from torch import nn

from clipfam import phase6_casp as casp


class _TinyVisAttn(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        out: torch.Tensor = self.proj(q + k + v)
        return out


class _TinyVisMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(torch.relu(self.fc1(x)))
        return out


class _TinyVisionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyVisAttn(width)
        self.mlp = _TinyVisMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.attn(x)
        m: torch.Tensor = self.mlp(h)
        return x + m


class _TinyAttnPool(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.latent = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax((tokens * self.latent).sum(dim=-1), dim=-1)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        out: torch.Tensor = self.proj(pooled)
        return out


class _TinyTrunk(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.patch_proj = nn.Conv2d(3, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_TinyVisionBlock(width), _TinyVisionBlock(width)]
        )
        self.norm = nn.LayerNorm(width)
        self.attn_pool = _TinyAttnPool(width)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.patch_proj(x).flatten(2).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        out: torch.Tensor = self.norm(h)
        return out

    def forward_head(self, tokens: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.attn_pool(tokens)
        return out


class _TinyVisual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.trunk = _TinyTrunk(width)


class _TinyTextAttn(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.randn(3 * width, width) * 0.05)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = x @ self.in_proj_weight.T
        q, k, v = qkv.chunk(3, dim=-1)
        out: torch.Tensor = self.out_proj(q + k + v)
        return out


class _TinyTextMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 2 * width)
        self.c_proj = nn.Linear(2 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.c_proj(torch.relu(self.c_fc(x)))
        return out


class _TinyTextBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyTextAttn(width)
        self.mlp = _TinyTextMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.attn(x)
        m: torch.Tensor = self.mlp(h)
        return x + m


class _TinyTransformer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList(
            [_TinyTextBlock(width), _TinyTextBlock(width)]
        )


class _TinyText(nn.Module):
    def __init__(self, width: int, vocab: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.transformer = _TinyTransformer(width)
        self.proj = nn.Linear(width, width)


class _TinySiglip2(nn.Module):
    """Minimal SigLIP 2 structural twin matching open_clip TimmModel paths."""

    def __init__(self, width: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(2.3))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))
        self.visual = _TinyVisual(width)
        self.text = _TinyText(width, vocab)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.visual.trunk.forward_head(
            self.visual.trunk.forward_features(images)
        )

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.text.embed(tokens)
        for block in self.text.transformer.resblocks:
            h = block(h)
        out: torch.Tensor = self.text.proj(h.mean(dim=1))
        return out


def test_apply_casp_adapters_zero_init_and_unfreezes_attn_pool() -> None:
    torch.manual_seed(0)
    model = _TinySiglip2()
    images = torch.randn(3, 3, 4, 4)
    tokens = torch.randint(0, 32, (4, 6))
    with torch.no_grad():
        base_im = model.encode_image(images).clone()
        base_tx = model.encode_text(tokens).clone()

    handle = casp.apply_casp_adapters(model, rank=4, alpha=8.0)
    assert handle.vision_blocks == 2
    assert handle.text_blocks == 2
    assert not model.logit_scale.requires_grad
    assert not model.logit_bias.requires_grad
    assert all(
        p.requires_grad for p in model.visual.trunk.attn_pool.parameters()
    )
    assert not model.visual.trunk.patch_proj.weight.requires_grad
    with torch.no_grad():
        assert torch.allclose(model.encode_image(images), base_im, atol=1e-6)
        assert torch.allclose(model.encode_text(tokens), base_tx, atol=1e-6)


def test_spatial_density_head_and_loss() -> None:
    torch.manual_seed(1)
    head = casp.SpatialDensityHead(width=16, hidden=8)
    patches = torch.randn(2, 16, 16, requires_grad=True)
    queries = torch.randn(2, 16)
    pred = head(patches, queries)
    assert pred.shape == (2, 16)
    assert float(pred.detach().min()) >= 0.0

    target = torch.zeros(2, 16)
    target[0, 5] = 3.0
    target[1, 10] = 5.0
    loss_none = casp.spatial_density_loss(
        pred, target, torch.tensor([False, False])
    )
    assert float(loss_none.detach()) == 0.0
    loss_zero = casp.spatial_density_loss(
        target, target, torch.tensor([True, True])
    )
    assert float(loss_zero.detach()) == pytest.approx(0.0, abs=1e-7)

    loss = casp.spatial_density_loss(pred, target, torch.tensor([True, False]))
    assert float(loss.detach()) > 0.0
    torch.autograd.backward(loss)
    assert patches.grad is not None
    assert float(patches.grad[0].abs().sum()) > 0.0
    assert float(patches.grad[1].abs().sum()) == 0.0


def test_spatial_density_head_initializes_near_realistic_total_count() -> None:
    torch.manual_seed(7)
    head = casp.SpatialDensityHead(width=64, hidden=32)
    patches = torch.randn(4, 576, 64)
    query = torch.randn(4, 64)
    with torch.no_grad():
        pred = head(patches, query)
    totals = pred.sum(dim=-1)
    assert float(totals.min()) > 1.0
    assert float(totals.max()) < 15.0


def test_count_emd_loss_penalizes_ordinal_distance() -> None:
    target = torch.tensor([2])  # N = 4 (index 2 in 2..10)
    exact = torch.full((1, 9), -10.0)
    exact[0, 2] = 10.0
    off1 = torch.full((1, 9), -10.0)
    off1[0, 3] = 10.0
    off3 = torch.full((1, 9), -10.0)
    off3[0, 5] = 10.0

    l_exact = float(casp.count_emd_loss(exact, target))
    l_off1 = float(casp.count_emd_loss(off1, target))
    l_off3 = float(casp.count_emd_loss(off3, target))
    assert l_exact < 1e-4
    assert l_off1 == pytest.approx(1.0, abs=1e-3)
    assert l_off3 == pytest.approx(3.0, abs=1e-3)
    assert l_exact < l_off1 < l_off3


def test_anchor_and_distill_losses_are_zero_at_init() -> None:
    torch.manual_seed(2)
    f0 = torch.randn(8, 16)
    g0 = torch.randn(8, 16)
    assert float(casp.anchor_loss(f0, g0, f0, g0)) == pytest.approx(
        0.0, abs=1e-6
    )
    assert float(
        casp.similarity_distill_loss(f0, g0, f0, g0, temperature=10.0)
    ) == pytest.approx(0.0, abs=1e-6)

    f1 = (f0 + 0.3 * torch.randn_like(f0)).requires_grad_(True)
    g1 = (g0 + 0.3 * torch.randn_like(g0)).requires_grad_(True)
    l_anc = casp.anchor_loss(f1, g1, f0, g0)
    l_kl = casp.similarity_distill_loss(f1, g1, f0, g0, temperature=10.0)
    assert float(l_anc.detach()) > 0.0
    assert float(l_kl.detach()) > 0.0
    torch.autograd.backward(l_anc + l_kl)
    assert f1.grad is not None
    assert float(f1.grad.abs().sum()) > 0.0
    assert g1.grad is not None
    assert float(g1.grad.abs().sum()) > 0.0


def test_wise_ft_interpolates_attn_pool_and_lora_and_excludes_aux_head() -> (
    None
):
    torch.manual_seed(3)
    model = _TinySiglip2()
    images = torch.randn(2, 3, 4, 4)
    tokens = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        base_im = model.encode_image(images).clone()
        base_tx = model.encode_text(tokens).clone()

    handle = casp.apply_casp_adapters(model, rank=4, alpha=8.0)
    with torch.no_grad():
        for p in casp.trainable_parameters(model):
            p.add_(0.15 * torch.randn_like(p))
        trained_im = model.encode_image(images).clone()
        trained_tx = model.encode_text(tokens).clone()
    assert not torch.allclose(trained_im, base_im, atol=1e-3)
    assert not torch.allclose(trained_tx, base_tx, atol=1e-3)

    saved = casp.casp_state_dict(model, handle)
    assert all("spatial" not in k for k in saved["lora"])
    assert all("spatial" not in k for k in saved["attn_pool"])

    casp.apply_wise_ft(model, handle, saved, alpha_vis=0.0, alpha_text=0.0)
    with torch.no_grad():
        assert torch.allclose(model.encode_image(images), base_im, atol=1e-6)
        assert torch.allclose(model.encode_text(tokens), base_tx, atol=1e-6)

    casp.apply_wise_ft(model, handle, saved, alpha_vis=1.0, alpha_text=1.0)
    with torch.no_grad():
        assert torch.allclose(model.encode_image(images), trained_im, atol=1e-6)
        assert torch.allclose(model.encode_text(tokens), trained_tx, atol=1e-6)

    casp.apply_wise_ft(model, handle, saved, alpha_vis=0.5, alpha_text=0.0)
    with torch.no_grad():
        mid_im = model.encode_image(images)
        mid_tx = model.encode_text(tokens)
        assert torch.allclose(mid_tx, base_tx, atol=1e-6)
        assert not torch.allclose(mid_im, base_im, atol=1e-4)
        assert not torch.allclose(mid_im, trained_im, atol=1e-4)


def test_select_wise_ft_respects_retention_guard() -> None:
    grid = [
        casp.WiseFtPoint(
            0.0,
            0.0,
            d_nat_top1=0.78,
            d_b_top1=0.60,
            d_b_rho=0.30,
            d_ret_r1=85.0,
        ),
        casp.WiseFtPoint(
            1.0,
            1.0,
            d_nat_top1=0.92,
            d_b_top1=0.80,
            d_b_rho=0.60,
            d_ret_r1=82.5,
        ),
        casp.WiseFtPoint(
            0.6,
            0.4,
            d_nat_top1=0.88,
            d_b_top1=0.76,
            d_b_rho=0.55,
            d_ret_r1=84.3,
        ),
        casp.WiseFtPoint(
            0.8,
            0.5,
            d_nat_top1=0.88,
            d_b_top1=0.75,
            d_b_rho=0.54,
            d_ret_r1=84.4,
        ),
    ]
    chosen = casp.select_wise_ft(grid, base_d_ret=85.0, max_ret_drop=1.0)
    assert chosen.alpha_vis == pytest.approx(0.6)
    assert chosen.alpha_text == pytest.approx(0.4)


def test_casp_gradient_cache_matches_full_batch_exact() -> None:
    torch.manual_seed(7)
    model_full = _TinySiglip2()
    handle_full = casp.apply_casp_adapters(model_full, rank=4, alpha=8.0)
    head_full = casp.SpatialDensityHead(width=16, hidden=8)
    with torch.no_grad():
        for p in casp.trainable_parameters(model_full):
            p.add_(0.05 * torch.randn_like(p))

    model_gc = copy.deepcopy(model_full)
    head_gc = copy.deepcopy(head_full)

    batch = casp.CaspBatch(
        count_images=torch.randn(6, 3, 4, 4),
        count_tokens=torch.randint(0, 32, (6, 9, 5)),
        count_target=torch.tensor([0, 2, 4, 6, 7, 8]),
        query_tokens=torch.randint(0, 32, (6, 5)),
        density_targets=torch.rand(6, 16),
        has_density=torch.tensor([True, True, False, True, False, True]),
        replay_images=torch.randn(8, 3, 4, 4),
        replay_tokens=torch.randint(0, 32, (8, 5)),
        teacher_replay_images=torch.randn(8, 16),
        teacher_replay_texts=torch.randn(8, 16),
    )
    weights = casp.CaspLossWeights(
        lambda_ord=0.5,
        lambda_sp=0.25,
        lambda_emb=1.0,
        lambda_sim=0.5,
        distill_temp=10.0,
    )
    settings = casp.CaspTrainSettings(
        micro_count=2, micro_replay=4, device=torch.device("cpu")
    )

    loss_full = casp.casp_full_backward(model_full, head_full, batch, weights)
    loss_gc = casp.casp_gradient_cache_backward(
        model_gc, head_gc, batch, weights, settings
    )
    assert float(loss_gc.total) == pytest.approx(
        float(loss_full.total), rel=1e-5
    )
    assert float(loss_gc.spatial) == pytest.approx(
        float(loss_full.spatial), rel=1e-5
    )

    params_full = [
        *casp.trainable_parameters(model_full),
        *head_full.parameters(),
    ]
    params_gc = [*casp.trainable_parameters(model_gc), *head_gc.parameters()]
    assert len(params_full) == len(params_gc)
    for pf, pg in zip(params_full, params_gc, strict=True):
        assert pf.grad is not None
        assert pg.grad is not None
        assert torch.allclose(pf.grad, pg.grad, atol=1e-5, rtol=1e-4)
    assert handle_full.vision_blocks == 2
