"""Tests for native `open_clip.CLIP` ViT-L/14 LoRA adapters and trainer."""

from __future__ import annotations

import copy
import dataclasses
import pathlib
from typing import Any
from typing import cast

import pytest
import torch
from torch import nn

from clipfam import phase6_casp as casp
from clipfam import phase6_train_run as p6_train
from clipfam import phase7e_lora as lora7e


class _TinyResBlockAttn(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.randn(3 * width, width) * 0.05)
        self.out_proj = nn.Linear(width, width, bias=False)


class _TinyResBlockMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 2 * width, bias=False)
        self.c_proj = nn.Linear(2 * width, width, bias=False)


class _TinyResidualAttentionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyResBlockAttn(width)
        self.mlp = _TinyResBlockMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = torch.nn.functional.linear(x, self.attn.in_proj_weight)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.attn.out_proj(q)
        out: torch.Tensor = x + self.mlp.c_proj(torch.relu(self.mlp.c_fc(x)))
        return out


class _TinyNativeClip(nn.Module):
    """Minimal native `open_clip.CLIP` with no `visual.trunk` or `text`."""

    def __init__(
        self,
        width: int = 8,
        vocab: int = 32,
        n_vis: int = 2,
        n_txt: int = 2,
    ) -> None:
        super().__init__()
        self.visual = nn.Module()
        self.visual.patch = nn.Linear(3, width, bias=False)
        vis_tf = nn.Module()
        vis_tf.resblocks = nn.ModuleList(
            [_TinyResidualAttentionBlock(width) for _ in range(n_vis)]
        )
        self.visual.transformer = vis_tf

        self.token_embedding = nn.Embedding(vocab, width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(
            [_TinyResidualAttentionBlock(width) for _ in range(n_txt)]
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.5))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        b = images.shape[0]
        patches = images.reshape(b, 3, -1).transpose(1, 2)
        h = cast(torch.Tensor, cast(Any, self.visual).patch(patches))
        for block in cast(Any, self.visual).transformer.resblocks:
            h = cast(torch.Tensor, block(h))
        return h.mean(dim=1)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        h = cast(torch.Tensor, self.token_embedding(tokens).mean(dim=1))
        for block in cast(Any, self.transformer).resblocks:
            h = cast(torch.Tensor, block(h))
        return h


def _make_batch() -> lora7e.NativeClipBatch:
    gen = torch.Generator().manual_seed(77)
    return lora7e.NativeClipBatch(
        count_images=torch.randn(6, 3, 2, 2, generator=gen),
        count_tokens=torch.randint(1, 30, (6, 9, 4), generator=gen),
        count_target=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long),
        replay_images=torch.randn(8, 3, 2, 2, generator=gen),
        replay_tokens=torch.randint(1, 30, (8, 4), generator=gen),
    )


def test_stage7e_arms_registry_covers_all_12_arms() -> None:
    names = [arm.run_name for arm in lora7e.STAGE7E_ARMS]
    assert names == [
        "p7e-l14-core-seed1",
        "p7e-l14-core-seed2",
        "p7e-l14-core-seed3",
        "p7e-l14-nat-seed1",
        "p7e-l14-nat-seed2",
        "p7e-l14-nat-seed3",
        "p7e-l14-norep-seed1",
        "p7e-l14-norep-seed2",
        "p7e-l14-norep-seed3",
        "p7e-dfn-core-seed1",
        "p7e-dfn-core-seed2",
        "p7e-dfn-core-seed3",
    ]
    assert lora7e.ARMS_BY_NAME["p7e-l14-core-seed1"].full_imagenet_50k is True
    assert lora7e.ARMS_BY_NAME["p7e-l14-core-seed2"].full_imagenet_50k is False
    assert (
        lora7e.ARMS_BY_NAME["p7e-l14-nat-seed1"].count_sampling
        == lora7e.SAMPLING_NATURAL
    )
    assert lora7e.ARMS_BY_NAME["p7e-l14-norep-seed1"].lambda_rep == 0.0
    assert lora7e.ARMS_BY_NAME["p7e-l14-norep-seed1"].full_imagenet_50k is True
    assert lora7e.ARMS_BY_NAME["p7e-dfn-core-seed1"].full_imagenet_50k is True


def test_stage7f_arms_change_one_setting_of_the_recipe() -> None:
    changed = {
        "p7f-dfn-reponly-seed2": {"lambda_count": 0.0},
        "p7f-dfn-norep-seed2": {"lambda_rep": 0.0},
        "p7f-l14-long-seed2": {"steps": 1200},
        "p7f-l14-text-seed2": {
            "adapt_vision": False,
            "alpha_vis_grid": [0.0],
        },
    }
    assert len(lora7e.STAGE7F_ARMS) == 3 * len(changed)
    for name, want in changed.items():
        arm = lora7e.ARMS_BY_NAME[name].as_dict()
        recipe = "p7e-dfn-core-seed2" if "dfn" in name else "p7e-l14-core-seed2"
        core = lora7e.ARMS_BY_NAME[recipe].as_dict()
        diff = {k: v for k, v in arm.items() if v != core[k]}
        for key in ("run_name", "arm_family"):
            diff.pop(key)
        assert diff == want


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_long_arm_continues_the_replay_stream_of_the_recipe(seed: int) -> None:
    core = lora7e.ARMS_BY_NAME[f"p7e-l14-core-seed{seed}"]
    long = lora7e.ARMS_BY_NAME[f"p7f-l14-long-seed{seed}"]
    starts = [lora7e.replay_start(core, step, 200_000) for step in range(400)]
    assert starts[0] == seed * 51_200
    assert starts == [
        lora7e.replay_start(long, step, 200_000) for step in range(400)
    ]


def test_apply_wise_ft_and_merge_preserve_exact_outputs_and_zero_overhead() -> (
    None
):
    torch.manual_seed(11)
    model = _TinyNativeClip(width=8, n_vis=2, n_txt=2)
    base_params = sum(p.numel() for p in model.parameters())
    imgs = torch.randn(4, 3, 2, 2)
    toks = torch.randint(1, 30, (4, 4))
    with torch.no_grad():
        base_im = model.encode_image(imgs)
        base_tx = model.encode_text(toks)

    handle = lora7e.apply_native_clip_lora(model, rank=2, alpha=4.0, seed=0)
    assert handle.vision_blocks == 2
    assert handle.text_blocks == 2
    assert not hasattr(model, "text")
    assert not hasattr(model.visual, "trunk")

    counts = lora7e.count_native_clip_parameters(model, handle)
    assert counts["base_total"] == base_params
    assert counts["vision_lora"] > 0
    assert counts["text_lora"] > 0

    with torch.no_grad():
        assert torch.allclose(model.encode_image(imgs), base_im, atol=1e-6)
        assert torch.allclose(model.encode_text(toks), base_tx, atol=1e-6)

    # Perturb LoRA B weights so delta is non-zero and check merge parity.
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, casp.CaspLoraDelta):
                mod.lora_b.fill_(0.1 if name.startswith("visual.") else -0.05)

    state = lora7e.native_clip_state_dict(model, handle)
    assert lora7e.has_text_lora(state) is True
    assert lora7e.has_text_lora({"lora": state["lora"]}) is True
    assert any(k.startswith("transformer.resblocks.") for k in state["lora"])

    lora7e.apply_native_wise_ft(
        model, handle, state, alpha_vis=0.75, alpha_text=0.5
    )
    with torch.no_grad():
        unmerged_im = model.encode_image(imgs)
        unmerged_tx = model.encode_text(toks)
    assert not torch.allclose(unmerged_im, base_im, atol=1e-4)
    assert not torch.allclose(unmerged_tx, base_tx, atol=1e-4)

    removed = lora7e.merge_native_clip_lora(
        model, handle, state, alpha_vis=0.75, alpha_text=0.5
    )
    assert removed == (2 + 2) * 4
    assert sum(p.numel() for p in model.parameters()) == base_params
    with torch.no_grad():
        assert torch.allclose(model.encode_image(imgs), unmerged_im, atol=1e-6)
        assert torch.allclose(model.encode_text(toks), unmerged_tx, atol=1e-6)


@pytest.mark.parametrize(
    ("lambda_rep", "lambda_count", "adapt_vision"),
    [(1.0, 1.0, True), (0.0, 1.0, True), (1.0, 0.0, True), (1.0, 1.0, False)],
)
def test_native_gradient_cache_matches_full_backward(
    lambda_rep: float, lambda_count: float, adapt_vision: bool
) -> None:
    torch.manual_seed(17)
    base = _TinyNativeClip(width=8, n_vis=2, n_txt=2)
    m_full = copy.deepcopy(base)
    m_cache = copy.deepcopy(base)
    lora7e.apply_native_clip_lora(
        m_full, rank=2, alpha=4.0, adapt_vision=adapt_vision, seed=0
    )
    lora7e.apply_native_clip_lora(
        m_cache, rank=2, alpha=4.0, adapt_vision=adapt_vision, seed=0
    )
    batch = _make_batch()

    p_full = lora7e.native_std_lora_full_backward(
        m_full, batch, lambda_rep=lambda_rep, lambda_count=lambda_count
    )
    p_cache = lora7e.native_std_lora_gradient_cache_backward(
        m_cache,
        batch,
        lambda_rep=lambda_rep,
        lambda_count=lambda_count,
        settings=casp.CaspTrainSettings(
            micro_count=2, micro_replay=3, device=torch.device("cpu")
        ),
    )

    assert torch.allclose(p_full.total, p_cache.total, atol=1e-5)
    assert torch.allclose(p_full.count_ce, p_cache.count_ce, atol=1e-5)
    assert torch.allclose(p_full.distill, p_cache.distill, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(
        m_full.named_parameters(), m_cache.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n1
    trained = {
        n.split(".")[0]
        for n, p in m_cache.named_parameters()
        if p.requires_grad and p.grad is not None and bool(p.grad.any())
    }
    assert trained == (
        {"visual", "transformer"} if adapt_vision else {"transformer"}
    )
    if lambda_count == 0.0:
        swapped = dataclasses.replace(
            batch, count_target=batch.count_target.flip(0)
        )
        m_other = copy.deepcopy(base)
        lora7e.apply_native_clip_lora(m_other, rank=2, alpha=4.0, seed=0)
        lora7e.native_std_lora_full_backward(
            m_other, swapped, lambda_rep=lambda_rep, lambda_count=0.0
        )
        for p1, p2 in zip(
            m_cache.parameters(), m_other.parameters(), strict=True
        ):
            if p1.requires_grad:
                assert p1.grad is not None
                assert p2.grad is not None
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_natural_count_sampler_follows_pool_frequency_and_records() -> None:
    pools = {
        "coco_grounded": {
            2: [f"g2_{i}" for i in range(90)],
            10: [f"g10_{i}" for i in range(10)],
        },
        "natural": {
            2: [f"n2_{i}" for i in range(50)],
            10: [f"n10_{i}" for i in range(50)],
        },
    }
    arm = dataclasses.replace(
        lora7e.ARMS_BY_NAME["p7e-l14-nat-seed1"],
        steps=10,
        per_count=4,
    )
    sampler = lora7e.count_sampler(arm, pools)
    schedule = [sampler.draw() for _ in range(arm.steps)]
    rec = lora7e.sampling_record(arm, pools, schedule)
    assert rec["slots"] == 360
    assert rec["slots_total"]["2"] > rec["slots_total"]["10"]
    assert (
        rec["slots_by_source"]["coco_grounded"]["2"]
        > (rec["slots_by_source"]["coco_grounded"]["10"])
    )


def test_train_stage7e_loop_saves_step_adapters_resumes_and_selects(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(23)
    base = _TinyNativeClip(width=8, n_vis=1, n_txt=1)
    model_part1 = copy.deepcopy(base)
    handle1 = lora7e.apply_native_clip_lora(
        model_part1, rank=2, alpha=4.0, seed=1
    )
    batch = _make_batch()
    calls = {"eval": 0}

    def eval_dev(m: nn.Module) -> p6_train.DevSuiteMetrics:
        del m
        calls["eval"] += 1
        return p6_train.DevSuiteMetrics(
            d_nat_top1=0.50 + 0.001 * calls["eval"],
            d_nat_correct=50,
            d_nat_items=100,
            d_nat_per_count={"2": 0.5},
            d_b_top1=0.30,
            d_b_rho=0.55,
            d_b_items=100,
            d_ret_r1=70.0,
            d_ret_hits=70,
            d_ret_items=100,
        )

    arm_2 = lora7e.Stage7EArmSpec(
        run_name="p7e-smoke",
        base_name="l14-openai",
        arm_family="core",
        seed=1,
        steps=2,
        lr_schedule_steps=12,
        eval_every=2,
        save_every=2,
        micro_count=3,
        micro_replay=4,
        alpha_vis_grid=(0.5, 1.0),
        alpha_text_grid=(0.5, 1.0),
    )
    summary_part1 = lora7e.train_stage7e_loop(
        model=model_part1,
        handle=handle1,
        batch_for_step=lambda _s: batch,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev,
        arm=arm_2,
        out_dir=tmp_path,
        base_d_ret=70.0,
        device=torch.device("cpu"),
    )
    assert summary_part1["resumed_from_step"] == 0
    assert summary_part1["final_step"] == 2
    assert (tmp_path / "checkpoint-step-00002.pt").is_file()
    assert (tmp_path / "adapter-step-00002.pt").is_file()

    # Resume into a fresh model instance from step 2 to step 4, from a
    # checkpoint written before the fields of the Stage 7F arms existed.
    ckpt = tmp_path / "checkpoint-step-00002.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    del saved["arm_config"]["lambda_count"], saved["arm_config"]["adapt_vision"]
    torch.save(saved, ckpt)
    model_part2 = copy.deepcopy(base)
    handle2 = lora7e.apply_native_clip_lora(
        model_part2, rank=2, alpha=4.0, seed=1
    )
    arm_4 = dataclasses.replace(arm_2, steps=4)
    summary = lora7e.train_stage7e_loop(
        model=model_part2,
        handle=handle2,
        batch_for_step=lambda _s: batch,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev,
        arm=arm_4,
        out_dir=tmp_path,
        base_d_ret=70.0,
        device=torch.device("cpu"),
    )
    assert summary["resumed_from_step"] == 2
    assert summary["final_step"] == 4
    assert (tmp_path / "adapter-step-00004.pt").is_file()
    assert (tmp_path / "selected_inference.pt").is_file()
    assert (tmp_path / "wise_ft.json").is_file()

    sel = torch.load(
        tmp_path / "selected_inference.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert lora7e.has_text_lora(sel) is True
    assert sel["base_name"] == "l14-openai"


def test_real_open_clip_class_accepts_native_lora_and_grad_checkpoint() -> None:
    """Verifies real `open_clip.model.CLIP` grad-cache and merge parity."""
    import open_clip.model as oc_model

    torch.manual_seed(31)
    base = oc_model.CLIP(
        embed_dim=32,
        vision_cfg={
            "image_size": 32,
            "layers": 2,
            "width": 64,
            "head_width": 32,
            "patch_size": 16,
        },
        text_cfg={
            "context_length": 8,
            "vocab_size": 64,
            "width": 64,
            "heads": 2,
            "layers": 2,
        },
    )
    m_full = copy.deepcopy(base)
    m_cache = copy.deepcopy(base)
    m_cache.set_grad_checkpointing(True)
    lora7e.apply_native_clip_lora(m_full, rank=4, alpha=8.0, seed=0)
    handle = lora7e.apply_native_clip_lora(m_cache, rank=4, alpha=8.0, seed=0)
    assert handle.vision_blocks == 2
    assert handle.text_blocks == 2
    counts = lora7e.count_native_clip_parameters(m_cache, handle)
    assert counts["vision_lora"] > 0
    assert counts["text_lora"] > 0

    gen = torch.Generator().manual_seed(91)
    batch = lora7e.NativeClipBatch(
        count_images=torch.randn(4, 3, 32, 32, generator=gen),
        count_tokens=torch.randint(1, 60, (4, 9, 8), generator=gen),
        count_target=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        replay_images=torch.randn(4, 3, 32, 32, generator=gen),
        replay_tokens=torch.randint(1, 60, (4, 8), generator=gen),
    )
    p_full = lora7e.native_std_lora_full_backward(m_full, batch, lambda_rep=1.0)
    p_cache = lora7e.native_std_lora_gradient_cache_backward(
        m_cache,
        batch,
        lambda_rep=1.0,
        settings=casp.CaspTrainSettings(
            micro_count=2, micro_replay=2, device=torch.device("cpu")
        ),
    )
    assert torch.isfinite(p_cache.total)
    assert torch.allclose(p_full.total, p_cache.total, atol=1e-5)
    vis_nonzero = 0
    txt_nonzero = 0
    for (n1, p1), (n2, p2) in zip(
        m_full.named_parameters(), m_cache.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n1
            if float(p2.grad.abs().sum()) > 0.0:
                if n1.startswith("visual."):
                    vis_nonzero += 1
                else:
                    txt_nonzero += 1
    assert vis_nonzero > 0
    assert txt_nonzero > 0

    # Make LoRA B non-zero and verify unmerged vs merged output parity.
    with torch.no_grad():
        for name, mod in m_cache.named_modules():
            if isinstance(mod, casp.CaspLoraDelta):
                mod.lora_b.fill_(0.05 if name.startswith("visual.") else -0.04)
    state = lora7e.native_clip_state_dict(m_cache, handle)
    m_cache.eval()
    lora7e.apply_native_wise_ft(
        m_cache, handle, state, alpha_vis=0.9, alpha_text=0.75
    )
    with torch.no_grad():
        unmerged_im = m_cache.encode_image(batch.count_images)
        unmerged_tx = m_cache.encode_text(batch.replay_tokens)
    removed = lora7e.merge_native_clip_lora(
        m_cache, handle, state, alpha_vis=0.9, alpha_text=0.75
    )
    assert removed == (2 + 2) * 4
    with torch.no_grad():
        merged_im = m_cache.encode_image(batch.count_images)
        merged_tx = m_cache.encode_text(batch.replay_tokens)
    assert torch.allclose(unmerged_im, merged_im, atol=1e-5)
    assert torch.allclose(unmerged_tx, merged_tx, atol=1e-5)
