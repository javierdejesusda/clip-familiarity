"""Tests for the Phase 5 step-B LoRA adapters (arms B4a and B4b)."""

import math

from open_clip.model import CustomTextCLIP
import pytest
import torch
from torch.nn.utils import parametrize

from clipfam import phase5_lora as lora

_DIM = 16
_DEPTH = 2
_CONTEXT = 8


def _tiny_model() -> CustomTextCLIP:
    torch.manual_seed(0)
    return CustomTextCLIP(
        embed_dim=_DIM,
        vision_cfg={
            "image_size": 32,
            "timm_model_name": "vit_base_patch16_siglip_224",
            "timm_model_pretrained": False,
            "timm_pool": "map",
            "timm_proj": "none",
            "timm_model_kwargs": {
                "depth": _DEPTH,
                "embed_dim": _DIM,
                "num_heads": 2,
                "img_size": 32,
                "patch_size": 16,
            },
        },
        text_cfg={
            "context_length": _CONTEXT,
            "vocab_size": 50,
            "width": _DIM,
            "heads": 2,
            "layers": _DEPTH,
            "no_causal_mask": True,
            "proj_bias": True,
            "pool_type": "last",
        },
        init_logit_bias=-10.0,
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    images = torch.randn(3, 3, 32, 32, generator=generator)
    tokens = torch.randint(1, 50, (3, _CONTEXT), generator=generator)
    return images, tokens


def _outputs(model: CustomTextCLIP) -> tuple[torch.Tensor, torch.Tensor]:
    images, tokens = _inputs()
    model.eval()
    with torch.no_grad():
        return model.encode_image(images), model.encode_text(tokens)


def _perturb(model: CustomTextCLIP) -> None:
    with torch.no_grad():
        for parameter in lora.trainable_parameters(model):
            parameter.add_(0.1 * torch.randn_like(parameter))


def test_scale_is_alpha_over_rank() -> None:
    assert (lora.RANK, lora.ALPHA, lora.SCALE) == (16, 32, 2.0)


def test_adapted_model_equals_frozen_model_at_step_zero() -> None:
    for arm in lora.ARMS:
        model = _tiny_model()
        before = _outputs(model)
        lora.apply_lora(model, arm)
        after = _outputs(model)
        assert torch.equal(before[0], after[0])
        assert torch.equal(before[1], after[1])


def test_b4a_adapts_vision_blocks_only() -> None:
    model = _tiny_model()
    counts = lora.apply_lora(model, lora.B4A)
    # qkv 3 x (D + D), proj D + D, fc1 and fc2 D + 4D each: 18 D per rank.
    per_block = lora.RANK * 18 * _DIM
    assert counts == lora.AdapterCounts(
        vision_blocks=_DEPTH,
        text_blocks=0,
        adapters=4 * _DEPTH,
        low_rank_pairs=6 * _DEPTH,
        parameters=per_block * _DEPTH,
    )
    assert lora.adapter_counts(model) == counts
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    assert names
    assert all(name.startswith("visual.trunk.blocks.") for name in names)
    assert all("lora_" in name for name in names)


def test_b4b_adapts_vision_and_text_blocks() -> None:
    model = _tiny_model()
    counts = lora.apply_lora(model, lora.B4B)
    assert counts.vision_blocks == _DEPTH
    assert counts.text_blocks == _DEPTH
    assert counts.adapters == 8 * _DEPTH
    assert counts.low_rank_pairs == 12 * _DEPTH
    trainable = lora.trainable_parameters(model)
    assert counts.parameters == sum(p.numel() for p in trainable)
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    assert any(name.startswith("text.transformer.resblocks.") for name in names)


@pytest.mark.parametrize("arm", lora.ARMS)
def test_everything_but_the_adapters_is_frozen(arm: str) -> None:
    model = _tiny_model()
    lora.apply_lora(model, arm)
    frozen = {
        name for name, p in model.named_parameters() if not p.requires_grad
    }
    assert {"logit_scale", "logit_bias"} <= frozen
    assert any(name.startswith("visual.trunk.attn_pool.") for name in frozen)
    assert all(
        not p.requires_grad
        for name, p in model.named_parameters()
        if "attn_pool" in name or "embed" in name or "norm" in name
    )
    assert not any(
        parametrize.is_parametrized(module)
        for module in model.visual.trunk.attn_pool.modules()
    )


def test_adapters_cover_q_k_v_output_and_mlp_of_every_block() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)
    for block in model.visual.trunk.blocks:
        assert block.attn.qkv.parametrizations.weight[0].parts == 3
        for linear in (block.attn.proj, block.mlp.fc1, block.mlp.fc2):
            assert linear.parametrizations.weight[0].parts == 1
    for block in model.text.transformer.resblocks:
        assert block.attn.parametrizations.in_proj_weight[0].parts == 3
        for linear in (block.attn.out_proj, block.mlp.c_fc, block.mlp.c_proj):
            assert linear.parametrizations.weight[0].parts == 1


def test_initialization_is_kaiming_uniform_a_and_zero_b() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)
    delta = model.visual.trunk.blocks[0].mlp.fc1.parametrizations.weight[0]
    bound = 1.0 / math.sqrt(_DIM)
    assert delta.lora_b.abs().max().item() == 0.0
    assert delta.lora_a.abs().max().item() <= bound
    assert delta.lora_a.abs().max().item() > 0.5 * bound
    assert delta.lora_a.shape == (1, lora.RANK, _DIM)
    assert delta.lora_b.shape == (1, 4 * _DIM, lora.RANK)


def test_adapters_are_drawn_in_sequence_from_one_seeded_generator() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)
    blocks = model.visual.trunk.blocks
    first = blocks[0].mlp.fc1.parametrizations.weight[0].lora_a
    second = blocks[1].mlp.fc1.parametrizations.weight[0].lora_a
    assert not torch.equal(first, second)
    qkv = blocks[0].attn.qkv.parametrizations.weight[0].lora_a
    assert not torch.equal(qkv[0], qkv[1])
    other = _tiny_model()
    lora.apply_lora(other, lora.B4B)
    state, again = lora.lora_state_dict(model), lora.lora_state_dict(other)
    assert all(torch.equal(state[k], again[k]) for k in state)


def test_each_fused_part_has_its_own_adapter() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4A)
    qkv = model.visual.trunk.blocks[0].attn.qkv
    delta = qkv.parametrizations.weight[0]
    original = qkv.parametrizations.weight.original.detach().clone()
    with torch.no_grad():
        delta.lora_b[1].fill_(1.0)
    change = qkv.weight.detach() - original
    assert torch.equal(change[:_DIM], torch.zeros(_DIM, _DIM))
    assert torch.equal(change[2 * _DIM :], torch.zeros(_DIM, _DIM))
    expected = lora.SCALE * torch.ones(_DIM, lora.RANK) @ delta.lora_a[1]
    torch.testing.assert_close(change[_DIM : 2 * _DIM], expected.detach())


def test_reset_lora_restores_the_seeded_initialization() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)
    first = lora.lora_state_dict(model)
    before = _outputs(model)
    _perturb(model)
    assert not torch.equal(_outputs(model)[0], before[0])
    lora.reset_lora(model)
    restored = lora.lora_state_dict(model)
    assert restored.keys() == first.keys()
    assert all(torch.equal(restored[k], first[k]) for k in first)
    assert torch.equal(_outputs(model)[0], before[0])


def test_lora_state_dict_round_trip() -> None:
    source = _tiny_model()
    lora.apply_lora(source, lora.B4B)
    _perturb(source)
    state = lora.lora_state_dict(source)
    assert state
    assert all("lora_" in key for key in state)
    target = _tiny_model()
    lora.apply_lora(target, lora.B4B)
    assert not torch.equal(_outputs(target)[1], _outputs(source)[1])
    lora.load_lora_state_dict(target, state)
    assert torch.equal(_outputs(target)[0], _outputs(source)[0])
    assert torch.equal(_outputs(target)[1], _outputs(source)[1])


def test_load_lora_state_dict_rejects_other_keys() -> None:
    source = _tiny_model()
    lora.apply_lora(source, lora.B4B)
    target = _tiny_model()
    lora.apply_lora(target, lora.B4A)
    with pytest.raises(ValueError, match="LoRA keys"):
        lora.load_lora_state_dict(target, lora.lora_state_dict(source))


def test_unknown_arm_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown arm"):
        lora.apply_lora(_tiny_model(), "B3")


def test_apply_lora_twice_is_rejected() -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4A)
    with pytest.raises(ValueError, match="already"):
        lora.apply_lora(model, lora.B4A)
