"""Tests for Phase 7B CASP ablations, seeded head, and std-LoRA backward."""

import collections
import copy
import dataclasses
import pathlib
from typing import Any
from typing import cast

import pytest
import torch
from torch import nn

from clipfam import phase6_casp as casp
from clipfam import phase6_data as data6
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_casp as casp7


class _TinyAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)


class _TinyMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, 2 * width, bias=False)
        self.fc2 = nn.Linear(2 * width, width, bias=False)


class _TinyVisionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyAttention(width)
        self.mlp = _TinyMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.attn.qkv(x)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.attn.proj(q)
        out: torch.Tensor = x + self.mlp.fc2(torch.relu(self.mlp.fc1(x)))
        return out


class _TinyTextAttn(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.randn(3 * width, width) * 0.05)
        self.out_proj = nn.Linear(width, width, bias=False)


class _TinyTextMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 2 * width, bias=False)
        self.c_proj = nn.Linear(2 * width, width, bias=False)


class _TinyTextBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyTextAttn(width)
        self.mlp = _TinyTextMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = torch.nn.functional.linear(x, self.attn.in_proj_weight)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.attn.out_proj(q)
        out: torch.Tensor = x + self.mlp.c_proj(torch.relu(self.mlp.c_fc(x)))
        return out


class _TinyTrunk(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.patch = nn.Linear(3, width, bias=False)
        self.blocks = nn.ModuleList([_TinyVisionBlock(width)])
        self.attn_pool = nn.Linear(width, width, bias=False)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        # (B, 3, 2, 2) -> (B, 4, width)
        b = images.shape[0]
        patches = images.reshape(b, 3, -1).transpose(1, 2)
        h = cast(torch.Tensor, self.patch(patches))
        for block in self.blocks:
            h = cast(torch.Tensor, block(h))
        return h

    def forward_head(self, patches: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.attn_pool(patches.mean(dim=1)))


class _TinyDualEncoder(nn.Module):
    def __init__(self, width: int = 8, vocab: int = 32) -> None:
        super().__init__()
        self.visual = nn.Module()
        self.visual.trunk = _TinyTrunk(width)
        self.text = nn.Module()
        self.text.emb = nn.Embedding(vocab, width)
        transformer = nn.Module()
        transformer.resblocks = nn.ModuleList([_TinyTextBlock(width)])
        self.text.transformer = transformer
        self.logit_scale = nn.Parameter(torch.tensor(2.0))
        self.logit_bias = nn.Parameter(torch.tensor(-5.0))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        trunk: _TinyTrunk = self.visual.trunk  # type: ignore[assignment]
        return trunk.forward_head(trunk.forward_features(images))

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        emb = cast(nn.Embedding, self.text.emb)
        h = cast(torch.Tensor, emb(tokens).mean(dim=1))
        transformer: Any = self.text.transformer
        for block in transformer.resblocks:
            h = cast(torch.Tensor, block(h))
        return h


def _make_batch(width: int = 8) -> casp.CaspBatch:
    gen = torch.Generator().manual_seed(123)
    return casp.CaspBatch(
        count_images=torch.randn(6, 3, 2, 2, generator=gen),
        count_tokens=torch.randint(1, 30, (6, 9, 4), generator=gen),
        count_target=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long),
        query_tokens=torch.randint(1, 30, (6, 4), generator=gen),
        density_targets=torch.rand(6, 4, generator=gen),
        has_density=torch.tensor([True, True, False, True, False, False]),
        replay_images=torch.randn(8, 3, 2, 2, generator=gen),
        replay_tokens=torch.randint(1, 30, (8, 4), generator=gen),
        teacher_replay_images=torch.randn(8, width, generator=gen),
        teacher_replay_texts=torch.randn(8, width, generator=gen),
    )


def test_stage7b_arms_registry_contains_all_nine_preregistered_arms() -> None:
    names = [arm.run_name for arm in casp7.STAGE7B_ARMS]

    assert names == [
        "p7-abl-std-lora",
        "p7-abl-no-spatial",
        "p7-abl-no-composites",
        "p7-abl-frozen-pool",
        "p7-abl-no-emd",
        "p7-abl-no-distill",
        "p7-casp-gopt-seed1",
        "p7-casp-gopt-seed2",
        "p7-casp-so400m-seed0",
    ]
    assert 0.9 in casp7.PHASE7_ALPHA_TEXT_GRID
    assert casp7.ARMS_BY_NAME["p7-abl-std-lora"].mode == casp7.MODE_STD_LORA
    assert not casp7.ARMS_BY_NAME["p7-abl-frozen-pool"].unfreeze_attn_pool
    assert casp7.ARMS_BY_NAME["p7-abl-no-spatial"].lambda_sp == 0.0
    assert casp7.ARMS_BY_NAME["p7-abl-no-emd"].lambda_ord == 0.0
    assert casp7.ARMS_BY_NAME["p7-abl-no-distill"].lambda_emb == 0.0
    assert casp7.ARMS_BY_NAME["p7-abl-no-distill"].lambda_sim == 0.0
    assert (
        casp7.ARMS_BY_NAME["p7-abl-no-composites"].source_weights["composite"]
        == 0.0
    )
    assert casp7.ARMS_BY_NAME["p7-casp-so400m-seed0"].base_name == (
        "siglip2-so400m-384"
    )
    assert casp7.ARMS_BY_NAME["p7-casp-so400m-seed0"].steps == 1200


def test_make_seeded_density_head_is_deterministic_across_rng_states() -> None:
    torch.manual_seed(999)
    h1 = casp7.make_seeded_density_head(width=16, seed=2)
    torch.manual_seed(111)
    h2 = casp7.make_seeded_density_head(width=16, seed=2)
    h3 = casp7.make_seeded_density_head(width=16, seed=3)

    for key in h1.state_dict():
        assert torch.equal(h1.state_dict()[key], h2.state_dict()[key])
    assert not torch.equal(h1.patch_proj.weight, h3.patch_proj.weight)


def test_set_attn_pool_trainable_freezes_only_attn_pool() -> None:
    model = _TinyDualEncoder(width=8)
    casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)

    casp7.set_attn_pool_trainable(model, False)

    assert not any(
        p.requires_grad
        for p in model.get_submodule("visual.trunk.attn_pool").parameters()
    )
    assert any(p.requires_grad for p in model.parameters())


def test_std_lora_gradient_cache_matches_full_backward() -> None:
    torch.manual_seed(5)
    base = _TinyDualEncoder(width=8)
    m_full = copy.deepcopy(base)
    m_cache = copy.deepcopy(base)
    casp.apply_casp_adapters(m_full, rank=2, alpha=4.0, seed=0)
    casp.apply_casp_adapters(m_cache, rank=2, alpha=4.0, seed=0)
    casp7.set_attn_pool_trainable(m_full, False)
    casp7.set_attn_pool_trainable(m_cache, False)
    batch = _make_batch(width=8)

    parts_full = casp7.std_lora_full_backward(m_full, batch, lambda_rep=1.0)
    parts_cache = casp7.std_lora_gradient_cache_backward(
        m_cache,
        batch,
        lambda_rep=1.0,
        settings=casp.CaspTrainSettings(
            micro_count=2, micro_replay=3, device=torch.device("cpu")
        ),
    )

    assert torch.allclose(parts_full.total, parts_cache.total, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(
        m_full.named_parameters(), m_cache.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n1


def test_train_phase7_loop_respects_lr_schedule_and_exports_merged_state(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(3)
    model = _TinyDualEncoder(width=8)
    handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)
    head = casp7.make_seeded_density_head(width=8, seed=0)
    batch = _make_batch(width=8)

    def eval_dev(m: nn.Module) -> p6_train.DevSuiteMetrics:
        del m
        return p6_train.DevSuiteMetrics(
            d_nat_top1=0.45,
            d_nat_correct=45,
            d_nat_items=100,
            d_nat_per_count={"2": 0.5},
            d_b_top1=0.25,
            d_b_rho=0.5,
            d_b_items=100,
            d_ret_r1=73.0,
            d_ret_hits=73,
            d_ret_items=100,
        )

    arm = casp7.Phase7ArmSpec(
        run_name="p7-smoke",
        base_name="siglip2-gopt-384",
        steps=2,
        lr_schedule_steps=1200,
        eval_every=2,
        save_every=2,
        micro_count=3,
        micro_replay=4,
        alpha_vis_grid=(0.0, 0.9),
        alpha_text_grid=(0.9, 1.0),
    )

    summary = casp7.train_phase7_loop(
        model=model,
        handle=handle,
        density_head=head,
        batch_for_step=lambda _step: batch,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev,
        arm=arm,
        out_dir=tmp_path / "p7-smoke",
        base_d_ret=73.4,
        device=torch.device("cpu"),
    )

    assert summary["final_step"] == 2
    assert summary["lr_schedule_steps"] == 1200
    assert (tmp_path / "p7-smoke" / "selected_inference.pt").is_file()
    assert (tmp_path / "p7-smoke" / "wise_ft.json").is_file()
    assert summary["selected_wise_ft"]["alpha_text"] in (0.9, 1.0)


def test_build_phase7_optimizer_matches_phase6_decay_split_and_eps() -> None:
    model = _TinyDualEncoder(width=8)
    # Give attn_pool a bias so 1D no-decay splitting is tested directly.
    trunk: Any = model.visual.trunk
    trunk.attn_pool = nn.Linear(8, 8, bias=True)
    casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)
    head = casp7.make_seeded_density_head(width=8, seed=0)
    arm = casp7.ARMS_BY_NAME["p7-casp-gopt-seed1"]

    opt = casp7.build_phase7_optimizer(model, head, arm)

    assert opt.defaults["eps"] == 1e-6
    assert opt.defaults["betas"] == (0.9, 0.98)
    for group in opt.param_groups:
        wd = float(group["weight_decay"])
        for param in group["params"]:
            if param.ndim >= 2:
                assert wd == arm.weight_decay
            else:
                assert wd == 0.0


def test_train_phase7_loop_resume_preserves_train_log_rng_and_checks_config(
    tmp_path: pathlib.Path,
) -> None:
    out_dir = tmp_path / "p7-resume"
    arm_step1 = casp7.Phase7ArmSpec(
        run_name="p7-resume",
        base_name="siglip2-gopt-384",
        mode=casp7.MODE_CASP,
        unfreeze_attn_pool=True,
        steps=1,
        lr_schedule_steps=1200,
        eval_every=1,
        save_every=1,
        micro_count=2,
        micro_replay=2,
        alpha_vis_grid=(0.9,),
        alpha_text_grid=(0.9, 1.0),
        seed=0,
    )
    arm_step2 = dataclasses.replace(arm_step1, steps=2)
    arm_wrong = dataclasses.replace(arm_step2, seed=99)

    def _run(arm: casp7.Phase7ArmSpec) -> dict[str, Any]:
        torch.manual_seed(0)
        model = _TinyDualEncoder(width=8)
        handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)
        head = casp7.make_seeded_density_head(width=8, seed=0)

        def eval_dev(_m: nn.Module) -> p6_train.DevSuiteMetrics:
            return p6_train.DevSuiteMetrics(
                d_nat_top1=0.35,
                d_nat_correct=35,
                d_nat_items=100,
                d_nat_per_count={"2": 0.35},
                d_b_top1=0.25,
                d_b_rho=0.45,
                d_b_items=100,
                d_ret_r1=73.0,
                d_ret_hits=730,
                d_ret_items=1000,
            )

        return casp7.train_phase7_loop(
            model=model,
            handle=handle,
            density_head=head,
            batch_for_step=lambda _s: _make_batch(width=8),
            eval_dev=eval_dev,
            eval_dev_reuse_images=eval_dev,
            arm=arm,
            out_dir=out_dir,
            base_d_ret=73.4,
            device=torch.device("cpu"),
        )

    s1 = _run(arm_step1)
    assert len(s1["train_log_tail"]) == 1
    ckpt1 = torch.load(
        out_dir / "checkpoint-step-00001.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert "train_log" in ckpt1
    assert len(ckpt1["train_log"]) == 1
    assert "cpu_rng_state" in ckpt1
    assert "arm_config" in ckpt1

    with pytest.raises(ValueError, match="incompatible"):
        _run(arm_wrong)

    s2 = _run(arm_step2)
    assert [row["step"] for row in s2["train_log_tail"]] == [1, 2]

    # Resuming after final step must still retain the full training log tail.
    s2_again = _run(arm_step2)
    assert [row["step"] for row in s2_again["train_log_tail"]] == [1, 2]


def _arm(name: str) -> casp7.Phase7ArmSpec:
    return casp7.ARMS_BY_NAME[name]


def test_stage7c_arms_copy_the_std_lora_recipe_and_change_only_the_design() -> (
    None
):
    names = [arm.run_name for arm in casp7.STAGE7C_ARMS]

    assert names == [
        "p7c-std-lora-seed1",
        "p7c-std-lora-seed2",
        "p7c-std-lora-seed3",
        "p7c-single-neg-seed1",
        "p7c-single-neg-seed2",
        "p7c-single-neg-seed3",
    ]
    assert len(casp7.STAGE7B_ARMS) == 9
    reference = _arm("p7-abl-std-lora").as_dict()
    allowed = {
        "run_name",
        "seed",
        "seeded_replay",
        "count_loss",
        "full_imagenet_50k",
    }
    for arm in casp7.STAGE7C_ARMS:
        changed = {
            key
            for key, value in arm.as_dict().items()
            if value != reference[key]
        }
        assert changed <= allowed, arm.run_name
        assert arm.seeded_replay
        assert arm.seed == int(arm.run_name[-1])
        single = arm.run_name.startswith("p7c-single-neg")
        assert arm.count_loss == (
            casp7.LOSS_SINGLE_NEGATIVE if single else casp7.LOSS_NINE_WAY
        )
    with_50k = [a.run_name for a in casp7.STAGE7C_ARMS if a.full_imagenet_50k]
    assert with_50k == ["p7c-std-lora-seed1"]


def test_stage7d_arms_change_only_the_count_sampling_of_stage_7c() -> None:
    names = [arm.run_name for arm in casp7.STAGE7D_ARMS]

    assert names == [f"p7d-natural-count-seed{seed}" for seed in (1, 2, 3)]
    assert len(casp7.ARMS_BY_NAME) == 18
    for seed, arm in enumerate(casp7.STAGE7D_ARMS, start=1):
        twin = _arm(f"p7c-std-lora-seed{seed}").as_dict()
        changed = {
            key: value
            for key, value in arm.as_dict().items()
            if value != twin[key]
        }
        expected = {
            "run_name": arm.run_name,
            "count_sampling": casp7.SAMPLING_NATURAL,
        }
        if seed == 1:
            expected["full_imagenet_50k"] = False
        assert changed == expected
    earlier = (*casp7.STAGE7B_ARMS, *casp7.STAGE7C_ARMS)
    assert {arm.count_sampling for arm in earlier} == {casp7.SAMPLING_BALANCED}


def _pools() -> dict[str, dict[int, list[str]]]:
    """Two unequal pools, as in training, and a composite pool of weight 0."""
    sizes = {
        "natural": {2: 60, 3: 20, 4: 10, 5: 5, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1},
        "coco_grounded": {2: 5, 3: 10, 4: 5, 7: 20, 10: 0},
        "composite": dict.fromkeys(range(2, 11), 50),
    }
    return {
        source: {
            count: [f"{source}:{count}:{i}" for i in range(size)]
            for count, size in by_count.items()
        }
        for source, by_count in sizes.items()
    }


def test_natural_sampling_follows_the_source_weights_and_pool_counts() -> None:
    arm = _arm("p7d-natural-count-seed1")
    pools = _pools()
    sampler = casp7.count_sampler(arm, pools)

    batches = [sampler.draw() for _ in range(3000)]

    assert {len(batch) for batch in batches} == {9 * arm.per_count} == {36}
    slots = [slot for batch in batches for slot in batch]
    assert all(slot.item_id in pools[slot.source][slot.count] for slot in slots)
    sources = collections.Counter(slot.source for slot in slots)
    assert set(sources) == {"natural", "coco_grounded"}
    assert sources["natural"] / len(slots) == pytest.approx(0.5625, abs=0.01)
    for source, total in (("natural", 100), ("coco_grounded", 40)):
        items = collections.Counter(
            slot.item_id for slot in slots if slot.source == source
        )
        assert len(items) == total
        share = 1 / total
        for drawn in items.values():
            assert drawn / sources[source] == pytest.approx(share, rel=0.25)


def test_natural_sampling_does_not_fix_the_counts_or_sources_of_a_batch() -> (
    None
):
    sampler = casp7.count_sampler(_arm("p7d-natural-count-seed1"), _pools())
    batches = [sampler.draw() for _ in range(50)]

    for key in ("count", "source"):
        seen = {
            tuple(sorted(getattr(slot, key) for slot in batch))
            for batch in batches
        }
        assert len(seen) > 5


def test_natural_sampling_is_keyed_by_the_seed() -> None:
    def draws(seed: int) -> list[tuple[data6.SampledSlot, ...]]:
        arm = _arm(f"p7d-natural-count-seed{seed}")
        sampler = casp7.count_sampler(arm, _pools())
        return [sampler.draw() for _ in range(3)]

    assert draws(1) == draws(1)
    assert draws(1) != draws(2)


def test_natural_sampling_refuses_an_empty_source() -> None:
    pools = _pools()
    pools["coco_grounded"] = {2: []}

    with pytest.raises(ValueError, match="coco_grounded"):
        casp7.count_sampler(_arm("p7d-natural-count-seed1"), pools)


def test_balanced_arms_keep_the_sampler_of_phase_6() -> None:
    arm = _arm("p7c-std-lora-seed2")
    pools = _pools()
    old = data6.UniformCountSampler(
        pools,
        source_weights=dict(arm.source_weights),
        per_count=arm.per_count,
        seed=arm.seed,
    )

    new = casp7.count_sampler(arm, pools)

    assert [new.draw() for _ in range(5)] == [old.draw() for _ in range(5)]


def test_an_unknown_count_sampling_is_refused() -> None:
    arm = dataclasses.replace(
        _arm("p7d-natural-count-seed1"), count_sampling="other"
    )

    with pytest.raises(ValueError, match="other"):
        casp7.count_sampler(arm, _pools())


def test_sampling_record_counts_pools_and_drawn_slots() -> None:
    arm = _arm("p7d-natural-count-seed1")
    slot = data6.SampledSlot
    schedule = [
        (slot("natural", 2, "a"), slot("natural", 2, "b")),
        (slot("coco_grounded", 7, "c"), slot("natural", 10, "d")),
    ]

    record = casp7.sampling_record(arm, _pools(), schedule)

    assert record["run_name"] == arm.run_name
    assert record["count_sampling"] == casp7.SAMPLING_NATURAL
    assert record["steps"] == 2
    assert record["slots"] == 4
    assert set(record["pool_items"]) == {"natural", "coco_grounded"}
    assert record["pool_items"]["natural"]["2"] == 60
    assert record["pool_items"]["coco_grounded"] == {
        **{str(n): 0 for n in range(2, 11)},
        "2": 5,
        "3": 10,
        "4": 5,
        "7": 20,
    }
    zero = {str(n): 0 for n in range(2, 11)}
    assert record["slots_by_source"] == {
        "natural": {**zero, "2": 2, "10": 1},
        "coco_grounded": {**zero, "7": 1},
    }
    assert record["slots_by_count"] == {**zero, "2": 2, "7": 1, "10": 1}


def test_stage7b_arms_keep_the_nine_way_loss_and_unseeded_replay() -> None:
    for arm in casp7.STAGE7B_ARMS:
        assert arm.count_loss == casp7.LOSS_NINE_WAY
        assert not arm.seeded_replay


def test_replay_start_ignores_the_seed_unless_the_arm_asks_for_it() -> None:
    n = 200_000

    old = _arm("p7-casp-gopt-seed2")
    assert casp7.replay_start(old, 3, n) == 3 * 128
    new = _arm("p7c-std-lora-seed2")
    assert casp7.replay_start(new, 0, n) == 2 * 400 * 128
    assert casp7.replay_start(new, 3, n) == 2 * 400 * 128 + 3 * 128
    assert casp7.replay_start(new, 3, 1000) == (2 * 400 * 128 + 384) % 1000


def test_replay_windows_of_the_three_seeds_do_not_overlap() -> None:
    n = 200_000
    windows = []
    for seed in (1, 2, 3):
        arm = _arm(f"p7c-std-lora-seed{seed}")
        windows.append(
            {
                (casp7.replay_start(arm, step, n) + i) % n
                for step in range(arm.steps)
                for i in range(arm.replay_batch)
            }
        )

    assert [len(w) for w in windows] == [400 * 128] * 3
    assert not windows[0] & windows[1]
    assert not windows[0] & windows[2]
    assert not windows[1] & windows[2]


def test_single_negatives_are_wrong_uniform_and_keyed_by_seed_and_step() -> (
    None
):
    target = torch.arange(9).repeat(400)

    first = casp7.single_negatives(target, seed=1, step=7)

    assert torch.equal(first, casp7.single_negatives(target, seed=1, step=7))
    assert not torch.equal(
        first, casp7.single_negatives(target, seed=1, step=8)
    )
    assert not torch.equal(
        first, casp7.single_negatives(target, seed=2, step=7)
    )
    assert first.dtype == torch.long
    assert not bool((first == target).any())
    assert int(first.min()) == 0
    assert int(first.max()) == 8
    for true in range(9):
        drawn = torch.bincount(first[target == true], minlength=9)
        assert int(drawn[true]) == 0
        others = drawn[torch.arange(9) != true]
        # 400 draws over eight wrong numbers: 50 expected, sd 6.6.
        assert int(others.min()) > 20
        assert int(others.max()) < 80


def test_count_cross_entropy_with_negatives_is_the_two_way_loss() -> None:
    logits = torch.tensor(
        [[2.0, 1.0, -1.0, 5.0], [0.5, 0.0, 3.0, 1.0]], requires_grad=True
    )
    target = torch.tensor([0, 2])

    plain = casp7.count_cross_entropy(logits, target, None)
    two_way = casp7.count_cross_entropy(logits, target, torch.tensor([1, 3]))
    two_way.backward()

    assert torch.allclose(
        plain, torch.nn.functional.cross_entropy(logits, target)
    )
    expected = 0.5 * (
        torch.log1p(torch.exp(torch.tensor(-1.0)))
        + torch.log1p(torch.exp(torch.tensor(-2.0)))
    )
    assert torch.allclose(two_way, expected)
    assert logits.grad is not None
    assert torch.equal(
        logits.grad != 0,
        torch.tensor([[True, True, False, False], [False, False, True, True]]),
    )


def test_single_negative_gradient_cache_matches_full_backward() -> None:
    torch.manual_seed(5)
    base = _TinyDualEncoder(width=8)
    models = [copy.deepcopy(base) for _ in range(3)]
    for model in models:
        casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)
        casp7.set_attn_pool_trainable(model, False)
    m_full, m_cache, m_nine = models
    batch = _make_batch(width=8)
    negatives = casp7.single_negatives(batch.count_target, seed=1, step=0)
    settings = casp.CaspTrainSettings(
        micro_count=2, micro_replay=3, device=torch.device("cpu")
    )

    full = casp7.std_lora_full_backward(m_full, batch, negatives=negatives)
    cache = casp7.std_lora_gradient_cache_backward(
        m_cache, batch, settings=settings, negatives=negatives
    )
    nine = casp7.std_lora_gradient_cache_backward(
        m_nine, batch, settings=settings
    )

    assert torch.allclose(full.total, cache.total, atol=1e-5)
    assert not torch.allclose(cache.count_ce, nine.count_ce, atol=1e-3)
    assert torch.allclose(cache.distill, nine.distill, atol=1e-5)
    compared = 0
    for (n1, p1), (n2, p2) in zip(
        m_full.named_parameters(), m_cache.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n1
            compared += 1
    assert compared > 0


def _train_tiny(
    out_dir: pathlib.Path, arm: casp7.Phase7ArmSpec
) -> dict[str, Any]:
    torch.manual_seed(3)
    model = _TinyDualEncoder(width=8)
    handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=arm.seed)

    def eval_dev(_m: nn.Module) -> p6_train.DevSuiteMetrics:
        return p6_train.DevSuiteMetrics(
            d_nat_top1=0.45,
            d_nat_correct=45,
            d_nat_items=100,
            d_nat_per_count={"2": 0.5},
            d_b_top1=0.25,
            d_b_rho=0.5,
            d_b_items=100,
            d_ret_r1=73.0,
            d_ret_hits=73,
            d_ret_items=100,
        )

    return casp7.train_phase7_loop(
        model=model,
        handle=handle,
        density_head=casp7.make_seeded_density_head(width=8, seed=arm.seed),
        batch_for_step=lambda _step: _make_batch(width=8),
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev,
        arm=arm,
        out_dir=out_dir,
        base_d_ret=73.4,
        device=torch.device("cpu"),
    )


def _tiny_arm(name: str) -> casp7.Phase7ArmSpec:
    return dataclasses.replace(
        _arm(name),
        rank=2,
        alpha=4.0,
        steps=2,
        eval_every=1,
        save_every=1,
        micro_count=2,
        micro_replay=4,
        warmup_steps=0,
        alpha_vis_grid=(0.9,),
        alpha_text_grid=(0.9, 1.0),
    )


def test_training_loop_feeds_the_single_negative_loss(
    tmp_path: pathlib.Path,
) -> None:
    nine = _train_tiny(tmp_path / "nine", _tiny_arm("p7c-std-lora-seed1"))
    single = _train_tiny(tmp_path / "one", _tiny_arm("p7c-single-neg-seed1"))

    assert single["count_loss"] == casp7.LOSS_SINGLE_NEGATIVE
    assert nine["count_loss"] == casp7.LOSS_NINE_WAY
    # Two candidates start near log 2, nine near log 9.
    assert (
        single["train_log_tail"][0]["count_ce"]
        < 0.75 * (nine["train_log_tail"][0]["count_ce"])
    )


def test_training_loop_keeps_a_loadable_adapter_for_every_saved_step(
    tmp_path: pathlib.Path,
) -> None:
    out_dir = tmp_path / "arm"

    _train_tiny(out_dir, _tiny_arm("p7c-std-lora-seed1"))

    for step in (1, 2):
        saved = torch.load(
            out_dir / f"adapter-step-{step:05d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        ckpt = torch.load(
            out_dir / f"checkpoint-step-{step:05d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert saved["checkpoint_step"] == step
        assert saved["alpha_vis"] == 1.0
        assert saved["alpha_text"] == 1.0
        assert saved["run_name"] == "p7c-std-lora-seed1"
        assert set(saved) == set(
            torch.load(
                out_dir / "selected_inference.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        for key, value in ckpt["casp_state"]["lora"].items():
            assert torch.equal(saved["lora"][key], value)
    assert not list(out_dir.glob("*.partial"))
