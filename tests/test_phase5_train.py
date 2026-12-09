"""Tests for the Phase 5 step-B losses, gradient caching and trainer."""

from collections.abc import Generator
import math
import pathlib

import numpy as np
from open_clip.model import CustomTextCLIP
import pytest
import torch
from torch.nn import functional

from clipfam import phase5_lora as lora
from clipfam import phase5_registry
from clipfam import phase5_train as pt
from clipfam.analysis import phase5_metrics as pm

_DIM = 16
_CONTEXT = 8
_BLOCK = 4
_BLOCKS = 2
_REPLAY = 6
_CHUNKED = pt.TrainSettings(
    form=phase5_registry.SIGMOID, micro_blocks=1, micro_replay=2
)
_WHOLE = pt.TrainSettings(
    form=phase5_registry.SIGMOID, micro_blocks=_BLOCKS, micro_replay=_REPLAY
)


def _tiny_model(drop: float = 0.0) -> CustomTextCLIP:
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
                "depth": 2,
                "embed_dim": _DIM,
                "num_heads": 2,
                "img_size": 32,
                "patch_size": 16,
                "proj_drop_rate": drop,
                "attn_drop_rate": drop,
            },
        },
        text_cfg={
            "context_length": _CONTEXT,
            "vocab_size": 50,
            "width": _DIM,
            "heads": 2,
            "layers": 2,
            "no_causal_mask": True,
            "proj_bias": True,
            "pool_type": "last",
        },
        init_logit_bias=-10.0,
    )


def _adapted(arm: str, drop: float = 0.0) -> CustomTextCLIP:
    model = _tiny_model(drop)
    lora.apply_lora(model, arm)
    with torch.no_grad():
        model.logit_bias.fill_(-2.0)
        for parameter in lora.trainable_parameters(model):
            parameter.normal_(0.0, 0.2)
    return model


def _batch(seed: int) -> pt.TrainBatch:
    generator = torch.Generator().manual_seed(seed)
    cells = _BLOCK * _BLOCKS
    counts = torch.randint(2, 11, (cells,), generator=generator)
    readout = torch.randint(1, 50, (_BLOCKS, 9, _CONTEXT), generator=generator)
    return pt.TrainBatch(
        count_images=torch.randn(cells, 3, 32, 32, generator=generator),
        count_tokens=torch.randint(
            1, 50, (cells, 9, _CONTEXT), generator=generator
        ),
        count_target=counts - 2,
        readout_tokens=readout.repeat_interleave(_BLOCK, dim=0),
        counts=counts,
        blocks=torch.arange(_BLOCKS).repeat_interleave(_BLOCK) + 7,
        replay_images=torch.randn(_REPLAY, 3, 32, 32, generator=generator),
        replay_tokens=torch.randint(
            1, 50, (_REPLAY, _CONTEXT), generator=generator
        ),
    )


def _stream(start: int) -> Generator[pt.TrainBatch]:
    step = start
    while True:
        yield _batch(100 + step)
        step += 1


def _double(
    arm: str, drop: float = 0.0
) -> tuple[CustomTextCLIP, pt.TrainBatch]:
    batch = _batch(6)
    images = {
        "count_images": batch.count_images.double(),
        "replay_images": batch.replay_images.double(),
    }
    return _adapted(arm, drop).double(), pt.TrainBatch(
        **{**vars(batch), **images}
    )


def _grads(model: CustomTextCLIP) -> list[torch.Tensor]:
    grads = [p.grad for p in lora.trainable_parameters(model)]
    assert all(g is not None for g in grads)
    return [g.detach().clone() for g in grads if g is not None]


def _direct_grads(
    model: CustomTextCLIP,
    batch: pt.TrainBatch,
    settings: pt.TrainSettings,
    lambda_ord: float,
) -> list[torch.Tensor]:
    model.zero_grad(set_to_none=True)
    embeddings = pt.encode_batch(model, batch, settings)
    loss = pt.batch_loss(
        embeddings, batch, *pt.frozen_logits(model), settings.form, lambda_ord
    )
    torch.autograd.backward(loss.total)
    return _grads(model)


def _cached_grads(
    model: CustomTextCLIP,
    batch: pt.TrainBatch,
    settings: pt.TrainSettings,
    lambda_ord: float,
) -> list[torch.Tensor]:
    model.zero_grad(set_to_none=True)
    pt.gradient_cache_backward(model, batch, settings, lambda_ord)
    return _grads(model)


def _max_difference(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    assert len(a) == len(b)
    assert a
    return max((x - y).abs().max().item() for x, y in zip(a, b, strict=True))


def test_readout_s_matches_the_numpy_readout() -> None:
    generator = torch.Generator().manual_seed(3)
    image = torch.randn(5, _DIM, generator=generator, dtype=torch.float64)
    captions = torch.randn(5, 9, _DIM, generator=generator, dtype=torch.float64)
    image.requires_grad_(True)
    s = pt.readout_s(image, captions, torch.tensor(7.5, dtype=torch.float64))
    expected = pm.readout_s(image.detach().numpy(), captions.numpy(), 7.5)
    np.testing.assert_allclose(s.detach().numpy(), expected, rtol=1e-12)
    torch.autograd.backward(s.sum())
    assert image.grad is not None
    assert image.grad.abs().sum().item() > 0


def test_readout_s_needs_nine_captions() -> None:
    with pytest.raises(ValueError, match="9 captions"):
        pt.readout_s(torch.ones(2, 4), torch.ones(2, 8, 4), torch.tensor(1.0))


def _cosines(image: np.ndarray, text: np.ndarray) -> np.ndarray:
    a = image / np.linalg.norm(image, axis=1, keepdims=True)
    b = text / np.linalg.norm(text, axis=1, keepdims=True)
    return np.asarray(a @ b.T)


def test_sigmoid_contrastive_loss_matches_the_protocol_formula() -> None:
    rng = np.random.default_rng(0)
    image, text = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    t, b = 10.0, -3.0
    cos = _cosines(image, text)
    total = 0.0
    for i in range(4):
        for j in range(4):
            z = 1.0 if i == j else -1.0
            total += -math.log(1.0 / (1.0 + math.exp(-z * (t * cos[i, j] + b))))
    loss = pt.contrastive_loss(
        torch.from_numpy(image),
        torch.from_numpy(text),
        torch.tensor(t, dtype=torch.float64),
        torch.tensor(b, dtype=torch.float64),
        phase5_registry.SIGMOID,
    )
    assert loss.item() == pytest.approx(total / 4, rel=1e-12)


def test_infonce_contrastive_loss_is_symmetric_cross_entropy() -> None:
    rng = np.random.default_rng(1)
    image, text = rng.normal(size=(5, 6)), rng.normal(size=(5, 6))
    logits = 20.0 * _cosines(image, text)

    def cross_entropy(x: np.ndarray) -> float:
        shifted = x - x.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return float(-np.mean(np.diag(log_p)))

    expected = (cross_entropy(logits) + cross_entropy(logits.T)) / 2
    loss = pt.contrastive_loss(
        torch.from_numpy(image),
        torch.from_numpy(text),
        torch.tensor(20.0, dtype=torch.float64),
        None,
        phase5_registry.INFONCE,
    )
    assert loss.item() == pytest.approx(expected, rel=1e-12)


def test_contrastive_loss_rejects_unknown_form_and_missing_bias() -> None:
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match="Unknown loss form"):
        pt.contrastive_loss(x, x, torch.tensor(1.0), None, "hinge")
    with pytest.raises(ValueError, match="logit bias"):
        pt.contrastive_loss(
            x, x, torch.tensor(1.0), None, phase5_registry.SIGMOID
        )


def test_count_loss_is_cross_entropy_of_scaled_cosines_without_bias() -> None:
    generator = torch.Generator().manual_seed(4)
    image = torch.randn(3, _DIM, generator=generator, dtype=torch.float64)
    captions = torch.randn(3, 9, _DIM, generator=generator, dtype=torch.float64)
    target = torch.tensor([0, 4, 8])
    logits = 12.0 * torch.einsum(
        "id,ikd->ik",
        functional.normalize(image, dim=-1),
        functional.normalize(captions, dim=-1),
    )
    expected = functional.cross_entropy(logits, target)
    loss = pt.count_loss(
        image, captions, target, torch.tensor(12.0, dtype=torch.float64)
    )
    assert loss.item() == pytest.approx(expected.item(), rel=1e-12)


def test_ordinal_loss_averages_pairs_then_blocks_with_pairs() -> None:
    s = torch.tensor([1.0, 1.05, 0.5, 2.0, 2.0, 3.0])
    counts = torch.tensor([3, 2, 5, 4, 4, 4])
    blocks = torch.tensor([0, 0, 0, 1, 1, 2])
    hinges = [
        max(0.0, 0.1 - (1.0 - 1.05)),
        max(0.0, 0.1 - (0.5 - 1.0)),
        max(0.0, 0.1 - (0.5 - 1.05)),
    ]
    loss = pt.ordinal_loss(s, counts, blocks)
    assert loss.item() == pytest.approx(sum(hinges) / 3)


def test_ordinal_loss_is_zero_when_no_block_has_a_pair() -> None:
    loss = pt.ordinal_loss(
        torch.tensor([1.0, 2.0]), torch.tensor([4, 4]), torch.tensor([0, 0])
    )
    assert loss.item() == 0.0


def test_batch_loss_sums_the_three_terms() -> None:
    model = _adapted(lora.B4B)
    batch = _batch(5)
    with torch.no_grad():
        embeddings = pt.encode_batch(model, batch, _WHOLE)
        scale, bias = pt.frozen_logits(model)
        loss = pt.batch_loss(embeddings, batch, scale, bias, "sigmoid", 0.5)
        s = pt.readout_s(
            embeddings.count_images, embeddings.readout_text, scale
        )
    expected_con = pt.contrastive_loss(
        embeddings.replay_images, embeddings.replay_text, scale, bias, "sigmoid"
    )
    expected_count = pt.count_loss(
        embeddings.count_images,
        embeddings.count_text,
        batch.count_target,
        scale,
    )
    expected_ord = pt.ordinal_loss(s, batch.counts, batch.blocks)
    assert loss.contrastive.item() == pytest.approx(expected_con.item())
    assert loss.count.item() == pytest.approx(expected_count.item())
    assert loss.ordinal.item() == pytest.approx(expected_ord.item())
    assert loss.total.item() == pytest.approx(
        (expected_con + expected_count + 0.5 * expected_ord).item()
    )
    assert loss.ordinal.item() > 0


def test_frozen_logits_are_exp_scale_and_bias() -> None:
    model = _tiny_model()
    scale, bias = pt.frozen_logits(model)
    assert scale.item() == pytest.approx(math.exp(model.logit_scale.item()))
    assert bias is not None
    assert bias.item() == -10.0
    assert not scale.requires_grad


@pytest.mark.parametrize("arm", lora.ARMS)
@pytest.mark.parametrize("lambda_ord", [0.0, 0.5])
def test_gradient_caching_equals_the_direct_full_batch_gradient(
    arm: str, lambda_ord: float
) -> None:
    model, batch = _double(arm)
    model.train()
    direct = _direct_grads(model, batch, _WHOLE, lambda_ord)
    cached = _cached_grads(model, batch, _CHUNKED, lambda_ord)
    assert _max_difference(direct, cached) < 1e-12


@pytest.mark.parametrize("arm", lora.ARMS)
def test_gradient_caching_replays_dropout_masks(arm: str) -> None:
    model, batch = _double(arm, drop=0.3)
    model.train()
    with torch.no_grad():
        first = model.encode_image(batch.replay_images)
        second = model.encode_image(batch.replay_images)
    assert not torch.equal(first, second)
    torch.manual_seed(11)
    direct = _direct_grads(model, batch, _CHUNKED, 0.5)
    torch.manual_seed(11)
    cached = _cached_grads(model, batch, _CHUNKED, 0.5)
    assert _max_difference(direct, cached) < 1e-12


def test_gradient_caching_works_with_activation_checkpointing() -> None:
    model, batch = _double(lora.B4B)
    model.train()
    direct = _direct_grads(model, batch, _WHOLE, 0.5)
    model.set_grad_checkpointing(True)
    cached = _cached_grads(model, batch, _CHUNKED, 0.5)
    assert _max_difference(direct, cached) < 1e-12


@pytest.mark.parametrize(("arm", "passes"), [(lora.B4A, 1), (lora.B4B, 2)])
def test_gradient_caching_reruns_the_text_tower_only_when_adapted(
    arm: str, passes: int
) -> None:
    model = _adapted(arm)
    batch = _batch(8)
    calls = 0

    def count(*_: object) -> None:
        nonlocal calls
        calls += 1

    model.text.register_forward_hook(count)
    with torch.no_grad():
        pt.encode_batch(model, batch, _CHUNKED)
    per_pass, calls = calls, 0
    pt.gradient_cache_backward(model, batch, _CHUNKED, 0.5)
    assert calls == passes * per_pass


def test_gradient_caching_returns_the_full_batch_losses() -> None:
    model = _adapted(lora.B4A)
    batch = _batch(9)
    with torch.no_grad():
        expected = pt.batch_loss(
            pt.encode_batch(model, batch, _WHOLE),
            batch,
            *pt.frozen_logits(model),
            "sigmoid",
            0.5,
        )
    loss = pt.gradient_cache_backward(model, batch, _CHUNKED, 0.5)
    assert loss.total.item() == pytest.approx(expected.total.item(), rel=1e-5)
    assert not loss.total.requires_grad


def test_micro_batches_must_hold_whole_contiguous_blocks() -> None:
    batch = _batch(10)
    shuffled = pt.TrainBatch(
        **{**vars(batch), "blocks": torch.tensor([0, 1] * _BLOCK)}
    )
    with pytest.raises(ValueError, match="contiguous"):
        pt.encode_batch(_adapted(lora.B4A), shuffled, _CHUNKED)


def test_grid_order_and_recipe_constants() -> None:
    assert pt.GRID == ((1e-4, 0.0), (3e-4, 0.0), (1e-4, 0.5), (3e-4, 0.5))
    assert (pt.BETAS, pt.WEIGHT_DECAY, pt.WARMUP_FRACTION) == (
        (0.9, 0.98),
        0.05,
        0.05,
    )
    assert (pt.SEED, pt.ORD_MARGIN, pt.EVALUATIONS) == (0, 0.1, 10)


def test_lr_factor_warms_up_linearly_then_follows_a_cosine() -> None:
    steps = 100
    warmup = [pt.lr_factor(step, steps) for step in range(5)]
    assert warmup == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert pt.lr_factor(5, steps) == pytest.approx(1.0)
    middle = 5 + 95 / 2
    assert pt.lr_factor(int(middle), steps) == pytest.approx(
        0.5 * (1 + math.cos(math.pi * (int(middle) - 5) / 95))
    )
    assert pt.lr_factor(steps, steps) == pytest.approx(0.0)


def test_steps_per_configuration_is_floor_h_times_r() -> None:
    assert pt.steps_per_configuration(8.0, 0.2, 1000.5) == 1800
    assert pt.steps_per_configuration(8.0, 0.0, 10.0) == 20


def test_steps_per_configuration_rejects_an_empty_budget() -> None:
    with pytest.raises(ValueError, match="budget"):
        pt.steps_per_configuration(8.0, 2.0, 1000.0)


def test_steps_per_hour_from_the_smoke_run() -> None:
    assert pt.steps_per_hour(50, 300.0) == pytest.approx(600.0)
    with pytest.raises(ValueError, match="positive"):
        pt.steps_per_hour(50, 0.0)


def test_evaluation_steps_every_ten_percent() -> None:
    assert pt.evaluation_steps(100) == tuple(range(10, 101, 10))
    assert pt.evaluation_steps(25) == (3, 5, 8, 10, 13, 15, 18, 20, 23, 25)
    assert pt.evaluation_steps(4) == (1, 2, 3, 4)


def test_d_a_comparator_and_futility() -> None:
    assert pt.d_a_comparator(0.30, 0.40) == 0.40
    assert pt.d_a_comparator(None, 0.40) == 0.40
    with pytest.raises(ValueError, match="comparator"):
        pt.d_a_comparator(None, None)
    assert pt.is_futile([0.40, 0.39], 0.40)
    assert pt.is_futile([None, None], 0.40)
    assert not pt.is_futile([None, 0.41], 0.40)


def test_choose_configuration_takes_the_best_d_a() -> None:
    assert pt.choose_configuration([0.1, None, 0.3, 0.3]) == 2
    assert pt.choose_configuration([None, None]) is None


class _Scripted:
    """D_a callback returning scripted values and recording LoRA states."""

    def __init__(self, values: list[float | None]) -> None:
        self.values = values
        self.states: list[dict[str, torch.Tensor]] = []
        self.training: list[bool] = []

    def __call__(self, model: torch.nn.Module) -> float | None:
        self.training.append(model.training)
        self.states.append(lora.lora_state_dict(model))
        return self.values[len(self.states) - 1]


def test_train_configuration_keeps_the_best_d_a_checkpoint(
    tmp_path: pathlib.Path,
) -> None:
    model = _adapted(lora.B4B)
    frozen = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }
    values: list[float | None] = [0.1, 0.3, None, 0.2, 0.3, 0.0, 0, 0, 0, 0]
    evaluate = _Scripted(values)
    result = pt.train_configuration(
        model,
        pt.Configuration(learning_rate=1e-3, lambda_ord=0.5, steps=10),
        batch_stream=_stream,
        evaluate=evaluate,
        checkpoint_dir=tmp_path,
        settings=_CHUNKED,
    )
    assert result.curve == tuple(zip(range(1, 11), values, strict=True))
    assert (result.best_step, result.best_d_a) == (2, 0.3)
    assert evaluate.training == [False] * 10
    best = evaluate.states[1]
    assert result.best_state.keys() == best.keys()
    assert all(torch.equal(result.best_state[k], best[k]) for k in best)
    assert not torch.equal(
        evaluate.states[0][next(iter(best))],
        evaluate.states[9][next(iter(best))],
    )
    for name, p in model.named_parameters():
        if name in frozen:
            assert torch.equal(p, frozen[name])
    assert (tmp_path / "state.pt").is_file()


def test_train_configuration_stores_d_a_as_a_finite_float_or_none(
    tmp_path: pathlib.Path,
) -> None:
    configuration = pt.Configuration(
        learning_rate=1e-3, lambda_ord=0.5, steps=10
    )
    values: list[float | None] = [math.nan, np.float64(0.2)]
    values += [np.float64(0.1)] * 8
    result = pt.train_configuration(
        _adapted(lora.B4B),
        configuration,
        batch_stream=_stream,
        evaluate=_Scripted(values),
        checkpoint_dir=tmp_path,
        settings=_CHUNKED,
    )
    assert result.curve[0] == (1, None)
    assert {type(v) for _, v in result.curve[1:]} == {float}
    assert (result.best_step, result.best_d_a) == (2, 0.2)
    finished = pt.train_configuration(
        _adapted(lora.B4B),
        configuration,
        batch_stream=_stream,
        evaluate=_Scripted([]),
        checkpoint_dir=tmp_path,
        settings=_CHUNKED,
    )
    assert finished.curve == result.curve


def test_train_configuration_resumes_exactly(tmp_path: pathlib.Path) -> None:
    configuration = pt.Configuration(
        learning_rate=1e-3, lambda_ord=0.5, steps=10
    )

    def d_a(model: torch.nn.Module) -> float:
        return float(model.encode_image(_batch(1).replay_images).sum())

    whole = pt.train_configuration(
        _adapted(lora.B4B, drop=0.2),
        configuration,
        batch_stream=_stream,
        evaluate=d_a,
        checkpoint_dir=tmp_path / "whole",
        settings=_CHUNKED,
    )
    calls = []

    def interrupted(model: torch.nn.Module) -> float:
        calls.append(1)
        if len(calls) == 6:
            raise RuntimeError("runtime stopped")
        return d_a(model)

    with pytest.raises(RuntimeError, match="runtime stopped"):
        pt.train_configuration(
            _adapted(lora.B4B, drop=0.2),
            configuration,
            batch_stream=_stream,
            evaluate=interrupted,
            checkpoint_dir=tmp_path / "split",
            settings=_CHUNKED,
        )
    resumed_model = _adapted(lora.B4B, drop=0.2)
    resumed = pt.train_configuration(
        resumed_model,
        configuration,
        batch_stream=_stream,
        evaluate=d_a,
        checkpoint_dir=tmp_path / "split",
        settings=_CHUNKED,
    )
    assert resumed.curve == whole.curve
    assert (resumed.best_step, resumed.best_d_a) == (
        whole.best_step,
        whole.best_d_a,
    )
    assert all(
        torch.equal(resumed.best_state[k], whole.best_state[k])
        for k in whole.best_state
    )
    finished = pt.train_configuration(
        _adapted(lora.B4B),
        configuration,
        batch_stream=_stream,
        evaluate=d_a,
        checkpoint_dir=tmp_path / "split",
        settings=_CHUNKED,
    )
    assert finished.curve == whole.curve


def test_train_configuration_rejects_another_configurations_state(
    tmp_path: pathlib.Path,
) -> None:
    def d_a(model: torch.nn.Module) -> float:
        return 0.0

    pt.train_configuration(
        _adapted(lora.B4A),
        pt.Configuration(learning_rate=1e-4, lambda_ord=0.0, steps=2),
        batch_stream=_stream,
        evaluate=d_a,
        checkpoint_dir=tmp_path,
        settings=_CHUNKED,
    )
    with pytest.raises(ValueError, match="configuration"):
        pt.train_configuration(
            _adapted(lora.B4A),
            pt.Configuration(learning_rate=3e-4, lambda_ord=0.0, steps=2),
            batch_stream=_stream,
            evaluate=d_a,
            checkpoint_dir=tmp_path,
            settings=_CHUNKED,
        )


def test_configurations_start_from_the_same_initialization(
    tmp_path: pathlib.Path,
) -> None:
    model = _tiny_model()
    lora.apply_lora(model, lora.B4A)
    initial = lora.lora_state_dict(model)
    starts: list[dict[str, torch.Tensor]] = []

    def d_a(model: torch.nn.Module) -> float:
        return 0.0

    def stream(start: int) -> Generator[pt.TrainBatch]:
        starts.append(lora.lora_state_dict(model))
        return _stream(start)

    for rate in (1e-4, 3e-4):
        pt.train_configuration(
            model,
            pt.Configuration(learning_rate=rate, lambda_ord=0.0, steps=2),
            batch_stream=stream,
            evaluate=d_a,
            checkpoint_dir=tmp_path / str(rate),
            settings=_CHUNKED,
        )
    for start in starts:
        assert all(torch.equal(start[k], initial[k]) for k in initial)


def _arm_callback(per_configuration: list[float]) -> _Scripted:
    values: list[float | None] = []
    for value in per_configuration:
        values.extend([value - 0.1] * 9 + [value])
    return _Scripted(values)


def test_train_arm_stops_when_the_first_two_configurations_are_futile(
    tmp_path: pathlib.Path,
) -> None:
    evaluate = _arm_callback([0.40, 0.35, 0.9, 0.9])
    result = pt.train_arm(
        _adapted(lora.B4A),
        steps=10,
        comparator=0.40,
        batch_stream=_stream,
        evaluate=evaluate,
        checkpoint_root=tmp_path,
        settings=_CHUNKED,
    )
    assert result.futile
    assert result.chosen is None
    assert result.comparator == 0.40
    assert [
        (c.learning_rate, c.lambda_ord) for c in result.configurations
    ] == list(pt.GRID[:2])
    assert len(evaluate.states) == 20


def test_train_arm_runs_the_grid_and_chooses_on_d_a(
    tmp_path: pathlib.Path,
) -> None:
    evaluate = _arm_callback([0.30, 0.45, 0.50, 0.42])
    result = pt.train_arm(
        _adapted(lora.B4A),
        steps=10,
        comparator=0.40,
        batch_stream=_stream,
        evaluate=evaluate,
        checkpoint_root=tmp_path,
        settings=_CHUNKED,
    )
    assert not result.futile
    assert result.chosen == 2
    assert [
        (c.learning_rate, c.lambda_ord) for c in result.configurations
    ] == list(pt.GRID)
    assert [c.best_d_a for c in result.configurations] == pytest.approx(
        [0.30, 0.45, 0.50, 0.42]
    )
    assert all(c.best_step == 10 for c in result.configurations)
    assert len({p.name for p in tmp_path.iterdir()}) == 4


@pytest.mark.slow
def test_gradient_caching_runs_under_bf16_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = _adapted(lora.B4B).cuda()
    settings = pt.TrainSettings(
        form=phase5_registry.SIGMOID,
        micro_blocks=1,
        micro_replay=2,
        device=torch.device("cuda"),
    )
    batch = _batch(12).to(settings.device)
    loss = pt.gradient_cache_backward(model, batch, settings, 0.5)
    assert math.isfinite(loss.total.item())
    assert all(p.grad is not None for p in lora.trainable_parameters(model))


def test_train_configuration_closes_its_stream_when_evaluate_raises(
    tmp_path: pathlib.Path,
) -> None:
    closed: list[int] = []

    def stream(start: int) -> Generator[pt.TrainBatch]:
        try:
            yield from _stream(start)
        finally:
            closed.append(start)

    def fail(model: torch.nn.Module) -> float:
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        pt.train_configuration(
            _adapted(lora.B4B),
            pt.Configuration(learning_rate=1e-3, lambda_ord=0.5, steps=10),
            batch_stream=stream,
            evaluate=fail,
            checkpoint_dir=tmp_path,
            settings=_CHUNKED,
        )

    assert closed == [0]
