"""Phase 5 step B: losses, exact gradient caching and the LoRA trainer.

Implements the shared recipe of protocol section 5 for arms B4a and B4b:
Loss = L_con + L_count + lambda_ord * L_ord on an effective batch of 64
counting cells (4 blocks of 16) plus 192 replay pairs, the exact full-batch
gradient through gradient caching, AdamW with a cosine schedule and 5% linear
warmup, bf16 autocast on CUDA, D_a every 10% of steps with the best D_a
checkpoint kept, the four-configuration grid and the futility rule.
"""

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Sequence
import contextlib
import dataclasses
import io
import math
import pathlib
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils import parametrize

from clipfam import phase4_run
from clipfam import phase5_lora as lora
from clipfam import phase5_registry
from clipfam.analysis import phase4_stats as ps

GRID = ((1e-4, 0.0), (3e-4, 0.0), (1e-4, 0.5), (3e-4, 0.5))
"""(learning rate, lambda_ord) of the LoRA arms, in protocol order."""
BETAS = (0.9, 0.98)
WEIGHT_DECAY = 0.05
WARMUP_FRACTION = 0.05
SEED = 0
ORD_MARGIN = 0.1
"""Margin of the L_ord hinge."""
EVALUATIONS = 10
"""D_a evaluations per configuration, one every 10% of its steps."""
CONFIGURATIONS_BEFORE_FUTILITY = 2
READOUT_CAPTIONS = len(ps.RANKING_COUNTS)
"""The 9 captions, N = two..ten, of L_count and readout s."""
STATE_FILE = "state.pt"
_CPU = torch.device("cpu")

type DaCallback = Callable[[nn.Module], float | None]
type BatchStream = Callable[[int], Generator["TrainBatch"]]


@dataclasses.dataclass(frozen=True)
class TrainBatch:
    """One optimizer step's inputs, built by the step-B runner.

    Counting cells of one 16-cell block are contiguous.

    Attributes:
        count_images: Counting-cell images, shape (cells, 3, H, W).
        count_tokens: Tokens of each cell's 9 number-swapped count captions
            (its sampled template), shape (cells, 9, context).
        count_target: Index of the cell's true N among its 9 captions.
        readout_tokens: Tokens of the 9 readout captions "a photo of {n}
            {plural}." of the cell's category, shape (cells, 9, context).
        counts: True N of each cell.
        blocks: Block id of each cell.
        replay_images: Replay images, shape (pairs, 3, H, W).
        replay_tokens: Replay caption tokens, shape (pairs, context).
    """

    count_images: torch.Tensor
    count_tokens: torch.Tensor
    count_target: torch.Tensor
    readout_tokens: torch.Tensor
    counts: torch.Tensor
    blocks: torch.Tensor
    replay_images: torch.Tensor
    replay_tokens: torch.Tensor

    def to(self, device: torch.device) -> "TrainBatch":
        """Returns the batch on `device`.

        Args:
            device: Target device.
        """
        return TrainBatch(
            **{
                field.name: getattr(self, field.name).to(device)
                for field in dataclasses.fields(self)
            }
        )


@dataclasses.dataclass(frozen=True)
class Embeddings:
    """Encoder outputs of one batch, not normalized.

    Attributes:
        count_images: Shape (cells, dim).
        count_text: Shape (cells, 9, dim).
        readout_text: Shape (cells, 9, dim).
        replay_images: Shape (pairs, dim).
        replay_text: Shape (pairs, dim).
    """

    count_images: torch.Tensor
    count_text: torch.Tensor
    readout_text: torch.Tensor
    replay_images: torch.Tensor
    replay_text: torch.Tensor


@dataclasses.dataclass(frozen=True)
class LossParts:
    """The loss terms of one batch.

    Attributes:
        contrastive: L_con.
        count: L_count.
        ordinal: L_ord.
        total: L_con + L_count + lambda_ord * L_ord.
    """

    contrastive: torch.Tensor
    count: torch.Tensor
    ordinal: torch.Tensor
    total: torch.Tensor


@dataclasses.dataclass(frozen=True)
class TrainSettings:
    """How the trainer runs, fixed for an arm.

    Attributes:
        form: phase5_registry.SIGMOID or INFONCE, the base's loss form.
        micro_blocks: Whole counting blocks per micro-batch.
        micro_replay: Replay pairs per micro-batch.
        device: Training device; bf16 autocast only on CUDA.
        grad_checkpointing: Whether to enable activation checkpointing.
    """

    form: str
    micro_blocks: int = 1
    micro_replay: int = 64
    device: torch.device = _CPU
    grad_checkpointing: bool = False


@dataclasses.dataclass(frozen=True)
class Configuration:
    """One grid configuration.

    Attributes:
        learning_rate: AdamW peak learning rate.
        lambda_ord: Weight of L_ord.
        steps: Optimizer steps, floor(h x r).
    """

    learning_rate: float
    lambda_ord: float
    steps: int


@dataclasses.dataclass(frozen=True)
class ConfigurationResult:
    """A trained configuration.

    Attributes:
        learning_rate: AdamW peak learning rate.
        lambda_ord: Weight of L_ord.
        steps: Optimizer steps.
        curve: (step, D_a `rho_wc`) of each evaluation.
        best_step: Step of the best D_a checkpoint, None if no value.
        best_d_a: Its D_a `rho_wc`.
        best_state: Its LoRA state (lora_state_dict), empty if none.
    """

    learning_rate: float
    lambda_ord: float
    steps: int
    curve: tuple[tuple[int, float | None], ...]
    best_step: int | None
    best_d_a: float | None
    best_state: dict[str, torch.Tensor]


@dataclasses.dataclass(frozen=True)
class ArmResult:
    """The grid of one arm.

    Attributes:
        configurations: Trained configurations, in grid order.
        chosen: Index of the configuration chosen on D_a, None if futile or
            no configuration has a D_a value.
        futile: Whether the futility rule stopped the arm.
        comparator: The D_a comparator of the futility rule.
    """

    configurations: tuple[ConfigurationResult, ...]
    chosen: int | None
    futile: bool
    comparator: float


def _cosines(image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    return (
        functional.normalize(image, dim=-1)
        @ functional.normalize(text, dim=-1).T
    )


def _caption_cosines(
    image: torch.Tensor, captions: torch.Tensor
) -> torch.Tensor:
    if captions.shape[1] != READOUT_CAPTIONS:
        raise ValueError(f"Expected {READOUT_CAPTIONS} captions per item")
    return torch.einsum(
        "id,ikd->ik",
        functional.normalize(image, dim=-1),
        functional.normalize(captions, dim=-1),
    )


def contrastive_loss(
    image: torch.Tensor,
    text: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    form: str,
) -> torch.Tensor:
    """Computes L_con on the replay pairs in the base's own form.

    Args:
        image: Replay image embeddings, shape (pairs, dim).
        text: Their caption embeddings, shape (pairs, dim).
        scale: The frozen exponentiated logit scale t.
        bias: The frozen logit bias b (sigmoid form only).
        form: phase5_registry.SIGMOID or INFONCE.

    Returns:
        Sigmoid: the mean over images of the sum over texts of
        -log sigmoid(z_ij (t cos_ij + b)), z = +1 on the diagonal, -1 off.
        InfoNCE: the mean of the image-to-text and text-to-image cross
        entropies of t cos.

    Raises:
        ValueError: Unknown form, or the sigmoid form without a bias.
    """
    logits = scale * _cosines(image, text)
    pairs = image.shape[0]
    if form == phase5_registry.SIGMOID:
        if bias is None:
            raise ValueError("The sigmoid form needs the logit bias")
        eye = torch.eye(pairs, dtype=logits.dtype, device=logits.device)
        signs = 2 * eye - 1
        return -functional.logsigmoid(signs * (logits + bias)).sum() / pairs
    if form == phase5_registry.INFONCE:
        target = torch.arange(pairs, device=logits.device)
        return (
            functional.cross_entropy(logits, target)
            + functional.cross_entropy(logits.T, target)
        ) / 2
    raise ValueError(f"Unknown loss form {form!r}")


def count_loss(
    image: torch.Tensor,
    captions: torch.Tensor,
    target: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Computes L_count, the cross entropy over the 9 count captions.

    Args:
        image: Counting-cell image embeddings, shape (cells, dim).
        captions: Embeddings of each cell's 9 number-swapped captions,
            shape (cells, 9, dim).
        target: Index of the true N.
        scale: The frozen exponentiated logit scale; the logits are
            scale * cos, with no bias.

    Returns:
        The mean cross entropy over the cells.
    """
    return functional.cross_entropy(
        scale * _caption_cosines(image, captions), target
    )


def readout_s(
    image: torch.Tensor, captions: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Computes readout s, differentiably (phase5_metrics.readout_s).

    Args:
        image: Image embeddings, shape (items, dim).
        captions: Embeddings of the 9 readout captions "a photo of {n}
            {plural}.", N = 2..10, shape (items, 9, dim).
        scale: The exponentiated logit scale.

    Returns:
        Expected log2 N under the softmax of scale * cos, shape (items,).

    Raises:
        ValueError: The caption axis is not 9 long.
    """
    probabilities = torch.softmax(
        scale * _caption_cosines(image, captions), dim=1
    )
    log2_counts = torch.log2(
        torch.tensor(
            ps.RANKING_COUNTS, dtype=probabilities.dtype, device=image.device
        )
    )
    return probabilities @ log2_counts


def ordinal_loss(
    s: torch.Tensor,
    counts: torch.Tensor,
    blocks: torch.Tensor,
    margin: float = ORD_MARGIN,
) -> torch.Tensor:
    """Computes L_ord.

    Args:
        s: Readout s of each counting cell.
        counts: True N of each cell.
        blocks: Block id of each cell.
        margin: Hinge margin.

    Returns:
        The mean over blocks with at least one pair N_i > N_j of the block's
        mean of max(0, margin - (s_i - s_j)) over those pairs; 0 when no
        block has a pair.
    """
    values = []
    for block in torch.unique(blocks):
        member = blocks == block
        block_s, block_n = s[member], counts[member]
        pairs = block_n[:, None] > block_n[None, :]
        if pairs.any():
            hinge = torch.relu(margin - (block_s[:, None] - block_s[None, :]))
            values.append(hinge[pairs].mean())
    if not values:
        return s.new_zeros(())
    return torch.stack(values).mean()


def frozen_logits(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Returns the frozen exp(logit scale) and logit bias of a model.

    Args:
        model: open_clip model.

    Returns:
        The detached exponentiated logit scale and logit bias (None when the
        model has none).
    """
    handle: Any = model
    scale: torch.Tensor = handle.logit_scale.detach().exp()
    bias = getattr(handle, "logit_bias", None)
    return scale, None if bias is None else bias.detach()


def batch_loss(
    embeddings: Embeddings,
    batch: TrainBatch,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    form: str,
    lambda_ord: float,
) -> LossParts:
    """Computes the full-batch loss terms.

    Args:
        embeddings: Encoder outputs of the whole batch.
        batch: The batch.
        scale: The frozen exponentiated logit scale.
        bias: The frozen logit bias.
        form: The base's contrastive form.
        lambda_ord: Weight of L_ord.

    Returns:
        L_con, L_count, L_ord and their weighted sum.
    """
    contrastive = contrastive_loss(
        embeddings.replay_images, embeddings.replay_text, scale, bias, form
    )
    count = count_loss(
        embeddings.count_images,
        embeddings.count_text,
        batch.count_target,
        scale,
    )
    s = readout_s(embeddings.count_images, embeddings.readout_text, scale)
    ordinal = ordinal_loss(s, batch.counts, batch.blocks)
    return LossParts(
        contrastive=contrastive,
        count=count,
        ordinal=ordinal,
        total=contrastive + count + lambda_ord * ordinal,
    )


@dataclasses.dataclass(frozen=True)
class _Chunk:
    replay: bool
    rows: slice


def _chunks(batch: TrainBatch, settings: TrainSettings) -> list[_Chunk]:
    blocks = batch.blocks.tolist()
    starts = [
        i for i in range(len(blocks)) if i == 0 or blocks[i] != blocks[i - 1]
    ]
    if len(starts) != len(set(blocks)):
        raise ValueError("Each block's cells must be contiguous")
    bounds = [*starts, len(blocks)]
    chunks = [
        _Chunk(
            False,
            slice(
                bounds[i], bounds[min(i + settings.micro_blocks, len(starts))]
            ),
        )
        for i in range(0, len(starts), settings.micro_blocks)
    ]
    pairs = batch.replay_images.shape[0]
    chunks.extend(
        _Chunk(True, slice(i, min(i + settings.micro_replay, pairs)))
        for i in range(0, pairs, settings.micro_replay)
    )
    return chunks


def _encode_captions(model: Any, tokens: torch.Tensor) -> torch.Tensor:
    flat = tokens.reshape(-1, tokens.shape[-1])
    unique, inverse = torch.unique(flat, dim=0, return_inverse=True)
    text: torch.Tensor = model.encode_text(unique)[inverse]
    return text.reshape(*tokens.shape[:2], -1)


def _encode_image(model: Any, batch: TrainBatch, chunk: _Chunk) -> torch.Tensor:
    images = batch.replay_images if chunk.replay else batch.count_images
    image: torch.Tensor = model.encode_image(images[chunk.rows])
    return image


def _encode_chunk(
    model: Any, batch: TrainBatch, chunk: _Chunk
) -> tuple[torch.Tensor, ...]:
    image = _encode_image(model, batch, chunk)
    if chunk.replay:
        return image, model.encode_text(batch.replay_tokens[chunk.rows])
    return (
        image,
        _encode_captions(model, batch.count_tokens[chunk.rows]),
        _encode_captions(model, batch.readout_tokens[chunk.rows]),
    )


def _assemble(
    chunks: Sequence[_Chunk], outputs: Sequence[Sequence[torch.Tensor]]
) -> Embeddings:
    count = [o for c, o in zip(chunks, outputs, strict=True) if not c.replay]
    replay = [o for c, o in zip(chunks, outputs, strict=True) if c.replay]
    return Embeddings(
        count_images=torch.cat([o[0] for o in count]),
        count_text=torch.cat([o[1] for o in count]),
        readout_text=torch.cat([o[2] for o in count]),
        replay_images=torch.cat([o[0] for o in replay]),
        replay_text=torch.cat([o[1] for o in replay]),
    )


def _autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def encode_batch(
    model: nn.Module, batch: TrainBatch, settings: TrainSettings
) -> Embeddings:
    """Encodes a batch micro-batch by micro-batch under the current grad mode.

    Args:
        model: The adapted model.
        batch: The batch, on the model's device.
        settings: Micro-batch sizes and device.

    Returns:
        The concatenated encoder outputs.

    Raises:
        ValueError: A block's cells are not contiguous.
    """
    chunks = _chunks(batch, settings)
    with _autocast(settings.device):
        outputs = [_encode_chunk(model, batch, chunk) for chunk in chunks]
    return _assemble(chunks, outputs)


def rng_state(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Returns the CPU RNG state and, on CUDA, the device's RNG state.

    Args:
        device: The training device.

    Returns:
        Both states as CPU byte tensors; the CUDA state is None off CUDA.
    """
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return torch.get_rng_state(), cuda


def set_rng_state(
    device: torch.device, state: tuple[torch.Tensor, torch.Tensor | None]
) -> None:
    """Restores RNG states saved by `rng_state`.

    Args:
        device: The training device.
        state: The CPU state and the CUDA state (or None), CPU byte tensors.

    Raises:
        TypeError: A state is not a CPU byte tensor.
    """
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def gradient_cache_backward(
    model: nn.Module,
    batch: TrainBatch,
    settings: TrainSettings,
    lambda_ord: float,
) -> LossParts:
    """Accumulates the exact full-batch gradient into the LoRA parameters.

    Pass 1 encodes every micro-batch without gradients, recording the RNG
    state before each; the full-batch loss and its gradient with respect to
    the cached embeddings follow; pass 2 re-encodes each micro-batch with
    gradients under its recorded RNG state and backpropagates those
    gradients. Pass 2 runs the text tower only when it has trainable
    parameters; the image tower runs first in each micro-batch, so its RNG
    state is the same either way. No memory bank or earlier-step embedding
    is used.

    Args:
        model: The adapted model.
        batch: The batch, on the model's device.
        settings: Micro-batch sizes, loss form and device.
        lambda_ord: Weight of L_ord.

    Returns:
        The detached full-batch loss terms.

    Raises:
        ValueError: A block's cells are not contiguous.
    """
    chunks = _chunks(batch, settings)
    states, outputs = [], []
    with torch.no_grad(), parametrize.cached(), _autocast(settings.device):
        for chunk in chunks:
            states.append(rng_state(settings.device))
            outputs.append(_encode_chunk(model, batch, chunk))
    after = rng_state(settings.device)
    leaves = [
        [
            o.detach()
            .to(torch.promote_types(o.dtype, torch.float32))
            .requires_grad_(True)
            for o in output
        ]
        for output in outputs
    ]
    loss = batch_loss(
        _assemble(chunks, leaves),
        batch,
        *frozen_logits(model),
        settings.form,
        lambda_ord,
    )
    flat = [leaf for chunk_leaves in leaves for leaf in chunk_leaves]
    grads = iter(torch.autograd.grad(loss.total, flat, allow_unused=True))
    text = any(
        p.requires_grad for p in model.get_submodule("text").parameters()
    )
    for chunk, state, chunk_leaves in zip(chunks, states, leaves, strict=True):
        chunk_grads = [next(grads) for _ in chunk_leaves]
        set_rng_state(settings.device, state)
        with _autocast(settings.device):
            if text:
                output = _encode_chunk(model, batch, chunk)
            else:
                output = (_encode_image(model, batch, chunk),)
        pairs = [
            (o, g.to(o.dtype))
            for o, g in zip(output, chunk_grads[: len(output)], strict=True)
            if o.requires_grad and g is not None
        ]
        if pairs:
            torch.autograd.backward(
                [o for o, _ in pairs], [g for _, g in pairs]
            )
    set_rng_state(settings.device, after)
    return LossParts(
        **{
            field.name: getattr(loss, field.name).detach()
            for field in dataclasses.fields(loss)
        }
    )


def lr_factor(step: int, steps: int) -> float:
    """Returns the learning-rate multiplier of a step.

    Linear warmup over the first ceil(5% of steps) steps, reaching 1 at the
    last warmup step, then a cosine decay to 0 at `steps`.

    Args:
        step: Optimizer steps taken so far.
        steps: Total optimizer steps.
    """
    warmup = max(1, math.ceil(WARMUP_FRACTION * steps))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def make_scheduler(
    optimizer: torch.optim.Optimizer, steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Returns the recipe's schedule, `lr_factor` over `steps` steps.

    Args:
        optimizer: The optimizer whose learning rate is scheduled.
        steps: Total optimizer steps of the configuration.
    """
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, steps)
    )


def steps_per_hour(steps: int, seconds: float) -> float:
    """Returns r, optimizer steps per hour, from the smoke run.

    Args:
        steps: Optimizer steps the smoke run completed.
        seconds: Their wall time.

    Raises:
        ValueError: `steps` or `seconds` is not positive.
    """
    if steps < 1 or seconds <= 0:
        raise ValueError("steps and seconds must be positive")
    return steps * 3600.0 / seconds


def steps_per_configuration(
    arm_budget_hours: float, evaluation_hours: float, rate: float
) -> int:
    """Returns floor(h x r) for one configuration.

    Args:
        arm_budget_hours: The arm budget; each configuration gets a quarter.
        evaluation_hours: Total time of the configuration's 10 D_a
            evaluations.
        rate: r, optimizer steps per hour at the effective batch.

    Returns:
        floor(h x r), h = arm_budget_hours / 4 - evaluation_hours.

    Raises:
        ValueError: The budget leaves no optimizer step.
    """
    hours = arm_budget_hours / len(GRID) - evaluation_hours
    steps = math.floor(hours * rate) if hours > 0 else 0
    if steps < 1:
        raise ValueError("The budget leaves no optimizer step")
    return steps


def evaluation_steps(steps: int) -> tuple[int, ...]:
    """Returns the steps after which D_a is evaluated.

    Args:
        steps: Optimizer steps of the configuration.

    Returns:
        ceil(k x steps / 10) for k = 1..10, without repeats.
    """
    return tuple(
        dict.fromkeys(
            math.ceil(k * steps / EVALUATIONS)
            for k in range(1, EVALUATIONS + 1)
        )
    )


def d_a_comparator(b0_s: float | None, b0_probe: float | None) -> float:
    """Returns max(`rho_wc`(B0, s), `rho_wc`(B0 probe)) on D_a.

    Args:
        b0_s: D_a `rho_wc` of B0 with readout s.
        b0_probe: D_a `rho_wc` of the B0 probe.

    Raises:
        ValueError: Neither comparator value is defined.
    """
    values = [v for v in (b0_s, b0_probe) if v is not None]
    if not values:
        raise ValueError("The D_a comparator needs a defined value")
    return max(values)


def is_futile(best_d_a: Sequence[float | None], comparator: float) -> bool:
    """Applies the futility rule to the first two configurations.

    Args:
        best_d_a: Best D_a `rho_wc` of each configuration so far.
        comparator: The D_a comparator (point estimate).

    Returns:
        True when none of them beats the comparator.
    """
    return not any(v is not None and v > comparator for v in best_d_a)


def choose_configuration(best_d_a: Sequence[float | None]) -> int | None:
    """Returns the index of the highest best D_a, the first on ties.

    Args:
        best_d_a: Best D_a `rho_wc` of each configuration.
    """
    chosen: int | None = None
    for index, value in enumerate(best_d_a):
        if value is None:
            continue
        current = None if chosen is None else best_d_a[chosen]
        if current is None or value > current:
            chosen = index
    return chosen


def make_optimizer(
    parameters: Sequence[nn.Parameter], learning_rate: float
) -> torch.optim.AdamW:
    """Returns the recipe's AdamW.

    Args:
        parameters: The trainable LoRA parameters.
        learning_rate: Peak learning rate.
    """
    return torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        betas=BETAS,
        weight_decay=WEIGHT_DECAY,
    )


def configuration_dir(
    root: pathlib.Path, learning_rate: float, lambda_ord: float
) -> pathlib.Path:
    """Returns the checkpoint directory of a grid configuration.

    Args:
        root: The arm's checkpoint root.
        learning_rate: The configuration's peak learning rate.
        lambda_ord: Its weight of L_ord.
    """
    return root / f"lr{learning_rate:g}-ord{lambda_ord:g}"


def save(path: pathlib.Path, state: dict[str, Any]) -> None:
    """Saves a training state atomically with `torch.save`.

    Args:
        path: The state file.
        state: Tensors and plain values.
    """
    buffer = io.BytesIO()
    torch.save(state, buffer)
    phase4_run._write_bytes(path, buffer.getvalue())


def _identity(configuration: Configuration) -> dict[str, float | int]:
    return dataclasses.asdict(configuration)


def _evaluate(model: nn.Module, evaluate: DaCallback) -> float | None:
    model.eval()
    with torch.no_grad():
        value = evaluate(model)
    model.train()
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def train_configuration(
    model: nn.Module,
    configuration: Configuration,
    *,
    batch_stream: BatchStream,
    evaluate: DaCallback,
    checkpoint_dir: pathlib.Path,
    settings: TrainSettings,
) -> ConfigurationResult:
    """Trains one configuration, resuming from its checkpoint if present.

    A fresh configuration starts from the seeded LoRA initialization and
    seed 0. The state (LoRA, optimizer, scheduler, RNG, D_a curve and best
    checkpoint) is saved atomically after every D_a evaluation.

    Args:
        model: Model passed through phase5_lora.apply_lora, on the device.
        configuration: Learning rate, lambda_ord and steps.
        batch_stream: Called with the first step to run; yields that step's
            batch and the following ones, and is closed when training ends
            or fails.
        evaluate: Returns the D_a `rho_wc` of readout s of a model; called
            in eval mode without gradients. A non-finite value is recorded
            as undefined (None).
        checkpoint_dir: Directory of this configuration's state.
        settings: Loss form, micro-batches and device.

    Returns:
        The D_a curve and the best D_a checkpoint.

    Raises:
        ValueError: The saved state belongs to another configuration.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / STATE_FILE
    optimizer = make_optimizer(
        lora.trainable_parameters(model), configuration.learning_rate
    )
    scheduler = make_scheduler(optimizer, configuration.steps)
    state: dict[str, Any]
    if path.is_file():
        state = torch.load(path, weights_only=True)
        if state["configuration"] != _identity(configuration):
            raise ValueError(f"{path} holds another configuration")
        lora.load_lora_state_dict(model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        set_rng_state(settings.device, (state["rng"], state["cuda_rng"]))
    else:
        lora.reset_lora(model)
        torch.manual_seed(SEED)
        state = {
            "configuration": _identity(configuration),
            "step": 0,
            "curve": [],
            "best_step": None,
            "best_d_a": None,
            "best_lora": {},
        }
    handle: Any = model
    handle.set_grad_checkpointing(settings.grad_checkpointing)
    marks = set(evaluation_steps(configuration.steps))
    step = state["step"]
    model.train()
    with contextlib.closing(batch_stream(step)) as batches:
        while step < configuration.steps:
            optimizer.zero_grad(set_to_none=True)
            gradient_cache_backward(
                model,
                next(batches).to(settings.device),
                settings,
                configuration.lambda_ord,
            )
            optimizer.step()
            scheduler.step()
            step += 1
            if step not in marks:
                continue
            value = _evaluate(model, evaluate)
            state["curve"].append([step, value])
            best = state["best_d_a"]
            if value is not None and (best is None or value > best):
                state["best_step"], state["best_d_a"] = step, value
                state["best_lora"] = lora.lora_state_dict(model)
            rng, cuda_rng = rng_state(settings.device)
            state.update(
                step=step,
                lora=lora.lora_state_dict(model),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=rng,
                cuda_rng=cuda_rng,
            )
            save(path, state)
    return ConfigurationResult(
        learning_rate=configuration.learning_rate,
        lambda_ord=configuration.lambda_ord,
        steps=configuration.steps,
        curve=tuple((int(s), v) for s, v in state["curve"]),
        best_step=state["best_step"],
        best_d_a=state["best_d_a"],
        best_state=dict(state["best_lora"]),
    )


def train_arm(
    model: nn.Module,
    *,
    steps: int,
    comparator: float,
    batch_stream: BatchStream,
    evaluate: DaCallback,
    checkpoint_root: pathlib.Path,
    settings: TrainSettings,
) -> ArmResult:
    """Runs the grid of one LoRA arm with the futility rule.

    Args:
        model: Model passed through phase5_lora.apply_lora, on the device.
        steps: Optimizer steps per configuration.
        comparator: d_a_comparator of B0 on D_a.
        batch_stream: As in train_configuration.
        evaluate: As in train_configuration; reads only D_a.
        checkpoint_root: Parent of one directory per configuration.
        settings: Loss form, micro-batches and device.

    Returns:
        The trained configurations, the chosen one and the futility flag.
    """
    results: list[ConfigurationResult] = []
    for learning_rate, lambda_ord in GRID:
        if len(results) == CONFIGURATIONS_BEFORE_FUTILITY and is_futile(
            [r.best_d_a for r in results], comparator
        ):
            return ArmResult(tuple(results), None, True, comparator)
        results.append(
            train_configuration(
                model,
                Configuration(learning_rate, lambda_ord, steps),
                batch_stream=batch_stream,
                evaluate=evaluate,
                checkpoint_dir=configuration_dir(
                    checkpoint_root, learning_rate, lambda_ord
                ),
                settings=settings,
            )
        )
    chosen = choose_configuration([r.best_d_a for r in results])
    return ArmResult(tuple(results), chosen, False, comparator)
