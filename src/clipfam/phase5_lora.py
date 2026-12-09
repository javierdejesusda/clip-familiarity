"""Phase 5 step B: LoRA adapters for arms B4a and B4b.

Protocol section 5: LoRA rank 16, alpha 32, on attention q, k, v, output and
MLP layers of every transformer block; a post-block attention-pooling head
stays frozen. Fused projections (the timm vision `attn.qkv` Linear and the
open_clip text `attn.in_proj_weight`) get one adapter per q, k and v part.
Each adapter is a weight parametrization W + (alpha / rank) * B A, with A
initialized as PEFT does (Kaiming uniform, a = sqrt(5)) and B zero, so the
adapted model equals the frozen model before the first step.
"""

from collections.abc import Iterator
from collections.abc import Mapping
import dataclasses
import math
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

RANK = 16
ALPHA = 32
SCALE = ALPHA / RANK
"""The LoRA scale alpha / rank applied to B A."""
SEED = 0
"""Seed of the adapter initialization."""
B4A = "B4a"
"""Vision LoRA on all blocks, text frozen."""
B4B = "B4b"
"""Vision plus text LoRA on all blocks."""
ARMS = (B4A, B4B)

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
_TOWERS = {
    "vision": ("visual.trunk.blocks", _VISION_TARGETS),
    "text": ("text.transformer.resblocks", _TEXT_TARGETS),
}
_ARM_TOWERS = {B4A: ("vision",), B4B: ("vision", "text")}


class LoraDelta(nn.Module):
    """Parametrization W + scale * B A, one low-rank pair per fused part.

    Attributes:
        parts: Number of row blocks of W with their own pair (3 for fused
            q, k, v projections, else 1).
        scale: alpha / rank.
        lora_a: A of each part, shape (parts, rank, in_features).
        lora_b: B of each part, shape (parts, out_features / parts, rank).
    """

    def __init__(self, weight: torch.Tensor, parts: int) -> None:
        """Creates zero-effect adapters of rank RANK shaped for `weight`.

        Args:
            weight: The frozen weight, shape (out_features, in_features).
            parts: Number of equal row blocks with their own pair.

        Raises:
            ValueError: The rows of `weight` do not split into `parts`.
        """
        super().__init__()
        rows, columns = weight.shape
        if rows % parts:
            raise ValueError(f"{rows} rows do not split into {parts} parts")
        self.parts = parts
        self.scale = SCALE
        options: dict[str, Any] = {
            "dtype": weight.dtype,
            "device": weight.device,
        }
        self.lora_a = nn.Parameter(torch.zeros(parts, RANK, columns, **options))
        self.lora_b = nn.Parameter(
            torch.zeros(parts, rows // parts, RANK, **options)
        )

    def reset(self, generator: torch.Generator) -> None:
        """Draws A as PEFT does and sets B to zero.

        Args:
            generator: CPU source of the Kaiming uniform draws, so the draws
                do not depend on the device.
        """
        with torch.no_grad():
            for part in self.lora_a:
                draw = torch.empty(part.shape)
                nn.init.kaiming_uniform_(
                    draw, a=math.sqrt(5), generator=generator
                )
                part.copy_(draw)
            self.lora_b.zero_()

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Returns the adapted weight.

        Args:
            weight: The frozen weight.

        Returns:
            weight plus scale times the stacked B A of every part.
        """
        delta = torch.bmm(self.lora_b, self.lora_a).reshape(weight.shape)
        return weight + self.scale * delta


@dataclasses.dataclass(frozen=True)
class AdapterCounts:
    """What apply_lora adapted.

    Attributes:
        vision_blocks: Vision blocks carrying adapters.
        text_blocks: Text blocks carrying adapters.
        adapters: Parametrized weights.
        low_rank_pairs: (A, B) pairs, q, k and v counted separately.
        parameters: Trainable LoRA parameters.
    """

    vision_blocks: int
    text_blocks: int
    adapters: int
    low_rank_pairs: int
    parameters: int


def _blocks(model: nn.Module, path: str) -> list[nn.Module]:
    blocks: Any = model.get_submodule(path)
    return list(blocks)


def _deltas(model: nn.Module) -> Iterator[tuple[str, LoraDelta]]:
    for name, module in model.named_modules():
        if isinstance(module, LoraDelta):
            yield name, module


def apply_lora(model: nn.Module, arm: str) -> AdapterCounts:
    """Freezes the model and adds the arm's adapters.

    Args:
        model: open_clip CustomTextCLIP with a timm vision trunk
            (`visual.trunk.blocks`) and an open_clip text transformer
            (`text.transformer.resblocks`).
        arm: B4A or B4B.

    Returns:
        The adapter counts.

    Raises:
        ValueError: Unknown arm, or the model already carries adapters.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; use {ARMS}")
    if next(_deltas(model), None) is not None:
        raise ValueError("The model already carries LoRA adapters")
    model.requires_grad_(False)
    for tower in _ARM_TOWERS[arm]:
        blocks_path, targets = _TOWERS[tower]
        for block in _blocks(model, blocks_path):
            for path, attribute, parts in targets:
                module = block.get_submodule(path)
                weight = getattr(module, attribute)
                parametrize.register_parametrization(
                    module, attribute, LoraDelta(weight, parts)
                )
    reset_lora(model)
    return adapter_counts(model)


def adapter_counts(model: nn.Module) -> AdapterCounts:
    """Counts the adapters of a model passed through apply_lora.

    Args:
        model: The adapted model.

    Returns:
        The adapter counts.
    """
    blocks: dict[str, set[str]] = {tower: set() for tower in _TOWERS}
    adapters = pairs = 0
    for name, delta in _deltas(model):
        adapters += 1
        pairs += delta.parts
        for tower, (path, _) in _TOWERS.items():
            prefix = f"{path}."
            if name.startswith(prefix):
                blocks[tower].add(name[len(prefix) :].split(".", 1)[0])
    return AdapterCounts(
        vision_blocks=len(blocks["vision"]),
        text_blocks=len(blocks["text"]),
        adapters=adapters,
        low_rank_pairs=pairs,
        parameters=sum(p.numel() for p in trainable_parameters(model)),
    )


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Returns the parameters that require gradients, in module order.

    Args:
        model: The adapted model.
    """
    return [p for p in model.parameters() if p.requires_grad]


def reset_lora(model: nn.Module) -> None:
    """Draws every adapter as at creation, B zero.

    A is drawn in module order from one CPU generator seeded with SEED.

    Args:
        model: The adapted model.
    """
    generator = torch.Generator().manual_seed(SEED)
    for _, delta in _deltas(model):
        delta.reset(generator)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Returns detached CPU copies of the adapter parameters.

    Args:
        model: The adapted model.

    Returns:
        Adapter tensors keyed by their parameter names in `model`.
    """
    return {
        f"{name}.{key}": value.detach().cpu().clone()
        for name, delta in _deltas(model)
        for key, value in delta.state_dict().items()
    }


def load_lora_state_dict(
    model: nn.Module, state: Mapping[str, torch.Tensor]
) -> None:
    """Copies saved adapter tensors into an adapted model.

    Args:
        model: Adapted model of the same arm as the saved state.
        state: Output of lora_state_dict.

    Raises:
        ValueError: The LoRA keys differ from the model's.
    """
    targets = {
        f"{name}.{key}": value
        for name, delta in _deltas(model)
        for key, value in delta.named_parameters()
    }
    if targets.keys() != state.keys():
        raise ValueError("The saved LoRA keys differ from the model's")
    with torch.no_grad():
        for key, value in targets.items():
            value.copy_(state[key])
