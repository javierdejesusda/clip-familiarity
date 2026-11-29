"""Defines the pilot, gate and number axis CLIP models and loads them."""

from collections.abc import Callable
import contextlib
import dataclasses
import importlib
import pathlib
from types import MappingProxyType
from typing import Protocol

import numpy as np
import open_clip
from PIL import Image
import torch

from clipfam import fetch


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """An immutable pretrained model reference.

    Attributes:
        name: Registry key and cache directory name.
        repo_id: Public checkpoint repository.
        revision: Immutable checkpoint revision.
        filename: Checkpoint file in the repository.
        samples_seen: Nominal number of training examples, including repeats,
            or zero when the checkpoint does not record it.
        architecture: OpenCLIP architecture name.
        pretrained_tag: OpenCLIP tag, when one exists.
    """

    name: str
    repo_id: str
    revision: str
    filename: str
    samples_seen: int
    architecture: str = "ViT-B-32"
    pretrained_tag: str | None = None


class ClipTower(Protocol):
    """Projected CLIP encoding operations used by the embedding pipeline.

    Attributes:
        embed_dim: Projection width shared by both towers.
    """

    embed_dim: int

    def encode_text(
        self, text: torch.Tensor, normalize: bool = False
    ) -> torch.Tensor:
        """Projects a batch of tokenized prompts."""

    def encode_image(
        self, image: torch.Tensor, normalize: bool = False
    ) -> torch.Tensor:
        """Projects a batch of preprocessed images."""


class ClipTokenizer(Protocol):
    """Tokenizer operations provided by OpenCLIP's SimpleTokenizer."""

    def __call__(self, texts: list[str]) -> torch.Tensor:
        """Makes a padded batch of model-ready tokens."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encodes a string without padding or model context truncation."""


@dataclasses.dataclass(frozen=True)
class ModelHandle:
    """An inference-ready model and its input transforms.

    Attributes:
        model: CLIP text and image towers.
        preprocess: Evaluation-time image transform.
        tokenizer: CLIP text tokenizer.
        logit_scale: Exponentiated scale for cosine logits.
        device: Device that receives input batches.
    """

    model: ClipTower
    preprocess: Callable[[Image.Image], torch.Tensor]
    tokenizer: ClipTokenizer
    logit_scale: float
    device: str | torch.device = "cpu"


def _ladder(samples: int, training_config: str) -> ModelSpec:
    return ModelSpec(
        name=f"b32-400m-{samples}b",
        repo_id="laion/scaling-laws-openclip",
        revision="ff857939164def1f6a27e2403ad5b978e1a8f839",
        filename=f"Model-B-32_Data-400M_Samples-{samples}B_{training_config}.pt",
        samples_seen=samples * 10**9,
    )


MODEL_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ModelSpec(
                name="b32-laion400m-e32",
                repo_id="timm/vit_base_patch32_clip_224.laion400m_e32",
                revision="faf88d716a164f74a5eaf785acf215a1bb7cfccd",
                filename="open_clip_model.safetensors",
                samples_seen=400_000_000 * 32,
                pretrained_tag="laion400m_e32",
            ),
            _ladder(3, "lr-1e-3_bs-88k"),
            _ladder(13, "lr-1e-3_bs-86k"),
            _ladder(34, "lr-5e-4_bs-32k"),
        )
    }
)
GATE_MODEL_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ModelSpec(
                name=f"rn50-{corpus}",
                repo_id=f"timm/resnet50_clip.{corpus}",
                revision=revision,
                filename="open_clip_model.safetensors",
                samples_seen=0,
                architecture="RN50-quickgelu",
                pretrained_tag=corpus,
            )
            for corpus, revision in (
                ("cc12m", "d72a2fdb0278498f216ca970010d730b95249beb"),
                ("yfcc15m", "c94a9e3bde942b58c1cd13bb0a03d3c1ff4cb056"),
            )
        )
    }
)
"""Checkpoints for the data specificity gate, kept out of the ladder."""
NUMBER_MODEL_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ModelSpec(
                name="b32-openai",
                repo_id="timm/vit_base_patch32_clip_224.openai",
                revision="a6f597a30f7b82c51704746581f9a4e41421e878",
                filename="open_clip_model.safetensors",
                samples_seen=0,
                pretrained_tag="openai",
            ),
        )
    }
)
"""Reported checkpoints of the number axis pilot, kept out of the ladder."""
_LADDER_SPECS = frozenset(
    spec for spec in MODEL_SPECS.values() if spec.pretrained_tag is None
)


def _checkpoint_globals(
    spec: ModelSpec,
) -> contextlib.AbstractContextManager[None]:
    if spec not in _LADDER_SPECS:
        return contextlib.nullcontext()
    # The pinned training checkpoints include a legacy NumPy float64 metric.
    scalar = importlib.import_module("numpy._core.multiarray").scalar
    return torch.serialization.safe_globals(
        [
            (scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
        ]
    )


def fetch_model(spec: ModelSpec) -> pathlib.Path:
    """Returns the pinned checkpoint for the given model, fetching on miss."""
    return fetch.fetch_model_weights(spec.repo_id, spec.filename, spec.revision)


def load_model(spec: ModelSpec, device: str | torch.device) -> ModelHandle:
    """Loads an evaluation model from its pinned local checkpoint.

    Args:
        spec: Model registry entry.
        device: Torch device for inference.

    Returns:
        The evaluation model, input transforms and exponentiated logit scale.
    """
    options = {}
    if spec.pretrained_tag is not None:
        config = open_clip.get_pretrained_cfg(
            spec.architecture, spec.pretrained_tag
        )
        # A local weight path does not apply the tag's activation or transforms.
        options = {
            "force_quick_gelu": config["quick_gelu"],
            "image_mean": config["mean"],
            "image_std": config["std"],
            "image_interpolation": config["interpolation"],
            "image_resize_mode": config["resize_mode"],
        }
    checkpoint = fetch_model(spec)
    with _checkpoint_globals(spec):
        model, _, preprocess = open_clip.create_model_and_transforms(
            spec.architecture,
            pretrained=str(checkpoint),
            device=device,
            weights_only=True,
            **options,
        )
    model.eval()
    return ModelHandle(
        model=model,
        preprocess=preprocess,
        tokenizer=open_clip.get_tokenizer(spec.architecture),
        logit_scale=float(model.logit_scale.detach().exp().item()),
        device=device,
    )
