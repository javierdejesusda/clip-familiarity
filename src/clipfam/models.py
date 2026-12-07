"""Defines the pilot, gate and number axis CLIP models and loads them."""

from collections.abc import Callable
import contextlib
import dataclasses
import importlib
import pathlib
from types import MappingProxyType
from typing import Any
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
REPLICATION_MODEL_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ModelSpec(
                name="b16-laion400m-e32",
                repo_id="timm/vit_base_patch16_clip_224.laion400m_e32",
                revision="f07dd91aded299f886ab2e484b7fb84de65fc46d",
                filename="open_clip_model.safetensors",
                samples_seen=400_000_000 * 32,
                architecture="ViT-B-16",
                pretrained_tag="laion400m_e32",
            ),
            ModelSpec(
                name="b16-openai",
                repo_id="timm/vit_base_patch16_clip_224.openai",
                revision="977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d",
                filename="open_clip_model.safetensors",
                samples_seen=0,
                architecture="ViT-B-16",
                pretrained_tag="openai",
            ),
            ModelSpec(
                name="l14-laion400m-e32",
                repo_id="timm/vit_large_patch14_clip_224.laion400m_e32",
                revision="2fa800248fb235f0c0f7b55efe4ddcf6a397e5ab",
                filename="open_clip_model.safetensors",
                samples_seen=400_000_000 * 32,
                architecture="ViT-L-14",
                pretrained_tag="laion400m_e32",
            ),
            ModelSpec(
                name="l14-openai",
                repo_id="timm/vit_large_patch14_clip_224.openai",
                revision="18d0535469bb561bf468d76c1d73aa35156c922b",
                filename="open_clip_model.safetensors",
                samples_seen=0,
                architecture="ViT-L-14",
                pretrained_tag="openai",
            ),
            ModelSpec(
                name="siglip-b16-webli",
                repo_id="timm/ViT-B-16-SigLIP",
                revision="41f575766f40e752fdd1383e9565b7f02388c1c4",
                filename="open_clip_model.safetensors",
                samples_seen=0,
                architecture="ViT-B-16-SigLIP",
                pretrained_tag="webli",
            ),
        )
    }
)
"""Unseen replication checkpoints for the P3 number axis."""
REPLICATION_FAMILIES = MappingProxyType(
    {
        "b16-laion400m-e32": "b16",
        "b16-openai": "b16",
        "l14-laion400m-e32": "l14",
        "l14-openai": "l14",
        "siglip-b16-webli": "siglip",
    }
)
"""Model family key per checkpoint in REPLICATION_MODEL_SPECS."""
_HF_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
)
_LADDER_SPECS = frozenset(
    spec for spec in MODEL_SPECS.values() if spec.pretrained_tag is None
)


def _checkpoint_globals(
    spec: ModelSpec, legacy_numpy: bool = False
) -> contextlib.AbstractContextManager[None]:
    if spec not in _LADDER_SPECS and not legacy_numpy:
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


def _text_config(spec: ModelSpec) -> dict[str, Any]:
    config = open_clip.get_model_config(spec.architecture) or {}
    return dict(config.get("text_cfg") or {})


def _hf_tokenizer_repo(
    spec: ModelSpec, checkpoint_tokenizer: bool = False
) -> str | None:
    repo = _text_config(spec).get("hf_tokenizer_name")
    if not repo:
        if checkpoint_tokenizer:
            raise ValueError(
                f"{spec.architecture} has no Hugging Face tokenizer to take "
                "from the checkpoint repository"
            )
        return None
    if checkpoint_tokenizer:
        return spec.repo_id
    if repo != spec.repo_id:
        raise ValueError(
            f"HF tokenizer repo {repo!r} does not match {spec.repo_id!r}"
        )
    return str(repo)


def fetch_model_assets(
    spec: ModelSpec, *, checkpoint_tokenizer: bool = False
) -> tuple[pathlib.Path, ...]:
    """Returns the pinned checkpoint and any tokenizer assets for a model.

    Args:
        spec: Model registry entry.
        checkpoint_tokenizer: Take the Hugging Face tokenizer files from the
            pinned checkpoint repository even when the architecture names
            another tokenizer repository.

    Returns:
        Local paths starting with the checkpoint file.

    Raises:
        ValueError: The architecture's Hugging Face tokenizer repo differs
            from the pinned checkpoint repository, or `checkpoint_tokenizer`
            is set for an architecture without a Hugging Face tokenizer.
    """
    hf_repo = _hf_tokenizer_repo(spec, checkpoint_tokenizer)
    paths = [fetch_model(spec)]
    if hf_repo is not None:
        paths.extend(
            fetch.fetch_model_weights(spec.repo_id, filename, spec.revision)
            for filename in _HF_TOKENIZER_FILES
        )
    return tuple(paths)


def _tokenizer(
    spec: ModelSpec, *, hf: bool, checkpoint_tokenizer: bool = False
) -> ClipTokenizer:
    if not hf:
        tokenizer: ClipTokenizer = open_clip.get_tokenizer(spec.architecture)
        return tokenizer
    from transformers import PreTrainedConfig

    options: dict[str, Any] = {
        "revision": spec.revision,
        "token": False,
        "config": PreTrainedConfig(),
    }
    if not checkpoint_tokenizer:
        tokenizer = open_clip.get_tokenizer(spec.architecture, **options)
        return tokenizer
    text_cfg = _text_config(spec)
    tokenizer = open_clip.tokenizer.HFTokenizer(
        spec.repo_id,
        context_length=text_cfg["context_length"],
        **dict(text_cfg.get("tokenizer_kwargs") or {}),
        **options,
    )
    return tokenizer


def load_model(
    spec: ModelSpec,
    device: str | torch.device,
    *,
    checkpoint_tokenizer: bool = False,
    legacy_numpy_checkpoint: bool = False,
) -> ModelHandle:
    """Loads an evaluation model from its pinned local checkpoint.

    Args:
        spec: Model registry entry.
        device: Torch device for inference.
        checkpoint_tokenizer: Build the Hugging Face tokenizer from the files
            of the pinned checkpoint repository, with the architecture's
            context length and cleaning, instead of the tokenizer repository
            the architecture names.
        legacy_numpy_checkpoint: Allow the NumPy scalar and dtype globals of
            a training checkpoint under weights-only unpickling.

    Returns:
        The evaluation model, input transforms and exponentiated logit scale.

    Raises:
        ValueError: The architecture's Hugging Face tokenizer repo differs
            from the pinned checkpoint repository, or `checkpoint_tokenizer`
            is set for an architecture without a Hugging Face tokenizer.
    """
    options: dict[str, Any] = {}
    if spec.pretrained_tag is not None:
        config = open_clip.get_pretrained_cfg(
            spec.architecture, spec.pretrained_tag
        )
        # A local weight path does not apply the tag's activation or transforms.
        options = {
            "force_quick_gelu": bool(config.get("quick_gelu", False)),
            "image_mean": config["mean"],
            "image_std": config["std"],
            "image_interpolation": config["interpolation"],
            "image_resize_mode": config["resize_mode"],
        }
    assets = fetch_model_assets(spec, checkpoint_tokenizer=checkpoint_tokenizer)
    checkpoint = assets[0]
    with _checkpoint_globals(spec, legacy_numpy_checkpoint):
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
        tokenizer=_tokenizer(
            spec, hf=len(assets) > 1, checkpoint_tokenizer=checkpoint_tokenizer
        ),
        logit_scale=float(model.logit_scale.detach().exp().item()),
        device=device,
    )
