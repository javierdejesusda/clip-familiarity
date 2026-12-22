"""Phase 7A registry and loaders for unbenchmarked 2025-2026 dual encoders.

Pins six 2025-2026 single-embedding dual-encoder checkpoints outside the
Phase 5A / Stage 6A 29-model audit:
  - Google DeepMind TIPSv2 (`google/tipsv2-g14`, `google/tipsv2-so400m14`)
  - UC Berkeley TULIP (`TULIP-G-16-384`, `TULIP-so400m-14-384`, SL2)
  - NVIDIA C-RADIOv4-H with `siglip2-g` text adaptor (`nvidia/C-RADIOv4-H`)
  - Apple MobileCLIP2-S4 (`timm/MobileCLIP2-S4-OpenCLIP`)

Stage 7C adds one embedding model built on a vision-language model, Qwen
`Qwen3-VL-Embedding-2B`, in its own tuple, so the six Stage 7A records and
their summary stay as they are.
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import itertools
import logging
import pathlib
from types import MappingProxyType
from typing import Any
import urllib.request

from huggingface_hub import hf_hub_download
import numpy as np
import numpy.typing as npt
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from clipfam import models
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_run

HF_TIPSV2 = "hf_tipsv2"
TULIP_OPEN_CLIP = "tulip_open_clip"
NVIDIA_RADIO = "nvidia_radio"
OPEN_CLIP = "open_clip"
QWEN3_VL_EMBEDDING = "qwen3_vl_embedding"
LOADERS = (
    HF_TIPSV2,
    TULIP_OPEN_CLIP,
    NVIDIA_RADIO,
    OPEN_CLIP,
    QWEN3_VL_EMBEDDING,
)
"""Supported Phase 7 loader backends."""

_TIPSV2_PAPER = "https://arxiv.org/abs/2604.12012"
_TULIP_PAPER = "https://arxiv.org/abs/2503.15485"
_RADIO_PAPER = "https://arxiv.org/abs/2601.17237"
_MOBILECLIP2_PAPER = "https://arxiv.org/abs/2508.20691"
_TULIP_TOKENIZER_REPO = "ZinengTang/tulip-tokenizer"
_TULIP_TOKENIZER_REVISION = "a1336160d896feb141fd2d658367fa2a743ec59f"
_RADIO_HUB_REPO = "NVlabs/RADIO:4ffaf15d0ff48197c194e306772bdb5fb92db230"
_TEXT_BATCH = 256
QWEN_INSTRUCTION = "Represent the user's input."
"""Default instruction of the model card, used for images and captions."""
QWEN_IMAGE_BATCH = 16
"""Images per pass; one image can take 1,280 tokens."""
_LOG = logging.getLogger(__name__)

TULIP_PREPROCESS_KWARGS: MappingProxyType[str, Any] = MappingProxyType(
    {
        "image_mean": (0.5, 0.5, 0.5),
        "image_std": (0.5, 0.5, 0.5),
        "image_interpolation": "bicubic",
        "image_resize_mode": "squash",
    }
)
"""SigLIP/SigLIP 2 image preprocessing used by TULIP checkpoints."""

TULIP_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer.model",
)
"""Asset filenames fetched for the pinned TULIP Hugging Face tokenizer."""


@dataclasses.dataclass(frozen=True)
class Phase7Candidate:
    """One pinned Phase 7A 2025-2026 single-embedding dual-encoder candidate.

    Attributes:
        name: Stable short name used in result filenames.
        protocol_id: Canonical paper or Hugging Face identifier.
        repo_id: Hugging Face repo or download URL holding the weights.
        revision: Full 40-char HF commit SHA or checkpoint tag for URL weights.
        loader: One of LOADERS.
        corpus: Pretraining corpus or teacher summary.
        license_id: License identifier covering the weights.
        context_length: Maximum text token context length.
        image_size: Square input image side in pixels; for a loader that keeps
            the native size, the side of the largest area.
        lowercase: Whether prompts are lowercased before tokenizing.
        imagenet_top1: Published ImageNet-1k zero-shot top-1, or None.
        imagenet_source: Source URL of `imagenet_top1`, or None.
        architecture: OpenCLIP architecture name when applicable.
        pretrained_tag: OpenCLIP pretrained tag when applicable.
        checkpoint_url: Direct checkpoint URL for TULIP weights.
        checkpoint_sha256: Pinned sha256 of the `checkpoint_url` bytes; the
            file is rejected before unpickling when its digest differs.
        adaptor_name: RADIO text adaptor name when `loader == NVIDIA_RADIO`.
        notes: Short provenance note.
    """

    name: str
    protocol_id: str
    repo_id: str
    revision: str
    loader: str
    corpus: str
    license_id: str
    context_length: int
    image_size: int
    lowercase: bool = True
    imagenet_top1: float | None = None
    imagenet_source: str | None = None
    architecture: str | None = None
    pretrained_tag: str | None = None
    checkpoint_url: str | None = None
    checkpoint_sha256: str | None = None
    adaptor_name: str | None = None
    notes: str = ""


CANDIDATES: tuple[Phase7Candidate, ...] = (
    Phase7Candidate(
        name="tipsv2-g14",
        protocol_id="google/tipsv2-g14",
        repo_id="google/tipsv2-g14",
        revision="3b894860ec66202924d6938cfc6c4a7b780e19e1",
        loader=HF_TIPSV2,
        corpus="WebLI + iBOT++ dense spatial",
        license_id="apache-2.0",
        context_length=64,
        image_size=448,
        lowercase=True,
        imagenet_top1=80.7,
        imagenet_source=_TIPSV2_PAPER,
        notes="TIPSv2 g/14 (CVPR 2026), 1.49B params, 448px, IN-1k 80.7.",
    ),
    Phase7Candidate(
        name="tipsv2-so400m14",
        protocol_id="google/tipsv2-so400m14",
        repo_id="google/tipsv2-so400m14",
        revision="9b102a53330ded7d64a5ba5d743fbf333f23fc95",
        loader=HF_TIPSV2,
        corpus="WebLI + iBOT++ dense spatial",
        license_id="apache-2.0",
        context_length=64,
        image_size=448,
        lowercase=True,
        imagenet_top1=None,
        imagenet_source=_TIPSV2_PAPER,
        notes="TIPSv2 SO400M/14 (CVPR 2026), 860M params, 448px.",
    ),
    Phase7Candidate(
        name="tulip-g16-384",
        protocol_id="tulip-berkeley/TULIP-G-16-384-SL2",
        repo_id=_TULIP_TOKENIZER_REPO,
        revision="ckpt-s2/tulip-G-16-384.ckpt",
        loader=TULIP_OPEN_CLIP,
        corpus="SigLIP + generative aug + recon",
        license_id="mit",
        context_length=64,
        image_size=384,
        lowercase=True,
        imagenet_top1=None,
        imagenet_source=_TULIP_PAPER,
        architecture="TULIP-G-16-384",
        checkpoint_url=(
            "https://s3.us-west-1.wasabisys.com/tulip/ckpt-s2/"
            "tulip-G-16-384.ckpt"
        ),
        checkpoint_sha256=(
            "57f4c54452ad157c149e498ea9d9fc65ca70fa8ea48c60df419aec88e3302ee0"
        ),
        notes="TULIP Giant-16-384 SL2 (UC Berkeley 2025), targets counting.",
    ),
    Phase7Candidate(
        name="tulip-so400m-14-384",
        protocol_id="tulip-berkeley/TULIP-so400m-14-384-SL2",
        repo_id=_TULIP_TOKENIZER_REPO,
        revision="ckpt-s2/tulip-so400m-14-384.ckpt",
        loader=TULIP_OPEN_CLIP,
        corpus="SigLIP + generative aug + recon",
        license_id="mit",
        context_length=64,
        image_size=384,
        lowercase=True,
        imagenet_top1=None,
        imagenet_source=_TULIP_PAPER,
        architecture="TULIP-so400m-14-384",
        checkpoint_url=(
            "https://s3.us-west-1.wasabisys.com/tulip/ckpt-s2/"
            "tulip-so400m-14-384.ckpt"
        ),
        checkpoint_sha256=(
            "03bc2d2807f99522be722105c22bf3081400fb8a647b0d4baff80b43349ebb14"
        ),
        notes="TULIP SO400M-14-384 SL2 (UC Berkeley 2025), targets counting.",
    ),
    Phase7Candidate(
        name="c-radiov4-h-siglip2g",
        protocol_id="nvidia/C-RADIOv4-H@siglip2-g",
        repo_id="nvidia/C-RADIOv4-H",
        revision="0057b339059c0b9e1b4ba996f975410ebbfdfcc8",
        loader=NVIDIA_RADIO,
        corpus="Distilled SigLIP2-g + DINOv3-7B + SAM 3",
        license_id="nvidia-open-model",
        context_length=64,
        image_size=512,
        lowercase=True,
        imagenet_top1=None,
        imagenet_source=_RADIO_PAPER,
        adaptor_name="siglip2-g",
        notes="C-RADIOv4-H (Jan 2026) with SigLIP2-g single-vector adaptor.",
    ),
    Phase7Candidate(
        name="mobileclip2-s4",
        protocol_id="apple/MobileCLIP2-S4",
        repo_id="timm/MobileCLIP2-S4-OpenCLIP",
        revision="07c7be98ae338bbfe285eb669662d739432e6f14",
        loader=OPEN_CLIP,
        corpus="DataCompDR-2B reinforced",
        license_id="apple-amlr",
        context_length=77,
        image_size=256,
        lowercase=True,
        imagenet_top1=81.9,
        imagenet_source=_MOBILECLIP2_PAPER,
        architecture="MobileCLIP2-S4",
        pretrained_tag="dfndr2b",
        notes="Apple MobileCLIP2-S4 (TMLR Aug 2025), 428M, IN-1k 81.9.",
    ),
)
"""Six unbenchmarked 2025-2026 single-embedding dual encoders for Stage 7A."""

STAGE7C_CANDIDATES: tuple[Phase7Candidate, ...] = (
    Phase7Candidate(
        name="qwen3-vl-embedding-2b",
        protocol_id="Qwen/Qwen3-VL-Embedding-2B",
        repo_id="Qwen/Qwen3-VL-Embedding-2B",
        revision="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        loader=QWEN3_VL_EMBEDDING,
        corpus="Qwen3-VL-2B + multimodal retrieval pairs",
        license_id="apache-2.0",
        context_length=8192,
        image_size=1144,
        lowercase=False,
        notes="Qwen3-VL-Embedding-2B (Jan 2026), one tower for both inputs.",
    ),
)
"""The embedding model scored in Stage 7C."""

BY_NAME: MappingProxyType[str, Phase7Candidate] = MappingProxyType(
    {entry.name: entry for entry in (*CANDIDATES, *STAGE7C_CANDIDATES)}
)


_TULIP_CONFIGS: MappingProxyType[str, dict[str, Any]] = MappingProxyType(
    {
        "tulip-g16-384": {
            "embed_dim": 1536,
            "init_logit_bias": -15,
            "custom_text": True,
            "vision_cfg": {
                "image_size": 384,
                "timm_model_name": "vit_giantopt_patch16_siglip_384",
                "timm_model_pretrained": False,
                "timm_pool": "map",
                "timm_proj": "none",
            },
            "text_cfg": {
                "context_length": 64,
                "vocab_size": 109871,
                "hf_tokenizer_name": _TULIP_TOKENIZER_REPO,
                "tokenizer_kwargs": {"clean": "canonicalize"},
                "width": 1152,
                "heads": 16,
                "layers": 27,
                "mlp_ratio": 3.7362,
                "no_causal_mask": True,
                "proj_bias": True,
                "pool_type": "last",
                "norm_kwargs": {"eps": 1e-6},
                "act_kwargs": {"approximate": "tanh"},
            },
        },
        "tulip-so400m-14-384": {
            "embed_dim": 1152,
            "init_logit_bias": -15,
            "custom_text": True,
            "vision_cfg": {
                "image_size": 384,
                "timm_model_name": "vit_so400m_patch14_siglip_384",
                "timm_model_pretrained": False,
                "timm_pool": "map",
                "timm_proj": "none",
            },
            "text_cfg": {
                "context_length": 64,
                "vocab_size": 109871,
                "hf_tokenizer_name": _TULIP_TOKENIZER_REPO,
                "tokenizer_kwargs": {"clean": "canonicalize"},
                "width": 1152,
                "heads": 16,
                "layers": 27,
                "mlp_ratio": 3.7362,
                "no_causal_mask": True,
                "proj_bias": True,
                "pool_type": "last",
                "norm_kwargs": {"eps": 1e-6},
                "act_kwargs": {"approximate": "tanh"},
            },
        },
    }
)


def tulip_model_config(name: str) -> dict[str, Any]:
    """Returns a deep copy of the OpenCLIP config dict for a TULIP model."""
    if name not in _TULIP_CONFIGS:
        raise KeyError(f"Unknown TULIP candidate {name!r}")
    src = _TULIP_CONFIGS[name]
    return {
        "embed_dim": src["embed_dim"],
        "init_logit_bias": src["init_logit_bias"],
        "custom_text": src["custom_text"],
        "vision_cfg": dict(src["vision_cfg"]),
        "text_cfg": dict(src["text_cfg"]),
    }


def normalize_state_dict(raw: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Extracts a flat weight mapping and strips DDP `module.` prefixes."""
    inner: Mapping[str, Any] = raw
    for key in ("state_dict", "model", "module"):
        val = inner.get(key)
        if isinstance(val, Mapping):
            inner = val
            break
    out: dict[str, torch.Tensor] = {}
    for key, val in inner.items():
        if not isinstance(val, torch.Tensor):
            continue
        clean = key[7:] if key.startswith("module.") else key
        out[clean] = val
    return out


def load_tulip_state_dict(
    model: nn.Module, raw: Mapping[str, Any]
) -> list[str]:
    """Loads a TULIP checkpoint, refusing missing keys and logging extras.

    Args:
        model: Uninitialized OpenCLIP TULIP dual encoder.
        raw: Loaded checkpoint mapping.

    Returns:
        Sorted list of unexpected (for example reconstruction-decoder) keys.

    Raises:
        ValueError: Any model parameter or buffer key is missing from `raw`.
    """
    state = normalize_state_dict(raw)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        sample = ", ".join(missing[:10])
        raise ValueError(
            f"TULIP checkpoint missing {len(missing)} required keys: {sample}"
        )
    if unexpected:
        _LOG.info(
            "Ignored %d unexpected training-only TULIP checkpoint keys",
            len(unexpected),
        )
    return sorted(unexpected)


def tulip_token_counts(
    tokenizer: Any, texts: Sequence[str]
) -> npt.NDArray[np.int64]:
    """Counts pre-truncation TULIP tokens including special tokens.

    Uses `phase5_run.special_token_counts` so captions longer than
    `context_length` are never silently clipped before truncation accounting.
    """
    return phase5_run.special_token_counts(tokenizer, texts)


def to_phase5_encoder(entry: Phase7Candidate) -> p5_reg.Phase5Encoder:
    """Converts an OPEN_CLIP Phase 7A candidate into a Phase5Encoder record."""
    if entry.loader != OPEN_CLIP or entry.architecture is None:
        raise ValueError(
            f"{entry.name} uses loader {entry.loader!r}, not OPEN_CLIP"
        )
    spec = models.ModelSpec(
        name=entry.name,
        repo_id=entry.repo_id,
        revision=entry.revision,
        filename="open_clip_model.safetensors",
        samples_seen=0,
        architecture=entry.architecture,
        pretrained_tag=entry.pretrained_tag,
    )
    evidence = p5_reg.LicenseEvidence(
        f"https://huggingface.co/{entry.repo_id}/blob/{entry.revision}/"
        "README.md",
        f"model card declares license: {entry.license_id}",
    )
    imagenet = (
        p5_reg.ImageNetReference(
            entry.imagenet_top1,
            entry.imagenet_source or _MOBILECLIP2_PAPER,
            None,
            entry.notes,
        )
        if entry.imagenet_top1 is not None
        else None
    )
    return p5_reg.Phase5Encoder(
        protocol_id=entry.protocol_id,
        name=entry.name,
        group=p5_reg.G_FROZEN_GROUP,
        corpus=entry.corpus,
        spec=spec,
        text=p5_reg.TextPreprocessing(
            lowercase=entry.lowercase,
            context_length=entry.context_length,
        ),
        license=p5_reg.License(entry.license_id, evidence),
        imagenet=imagenet,
        loss_form=p5_reg.INFONCE,
    )


class TipsV2Encoder:
    """Wraps a Hugging Face TIPSv2 model as a `phase4_pipeline.Encoder`."""

    def __init__(
        self,
        *,
        model: nn.Module,
        device: torch.device,
        image_size: int = 448,
        context_length: int = 64,
        image_batch: int = 32,
        text_batch: int = _TEXT_BATCH,
        lowercase: bool = True,
    ) -> None:
        """Initializes the TIPSv2 dual-encoder wrapper."""
        self._model = model
        self._device = device
        self._image_size = image_size
        self._context_length = context_length
        self._image_batch = image_batch
        self._text_batch = text_batch
        self._lowercase = lowercase
        self._transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        )

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Embeds RGB images into global CLS embeddings in `[0, 1]` scale."""
        chunks: list[npt.NDArray[np.float32]] = []
        handle: Any = self._model
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(images, self._image_batch):
                tensors = torch.stack(
                    [self._transform(img.convert("RGB")) for img in batch],
                    dim=0,
                ).to(self._device)
                out = handle.encode_image(tensors)
                cls_tok: torch.Tensor = out.cls_token[:, 0, :]
                chunks.append(cls_tok.detach().float().cpu().numpy())
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Embeds text strings using TIPSv2's SentencePiece text encoder."""
        chunks: list[npt.NDArray[np.float32]] = []
        handle: Any = self._model
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(texts, self._text_batch):
                prepared = [
                    text.lower() if self._lowercase else text for text in batch
                ]
                feats: torch.Tensor = handle.encode_text(prepared)
                chunks.append(feats.detach().float().cpu().numpy())
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def token_counts(self, texts: Sequence[str]) -> npt.NDArray[np.int64]:
        """Counts non-padding tokens per text via TIPSv2's tokenizer."""
        handle: Any = self._model
        tok = getattr(handle, "_tokenizer", None)
        if tok is None and hasattr(handle, "_load_tokenizer"):
            tok = handle._load_tokenizer()
            handle._tokenizer = tok
        prepared = [text.lower() if self._lowercase else text for text in texts]
        if tok is None:
            return np.array([len(t.split()) for t in prepared], dtype=np.int64)
        # Use generous max_len to measure true pre-truncation token count.
        _, paddings = tok.tokenize(prepared, max_len=512)
        pad_arr = np.asarray(paddings, dtype=np.int64)
        return np.asarray((pad_arr == 0).sum(axis=1), dtype=np.int64)

    def logit_scale(self) -> float:
        """Returns inverse temperature (cosine logit scale)."""
        cfg = getattr(self._model, "config", None)
        temp = getattr(cfg, "temperature", None)
        if temp is None:
            temp = getattr(cfg, "temperature_init_value", 0.01)
        val = float(temp) if temp is not None else 0.01
        return 1.0 / val if val > 0.0 else 100.0


class RadioSiglip2Encoder:
    """Wraps NVIDIA C-RADIOv4-H with its SigLIP2-g single-vector adaptor."""

    def __init__(
        self,
        *,
        model: nn.Module,
        adaptor_name: str,
        device: torch.device,
        image_size: int = 512,
        context_length: int = 64,
        image_batch: int = 32,
        text_batch: int = _TEXT_BATCH,
    ) -> None:
        """Initializes the C-RADIOv4 + SigLIP2 adaptor wrapper."""
        self._model = model
        self._adaptor_name = adaptor_name
        self._device = device
        self._image_size = image_size
        self._context_length = context_length
        self._image_batch = image_batch
        self._text_batch = text_batch
        self._transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
            ]
        )

    def _adaptor(self) -> Any:
        adaptors: Any = self._model.adaptors
        return adaptors[self._adaptor_name]

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        )

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Embeds RGB images via RADIO's `siglip2-g` summary head."""
        chunks: list[npt.NDArray[np.float32]] = []
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(images, self._image_batch):
                tensors = torch.stack(
                    [self._transform(img.convert("RGB")) for img in batch],
                    dim=0,
                ).to(self._device)
                out = self._model(tensors)
                ada_out = out[self._adaptor_name]
                summary: torch.Tensor = ada_out.summary
                chunks.append(summary.detach().float().cpu().numpy())
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Embeds texts via the paired SigLIP2-g text adaptor."""
        adaptor = self._adaptor()
        chunks: list[npt.NDArray[np.float32]] = []
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(texts, self._text_batch):
                tok_out = adaptor.tokenizer(list(batch))
                moved = {
                    k: v.to(self._device) if isinstance(v, torch.Tensor) else v
                    for k, v in tok_out.items()
                }
                feats: torch.Tensor = adaptor.encode_text(
                    moved, normalize=False
                )
                chunks.append(feats.detach().float().cpu().numpy())
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def token_counts(self, texts: Sequence[str]) -> npt.NDArray[np.int64]:
        """Counts active tokens per text using the adaptor's tokenizer."""
        adaptor = self._adaptor()
        tok = adaptor.tokenizer
        proc = getattr(tok, "_proc", None)
        hf_tok = getattr(proc, "tokenizer", None)
        if hf_tok is not None and hasattr(hf_tok, "encode"):
            return np.fromiter(
                (
                    len(hf_tok.encode(text.lower(), add_special_tokens=True))
                    for text in texts
                ),
                dtype=np.int64,
                count=len(texts),
            )
        tok_out = tok(list(texts))
        ids = tok_out["input_ids"]
        return np.asarray(
            (ids != 0).sum(dim=1).detach().cpu().numpy(), dtype=np.int64
        )

    def logit_scale(self) -> float:
        """Returns cosine similarity logit scale."""
        return 100.0


class QwenEmbeddingEncoder:
    """Wraps `Qwen3-VL-Embedding` as a `phase4_pipeline.Encoder`.

    Follows the model card's defaults: every input is one user turn under the
    default instruction with the generation prompt, images keep their native
    size within the limits of the pinned processor, and the embedding is the
    last hidden state of the last token.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        processor: Any,
        device: torch.device,
        context_length: int,
        image_batch: int = QWEN_IMAGE_BATCH,
        text_batch: int = _TEXT_BATCH,
    ) -> None:
        """Initializes the wrapper.

        Args:
            model: The headless Qwen3-VL model.
            processor: Its processor, which must pad on the right.
            device: Device of the model.
            context_length: Longest input in tokens.
            image_batch: Images per pass.
            text_batch: Texts per pass.
        """
        self._model = model
        self._processor = processor
        self._device = device
        self._context_length = context_length
        self._image_batch = image_batch
        self._text_batch = text_batch

    def _prompts(self, contents: Sequence[dict[str, Any]]) -> list[str]:
        prompts: list[str] = self._processor.apply_chat_template(
            [
                [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": QWEN_INSTRUCTION}],
                    },
                    {"role": "user", "content": [content]},
                ]
                for content in contents
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        return prompts

    def _embed(
        self,
        contents: Sequence[dict[str, Any]],
        images: list[Image.Image] | None,
    ) -> npt.NDArray[np.float32]:
        inputs = self._processor(
            text=self._prompts(contents),
            images=images,
            padding=True,
            truncation=True,
            max_length=self._context_length,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            hidden = self._model(**inputs, use_cache=False).last_hidden_state
        last = inputs["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(contents), device=hidden.device)
        pooled: npt.NDArray[np.float32] = (
            hidden[rows, last].float().cpu().numpy()
        )
        return pooled

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Embeds RGB images, each as one user turn without text."""
        return np.concatenate(
            [
                self._embed(
                    [{"type": "image"}] * len(batch),
                    [image.convert("RGB") for image in batch],
                )
                for batch in itertools.batched(images, self._image_batch)
            ]
        )

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Embeds texts verbatim, each as one user turn."""
        return np.concatenate(
            [
                self._embed(
                    [{"type": "text", "text": text} for text in batch], None
                )
                for batch in itertools.batched(texts, self._text_batch)
            ]
        )

    def token_counts(self, texts: Sequence[str]) -> npt.NDArray[np.int64]:
        """Counts the tokens of each text with its prompt, untruncated."""
        prompts = self._prompts([{"type": "text", "text": t} for t in texts])
        ids = self._processor.tokenizer(prompts)["input_ids"]
        return np.array([len(row) for row in ids], dtype=np.int64)

    def logit_scale(self) -> float:
        """Returns 100, as for C-RADIOv4: the release states no scale."""
        return 100.0


def _load_qwen_embedding(
    entry: Phase7Candidate, device: torch.device, batch_size: int
) -> phase5_run.LoadedEncoder:
    """Loads a pinned `Qwen3-VL-Embedding` checkpoint in its released dtype."""
    from transformers import AutoModel
    from transformers import AutoProcessor

    model, info = AutoModel.from_pretrained(
        entry.repo_id,
        revision=entry.revision,
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"{entry.name} does not match its checkpoint: {info}")
    load_processor: Any = AutoProcessor.from_pretrained
    processor = load_processor(
        entry.repo_id, revision=entry.revision, padding_side="right"
    )
    model.eval().to(device)
    towers = QwenEmbeddingEncoder(
        model=model,
        processor=processor,
        device=device,
        context_length=entry.context_length,
        image_batch=min(batch_size, QWEN_IMAGE_BATCH),
    )
    vision, text = (
        sum(p.numel() for p in part.parameters())
        for part in (model.visual, model.language_model)
    )
    return phase5_run.LoadedEncoder(
        towers=towers,
        checkpoint_pin=f"{entry.repo_id}@{entry.revision}",
        preprocess=(
            "qwen3-vl-embedding:native-size:instruction=default:"
            f"transformers={importlib.metadata.version('transformers')}"
        ),
        token_counts=towers.token_counts,
        params=(vision, text, vision + text),
        handle=None,
    )


def _count_params(model: nn.Module) -> tuple[int, int, int]:
    total = sum(p.numel() for p in model.parameters())
    vision = 0
    text = 0
    for attr in ("vision_encoder", "visual", "model"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module):
            vision = sum(p.numel() for p in sub.parameters())
            break
    for attr in ("text_encoder", "text"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module):
            text = sum(p.numel() for p in sub.parameters())
            break
    if text == 0 and hasattr(model, "adaptors"):
        adaptors: Any = model.adaptors
        text = sum(p.numel() for p in adaptors.parameters())
    return vision, text, total


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_tulip_checkpoint(
    entry: Phase7Candidate, cache_dir: pathlib.Path
) -> tuple[pathlib.Path, str]:
    if entry.checkpoint_url is None:
        raise ValueError(f"{entry.name} has no checkpoint_url")
    if not entry.checkpoint_sha256:
        raise ValueError(f"{entry.name} has no checkpoint_sha256")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{entry.name}.ckpt"
    if target.is_file():
        candidate = target
        actual = _sha256_file(target)
    else:
        candidate = target.with_name(target.name + ".partial")
        digest = hashlib.sha256()
        req = urllib.request.Request(
            entry.checkpoint_url, headers={"User-Agent": "clipfam/0.1"}
        )
        with (
            urllib.request.urlopen(req, timeout=600) as resp,
            open(candidate, "wb") as handle,
        ):
            while chunk := resp.read(1 << 20):
                handle.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
    if actual != entry.checkpoint_sha256:
        candidate.unlink()
        raise ValueError(
            f"{entry.name} checkpoint sha256 mismatch: expected "
            f"{entry.checkpoint_sha256}, got {actual}"
        )
    if candidate != target:
        candidate.replace(target)
    return target, actual


def prepare_radio_model(model: nn.Module, device: torch.device) -> nn.Module:
    """Casts a loaded RADIO model to float32, eval mode, and target device.

    The released `c-radio_v4-h_half.pth.tar` checkpoint can leave both model
    weights and `input_conditioner.dtype` in float16, which conflicts with CUDA
    bfloat16 autocast unless both are cast to float32 before inference.
    """
    prepared = model.float().eval().to(device)
    conditioner: Any = getattr(prepared, "input_conditioner", None)
    if conditioner is not None and hasattr(conditioner, "dtype"):
        conditioner.dtype = torch.float32
    return prepared


def load_candidate(
    entry: Phase7Candidate,
    *,
    device: str = "cuda",
    batch_size: int = 32,
    tulip_cache_dir: pathlib.Path = pathlib.Path("cache/phase7/tulip"),
) -> phase5_run.LoadedEncoder:
    """Loads any Phase 7 candidate as a `LoadedEncoder`.

    Args:
        entry: Pinned candidate from `BY_NAME`.
        device: Torch device string.
        batch_size: Image batch size.
        tulip_cache_dir: Local cache directory for Wasabi TULIP checkpoints.

    Returns:
        `LoadedEncoder` compatible with Stage 6A / Stage 7A scoring.

    Raises:
        ValueError: Unknown loader type.
    """
    if entry.loader == OPEN_CLIP:
        return phase5_run.load_encoder(
            to_phase5_encoder(entry), 0, device=device, batch_size=batch_size
        )

    torch_device = torch.device(device)
    if entry.loader == QWEN3_VL_EMBEDDING:
        return _load_qwen_embedding(entry, torch_device, batch_size)
    tf_ver = importlib.metadata.version("transformers")

    if entry.loader == HF_TIPSV2:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            entry.repo_id,
            revision=entry.revision,
            trust_remote_code=True,
            dtype=torch.float32,
        )
        model.eval().to(torch_device)
        towers = TipsV2Encoder(
            model=model,
            device=torch_device,
            image_size=entry.image_size,
            context_length=entry.context_length,
            image_batch=batch_size,
            lowercase=entry.lowercase,
        )
        return phase5_run.LoadedEncoder(
            towers=towers,
            checkpoint_pin=f"{entry.repo_id}@{entry.revision}",
            preprocess=(
                f"tipsv2:resize={entry.image_size}:unit01:transformers={tf_ver}"
            ),
            token_counts=towers.token_counts,
            params=_count_params(model),
            handle=None,
        )

    if entry.loader == TULIP_OPEN_CLIP:
        import open_clip

        arch = entry.architecture or entry.name
        cfg = tulip_model_config(entry.name)
        open_clip.factory._MODEL_CONFIGS[arch] = cfg
        ckpt_path, ckpt_sha = _download_tulip_checkpoint(entry, tulip_cache_dir)
        model, _, preprocess = open_clip.create_model_and_transforms(
            arch,
            pretrained=None,
            device="cpu",
            **dict(TULIP_PREPROCESS_KWARGS),
        )
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        load_tulip_state_dict(model, raw_ckpt)
        model.eval().to(torch_device)

        hf_tok_path = hf_hub_download(
            repo_id=_TULIP_TOKENIZER_REPO,
            filename="tokenizer_config.json",
            revision=_TULIP_TOKENIZER_REVISION,
        )
        tok_dir = str(pathlib.Path(hf_tok_path).parent)
        # Ensure tokenizer assets are cached locally at pinned revision.
        for fname in TULIP_TOKENIZER_FILES:
            with contextlib.suppress(Exception):
                hf_hub_download(
                    repo_id=_TULIP_TOKENIZER_REPO,
                    filename=fname,
                    revision=_TULIP_TOKENIZER_REVISION,
                )
        tokenizer = open_clip.tokenizer.HFTokenizer(
            tok_dir,
            context_length=entry.context_length,
            clean="canonicalize",
        )
        logit_scale_param = getattr(model, "logit_scale", None)
        logit_scale_val = (
            float(logit_scale_param.exp().item())
            if isinstance(logit_scale_param, torch.Tensor)
            else 100.0
        )
        handle = models.ModelHandle(
            model=model,
            preprocess=preprocess,
            tokenizer=tokenizer,
            logit_scale=logit_scale_val,
            device=torch_device,
        )
        towers_oc = phase5_run.HandleEncoder(
            handle, batch_size, phase5_run.TEXT_BATCH
        )
        oc_ver = importlib.metadata.version("open-clip-torch")
        return phase5_run.LoadedEncoder(
            towers=towers_oc,
            checkpoint_pin=f"{entry.name}:sha256={ckpt_sha}",
            preprocess=f"tulip-open_clip:{arch}:open_clip={oc_ver}",
            token_counts=lambda texts: tulip_token_counts(tokenizer, texts),
            params=_count_params(model),
            handle=handle,
        )

    if entry.loader == NVIDIA_RADIO:
        adaptor_name = entry.adaptor_name or "siglip2-g"
        ckpt_file = hf_hub_download(
            repo_id=entry.repo_id,
            filename="c-radio_v4-h_half.pth.tar",
            revision=entry.revision,
        )
        hub_load: Any = torch.hub.load
        radio_model = hub_load(
            _RADIO_HUB_REPO,
            "radio_model",
            version=ckpt_file,
            adaptor_names=[adaptor_name],
            trust_repo=True,
        )
        radio_model = prepare_radio_model(radio_model, torch_device)
        towers_rad = RadioSiglip2Encoder(
            model=radio_model,
            adaptor_name=adaptor_name,
            device=torch_device,
            image_size=entry.image_size,
            context_length=entry.context_length,
            image_batch=batch_size,
        )
        return phase5_run.LoadedEncoder(
            towers=towers_rad,
            checkpoint_pin=(f"{entry.repo_id}@{entry.revision}:{adaptor_name}"),
            preprocess=(
                f"c-radiov4:resize={entry.image_size}:unit01:"
                f"adaptor={adaptor_name}:transformers={tf_ver}"
            ),
            token_counts=towers_rad.token_counts,
            params=_count_params(radio_model),
            handle=None,
        )

    raise ValueError(f"Unsupported Phase 7 loader {entry.loader!r}")
