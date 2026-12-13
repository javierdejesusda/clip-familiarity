"""Phase 6A registry and loaders for untested Dec-2026 dual encoders.

Pins five Apache-2.0 dual-encoder checkpoints released after or omitted from
Phase 5 step A: three fixed-resolution open_clip SigLIP 2 variants
(`siglip2-so400m-512`, `siglip2-so400m-14-378`, `siglip2-gopt-384`) and two
Hugging Face Transformers dynamic-resolution models (`siglip2-so400m-naflex`,
`fg-clip2-so400m`).
"""

from collections.abc import Iterable
from collections.abc import Sequence
import dataclasses
import importlib.metadata
import itertools
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch
from torch import nn

from clipfam import models
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_run

OPEN_CLIP = "open_clip"
HF_SIGLIP2_NAFLEX = "hf_siglip2_naflex"
HF_FGCLIP2 = "hf_fgclip2"
LOADERS = (OPEN_CLIP, HF_SIGLIP2_NAFLEX, HF_FGCLIP2)
"""Supported Phase 6A loader backends."""

_SIGLIP2_PAPER = "https://arxiv.org/abs/2502.14786v1"
_FGCLIP2_PAPER = "https://arxiv.org/abs/2510.10921"
_TEXT_BATCH = 256
_DEFAULT_MAX_PATCHES = 1024
_FGCLIP2_SHORT_CONTEXT = 64


@dataclasses.dataclass(frozen=True)
class Phase6Candidate:
    """One pinned Phase 6A frozen SOTA candidate encoder.

    Attributes:
        name: Stable short name used in result file names.
        protocol_id: Canonical Hugging Face model repository id.
        repo_id: Repository holding the loaded weights.
        revision: Full 40-character Hugging Face commit SHA.
        loader: One of LOADERS.
        corpus: Pretraining corpus label.
        license_id: SPDX license identifier covering the weights.
        context_length: Maximum text token length.
        lowercase: Whether prompts are lowercased before tokenization.
        imagenet_top1: Published ImageNet-1k zero-shot top-1, or None.
        imagenet_source: Source URL of `imagenet_top1`, or None.
        architecture: OpenCLIP architecture name (OPEN_CLIP loader only).
        pretrained_tag: OpenCLIP pretrained tag (OPEN_CLIP loader only).
        max_num_patches: Patch cap for NaFlex image processors.
        fgclip_long_threshold: Token threshold switching FG-CLIP 2 from
            `short` to `long` walk mode, or None for non-FG-CLIP models.
        trust_remote_code: Whether Transformers requires remote code.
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
    lowercase: bool = True
    imagenet_top1: float | None = None
    imagenet_source: str | None = None
    architecture: str | None = None
    pretrained_tag: str | None = None
    max_num_patches: int = _DEFAULT_MAX_PATCHES
    fgclip_long_threshold: int | None = None
    trust_remote_code: bool = False
    notes: str = ""


CANDIDATES: tuple[Phase6Candidate, ...] = (
    Phase6Candidate(
        name="siglip2-so400m-512",
        protocol_id="google/siglip2-so400m-patch16-512",
        repo_id="timm/ViT-SO400M-16-SigLIP2-512",
        revision="41c4437fbc0bd5507a5743d2358bf535d922abf4",
        loader=OPEN_CLIP,
        corpus="WebLI",
        license_id="apache-2.0",
        context_length=64,
        imagenet_top1=84.3,
        imagenet_source=_SIGLIP2_PAPER,
        architecture="ViT-SO400M-16-SigLIP2-512",
        pretrained_tag="webli",
        notes="512 px square (1,024 patches), SigLIP 2 Table 1 IN-1k 84.3.",
    ),
    Phase6Candidate(
        name="siglip2-so400m-14-378",
        protocol_id="google/siglip2-so400m-patch14-384",
        repo_id="timm/ViT-SO400M-14-SigLIP2-378",
        revision="93e0e6ad1063507a7777d0b570292a29a3d94c5f",
        loader=OPEN_CLIP,
        corpus="WebLI",
        license_id="apache-2.0",
        context_length=64,
        imagenet_top1=84.1,
        imagenet_source=_SIGLIP2_PAPER,
        architecture="ViT-SO400M-14-SigLIP2-378",
        pretrained_tag="webli",
        notes="Patch-14 at 378 px (729 patches), SigLIP 2 Table 1 IN-1k 84.1.",
    ),
    Phase6Candidate(
        name="siglip2-gopt-384",
        protocol_id="google/siglip2-giant-opt-patch16-384",
        repo_id="timm/ViT-gopt-16-SigLIP2-384",
        revision="ad3410bee2c3373be5ed01e7c4e7fcd2bf95a183",
        loader=OPEN_CLIP,
        corpus="WebLI",
        license_id="apache-2.0",
        context_length=64,
        imagenet_top1=85.0,
        imagenet_source=_SIGLIP2_PAPER,
        architecture="ViT-gopt-16-SigLIP2-384",
        pretrained_tag="webli",
        notes="Giant-opt 2B at 384 px, SigLIP 2 Table 1 IN-1k 85.0.",
    ),
    Phase6Candidate(
        name="siglip2-so400m-naflex",
        protocol_id="google/siglip2-so400m-patch16-naflex",
        repo_id="google/siglip2-so400m-patch16-naflex",
        revision="cc24074f717b612951c2dead130904ab9b65a81e",
        loader=HF_SIGLIP2_NAFLEX,
        corpus="WebLI",
        license_id="apache-2.0",
        context_length=64,
        imagenet_top1=None,
        imagenet_source=_SIGLIP2_PAPER,
        max_num_patches=1024,
        notes="Native aspect-ratio NaFlex checkpoint via Transformers.",
    ),
    Phase6Candidate(
        name="fg-clip2-so400m",
        protocol_id="qihoo360/fg-clip2-so400m",
        repo_id="qihoo360/fg-clip2-so400m",
        revision="d57d30fe94a107dd6a2610eb4e9a135004d823a4",
        loader=HF_FGCLIP2,
        corpus="LAION-2B plus FineHARD",
        license_id="apache-2.0",
        context_length=196,
        imagenet_top1=None,
        imagenet_source=_FGCLIP2_PAPER,
        max_num_patches=1024,
        fgclip_long_threshold=_FGCLIP2_SHORT_CONTEXT,
        trust_remote_code=True,
        notes="FG-CLIP 2 So400m NaFlex with 196-token long text and FineHARD.",
    ),
)
"""The five untested December 2026 Apache-2.0 frozen SOTA candidates."""

BY_NAME: MappingProxyType[str, Phase6Candidate] = MappingProxyType(
    {entry.name: entry for entry in CANDIDATES}
)


def to_phase5_encoder(entry: Phase6Candidate) -> p5_reg.Phase5Encoder:
    """Converts an OPEN_CLIP Phase 6A candidate into a Phase5Encoder record.

    Args:
        entry: Candidate with `loader == OPEN_CLIP`.

    Returns:
        Equivalent Phase5Encoder for reuse with `phase5_run.load_encoder`.

    Raises:
        ValueError: Entry does not use the OPEN_CLIP loader or lacks its
            architecture.
    """
    if entry.loader != OPEN_CLIP or entry.architecture is None:
        raise ValueError(
            f"{entry.name} uses loader {entry.loader!r}, not {OPEN_CLIP!r}"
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
            entry.imagenet_source or _SIGLIP2_PAPER,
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
        loss_form=p5_reg.SIGMOID,
    )


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    if isinstance(output, (tuple, list)) and isinstance(
        output[0], torch.Tensor
    ):
        return output[0]
    raise TypeError(f"Unsupported feature output type: {type(output)!r}")


def hf_token_counts(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    lowercase: bool = True,
) -> npt.NDArray[np.int64]:
    """Counts tokens including special tokens for a Hugging Face tokenizer.

    Args:
        tokenizer: Hugging Face tokenizer exposing `encode`.
        texts: Raw text strings.
        lowercase: Whether to lowercase texts before counting.

    Returns:
        Integer token count per text.
    """
    return np.fromiter(
        (
            len(
                tokenizer.encode(
                    text.lower() if lowercase else text,
                    add_special_tokens=True,
                )
            )
            for text in texts
        ),
        dtype=np.int64,
        count=len(texts),
    )


class HfDualEncoder:
    """Wraps a Hugging Face NaFlex or FG-CLIP 2 dual encoder as an Encoder."""

    def __init__(
        self,
        *,
        model: nn.Module,
        tokenizer: Any,
        image_processor: Any,
        device: torch.device,
        context_length: int,
        max_num_patches: int = _DEFAULT_MAX_PATCHES,
        image_batch: int = 32,
        text_batch: int = _TEXT_BATCH,
        lowercase: bool = True,
        fgclip_long_threshold: int | None = None,
    ) -> None:
        """Initializes the dual-encoder wrapper.

        Args:
            model: Loaded Transformers dual encoder in eval mode.
            tokenizer: Matching Hugging Face tokenizer.
            image_processor: Matching Hugging Face image processor.
            device: Torch device for forward passes.
            context_length: Maximum text sequence length.
            max_num_patches: Maximum patches per image for NaFlex processors.
            image_batch: Images per forward pass.
            text_batch: Texts per forward pass.
            lowercase: Lowercase prompts before tokenizing.
            fgclip_long_threshold: If set, passes `walk_type="short"` with
                `max_length=fgclip_long_threshold` when every text in a batch
                fits, else `walk_type="long"` with `max_length=context_length`.
        """
        self._model = model
        self._tokenizer = tokenizer
        self._processor = image_processor
        self._device = device
        self._context_length = context_length
        self._max_num_patches = max_num_patches
        self._image_batch = image_batch
        self._text_batch = text_batch
        self._lowercase = lowercase
        self._fgclip_long_threshold = fgclip_long_threshold

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        )

    def _move(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {
            key: val.to(self._device) if isinstance(val, torch.Tensor) else val
            for key, val in inputs.items()
        }

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Embeds RGB images in batches, preserving input order.

        Args:
            images: Stream of decoded RGB PIL images.

        Returns:
            Float32 array of shape (n_images, embed_dim).
        """
        chunks: list[npt.NDArray[np.float32]] = []
        handle: Any = self._model
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(images, self._image_batch):
                inputs = self._processor(
                    images=list(batch),
                    max_num_patches=self._max_num_patches,
                    return_tensors="pt",
                )
                feats = _extract_tensor(
                    handle.get_image_features(**self._move(dict(inputs)))
                )
                chunks.append(feats.detach().float().cpu().numpy())
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def _encode_text_chunk(
        self,
        prepared: list[str],
        *,
        max_len: int,
        walk_type: str | None,
    ) -> npt.NDArray[np.float32]:
        handle: Any = self._model
        inputs = self._tokenizer(
            prepared,
            padding="max_length",
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )
        extra: dict[str, Any] = (
            {"walk_type": walk_type} if walk_type is not None else {}
        )
        feats = _extract_tensor(
            handle.get_text_features(**self._move(dict(inputs)), **extra)
        )
        return np.asarray(
            feats.detach().float().cpu().numpy(), dtype=np.float32
        )

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Embeds texts verbatim (with configured lowercasing) in batches.

        Args:
            texts: Sequence of prompt strings.

        Returns:
            Float32 array of shape (n_texts, embed_dim).
        """
        chunks: list[npt.NDArray[np.float32]] = []
        with torch.no_grad(), self._autocast():
            for batch in itertools.batched(texts, self._text_batch):
                prepared = [
                    text.lower() if self._lowercase else text for text in batch
                ]
                if self._fgclip_long_threshold is None:
                    chunks.append(
                        self._encode_text_chunk(
                            prepared,
                            max_len=self._context_length,
                            walk_type=None,
                        )
                    )
                    continue
                counts = hf_token_counts(
                    self._tokenizer, prepared, lowercase=False
                )
                threshold = self._fgclip_long_threshold
                short_idx = [
                    i for i, c in enumerate(counts) if int(c) <= threshold
                ]
                long_idx = [
                    i for i, c in enumerate(counts) if int(c) > threshold
                ]
                if not long_idx:
                    chunks.append(
                        self._encode_text_chunk(
                            prepared, max_len=threshold, walk_type="short"
                        )
                    )
                elif not short_idx:
                    chunks.append(
                        self._encode_text_chunk(
                            prepared,
                            max_len=self._context_length,
                            walk_type="long",
                        )
                    )
                else:
                    short_out = self._encode_text_chunk(
                        [prepared[i] for i in short_idx],
                        max_len=threshold,
                        walk_type="short",
                    )
                    long_out = self._encode_text_chunk(
                        [prepared[i] for i in long_idx],
                        max_len=self._context_length,
                        walk_type="long",
                    )
                    merged = np.empty(
                        (len(prepared), short_out.shape[1]), dtype=np.float32
                    )
                    merged[short_idx] = short_out
                    merged[long_idx] = long_out
                    chunks.append(merged)
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def logit_scale(self) -> float:
        """Returns the exponentiated logit scale of the wrapped model."""
        handle: Any = self._model
        return float(handle.logit_scale.detach().exp().item())


def _hf_param_counts(model: nn.Module) -> tuple[int, int, int]:
    total = sum(p.numel() for p in model.parameters())
    vision_mod = getattr(model, "vision_model", None)
    text_mod = getattr(model, "text_model", None)
    vision = (
        sum(p.numel() for p in vision_mod.parameters())
        if isinstance(vision_mod, nn.Module)
        else 0
    )
    text = (
        sum(p.numel() for p in text_mod.parameters())
        if isinstance(text_mod, nn.Module)
        else total - vision
    )
    return vision, text, total


_FGCLIP2_LOADER_FIXES = 1


def hf_checkpoint_pin(entry: Phase6Candidate) -> str:
    """Returns the cache identity pin for a Hugging Face candidate."""
    base = f"{entry.name}:{entry.revision}"
    if entry.loader == HF_FGCLIP2:
        return f"{base}:loader-fix-{_FGCLIP2_LOADER_FIXES}"
    return base


def _repair_fgclip2_text_buffers(
    model: nn.Module, device: torch.device
) -> None:
    """Rebuilds FG-CLIP 2 text buffers corrupted by Transformers meta init.

    Transformers 5.x instantiates remote-code models on the meta device, leaving
    non-persistent `position_ids` uninitialized and plain attributes `mask1` /
    `mask2` on meta. Rebuilding them restores the exact values defined in
    `Fgclip2TextEmbeddings.__init__`.
    """
    text_model: Any = getattr(model, "text_model", None)
    embeddings: Any = getattr(text_model, "embeddings", None)
    cfg: Any = getattr(text_model, "config", None)
    if embeddings is None or cfg is None:
        raise ValueError(
            "FG-CLIP 2 model is missing text_model.embeddings or config"
        )
    raw_long = getattr(cfg, "longtext_len", None)
    raw_keep = getattr(cfg, "keep_len", None)
    if raw_long is None or raw_keep is None:
        raise ValueError(
            "FG-CLIP 2 text_model.config is missing longtext_len or keep_len"
        )
    longtext_len = int(raw_long)
    keep_len = int(raw_keep)
    pos = (
        torch.arange(longtext_len, dtype=torch.long, device=device)
        .expand((1, -1))
        .contiguous()
    )
    embeddings.register_buffer("position_ids", pos, persistent=False)
    mask1 = torch.zeros((longtext_len, 1), dtype=torch.float32, device=device)
    mask1[:keep_len, :] = 1.0
    mask2 = torch.zeros((longtext_len, 1), dtype=torch.float32, device=device)
    mask2[keep_len:, :] = 1.0
    embeddings.mask1 = mask1
    embeddings.mask2 = mask2


def load_candidate(
    entry: Phase6Candidate,
    *,
    device: str,
    batch_size: int,
) -> phase5_run.LoadedEncoder:
    """Loads a Phase 6A candidate encoder on `device`.

    Args:
        entry: Pinned candidate entry.
        device: Target device string ("cuda" or "cpu").
        batch_size: Images per forward pass.

    Returns:
        LoadedEncoder compatible with Phase 5 and Phase 6 scoring functions.
    """
    if entry.loader == OPEN_CLIP:
        return phase5_run.load_encoder(
            to_phase5_encoder(entry), 0, device=device, batch_size=batch_size
        )
    from transformers import AutoImageProcessor
    from transformers import AutoModel
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    torch_device = torch.device(device)
    dtype = torch.bfloat16 if torch_device.type == "cuda" else torch.float32
    common: dict[str, Any] = {
        "revision": entry.revision,
        "token": False,
        "trust_remote_code": entry.trust_remote_code,
    }
    if entry.loader == HF_FGCLIP2:
        model: nn.Module = AutoModelForCausalLM.from_pretrained(
            entry.repo_id, dtype=dtype, **common
        )
    elif entry.loader == HF_SIGLIP2_NAFLEX:
        model = AutoModel.from_pretrained(entry.repo_id, dtype=dtype, **common)
    else:
        raise ValueError(f"Unknown loader {entry.loader!r}")
    model.to(torch_device)
    if entry.loader == HF_FGCLIP2:
        _repair_fgclip2_text_buffers(model, torch_device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(entry.repo_id, **common)
    processor_cls: Any = AutoImageProcessor
    processor = processor_cls.from_pretrained(entry.repo_id, **common)
    towers = HfDualEncoder(
        model=model,
        tokenizer=tokenizer,
        image_processor=processor,
        device=torch_device,
        context_length=entry.context_length,
        max_num_patches=entry.max_num_patches,
        image_batch=batch_size,
        text_batch=_TEXT_BATCH,
        lowercase=entry.lowercase,
        fgclip_long_threshold=entry.fgclip_long_threshold,
    )
    tf_ver = importlib.metadata.version("transformers")
    pin = hf_checkpoint_pin(entry)
    preprocess = (
        f"transformers {tf_ver}; {entry.loader}; "
        f"max_num_patches={entry.max_num_patches}"
    )
    return phase5_run.LoadedEncoder(
        towers=towers,
        token_counts=lambda texts: hf_token_counts(
            tokenizer, texts, lowercase=entry.lowercase
        ),
        params=_hf_param_counts(model),
        checkpoint_pin=pin,
        preprocess=preprocess,
        handle=None,
    )
