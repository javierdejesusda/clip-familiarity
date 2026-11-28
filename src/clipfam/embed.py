"""Extracts CLIP projections and zero-shot weights and stores caches."""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import importlib.metadata
import itertools
import json
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from open_clip import zero_shot_metadata
from PIL import Image
import torch

from clipfam import models
from clipfam.analysis import _arrays

PHOTO_TEMPLATE = "a photo of a {}."
RAW_TEMPLATE = "{}"
ENSEMBLE_TEMPLATES: tuple[Callable[[str], str], ...] = (
    zero_shot_metadata.OPENAI_IMAGENET_TEMPLATES
)

type Prompt = str | Callable[[str], str]
type FloatArray = npt.NDArray[np.float32]


def _prompt_set(templates: str | Sequence[Prompt]) -> Sequence[Prompt]:
    if not isinstance(templates, str):
        if not templates:
            raise ValueError("Provide at least one text template")
        return templates
    if templates == "ensemble":
        return ENSEMBLE_TEMPLATES
    if templates == "photo":
        return (PHOTO_TEMPLATE,)
    if templates == "raw":
        return (RAW_TEMPLATE,)
    return (templates,)


def _raw_array(tensor: torch.Tensor) -> FloatArray:
    return np.asarray(
        tensor.to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32
    )


def embed_texts(
    handle: models.ModelHandle,
    texts: Iterable[str],
    templates: str | Sequence[Prompt] = PHOTO_TEMPLATE,
    batch_size: int = 256,
) -> FloatArray:
    """Embeds single prompts or builds unit weights from prompt ensembles.

    Args:
        handle: Loaded model or compatible inference stub.
        texts: Concept strings in desired row order.
        templates: 'photo', 'raw', 'ensemble' (80 prompts), or custom formats
            or callables. A single template returns raw projections for norm
            controls. Multiple templates follow the zero-shot classifier:
            normalize each projection, average by concept, then normalize.
        batch_size: Maximum number of prompts per forward pass.

    Returns:
        Array of shape (number of texts, projection width), in float32.

    Raises:
        ValueError: Batch size is nonpositive or the template list is empty.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    prompt_set = _prompt_set(templates)
    prompts = (
        template.format(text) if isinstance(template, str) else template(text)
        for text in texts
        for template in prompt_set
    )
    batches = []
    with torch.inference_mode():
        for batch in itertools.batched(prompts, batch_size):
            tokens = handle.tokenizer(list(batch)).to(handle.device)
            projections = handle.model.encode_text(tokens, normalize=False)
            if len(prompt_set) > 1:
                projections = torch.nn.functional.normalize(projections, dim=-1)
            batches.append(_raw_array(projections))
    if not batches:
        return np.empty((0, handle.model.embed_dim), dtype=np.float32)
    raw = np.concatenate(batches)
    if len(prompt_set) == 1:
        return raw
    average = raw.reshape(-1, len(prompt_set), raw.shape[-1]).mean(axis=1)
    return np.asarray(
        _arrays.unit_rows(average.astype(np.float64)), dtype=np.float32
    )


def embed_images(
    handle: models.ModelHandle,
    images: Iterable[Image.Image],
    batch_size: int = 64,
) -> FloatArray:
    """Batches an image stream and returns raw projections in input order.

    Args:
        handle: Loaded model or compatible inference stub.
        images: Decoded images, consumed a batch at a time.
        batch_size: Maximum number of images per forward pass.

    Returns:
        Array of shape (number of images, projection width), in float32.

    Raises:
        ValueError: Batch size is nonpositive.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches = []
    with torch.inference_mode():
        for batch in itertools.batched(images, batch_size):
            pixels = torch.stack([handle.preprocess(image) for image in batch])
            batches.append(
                _raw_array(
                    handle.model.encode_image(
                        pixels.to(handle.device), normalize=False
                    )
                )
            )
    if not batches:
        return np.empty((0, handle.model.embed_dim), dtype=np.float32)
    return np.concatenate(batches)


def token_counts(
    handle: models.ModelHandle, texts: Iterable[str]
) -> npt.NDArray[np.int64]:
    """Counts content tokens before truncation, excluding boundary tokens."""
    return np.fromiter(
        (
            len(handle.tokenizer.encode(text, add_special_tokens=False))
            for text in texts
        ),
        dtype=np.int64,
    )


def _cache_path(
    model_spec: models.ModelSpec, what: str, cache_dir: str | pathlib.Path
) -> pathlib.Path:
    for name in (model_spec.name, what):
        if not name or name in {".", ".."} or any(c in name for c in "/\\:"):
            raise ValueError(f"Expected a cache name component, got {name!r}")
    return pathlib.Path(cache_dir) / model_spec.name / f"{what}.npz"


def save_embedding_cache(
    model_spec: models.ModelSpec,
    what: str,
    arrays: Mapping[str, npt.NDArray[Any]],
    template: str | None,
    cache_dir: str | pathlib.Path = "cache",
) -> pathlib.Path:
    """Writes named arrays and a JSON sidecar without pickling objects.

    Args:
        model_spec: Exact checkpoint used to create the embeddings.
        what: Cache key, such as 'seen' or 'let-it-wag'.
        arrays: Named NumPy arrays, including embeddings and any row metadata.
        template: Template description, or None for image embeddings.
        cache_dir: Directory containing one cache subdirectory per model.

    Returns:
        Path to the NPZ file.

    Raises:
        ValueError: A path component is invalid or an array has object dtype.
    """
    path = _cache_path(model_spec, what, cache_dir)
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Embedding caches cannot store object arrays")
    metadata = {
        "model_spec": dataclasses.asdict(model_spec),
        "template": template,
        "open_clip_version": importlib.metadata.version("open-clip-torch"),
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, allow_pickle=False, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_embedding_cache(
    model_spec: models.ModelSpec,
    what: str,
    cache_dir: str | pathlib.Path = "cache",
) -> tuple[dict[str, npt.NDArray[Any]], dict[str, Any]]:
    """Reads cached arrays and verifies the sidecar model spec."""
    path = _cache_path(model_spec, what, cache_dir)
    metadata: dict[str, Any] = json.loads(
        path.with_suffix(".json").read_text(encoding="utf-8")
    )
    if metadata.get("model_spec") != dataclasses.asdict(model_spec):
        raise ValueError(f"Cache model spec does not match {model_spec.name}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return arrays, metadata
