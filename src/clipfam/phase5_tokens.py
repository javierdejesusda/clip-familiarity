"""Extracts and caches the frozen block tokens of the base for gate S2.

Protocol section 4: the patch tokens after blocks b1 = round(L/2),
b2 = round(3L/4) and b3 = L of the vision tower, 2x2 average pooled (on odd
grids the last partial window averages its valid tokens), stored in fp16 on
host memory or disk, never GPU memory. The mean of each block's unpooled
patch tokens (for H_mid) and the unit-normalized final image embedding (for
H_lin) come from the same forward pass.

Array contract for n images: `tokens` float16 (n, 3, M, W) with the pooled
tokens of each block in row-major grid order, `block_means` float32
(n, 3, W), `final` float32 (n, D) and `image_ids` (n,) in input order.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import pathlib
import shutil
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch

from clipfam import models
from clipfam import phase4_registry as p4
from clipfam.analysis import _arrays

POOLING = "avg2x2-partial-windows"
"""Identifier of the token pooling, bound into the cache key."""
SIDECAR = "cache.json"
"""JSON sidecar of a token cache, written last."""

_ARRAYS = ("tokens", "block_means", "final", "image_ids")
_PARTIAL_SUFFIX = ".partial"


def block_indices(depth: int) -> tuple[int, int, int]:
    """Returns the 1-based blocks b1, b2 and b3 of a tower of `depth` blocks.

    Rounding is half-up, floor(x + 0.5), as written in the protocol; for
    every base candidate it agrees with Python's round.

    Args:
        depth: Number of transformer blocks L of the vision tower.

    Returns:
        (round(L/2), round(3L/4), L), block b being the output of the b-th
        transformer block.

    Raises:
        ValueError: The depth is below one.
    """
    if depth < 1:
        raise ValueError(f"A tower has at least one block, got {depth}")
    return (
        math.floor(depth / 2 + 0.5),
        math.floor(3 * depth / 4 + 0.5),
        depth,
    )


def pooled_tokens(grid: tuple[int, int]) -> int:
    """Returns M, the pooled tokens per block of a (rows, cols) patch grid."""
    return math.ceil(grid[0] / 2) * math.ceil(grid[1] / 2)


def pool_2x2(tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Averages 2x2 windows of patch tokens, partial edge windows included.

    With no padding, `avg_pool2d` in ceil mode divides a window cut by the
    grid edge by its valid tokens only, so a 7 x 7 grid becomes 4 x 4.

    Args:
        tokens: Patch tokens (batch, rows * cols, width) in row-major order.
        grid: Patch grid (rows, cols).

    Returns:
        Pooled tokens (batch, M, width) in row-major order of the pooled grid.

    Raises:
        ValueError: The token count is not rows * cols.
    """
    batch, count, width = tokens.shape
    if count != grid[0] * grid[1]:
        raise ValueError(
            f"Expected {grid[0] * grid[1]} tokens for the {grid} grid, "
            f"got {count}"
        )
    images = tokens.reshape(batch, grid[0], grid[1], width).permute(0, 3, 1, 2)
    pooled = torch.nn.functional.avg_pool2d(images, 2, ceil_mode=True)
    return pooled.flatten(2).transpose(1, 2)


@dataclasses.dataclass(frozen=True)
class TowerLayout:
    """Where the patch tokens of a vision tower are.

    Attributes:
        blocks: The transformer blocks in order; block b is blocks[b - 1].
        prefix_tokens: Leading non-patch tokens of every block output (class
            and register tokens), sequence batch-first.
        grid: Patch grid (rows, cols), image size over patch size.
    """

    blocks: tuple[torch.nn.Module, ...]
    prefix_tokens: int
    grid: tuple[int, int]


def _pair(value: Any) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    first, second = value
    return int(first), int(second)


def _grid(image_size: Any, patch_size: Any) -> tuple[int, int]:
    image, patch = _pair(image_size), _pair(patch_size)
    return image[0] // patch[0], image[1] // patch[1]


def tower_layout(model: object) -> TowerLayout:
    """Finds the blocks, prefix tokens and patch grid of an image tower.

    Supported towers: timm trunks wrapped by open_clip (`visual.trunk`, the
    SigLIP, SigLIP 2 and PE-Core towers of open_clip 4.2.2, whose prefix is
    `num_prefix_tokens`: none for SigLIP, the class token for PE-Core, plus
    any register tokens), and open_clip's own VisionTransformer
    (`visual.transformer.resblocks`, batch-first, class token first).

    Args:
        model: open_clip model whose image tower is `model.visual`.

    Returns:
        The tower layout.

    Raises:
        ValueError: The image tower is neither structure.
    """
    visual: Any = getattr(model, "visual", None)
    trunk = getattr(visual, "trunk", None)
    if trunk is not None and hasattr(trunk, "blocks"):
        return TowerLayout(
            blocks=tuple(trunk.blocks),
            prefix_tokens=int(trunk.num_prefix_tokens),
            grid=_grid(
                trunk.patch_embed.img_size, trunk.patch_embed.patch_size
            ),
        )
    transformer = getattr(visual, "transformer", None)
    if transformer is not None and hasattr(visual, "class_embedding"):
        return TowerLayout(
            blocks=tuple(transformer.resblocks),
            prefix_tokens=1,
            grid=_grid(visual.image_size, visual.patch_size),
        )
    raise ValueError(
        f"Unsupported vision tower {type(visual).__name__}: expected a timm "
        "trunk or an open_clip VisionTransformer"
    )


def token_cache_key(
    set_name: str,
    image_sha256: Sequence[str],
    checkpoint_pin: str,
    preprocess: str,
    blocks: tuple[int, int, int],
) -> str:
    """Returns the key of a token cache, built like Phase 4's image key.

    Args:
        set_name: Name of the image set.
        image_sha256: Byte hashes of the images, in cache order.
        checkpoint_pin: Identifier of the pinned checkpoint files.
        preprocess: Identifier of the image preprocessing.
        blocks: The 1-based blocks b1, b2 and b3.

    Returns:
        SHA-256 of the canonical JSON of the set name, the ordered image
        hashes, the checkpoint pin, the preprocessing, the blocks and the
        pooling identifier.
    """
    parts = {
        "set": set_name,
        "image_sha256": list(image_sha256),
        "checkpoint": checkpoint_pin,
        "preprocess": preprocess,
        "blocks": list(blocks),
        "pooling": POOLING,
    }
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()


@dataclasses.dataclass(frozen=True)
class TokenCache:
    """A complete token cache, its arrays memory-mapped read-only from disk.

    Attributes:
        path: Cache directory.
        key: The token_cache_key the arrays are bound to.
        blocks: The 1-based blocks b1, b2 and b3.
        grid: Patch grid (rows, cols) before pooling.
        tokens: float16 (n, 3, M, W) pooled patch tokens per block.
        block_means: float32 (n, 3, W) means of the unpooled patch tokens.
        final: float32 (n, D) unit-normalized final image embeddings.
        image_ids: (n,) image identifiers in input order.
    """

    path: pathlib.Path
    key: str
    blocks: tuple[int, int, int]
    grid: tuple[int, int]
    tokens: npt.NDArray[np.float16]
    block_means: npt.NDArray[np.float32]
    final: npt.NDArray[np.float32]
    image_ids: npt.NDArray[Any]


def _partial(path: pathlib.Path) -> pathlib.Path:
    return path.with_name(path.name + _PARTIAL_SUFFIX)


def open_token_cache(
    path: pathlib.Path, expected_key: str | None = None
) -> TokenCache:
    """Opens a complete token cache with read-only memory maps.

    Args:
        path: Cache directory written by extract.
        expected_key: The token_cache_key the caller requires, if any.

    Returns:
        The cache; arrays stay on disk and in host memory.

    Raises:
        IntegrityError: The cache is missing or incomplete, an array
            disagrees with the sidecar, or the key is not the expected one.
    """
    sidecar = path / SIDECAR
    if not sidecar.is_file():
        raise p4.IntegrityError(f"Token cache {path} is missing or incomplete")
    meta: dict[str, Any] = json.loads(sidecar.read_text(encoding="utf-8"))
    if expected_key is not None and meta["key"] != expected_key:
        raise p4.IntegrityError(
            f"Token cache {path} has another key: it was built for another "
            "image set, checkpoint, preprocessing or blocks"
        )
    arrays = {}
    for name in _ARRAYS:
        file = path / f"{name}.npy"
        if not file.is_file():
            raise p4.IntegrityError(f"Token cache {path} has no {name} array")
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        spec = meta["arrays"][name]
        if (
            list(array.shape) != spec["shape"]
            or str(array.dtype) != (spec["dtype"])
        ):
            raise p4.IntegrityError(
                f"Token cache {path}: {name} is {array.dtype} {array.shape}, "
                f"its sidecar says {spec['dtype']} {tuple(spec['shape'])}"
            )
        arrays[name] = array
    return TokenCache(
        path=path,
        key=meta["key"],
        blocks=_triple(meta["blocks"]),
        grid=_pair(meta["grid"]),
        tokens=arrays["tokens"],
        block_means=arrays["block_means"],
        final=arrays["final"],
        image_ids=arrays["image_ids"],
    )


def _triple(values: Sequence[int]) -> tuple[int, int, int]:
    first, second, third = values
    return int(first), int(second), int(third)


class _BlockCapture:
    """Forward hooks that reduce each wanted block output as it is made."""

    def __init__(self, layout: TowerLayout, blocks: tuple[int, int, int]):
        self._layout = layout
        self._outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._handles = [
            layout.blocks[block - 1].register_forward_hook(self._hook(position))
            for position, block in enumerate(blocks)
        ]

    def _hook(self, position: int) -> Callable[..., None]:
        def hook(module: torch.nn.Module, args: Any, output: Any) -> None:
            del module, args
            patch = output[:, self._layout.prefix_tokens :].float()
            grid = self._layout.grid
            if patch.shape[1] != grid[0] * grid[1]:
                raise ValueError(
                    f"Captured {patch.shape[1]} patch tokens, expected the "
                    f"{grid[0] * grid[1]} of the {grid} grid"
                )
            self._outputs[position] = (
                pool_2x2(patch, grid),
                patch.mean(dim=1),
            )

        return hook

    def take(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pooled (b, 3, M, W), means (b, 3, W)) of the last pass."""
        if sorted(self._outputs) != [0, 1, 2]:
            raise ValueError("A forward pass did not reach every block")
        pooled = torch.stack([self._outputs[i][0] for i in range(3)], dim=1)
        means = torch.stack([self._outputs[i][1] for i in range(3)], dim=1)
        self._outputs.clear()
        return pooled, means

    def remove(self) -> None:
        """Removes every hook."""
        for handle in self._handles:
            handle.remove()


def _to_numpy(tensor: torch.Tensor) -> npt.NDArray[np.float32]:
    return np.asarray(
        tensor.to(device="cpu", dtype=torch.float32).numpy(), dtype=np.float32
    )


def _half(values: npt.NDArray[np.float32]) -> npt.NDArray[np.float16]:
    """Casts pooled tokens to float16, refusing values it cannot hold."""
    limit = float(np.finfo(np.float16).max)
    if not np.all(np.isfinite(values)) or np.abs(values).max() > limit:
        raise ValueError(
            "Pooled block tokens are not finite or exceed the float16 range"
        )
    return values.astype(np.float16)


def _write(
    handle: models.ModelHandle,
    images: Iterable[Image.Image],
    partial: pathlib.Path,
    count: int,
    layout: TowerLayout,
    blocks: tuple[int, int, int],
    batch_size: int,
) -> dict[str, dict[str, Any]]:
    """Fills and closes the arrays of the partial directory.

    Returns:
        The shape and dtype of each array written, by array name.
    """
    capture = _BlockCapture(layout, blocks)
    arrays: dict[str, Any] = {}
    done = 0
    try:
        with torch.inference_mode():
            for batch in itertools.batched(images, batch_size):
                if done + len(batch) > count:
                    raise ValueError(
                        f"Received more images than the {count} image ids"
                    )
                pixels = torch.stack([handle.preprocess(i) for i in batch])
                raw = handle.model.encode_image(
                    pixels.to(handle.device), normalize=False
                )
                pooled, means = capture.take()
                final = _arrays.unit_rows(_to_numpy(raw).astype(np.float64))
                if not arrays:
                    arrays = _open_arrays(
                        partial, count, pooled.shape[2:], final.shape[1]
                    )
                rows = slice(done, done + len(batch))
                arrays["tokens"][rows] = _half(_to_numpy(pooled))
                arrays["block_means"][rows] = _to_numpy(means)
                arrays["final"][rows] = final.astype(np.float32)
                done += len(batch)
        if done != count:
            raise ValueError(f"Received {done} images for {count} image ids")
        for name in arrays:
            arrays[name].flush()
        return {
            name: {"shape": list(array.shape), "dtype": str(array.dtype)}
            for name, array in arrays.items()
        }
    finally:
        capture.remove()
        # Windows cannot rename or delete a directory with open file maps.
        arrays.clear()


def _open_arrays(
    partial: pathlib.Path, count: int, token_shape: Any, dim: int
) -> dict[str, Any]:
    tokens_per_block, width = token_shape
    shapes = {
        "tokens": ((count, 3, tokens_per_block, width), np.float16),
        "block_means": ((count, 3, width), np.float32),
        "final": ((count, dim), np.float32),
    }
    return {
        name: np.lib.format.open_memmap(
            partial / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
        )
        for name, (shape, dtype) in shapes.items()
    }


def extract(
    handle: models.ModelHandle,
    images: Iterable[Image.Image],
    *,
    path: pathlib.Path,
    set_name: str,
    image_ids: Sequence[Any] | npt.NDArray[Any],
    image_sha256: Sequence[str],
    checkpoint_pin: str,
    preprocess: str,
    batch_size: int = 64,
) -> TokenCache:
    """Extracts the block tokens of a frozen encoder into a disk cache.

    One forward pass per batch, as embed.embed_images runs it (the
    encoder's own preprocess, inference mode, inputs on `handle.device`,
    the model's own precision), yields the final embedding and, through
    forward hooks, the patch tokens after blocks b1, b2 and b3. Arrays are
    written as memory-mapped .npy files in `<path>.partial` with the sidecar
    last, then the directory is renamed to `path`, so a cache that exists is
    complete. A complete cache with the same key is reused without reading
    the images; one with another key is refused, never rebuilt. A partial
    directory left by an interrupted run is discarded.

    Args:
        handle: Loaded open_clip model and its preprocess.
        images: Decoded images in `image_ids` order, consumed a batch at a
            time.
        path: Cache directory.
        set_name: Name of the image set, bound into the key.
        image_ids: Identifiers of the images, stored in the given order.
        image_sha256: Byte hashes of the images, in the same order.
        checkpoint_pin: Identifier of the pinned checkpoint files.
        preprocess: Identifier of the image preprocessing.
        batch_size: Maximum number of images per forward pass.

    Returns:
        The complete cache, opened read-only.

    Raises:
        ValueError: The batch size is not positive, the ids and hashes
            differ in length, the ids are objects or empty, the tower is
            unsupported, the captured patch tokens do not fill the grid or
            do not fit float16, or the images are not one per id.
        IntegrityError: An existing cache at `path` has another key or is
            damaged.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ids = np.asarray(image_ids)
    if len(ids) != len(image_sha256):
        raise ValueError(
            f"Got {len(ids)} image ids and {len(image_sha256)} image sha256s"
        )
    if ids.dtype.hasobject:
        raise ValueError("Image ids cannot be stored as object arrays")
    if not len(ids):
        raise ValueError("A token cache needs at least one image")
    layout = tower_layout(handle.model)
    blocks = block_indices(len(layout.blocks))
    key = token_cache_key(
        set_name, image_sha256, checkpoint_pin, preprocess, blocks
    )
    if path.exists():
        return open_token_cache(path, expected_key=key)
    partial = _partial(path)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    arrays = _write(
        handle, images, partial, len(ids), layout, blocks, batch_size
    )
    arrays["image_ids"] = {"shape": list(ids.shape), "dtype": str(ids.dtype)}
    np.save(partial / "image_ids.npy", ids, allow_pickle=False)
    meta = {
        "key": key,
        "set": set_name,
        "checkpoint": checkpoint_pin,
        "preprocess": preprocess,
        "blocks": list(blocks),
        "grid": list(layout.grid),
        "pooling": POOLING,
        "images": len(ids),
        "arrays": arrays,
        "open_clip_version": importlib.metadata.version("open-clip-torch"),
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    (partial / SIDECAR).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(partial, path)
    return open_token_cache(path, expected_key=key)
