"""Builds synthetic item-array images for the number axis study.

The grid crosses log N with log Size (Sz, total area times item area) and log
Spacing (Sp, field area times field area per item). Sz and Sp take the same
three levels, one octave apart, at every N, so log N is exactly orthogonal to
log Sz and log Sp over the grid. Item area is sqrt(Sz / N) and field area is
sqrt(Sp * N). Images use PIL and numpy only.
"""

from collections.abc import Iterator
import dataclasses
import hashlib
import io
import math
from typing import Any

import numpy as np
from PIL import Image

PRIMARY_N_VALUES: tuple[int, ...] = tuple(range(1, 11))
WIDE_N_VALUES: tuple[int, ...] = (13, 16, 20, 25, 32, 40, 50, 64, 80, 100)
N_VALUES: tuple[int, ...] = PRIMARY_N_VALUES + WIDE_N_VALUES
SHAPES: tuple[str, ...] = (
    "dot",
    "square",
    "triangle",
    "star",
    "cross",
    "ring",
    "diamond",
    "heart",
)
PALETTE: tuple[tuple[int, int, int], ...] = (
    (215, 48, 39),
    (244, 150, 30),
    (240, 220, 40),
    (40, 160, 70),
    (40, 90, 200),
    (140, 50, 170),
)
BACKGROUND: tuple[int, int, int] = (128, 128, 128)
IMAGE_SIZE = 448
REPLICATES = 5
SEED = 0

FIELD_RADIUS_MAX = 210.0
"""Field radius in pixels at the largest N and the top spacing level."""

COVERAGE_MAX = 0.08
"""Total item area over field area at the top size and bottom spacing."""

_SPACING_TOP = (math.pi * FIELD_RADIUS_MAX**2) ** 2 / max(N_VALUES)
SPACING_LEVELS: tuple[float, ...] = tuple(
    _SPACING_TOP * 2.0**k for k in (-2, -1, 0)
)
SIZE_LEVELS: tuple[float, ...] = tuple(
    COVERAGE_MAX**2 * SPACING_LEVELS[0] * 2.0**k for k in (-2, -1, 0)
)
_LEVELS = len(SIZE_LEVELS)

ITEM_GAP = 4.0
"""Minimum gap in pixels between the bounding circles of two items."""

MAX_PLACEMENT_LOAD = 0.35
"""Upper bound on placement_load over the grid.

Random sequential placement of discs jams near a packing fraction of 0.547
and slows down well before it; 0.35 keeps rejection sampling fast.
"""

_SUPERSAMPLE = 4
_BATCH = 64
_MAX_BATCHES = 200
_MAX_RESTARTS = 50


def _regular(radii: np.ndarray, start: float = math.pi / 2) -> np.ndarray:
    angles = start + 2 * math.pi * np.arange(len(radii)) / len(radii)
    return np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])


def _cross(half_width: float) -> np.ndarray:
    w = half_width
    arm = math.sqrt(1 - w**2)
    return np.array(
        [
            (w, arm),
            (w, w),
            (arm, w),
            (arm, -w),
            (w, -w),
            (w, -arm),
            (-w, -arm),
            (-w, -w),
            (-arm, -w),
            (-arm, w),
            (-w, w),
            (-w, arm),
        ]
    )


def _heart() -> np.ndarray:
    t = np.linspace(0.0, 2 * math.pi, 64, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    points = np.column_stack([x, y])
    points -= (points.max(axis=0) + points.min(axis=0)) / 2
    unit: np.ndarray = points / np.hypot(points[:, 0], points[:, 1]).max()
    return unit


_RING_HOLE = 0.6

# Outline of each polygon shape, y pointing up, inside the unit circle and
# touching it. Dot and ring are exact circles.
_POLYGONS: dict[str, np.ndarray] = {
    "square": _regular(np.ones(4), math.pi / 4),
    "triangle": _regular(np.ones(3)),
    "star": _regular(np.tile([1.0, 0.45], 5)),
    "cross": _cross(0.3),
    "diamond": np.array([(0.0, 1.0), (0.65, 0.0), (0.0, -1.0), (-0.65, 0.0)]),
    "heart": _heart(),
}


def _polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


SHAPE_AREAS: dict[str, float] = {
    "dot": math.pi,
    "ring": math.pi * (1 - _RING_HOLE**2),
    **{shape: _polygon_area(points) for shape, points in _POLYGONS.items()},
}
"""Area of each shape when its bounding circle has radius 1."""


def _inside(shape: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Tests points against a unit shape by the even-odd rule."""
    if shape in ("dot", "ring"):
        squared = x * x + y * y
        inside: np.ndarray = squared <= 1
        if shape == "ring":
            inside &= squared >= _RING_HOLE**2
        return inside
    points = _POLYGONS[shape]
    inside = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
    for (x0, y0), (x1, y1) in zip(
        points, np.roll(points, -1, axis=0), strict=True
    ):
        if y0 == y1:
            continue
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return inside


@dataclasses.dataclass(frozen=True)
class StimulusParams:
    """Parameters of one image.

    Attributes:
        n: Number of items.
        size_level: Index into SIZE_LEVELS.
        spacing_level: Index into SPACING_LEVELS.
        shape: One of SHAPES; all items in an image share it.
        replicate: Replicate index, 0 to REPLICATES - 1.
        seed: Global seed of the stimulus set.
        cell: Index of the (n, size, spacing, shape) cell, used in the seed.
        color: Item color, one of PALETTE.
    """

    n: int
    size_level: int
    spacing_level: int
    shape: str
    replicate: int
    seed: int
    cell: int
    color: tuple[int, int, int]

    @property
    def size(self) -> float:
        """Sz, total area times item area, in px^4."""
        return SIZE_LEVELS[self.size_level]

    @property
    def spacing(self) -> float:
        """Sp, field area times field area per item, in px^4."""
        return SPACING_LEVELS[self.spacing_level]

    @property
    def item_area(self) -> float:
        """Nominal area of one item in px^2."""
        return math.sqrt(self.size / self.n)

    @property
    def total_area(self) -> float:
        """Nominal area of all items in px^2."""
        return self.n * self.item_area

    @property
    def field_area(self) -> float:
        """Area of the disc the items are placed in, in px^2."""
        return math.sqrt(self.spacing * self.n)

    @property
    def field_radius(self) -> float:
        """Radius of the field disc in pixels."""
        return math.sqrt(self.field_area / math.pi)

    @property
    def item_radius(self) -> float:
        """Radius of the circle that bounds one item, in pixels."""
        return math.sqrt(self.item_area / SHAPE_AREAS[self.shape])


def grid_params(seed: int = SEED) -> Iterator[StimulusParams]:
    """Yields the parameters of every image in the grid.

    The order is N, size level, spacing level, shape, then replicate. Colors
    cycle through PALETTE in that order and restart at each N, so every N
    holds the same number of images of each color.

    Args:
        seed: Global seed stored in every record.

    Yields:
        One StimulusParams per image, 7,200 in all.
    """
    cell = 0
    for n in N_VALUES:
        position = 0
        for size_level in range(_LEVELS):
            for spacing_level in range(_LEVELS):
                for shape in SHAPES:
                    for replicate in range(REPLICATES):
                        yield StimulusParams(
                            n=n,
                            size_level=size_level,
                            spacing_level=spacing_level,
                            shape=shape,
                            replicate=replicate,
                            seed=seed,
                            cell=cell,
                            color=PALETTE[position % len(PALETTE)],
                        )
                        position += 1
                    cell += 1


def placement_load(params: StimulusParams) -> float:
    """Measures how hard it is to place the items of one image.

    Each bounding circle is padded by half of ITEM_GAP and its center is kept
    where the whole item fits in the field. The load is the padded item area
    over the area those padded circles can reach, a packing fraction.

    Args:
        params: Image parameters.

    Returns:
        The packing fraction of the padded bounding circles.
    """
    padded = params.item_radius + ITEM_GAP / 2
    return params.n * padded**2 / (params.field_radius + ITEM_GAP / 2) ** 2


def _disc_points(
    rng: np.random.Generator, radius: float, count: int
) -> np.ndarray:
    distance = radius * np.sqrt(rng.random(count))
    angle = 2 * math.pi * rng.random(count)
    middle = IMAGE_SIZE / 2
    return np.column_stack(
        [middle + distance * np.cos(angle), middle + distance * np.sin(angle)]
    )


def item_centers(params: StimulusParams) -> np.ndarray:
    """Places the items by rejection sampling in the field disc.

    Candidates are uniform in the disc where a whole item fits in the field.
    A candidate is kept when its bounding circle clears every placed one by
    more than ITEM_GAP. If an item finds no place, placement restarts with
    the same generator, so the result depends only on the parameters.

    Args:
        params: Image parameters.

    Returns:
        Array of shape (n, 2) with item centers in pixel coordinates (x, y).

    Raises:
        RuntimeError: If the items cannot be placed.
    """
    rng = np.random.default_rng([params.seed, params.cell, params.replicate])
    reach = params.field_radius - params.item_radius
    if reach < 0:
        raise RuntimeError(f"an item does not fit in the field: {params}")
    min_distance = 2 * params.item_radius + ITEM_GAP
    for _ in range(_MAX_RESTARTS):
        centers = np.empty((params.n, 2))
        for i in range(params.n):
            for _ in range(_MAX_BATCHES):
                candidates = _disc_points(rng, reach, _BATCH)
                offsets = candidates[:, None, :] - centers[None, :i, :]
                distance = np.hypot(offsets[..., 0], offsets[..., 1])
                free = np.all(distance > min_distance + 1e-9, axis=1)
                if free.any():
                    centers[i] = candidates[np.argmax(free)]
                    break
            else:
                break
        else:
            return centers
    raise RuntimeError(f"could not place the items: {params}")


def _coverage(params: StimulusParams) -> np.ndarray:
    """Counts the covered sub-pixel samples of every pixel."""
    scale = _SUPERSAMPLE
    radius = params.item_radius
    width = math.ceil(2 * radius) + 2
    centers = item_centers(params)
    starts = np.floor(centers - radius).astype(int)
    offsets = (np.arange(width * scale) + 0.5) / scale
    samples = starts[:, :, None] + offsets
    local_x = (samples[:, 0, :] - centers[:, 0, None]) / radius
    local_y = (centers[:, 1, None] - samples[:, 1, :]) / radius
    inside = _inside(params.shape, local_x[:, None, :], local_y[:, :, None])
    patches = inside.reshape(-1, width, scale, width, scale).sum(axis=(2, 4))
    counts = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.int64)
    for (x0, y0), patch in zip(starts.tolist(), patches, strict=True):
        counts[y0 : y0 + width, x0 : x0 + width] += patch
    return counts


def render(params: StimulusParams) -> Image.Image:
    """Renders one image.

    Each pixel is sampled on a 4 x 4 grid and takes the share of samples
    that fall inside an item as its alpha. Point sampling gives an unbiased
    ink area and antialiased edges.

    Args:
        params: Image parameters.

    Returns:
        RGB image, IMAGE_SIZE pixels square.
    """
    levels = np.arange(_SUPERSAMPLE**2 + 1)[:, None] / _SUPERSAMPLE**2
    background = np.array(BACKGROUND, dtype=np.float64)
    color = np.array(params.color, dtype=np.float64)
    table = np.rint(background + levels * (color - background))
    pixels = table.astype(np.uint8)[_coverage(params)]
    return Image.fromarray(pixels)


def png_bytes(image: Image.Image) -> bytes:
    """Encodes an image as PNG with fixed settings and no metadata.

    Args:
        image: Image to encode.

    Returns:
        The PNG file contents.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def png_sha256(image: Image.Image) -> str:
    """Hashes the PNG encoding of an image.

    Args:
        image: Image to hash.

    Returns:
        Hex SHA-256 of png_bytes(image).
    """
    return hashlib.sha256(png_bytes(image)).hexdigest()


def iter_stimuli(
    seed: int = SEED,
) -> Iterator[tuple[StimulusParams, Image.Image]]:
    """Renders the grid lazily, in grid_params order.

    Args:
        seed: Global seed of the stimulus set.

    Yields:
        (parameters, image) for every image in the grid.
    """
    for params in grid_params(seed):
        yield params, render(params)


def _hull_area(mask: np.ndarray) -> float:
    """Area of the convex hull of the centers of the true pixels."""
    rows = np.flatnonzero(mask.any(axis=1))
    first = mask[rows].argmax(axis=1)
    last = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    points = sorted(
        set(zip(first.tolist(), rows.tolist(), strict=True))
        | set(zip(last.tolist(), rows.tolist(), strict=True))
    )
    if len(points) < 3:
        return 0.0

    def chain(ordered: list[tuple[int, int]]) -> list[tuple[int, int]]:
        hull: list[tuple[int, int]] = []
        for x, y in ordered:
            while len(hull) >= 2:
                (ax, ay), (bx, by) = hull[-2], hull[-1]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0:
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    hull = chain(points) + chain(points[::-1])
    return _polygon_area(np.array(hull, dtype=np.float64))


def measure(image: Image.Image, params: StimulusParams) -> dict[str, float]:
    """Measures the covariates of a rendered image.

    Ink area sums the alpha recovered from the channel where the item color
    differs most from the background. The convex hull is taken over the
    centers of all pixels that differ from the background, so it runs about
    half a pixel inside the outer edge of the ink.

    Args:
        image: Image made by render(params).
        params: Its parameters.

    Returns:
        ink_area and hull_area in px^2, and density as n over hull_area.
    """
    pixels = np.asarray(image, dtype=np.float64)
    background = np.array(BACKGROUND, dtype=np.float64)
    contrast = np.array(params.color, dtype=np.float64) - background
    channel = int(np.argmax(np.abs(contrast)))
    alpha = (pixels[..., channel] - background[channel]) / contrast[channel]
    ink_area = float(np.clip(alpha, 0.0, 1.0).sum())
    hull_area = _hull_area(np.any(pixels != background, axis=-1))
    return {
        "ink_area": ink_area,
        "hull_area": hull_area,
        "density": params.n / hull_area,
    }


def manifest_record(
    params: StimulusParams, image: Image.Image, encoded: bytes | None = None
) -> dict[str, Any]:
    """Builds the JSON manifest record of one image.

    Args:
        params: Image parameters.
        image: Image made by render(params).
        encoded: png_bytes(image) when the caller already has it, so the
            image is not encoded twice.

    Returns:
        The parameters, the nominal geometry, the measured covariates and
        the SHA-256 of png_bytes(image), all JSON serializable.
    """
    record: dict[str, Any] = dataclasses.asdict(params)
    record["color"] = list(params.color)
    for key in (
        "size",
        "spacing",
        "item_area",
        "total_area",
        "field_area",
        "field_radius",
        "item_radius",
    ):
        record[key] = getattr(params, key)
    record.update(measure(image, params))
    record["sha256"] = (
        png_sha256(image)
        if encoded is None
        else hashlib.sha256(encoded).hexdigest()
    )
    return record
