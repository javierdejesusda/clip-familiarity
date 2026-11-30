"""Computes per-item detector and image covariates for the confound controls.

OWLv2 base gives, for one text query per item, the number of detected
instances, their median relative area and the area of their union, plus a
query-independent object count. Two image statistics, edge density and JPEG
size, are computed on a resized copy. Model inference is separated from the
pure post-processing so the thresholds can be varied without a rerun.
"""

from collections.abc import Sequence
import dataclasses
import io

import numpy as np
from numpy import typing as npt
from PIL import Image
from scipy import ndimage
import torch
import torchvision
import transformers

from clipfam import phase3_registry

STAT_SIDE = 512
"""Longer side, in pixels, of the image the statistics are computed on."""
JPEG_QUALITY = 75
"""PIL JPEG quality of the re-encode behind jpeg_bpp."""
AREA_GRID = 256
"""Side of the grid on which the union of boxes is measured."""

type _Array = npt.NDArray[np.float64]


def detector_query(singular_phrase: str) -> str:
    """Returns the OWLv2 text query for one item.

    Args:
        singular_phrase: Singular form of the item's noun phrase.

    Returns:
        The query "a photo of {singular_phrase}".
    """
    return f"a photo of {singular_phrase}"


@dataclasses.dataclass(frozen=True, eq=False)
class RawDetections:
    """Unfiltered OWLv2 outputs for one image and its one text query.

    Attributes:
        scores: Query score (sigmoid of the class logit) per box, shape (P,).
        boxes: Boxes as (x1, y1, x2, y2) in pixels of the original image,
            shape (P, 4); they may extend past the image.
        objectness_logits: Query-independent objectness logit per box,
            shape (P,).
        width: Original image width in pixels.
        height: Original image height in pixels.
    """

    scores: _Array
    boxes: _Array
    objectness_logits: _Array
    width: int
    height: int

    def __post_init__(self) -> None:
        """Validates the shapes.

        Raises:
            ValueError: The arrays do not hold one row per box, or the image
                size is not positive.
        """
        n = len(self.scores)
        if (
            self.scores.shape != (n,)
            or self.boxes.shape != (n, 4)
            or self.objectness_logits.shape != (n,)
        ):
            raise ValueError("Detection arrays have inconsistent shape")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image size must be positive")


@dataclasses.dataclass(frozen=True)
class DetectionCovariates:
    """Detector covariates of one item.

    Attributes:
        det_count: Number of kept query boxes.
        item_area: Median kept box area over image area, None when no box
            is kept.
        total_area: Fraction of an AREA_GRID square grid over the image
            covered by the union of kept boxes.
        n_objects: Number of boxes with objectness at the threshold or above
            after NMS, regardless of the query.
    """

    det_count: int
    item_area: float | None
    total_area: float
    n_objects: int


@dataclasses.dataclass(frozen=True)
class ImageStatistics:
    """Clutter proxies of one image, computed at STAT_SIDE.

    Attributes:
        mean_gradient: Mean Sobel gradient magnitude of the grayscale image
            scaled to 0..1.
        jpeg_bpp: Bits per pixel of a JPEG re-encode at JPEG_QUALITY.
    """

    mean_gradient: float
    jpeg_bpp: float


def _clipped(boxes: _Array, width: int, height: int) -> _Array:
    limits = np.array([width, height, width, height], dtype=np.float64)
    return np.clip(boxes, 0.0, limits)


def _nms_count(
    boxes: _Array, scores: _Array, threshold: float, nms_iou: float
) -> npt.NDArray[np.intp]:
    keep = np.flatnonzero(scores >= threshold)
    if len(keep) == 0:
        return keep
    kept = torchvision.ops.nms(
        torch.from_numpy(boxes[keep]),
        torch.from_numpy(scores[keep]),
        nms_iou,
    )
    return np.asarray(keep[kept.numpy()], dtype=np.intp)


def _union_fraction(boxes: _Array, width: int, height: int) -> float:
    centers = (np.arange(AREA_GRID) + 0.5) / AREA_GRID
    covered = np.zeros((AREA_GRID, AREA_GRID), dtype=bool)
    for x1, y1, x2, y2 in boxes / [width, height, width, height]:
        rows = (centers >= y1) & (centers < y2)
        columns = (centers >= x1) & (centers < x2)
        covered |= rows[:, None] & columns[None, :]
    return float(covered.mean())


def summarize_detections(
    raw: RawDetections,
    *,
    det_score: float,
    nms_iou: float,
    objectness: float,
) -> DetectionCovariates:
    """Turns raw detections into the four detector covariates.

    Boxes are clipped to the image, and boxes left with no area (for
    example boxes inside the padding of a non-square image) are dropped
    before NMS and before any count or area is taken. Both thresholds are
    inclusive.

    Args:
        raw: Outputs for one image and one query.
        det_score: Minimum query score of a kept box.
        nms_iou: IoU above which `torchvision.ops.nms` suppresses a box.
        objectness: Minimum objectness probability counted in n_objects.

    Returns:
        The detector covariates.
    """
    boxes = _clipped(raw.boxes, raw.width, raw.height)
    proper = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[proper]
    scores = raw.scores[proper]
    kept = boxes[_nms_count(boxes, scores, det_score, nms_iou)]
    objectness_scores = 1.0 / (1.0 + np.exp(-raw.objectness_logits[proper]))
    objects = _nms_count(boxes, objectness_scores, objectness, nms_iou)
    areas = (kept[:, 2] - kept[:, 0]) * (kept[:, 3] - kept[:, 1])
    item_area = (
        float(np.median(areas)) / (raw.width * raw.height)
        if len(kept)
        else None
    )
    return DetectionCovariates(
        det_count=len(kept),
        item_area=item_area,
        total_area=_union_fraction(kept, raw.width, raw.height),
        n_objects=len(objects),
    )


def resize_longer_side(image: Image.Image, side: int) -> Image.Image:
    """Resizes an image with bicubic resampling so its longer side is `side`.

    Args:
        image: Any PIL image.
        side: Target length of the longer side in pixels.

    Returns:
        The resized image; the shorter side is rounded, at least 1 pixel.
    """
    scale = side / max(image.size)
    size = tuple(max(1, round(length * scale)) for length in image.size)
    return image.resize((size[0], size[1]), Image.Resampling.BICUBIC)


def image_statistics(image: Image.Image) -> ImageStatistics:
    """Computes the two clutter proxies of one image.

    Args:
        image: Any PIL image; it is converted to RGB and resized so its
            longer side is STAT_SIDE.

    Returns:
        Mean gradient magnitude and JPEG bits per pixel.
    """
    resized = resize_longer_side(image.convert("RGB"), STAT_SIDE)
    gray = np.asarray(resized.convert("L"), dtype=np.float64) / 255.0
    gradient = np.hypot(
        ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0)
    )
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    width, height = resized.size
    return ImageStatistics(
        mean_gradient=float(gradient.mean()),
        jpeg_bpp=len(buffer.getvalue()) * 8 / (width * height),
    )


class OwlDetector:
    """OWLv2 base from the pinned files, one text query per image."""

    def __init__(self, device: str | torch.device) -> None:
        """Loads the pinned detector and its processor.

        Args:
            device: Torch device for inference.
        """
        path = phase3_registry.fetch_detector()
        self._device = torch.device(device)
        self._processor = transformers.Owlv2Processor.from_pretrained(path)
        model = transformers.Owlv2ForObjectDetection.from_pretrained(path)
        torch.nn.Module.eval(model)
        self._model = torch.nn.Module.to(model, self._device)

    @torch.inference_mode()
    def _batch(
        self, images: Sequence[Image.Image], queries: Sequence[str]
    ) -> list[RawDetections]:
        inputs = self._processor(
            text=[[query] for query in queries],
            images=list(images),
            return_tensors="pt",
        ).to(self._device)
        outputs = self._model(**inputs)
        scores = torch.sigmoid(outputs.logits[..., 0]).double().cpu().numpy()
        centers = outputs.pred_boxes.double().cpu().numpy()
        objectness = outputs.objectness_logits.double().cpu().numpy()
        results = []
        for index, image in enumerate(images):
            width, height = image.size
            cx, cy, w, h = centers[index].T * max(width, height)
            results.append(
                RawDetections(
                    scores=scores[index],
                    boxes=np.stack(
                        (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), axis=1
                    ),
                    objectness_logits=objectness[index],
                    width=width,
                    height=height,
                )
            )
        return results

    def detect(
        self,
        images: Sequence[Image.Image],
        queries: Sequence[str],
        *,
        batch_size: int = 8,
    ) -> list[RawDetections]:
        """Runs the detector with one query per image.

        Args:
            images: PIL images, converted to RGB by the processor.
            queries: One text query per image, same order.
            batch_size: Images per forward pass.

        Returns:
            One RawDetections per image, in input order.

        Raises:
            ValueError: The numbers of images and queries differ, or the
                batch size is not positive.
        """
        if len(images) != len(queries):
            raise ValueError("Need exactly one query per image")
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        results: list[RawDetections] = []
        for start in range(0, len(images), batch_size):
            stop = start + batch_size
            results.extend(self._batch(images[start:stop], queries[start:stop]))
        return results
