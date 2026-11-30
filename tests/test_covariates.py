import io

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import covariates
from clipfam import dotarrays

_THRESHOLDS = {"det_score": 0.2, "nms_iou": 0.5, "objectness": 0.3}


def _logit(p):
    return float(np.log(p / (1.0 - p)))


def _raw(boxes, scores, objectness, width=256, height=256):
    return covariates.RawDetections(
        scores=np.asarray(scores, dtype=np.float64),
        boxes=np.asarray(boxes, dtype=np.float64),
        objectness_logits=np.asarray(
            [_logit(p) for p in objectness], dtype=np.float64
        ),
        width=width,
        height=height,
    )


def test_known_union_area_median_and_suppression():
    boxes = [
        [0, 0, 128, 128],
        [64, 64, 192, 192],
        [0, 0, 64, 64],
        [1, 1, 129, 129],
        [200, 200, 256, 256],
    ]
    scores = [0.9, 0.8, 0.7, 0.6, 0.1]
    raw = _raw(boxes, scores, [0.1] * 5)
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.det_count == 3
    assert result.item_area == pytest.approx(0.25)
    assert result.total_area == pytest.approx(0.4375)


def test_no_box_leaves_item_area_undefined():
    raw = _raw([[0, 0, 10, 10]], [0.19], [0.5])
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.det_count == 0
    assert result.item_area is None
    assert result.total_area == 0.0
    assert result.n_objects == 1


def test_area_uses_the_image_frame_of_a_wide_image():
    raw = _raw(
        [[0, 0, 256, 128], [0, 0, 100, 128], [-50, 0, 512, 400]],
        [0.9, 0.3, 0.1],
        [0.1] * 3,
        width=512,
        height=256,
    )
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.det_count == 2
    assert result.total_area == pytest.approx(0.25)
    assert result.item_area == pytest.approx(
        (0.25 + 100 * 128 / (512 * 256)) / 2
    )


def test_boxes_are_clipped_to_the_image():
    raw = _raw([[-64, -64, 128, 128]], [0.9], [0.1])
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.item_area == pytest.approx(0.25)
    assert result.total_area == pytest.approx(0.25)


def test_boxes_inside_the_padding_are_dropped():
    raw = _raw(
        [[100, 300, 200, 400], [0, 0, 128, 128], [300, 260, 400, 300]],
        [0.9, 0.5, 0.8],
        [0.9, 0.1, 0.9],
        width=512,
        height=256,
    )
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.det_count == 1
    assert result.item_area == pytest.approx(128 * 128 / (512 * 256))
    assert result.n_objects == 0
    only = _raw([[100, 300, 200, 400]], [0.9], [0.9], width=512, height=256)
    empty = covariates.summarize_detections(only, **_THRESHOLDS)
    assert empty.det_count == 0
    assert empty.item_area is None


def test_objectness_count_ignores_the_query_and_applies_nms():
    boxes = [
        [0, 0, 100, 100],
        [2, 2, 102, 102],
        [150, 150, 250, 250],
        [0, 150, 100, 250],
    ]
    raw = _raw(boxes, [0.0] * 4, [0.9, 0.8, 0.31, 0.29])
    result = covariates.summarize_detections(raw, **_THRESHOLDS)
    assert result.det_count == 0
    assert result.n_objects == 2


def test_thresholds_are_inclusive():
    raw = _raw([[0, 0, 128, 128]], [0.5], [0.5])
    at = covariates.summarize_detections(
        raw, det_score=0.5, nms_iou=0.5, objectness=0.5
    )
    above = covariates.summarize_detections(
        raw, det_score=0.501, nms_iou=0.5, objectness=0.501
    )
    assert (at.det_count, at.n_objects) == (1, 1)
    assert (above.det_count, above.n_objects) == (0, 0)


def test_raw_detections_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="shape"):
        _raw([[0, 0, 1, 1]], [0.5, 0.5], [0.5])


def test_resize_sets_the_longer_side_with_bicubic():
    image = Image.new("RGB", (1024, 300), (10, 20, 30))
    resized = covariates.resize_longer_side(image, 512)
    assert resized.size == (512, 150)
    tall = covariates.resize_longer_side(Image.new("RGB", (100, 256)), 512)
    assert tall.size == (200, 512)


def test_mean_gradient_of_a_flat_and_a_step_image():
    flat = covariates.image_statistics(Image.new("RGB", (512, 512), "gray"))
    assert flat.mean_gradient == 0.0
    pixels = np.zeros((512, 512, 3), dtype=np.uint8)
    pixels[:, 256:] = 255
    step = covariates.image_statistics(Image.fromarray(pixels))
    assert step.mean_gradient == pytest.approx(2 * 4 / 512)


def test_jpeg_bpp_matches_a_quality_75_reencode_at_512():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(300, 1024, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    buffer = io.BytesIO()
    image.resize((512, 150), Image.Resampling.BICUBIC).save(
        buffer, format="JPEG", quality=75
    )
    expected = len(buffer.getvalue()) * 8 / (512 * 150)
    stats = covariates.image_statistics(image)
    assert stats.jpeg_bpp == pytest.approx(expected)
    flat = covariates.image_statistics(Image.new("RGB", (1024, 300), "gray"))
    assert flat.jpeg_bpp < stats.jpeg_bpp


def test_detector_query_uses_the_memo_template():
    assert covariates.detector_query("dog") == "a photo of dog"


def _dot_stimulus(n):
    params = next(
        p
        for p in dotarrays.grid_params()
        if p.n == n
        and p.shape == "dot"
        and p.size_level == 2
        and p.spacing_level == 2
    )
    return dotarrays.render(params)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_owlv2_counts_dots_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    counts = (2, 3, 4, 5)
    images = [_dot_stimulus(n) for n in counts]
    detector = covariates.OwlDetector("cuda")
    raws = detector.detect(images, ["dot"] * len(images), batch_size=2)
    found = [
        covariates.summarize_detections(raw, **_THRESHOLDS).det_count
        for raw in raws
    ]
    print(f"OWLv2 dot counts for N={counts}: {found}")
    assert all(raw.width == 448 and raw.height == 448 for raw in raws)
    assert all(abs(det - n) <= 1 for det, n in zip(found, counts, strict=True))
