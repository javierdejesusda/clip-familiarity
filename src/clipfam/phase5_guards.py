"""Phase 5 step-B guards: ImageNet-1k zero-shot top-1 and Flickr30k R@1.

Protocol line 109: point estimates of each arm against B0. The ImageNet-1k
validation split (50,000 images) is scored zero-shot with open_clip's 80
OpenAI templates, and an arm holds when its top-1 drop is at most 1.0
point. The Flickr30k 1k test split is scored by text-to-image R@1 over its
1,000 images and every caption, and an arm holds when its drop is at most
2.0 points. An arm passes the guards when both hold; a drop of exactly the
threshold holds.

Encoders are any `phase4_pipeline.Encoder`, so a LoRA-adapted model is
scored exactly as the base model is. Image embeddings are never cached here,
so nothing computed for one model is reused for another.
"""

from collections.abc import Iterable
from collections.abc import Iterator
import csv
import dataclasses
import fractions
import json
import pathlib
from typing import Any
import zipfile

import numpy as np
import numpy.typing as npt
from PIL import Image

from clipfam import embed
from clipfam import phase4_pipeline
from clipfam import phase4_registry
from clipfam import phase5_data
from clipfam import phase5_parity as parity
from clipfam.analysis import _arrays

IMAGENET_MAX_DROP = 1.0
FLICKR_MAX_DROP = 2.0
IMAGENET_IMAGES = parity.VALIDATION_ROWS
FLICKR_IMAGES = 1_000
FLICKR_REVISION = phase5_data.FLICKR_FILES[0].revision
OPENAI_TEMPLATE_RULE = str(parity.TemplateRule.OPENAI)


def _check_counts(
    hits: int, hits_name: str, total: int, total_name: str
) -> None:
    if total <= 0:
        raise ValueError(f"{total_name} must be positive, got {total}")
    if not 0 <= hits <= total:
        raise ValueError(f"{hits_name} {hits} is outside 0..{total}")


def _holds(
    b0_rate: fractions.Fraction,
    arm_rate: fractions.Fraction,
    max_drop: float,
) -> bool:
    return 100 * (b0_rate - arm_rate) <= fractions.Fraction(str(max_drop))


@dataclasses.dataclass(frozen=True)
class ImageNetScore:
    """One model's ImageNet-1k zero-shot top-1.

    Attributes:
        n_correct: Images whose highest-cosine class is their label.
        n_images: Images scored.
        revision: Hub revision of the validation split.
        template_rule: Template set of the classifier.
    """

    n_correct: int
    n_images: int
    revision: str = parity.IMAGENET_REVISION
    template_rule: str = OPENAI_TEMPLATE_RULE

    def __post_init__(self) -> None:
        """Rejects counts that cannot come from a scoring run."""
        _check_counts(self.n_correct, "n_correct", self.n_images, "n_images")

    @property
    def top1(self) -> float:
        """Zero-shot top-1, in points."""
        return 100.0 * self.n_correct / self.n_images

    @property
    def rate(self) -> fractions.Fraction:
        """Zero-shot top-1 as an exact ratio."""
        return fractions.Fraction(self.n_correct, self.n_images)

    @property
    def scope(self) -> tuple[int, str, str]:
        """What was scored: the images, the revision and the templates."""
        return self.n_images, self.revision, self.template_rule

    def as_dict(self) -> dict[str, Any]:
        """Returns the record, top-1 included, with JSON types only."""
        return dataclasses.asdict(self) | {"top1": self.top1}


@dataclasses.dataclass(frozen=True)
class FlickrScore:
    """One model's Flickr30k 1k test text-to-image R@1.

    Attributes:
        n_hits: Captions whose top-ranked image is their own image.
        n_captions: Captions scored.
        n_images: Images ranked for every caption.
        revision: Hub revision of the Flickr30k files.
    """

    n_hits: int
    n_captions: int
    n_images: int
    revision: str = FLICKR_REVISION

    def __post_init__(self) -> None:
        """Rejects counts that cannot come from a scoring run."""
        _check_counts(self.n_hits, "n_hits", self.n_captions, "n_captions")
        if self.n_images <= 0:
            raise ValueError(f"n_images must be positive, got {self.n_images}")

    @property
    def r1(self) -> float:
        """Text-to-image R@1, in points."""
        return 100.0 * self.n_hits / self.n_captions

    @property
    def rate(self) -> fractions.Fraction:
        """Text-to-image R@1 as an exact ratio."""
        return fractions.Fraction(self.n_hits, self.n_captions)

    @property
    def scope(self) -> tuple[int, int, str]:
        """What was scored: the captions, the images and the revision."""
        return self.n_captions, self.n_images, self.revision

    def as_dict(self) -> dict[str, Any]:
        """Returns the record, R@1 included, with JSON types only."""
        return dataclasses.asdict(self) | {"r1": self.r1}


@dataclasses.dataclass(frozen=True)
class GuardScores:
    """Both guard scores of one model.

    Attributes:
        imagenet: ImageNet-1k zero-shot top-1.
        flickr: Flickr30k 1k text-to-image R@1.
    """

    imagenet: ImageNetScore
    flickr: FlickrScore


@dataclasses.dataclass(frozen=True)
class GuardVerdict:
    """The guard verdict of one arm against B0.

    Drops are B0 minus the arm, in points; a negative drop is a gain. A
    guard holds when its drop, compared exactly as a ratio of counts, is at
    most its threshold.

    Attributes:
        arm: Arm name.
        imagenet_b0: B0's ImageNet-1k score.
        imagenet_arm: The arm's ImageNet-1k score.
        flickr_b0: B0's Flickr30k score.
        flickr_arm: The arm's Flickr30k score.
    """

    arm: str
    imagenet_b0: ImageNetScore
    imagenet_arm: ImageNetScore
    flickr_b0: FlickrScore
    flickr_arm: FlickrScore

    @property
    def imagenet_drop(self) -> float:
        """Top-1 drop, in points."""
        return self.imagenet_b0.top1 - self.imagenet_arm.top1

    @property
    def imagenet_max_drop(self) -> float:
        """Largest top-1 drop that holds, in points."""
        return IMAGENET_MAX_DROP

    @property
    def imagenet_holds(self) -> bool:
        """Whether the ImageNet-1k guard holds."""
        return _holds(
            self.imagenet_b0.rate, self.imagenet_arm.rate, IMAGENET_MAX_DROP
        )

    @property
    def flickr_drop(self) -> float:
        """R@1 drop, in points."""
        return self.flickr_b0.r1 - self.flickr_arm.r1

    @property
    def flickr_max_drop(self) -> float:
        """Largest R@1 drop that holds, in points."""
        return FLICKR_MAX_DROP

    @property
    def flickr_holds(self) -> bool:
        """Whether the Flickr30k guard holds."""
        return _holds(
            self.flickr_b0.rate, self.flickr_arm.rate, FLICKR_MAX_DROP
        )

    @property
    def holds(self) -> bool:
        """Whether both guards hold."""
        return self.imagenet_holds and self.flickr_holds

    def as_dict(self) -> dict[str, Any]:
        """Returns the record with JSON types only."""
        return {
            "arm": self.arm,
            "imagenet_b0": self.imagenet_b0.as_dict(),
            "imagenet_arm": self.imagenet_arm.as_dict(),
            "imagenet_drop": self.imagenet_drop,
            "imagenet_max_drop": self.imagenet_max_drop,
            "imagenet_holds": self.imagenet_holds,
            "flickr_b0": self.flickr_b0.as_dict(),
            "flickr_arm": self.flickr_arm.as_dict(),
            "flickr_drop": self.flickr_drop,
            "flickr_max_drop": self.flickr_max_drop,
            "flickr_holds": self.flickr_holds,
            "holds": self.holds,
        }


def imagenet_top1(
    encoder: phase4_pipeline.Encoder,
    rows: Iterable[parity.ValidationRow] | None = None,
    *,
    expected_images: int = IMAGENET_IMAGES,
) -> ImageNetScore:
    """Scores ImageNet-1k zero-shot top-1 with open_clip's 80 templates.

    The rows are decoded and embedded as they stream in, in one pass.

    Args:
        encoder: Encoder under test, base or adapted.
        rows: Validation rows; None streams the whole pinned split.
        expected_images: Number of rows the stream must hold.

    Returns:
        The score.

    Raises:
        ValueError: The stream holds a different number of rows.
        DecodeError: An image does not decode.
    """
    stream = parity.iter_validation() if rows is None else rows
    weights = parity.classifier_weights(encoder, embed.ENSEMBLE_TEMPLATES)
    labels: list[int] = []

    def images() -> Iterator[Image.Image]:
        for row in stream:
            labels.append(row.label)
            yield phase4_registry.decode_rgb(row.image)

    embeddings = encoder.embed_images(images())
    if len(labels) != expected_images:
        raise ValueError(
            f"{len(labels)} ImageNet rows, expected {expected_images}"
        )
    n_correct = parity.count_correct(embeddings, labels, weights)
    return ImageNetScore(n_correct=n_correct, n_images=len(labels))


@dataclasses.dataclass(frozen=True)
class FlickrImage:
    """One Flickr30k test image and its captions.

    Attributes:
        filename: File name inside the zip's image folder.
        captions: Its captions, in listing order.
    """

    filename: str
    captions: tuple[str, ...]


def read_flickr_listing(path: pathlib.Path) -> tuple[FlickrImage, ...]:
    """Reads the Flickr30k 1k test listing.

    Each CSV row is one image: `filename` names it and `raw` holds its
    captions as a JSON list of strings.

    Args:
        path: The pinned `test_1k_flickr.csv`.

    Returns:
        The images in listing order.

    Raises:
        ValueError: A file name repeats, or an image has no captions or a
            caption that is not a string.
    """
    images = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = row["filename"]
            if filename in seen:
                raise ValueError(f"{path} repeats {filename}")
            seen.add(filename)
            captions = json.loads(row["raw"])
            if not isinstance(captions, list):
                raise ValueError(f"{filename} captions are not a list")
            if not captions:
                raise ValueError(f"{filename} has no captions")
            if not all(isinstance(caption, str) for caption in captions):
                raise ValueError(
                    f"{filename} has a caption that is not a string"
                )
            images.append(FlickrImage(filename, tuple(captions)))
    return tuple(images)


def text_to_image_hits(
    image_embeddings: npt.ArrayLike,
    caption_embeddings: npt.ArrayLike,
    caption_images: npt.ArrayLike,
) -> npt.NDArray[np.bool_]:
    """Marks the captions whose top-ranked image is their own.

    Images are ranked by cosine similarity. Among tied images, the one with
    the lowest index ranks first.

    Args:
        image_embeddings: Image embeddings of shape (images, width).
        caption_embeddings: Caption embeddings of shape (captions, width).
        caption_images: Index of each caption's own image.

    Returns:
        One flag per caption.

    Raises:
        ValueError: The caption rows and their image indices differ in
            number, or an image index is out of range.
    """
    images = np.asarray(image_embeddings, dtype=np.float64)
    captions = np.asarray(caption_embeddings, dtype=np.float64)
    truth = np.asarray(caption_images).ravel()
    if captions.shape[0] != truth.size:
        raise ValueError(
            f"{captions.shape[0]} caption rows for {truth.size} captions"
        )
    if truth.size and not 0 <= truth.min() <= truth.max() < images.shape[0]:
        raise ValueError(f"An image index is outside 0..{images.shape[0] - 1}")
    cosine = _arrays.unit_rows(captions) @ _arrays.unit_rows(images).T
    return np.asarray(np.argmax(cosine, axis=1) == truth, dtype=np.bool_)


def flickr_text_to_image_r1(
    encoder: phase4_pipeline.Encoder,
    images_zip: pathlib.Path,
    listing: pathlib.Path,
    *,
    expected_images: int = FLICKR_IMAGES,
) -> FlickrScore:
    """Scores Flickr30k 1k test text-to-image R@1.

    Every caption ranks every listed image by cosine similarity; a caption
    hits when its own image ranks first, ties going to the image listed
    first.

    Args:
        encoder: Encoder under test, base or adapted.
        images_zip: The pinned `images_flickr_1k_test.zip`.
        listing: The pinned `test_1k_flickr.csv`.
        expected_images: Number of images the listing must name.

    Returns:
        The score.

    Raises:
        ValueError: As `read_flickr_listing`, or the listing names a
            different number of images.
        IntegrityError: A listed image is missing from the zip.
        DecodeError: An image does not decode.
    """
    entries = read_flickr_listing(listing)
    if len(entries) != expected_images:
        raise ValueError(
            f"{len(entries)} Flickr30k images, expected {expected_images}"
        )
    with zipfile.ZipFile(images_zip) as archive:
        found = set(archive.namelist())
        missing = [
            entry.filename
            for entry in entries
            if phase5_data.FLICKR_PREFIX + entry.filename not in found
        ]
        if missing:
            raise phase4_registry.IntegrityError(
                f"{len(missing)} Flickr30k images are not in {images_zip}, "
                f"first {missing[:3]}"
            )
        image_embeddings = encoder.embed_images(
            phase4_registry.decode_rgb(
                archive.read(phase5_data.FLICKR_PREFIX + entry.filename)
            )
            for entry in entries
        )
    if len(image_embeddings) != len(entries):
        raise ValueError(
            f"{len(image_embeddings)} image rows for {len(entries)} images"
        )
    captions = [caption for entry in entries for caption in entry.captions]
    caption_images = np.repeat(
        np.arange(len(entries)), [len(entry.captions) for entry in entries]
    )
    hits = text_to_image_hits(
        image_embeddings, encoder.embed_texts(captions), caption_images
    )
    return FlickrScore(
        n_hits=int(hits.sum()),
        n_captions=len(captions),
        n_images=len(entries),
    )


def guard_verdict(
    arm: str, b0: GuardScores, arm_scores: GuardScores
) -> GuardVerdict:
    """Applies both guards to one arm against B0.

    Drops are compared with the thresholds exactly, as ratios of counts, so
    a drop of exactly the threshold holds.

    Args:
        arm: Arm name.
        b0: B0's guard scores.
        arm_scores: The arm's guard scores.

    Returns:
        The verdict.

    Raises:
        ValueError: B0 and the arm were scored on different image sets.
    """
    if b0.imagenet.scope != arm_scores.imagenet.scope:
        raise ValueError(
            f"ImageNet scores of B0 and {arm} cover different image sets"
        )
    if b0.flickr.scope != arm_scores.flickr.scope:
        raise ValueError(
            f"Flickr30k scores of B0 and {arm} cover different image sets"
        )
    return GuardVerdict(
        arm=arm,
        imagenet_b0=b0.imagenet,
        imagenet_arm=arm_scores.imagenet,
        flickr_b0=b0.flickr,
        flickr_arm=arm_scores.flickr,
    )
