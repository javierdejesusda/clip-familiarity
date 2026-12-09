import csv
import dataclasses
import functools
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from clipfam import embed
from clipfam import phase3_registry
from clipfam import phase4_registry
from clipfam import phase5_data
from clipfam import phase5_guards as guards
from clipfam import phase5_parity as parity

_DIM = 48


@functools.cache
def _vector(key):
    vector = np.random.default_rng(key).standard_normal(_DIM)
    vector.flags.writeable = False
    return vector


def _png(key):
    image = Image.new("RGB", (2, 2), (key % 256, key // 256, 7))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _key_of(image):
    red, green, _ = image.getpixel((0, 0))
    return red + 256 * green


class _ImageNetEncoder:
    """Embeds class k and images of label k on the same random direction."""

    def __init__(self, n_templates, mistakes=()):
        self.n_templates = n_templates
        self.mistakes = set(mistakes)
        self.texts = []
        self.image_calls = 0
        self.image_count = 0

    def embed_texts(self, texts):
        self.texts.extend(texts)
        return np.asarray(
            [
                _vector(k // self.n_templates) * (1.0 + k % 3)
                for k in range(len(texts))
            ],
            dtype=np.float32,
        )

    def embed_images(self, images):
        self.image_calls += 1
        rows = []
        for image in images:
            self.image_count += 1
            label = _key_of(image)
            if label in self.mistakes:
                label = (label + 1) % parity.IMAGENET_CLASSES
            rows.append(5.0 * _vector(label))
        return np.asarray(rows, dtype=np.float32)

    def logit_scale(self):
        return 100.0


def _imagenet_rows(labels):
    return [
        parity.ValidationRow(row_index=i, label=label, image=_png(label))
        for i, label in enumerate(labels)
    ]


def test_guard_thresholds_are_the_protocol_values():
    assert guards.IMAGENET_MAX_DROP == 1.0
    assert guards.FLICKR_MAX_DROP == 2.0
    assert guards.IMAGENET_IMAGES == 50_000
    assert guards.FLICKR_IMAGES == 1_000


def test_imagenet_top1_scores_every_streamed_row_with_80_templates():
    labels = [3, 999, 0, 512, 3, 7, 7, 250]
    encoder = _ImageNetEncoder(len(embed.ENSEMBLE_TEMPLATES), mistakes={7})

    score = guards.imagenet_top1(
        encoder, iter(_imagenet_rows(labels)), expected_images=len(labels)
    )

    assert len(embed.ENSEMBLE_TEMPLATES) == 80
    expected_texts = [
        template(name)
        for name in parity.CLASS_NAMES
        for template in embed.ENSEMBLE_TEMPLATES
    ]
    assert encoder.texts == expected_texts
    assert encoder.image_calls == 1
    assert encoder.image_count == len(labels)
    assert score.n_correct == 6
    assert score.n_images == 8
    assert score.top1 == pytest.approx(75.0)
    assert score.revision == parity.IMAGENET_REVISION
    assert score.template_rule == "openai-80"


def test_imagenet_top1_defaults_to_the_full_validation_split():
    assert guards.imagenet_top1.__kwdefaults__ == {
        "expected_images": 50_000,
    }


def test_imagenet_top1_refuses_a_row_count_other_than_expected():
    encoder = _ImageNetEncoder(len(embed.ENSEMBLE_TEMPLATES))

    with pytest.raises(ValueError, match="3 ImageNet rows, expected 4"):
        guards.imagenet_top1(
            encoder, iter(_imagenet_rows([1, 2, 3])), expected_images=4
        )


def test_imagenet_score_rejects_counts_out_of_range():
    with pytest.raises(ValueError, match="n_correct"):
        guards.ImageNetScore(n_correct=6, n_images=5)
    with pytest.raises(ValueError, match="n_images"):
        guards.ImageNetScore(n_correct=0, n_images=0)


def _flickr_listing(path, captions_per_image, extra_columns=True):
    header = ["filename", "raw"]
    if extra_columns:
        header = ["sentids", "imgid", "split", "filename", "tokens", "raw"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for filename, captions in captions_per_image:
            row = {"filename": filename, "raw": json.dumps(captions)}
            if extra_columns:
                row |= {"sentids": "[]", "imgid": "[]", "split": "test"}
                row["tokens"] = "[]"
            writer.writerow(row)
    return path


def _flickr_zip(path, keys, extra=()):
    with zipfile.ZipFile(path, "w") as archive:
        for key in keys:
            archive.writestr(f"{phase5_data.FLICKR_PREFIX}{key}.jpg", _png(key))
        for name in extra:
            archive.writestr(name, b"unused")
    return path


def _captions(key, n=2):
    return [f"caption {j} of image {key}" for j in range(n)]


class _FlickrEncoder:
    """Embeds image k and its captions on one direction, save misdirected."""

    def __init__(self, misdirected=None):
        self.misdirected = dict(misdirected or {})
        self.texts = []
        self.image_keys = []
        self.image_calls = 0

    def embed_texts(self, texts):
        self.texts.extend(texts)
        rows = []
        for text in texts:
            key = self.misdirected.get(text, int(text.rsplit(" ", 1)[1]))
            rows.append(2.0 * _vector(key))
        return np.asarray(rows, dtype=np.float32)

    def embed_images(self, images):
        self.image_calls += 1
        rows = []
        for image in images:
            key = _key_of(image)
            self.image_keys.append(key)
            rows.append(_vector(key))
        return np.asarray(rows, dtype=np.float32)

    def logit_scale(self):
        return 100.0


def test_read_flickr_listing_keeps_file_order_and_captions(tmp_path):
    listing = _flickr_listing(
        tmp_path / "test.csv",
        [("12.jpg", ["a dog.", "two dogs."]), ("5.jpg", ["a cat."])],
    )

    images = guards.read_flickr_listing(listing)

    assert images == (
        guards.FlickrImage("12.jpg", ("a dog.", "two dogs.")),
        guards.FlickrImage("5.jpg", ("a cat.",)),
    )


def test_read_flickr_listing_rejects_a_repeated_file_name(tmp_path):
    listing = _flickr_listing(
        tmp_path / "test.csv", [("1.jpg", ["a."]), ("1.jpg", ["b."])]
    )

    with pytest.raises(ValueError, match=r"repeats 1\.jpg"):
        guards.read_flickr_listing(listing)


def test_read_flickr_listing_rejects_an_image_without_captions(tmp_path):
    listing = _flickr_listing(tmp_path / "test.csv", [("1.jpg", [])])

    with pytest.raises(ValueError, match=r"1\.jpg has no captions"):
        guards.read_flickr_listing(listing)


def test_read_flickr_listing_rejects_a_non_string_caption(tmp_path):
    listing = _flickr_listing(tmp_path / "test.csv", [("1.jpg", ["a.", 3])])

    with pytest.raises(ValueError, match=r"1\.jpg has a caption that is not"):
        guards.read_flickr_listing(listing)


def test_read_flickr_listing_rejects_raw_that_is_not_a_list(tmp_path):
    listing = _flickr_listing(tmp_path / "test.csv", [("1.jpg", "a dog")])

    with pytest.raises(ValueError, match=r"1\.jpg captions are not a list"):
        guards.read_flickr_listing(listing)


def test_text_to_image_hits_refuses_caption_rows_of_another_count():
    with pytest.raises(ValueError, match="caption"):
        guards.text_to_image_hits(np.eye(3), np.ones((1, 3)), np.arange(3))


def test_text_to_image_hits_refuses_an_image_index_out_of_range():
    with pytest.raises(ValueError, match="image index"):
        guards.text_to_image_hits(np.eye(2), np.eye(3, 2), np.arange(3))


class _ExtraRowEncoder(_FlickrEncoder):
    def embed_images(self, images):
        rows = super().embed_images(images)
        return np.vstack([rows, rows[:1]])


def test_flickr_recall_refuses_image_rows_of_another_count(tmp_path):
    keys = [40, 7]
    listing = _flickr_listing(
        tmp_path / "test.csv",
        [(f"{key}.jpg", _captions(key)) for key in keys],
    )
    archive = _flickr_zip(tmp_path / "images.zip", keys)

    with pytest.raises(ValueError, match="3 image rows for 2 images"):
        guards.flickr_text_to_image_r1(
            _ExtraRowEncoder(), archive, listing, expected_images=2
        )


def test_flickr_recall_ranks_every_listed_image_for_each_caption(tmp_path):
    keys = [40, 7, 300, 12]
    listing = _flickr_listing(
        tmp_path / "test.csv",
        [(f"{key}.jpg", _captions(key)) for key in keys],
    )
    archive = _flickr_zip(tmp_path / "images.zip", [*keys, 99])
    encoder = _FlickrEncoder(
        misdirected={"caption 1 of image 7": 300, "caption 0 of image 12": 40}
    )

    score = guards.flickr_text_to_image_r1(
        encoder, archive, listing, expected_images=len(keys)
    )

    assert encoder.image_keys == keys
    assert encoder.image_calls == 1
    assert encoder.texts == [text for key in keys for text in _captions(key)]
    assert score.n_hits == 6
    assert score.n_captions == 8
    assert score.n_images == 4
    assert score.r1 == pytest.approx(75.0)
    assert score.revision == phase5_data.FLICKR_FILES[0].revision


def test_flickr_recall_defaults_to_the_1k_test_images():
    assert guards.flickr_text_to_image_r1.__kwdefaults__ == {
        "expected_images": 1_000,
    }


def test_flickr_recall_refuses_an_image_count_other_than_expected(tmp_path):
    listing = _flickr_listing(tmp_path / "test.csv", [("1.jpg", ["c 1"])])
    archive = _flickr_zip(tmp_path / "images.zip", [1])

    with pytest.raises(ValueError, match="1 Flickr30k images, expected 2"):
        guards.flickr_text_to_image_r1(
            _FlickrEncoder(), archive, listing, expected_images=2
        )


def test_flickr_recall_refuses_an_image_missing_from_the_zip(tmp_path):
    listing = _flickr_listing(
        tmp_path / "test.csv", [("1.jpg", ["c 1"]), ("2.jpg", ["c 2"])]
    )
    archive = _flickr_zip(tmp_path / "images.zip", [1])

    with pytest.raises(phase4_registry.IntegrityError, match=r"2\.jpg"):
        guards.flickr_text_to_image_r1(
            _FlickrEncoder(), archive, listing, expected_images=2
        )


def test_recall_breaks_ties_toward_the_lowest_image_index():
    images = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    captions = np.array([[2.0, 0.0], [3.0, 0.0], [0.0, 1.0]])

    hits = guards.text_to_image_hits(images, captions, np.array([0, 1, 2]))

    np.testing.assert_array_equal(hits, [True, False, True])


def test_recall_ranks_by_cosine_not_by_dot_product():
    images = np.array([[1.0, 1.0], [10.0, 0.0]])
    captions = np.array([[1.0, 1.0]])

    hits = guards.text_to_image_hits(images, captions, np.array([0]))

    np.testing.assert_array_equal(hits, [True])


def test_flickr_score_rejects_counts_out_of_range():
    with pytest.raises(ValueError, match="n_hits"):
        guards.FlickrScore(n_hits=9, n_captions=8, n_images=4)
    with pytest.raises(ValueError, match="n_captions"):
        guards.FlickrScore(n_hits=0, n_captions=0, n_images=4)


def _scores(imagenet_correct, flickr_hits):
    return guards.GuardScores(
        imagenet=guards.ImageNetScore(
            n_correct=imagenet_correct, n_images=50_000
        ),
        flickr=guards.FlickrScore(
            n_hits=flickr_hits, n_captions=5_000, n_images=1_000
        ),
    )


def test_verdict_records_every_number_threshold_and_holds():
    b0 = _scores(imagenet_correct=40_000, flickr_hits=4_000)
    arm = _scores(imagenet_correct=39_750, flickr_hits=3_960)

    verdict = guards.guard_verdict("B4a", b0, arm)

    assert verdict.as_dict() == {
        "arm": "B4a",
        "imagenet_b0": {
            "n_correct": 40_000,
            "n_images": 50_000,
            "top1": 80.0,
            "revision": parity.IMAGENET_REVISION,
            "template_rule": "openai-80",
        },
        "imagenet_arm": {
            "n_correct": 39_750,
            "n_images": 50_000,
            "top1": 79.5,
            "revision": parity.IMAGENET_REVISION,
            "template_rule": "openai-80",
        },
        "imagenet_drop": pytest.approx(0.5),
        "imagenet_max_drop": 1.0,
        "imagenet_holds": True,
        "flickr_b0": {
            "n_hits": 4_000,
            "n_captions": 5_000,
            "n_images": 1_000,
            "r1": 80.0,
            "revision": phase5_data.FLICKR_FILES[0].revision,
        },
        "flickr_arm": {
            "n_hits": 3_960,
            "n_captions": 5_000,
            "n_images": 1_000,
            "r1": 79.2,
            "revision": phase5_data.FLICKR_FILES[0].revision,
        },
        "flickr_drop": pytest.approx(0.8),
        "flickr_max_drop": 2.0,
        "flickr_holds": True,
        "holds": True,
    }
    assert list(verdict.as_dict()) == [
        "arm",
        "imagenet_b0",
        "imagenet_arm",
        "imagenet_drop",
        "imagenet_max_drop",
        "imagenet_holds",
        "flickr_b0",
        "flickr_arm",
        "flickr_drop",
        "flickr_max_drop",
        "flickr_holds",
        "holds",
    ]
    assert json.loads(json.dumps(verdict.as_dict())) == verdict.as_dict()


@pytest.mark.parametrize(
    ("guard", "change"),
    [
        ("ImageNet", {"imagenet": {"n_images": 49_999}}),
        ("ImageNet", {"imagenet": {"template_rule": "other"}}),
        ("Flickr30k", {"flickr": {"n_captions": 5_001}}),
        ("Flickr30k", {"flickr": {"revision": "0" * 40}}),
    ],
)
def test_verdict_rejects_scores_of_different_image_sets(guard, change):
    b0 = _scores(imagenet_correct=40_000, flickr_hits=4_000)
    arm = _scores(imagenet_correct=40_000, flickr_hits=4_000)
    arm = dataclasses.replace(
        arm,
        **{
            name: dataclasses.replace(getattr(arm, name), **fields)
            for name, fields in change.items()
        },
    )
    with pytest.raises(ValueError, match=f"{guard} scores of B0 and B4a"):
        guards.guard_verdict("B4a", b0, arm)


def test_imagenet_drop_of_exactly_one_point_holds():
    verdict = guards.guard_verdict(
        "B1", _scores(40_000, 4_000), _scores(39_500, 4_000)
    )

    assert verdict.imagenet_drop == pytest.approx(1.0)
    assert verdict.imagenet_holds
    assert verdict.holds


def test_imagenet_drop_just_above_one_point_fails():
    verdict = guards.guard_verdict(
        "B1", _scores(40_000, 4_000), _scores(39_499, 4_000)
    )

    assert verdict.imagenet_drop == pytest.approx(1.002)
    assert not verdict.imagenet_holds
    assert verdict.flickr_holds
    assert not verdict.holds


def test_flickr_drop_of_exactly_two_points_holds():
    verdict = guards.guard_verdict(
        "B2", _scores(40_000, 4_000), _scores(40_000, 3_900)
    )

    assert verdict.flickr_drop == pytest.approx(2.0)
    assert verdict.flickr_holds
    assert verdict.holds


def test_flickr_drop_just_above_two_points_fails():
    verdict = guards.guard_verdict(
        "B2", _scores(40_000, 4_000), _scores(40_000, 3_899)
    )

    assert verdict.flickr_drop == pytest.approx(2.02)
    assert not verdict.flickr_holds
    assert verdict.imagenet_holds
    assert not verdict.holds


def test_an_arm_that_improves_has_a_negative_drop_and_holds():
    verdict = guards.guard_verdict(
        "B3", _scores(40_000, 4_000), _scores(41_000, 4_100)
    )

    assert verdict.imagenet_drop == pytest.approx(-2.0)
    assert verdict.flickr_drop == pytest.approx(-2.0)
    assert verdict.holds


def test_verdict_refuses_scores_over_different_image_sets():
    b0 = _scores(40_000, 4_000)
    smaller = guards.GuardScores(
        imagenet=guards.ImageNetScore(n_correct=800, n_images=1_000),
        flickr=b0.flickr,
    )

    with pytest.raises(ValueError, match="ImageNet"):
        guards.guard_verdict("B1", b0, smaller)


@pytest.mark.network
def test_pinned_flickr_listing_has_1000_images_with_5_captions_each():
    archive, listing = (
        phase3_registry.fetch_pinned(pin) for pin in phase5_data.FLICKR_FILES
    )

    images = guards.read_flickr_listing(listing)

    assert len(images) == 1_000
    assert {len(image.captions) for image in images} == {5}
    with zipfile.ZipFile(archive) as opened:
        names = set(opened.namelist())
    assert all(
        phase5_data.FLICKR_PREFIX + image.filename in names for image in images
    )
