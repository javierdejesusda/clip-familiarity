import inspect
import io
import json
import math
import re

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clipfam import embed
from clipfam import phase5_parity as parity


def _png(label):
    image = Image.new("RGB", (2, 2), (label % 256, label // 256, 7))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _label_of(image):
    red, green, _ = image.getpixel((0, 0))
    return red + 256 * green


def _write_shard(path, labels, row_group_size=2, image=None):
    images = [
        {"bytes": _png(label) if image is None else image, "path": f"{i}.png"}
        for i, label in enumerate(labels)
    ]
    table = pa.table(
        {
            "image": pa.array(
                images,
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "label": pa.array(labels, type=pa.int64()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=row_group_size)


class _Opener:
    def __init__(self, root):
        self.root = root
        self.opened = []

    def __call__(self, filename):
        self.opened.append(filename)
        return (self.root / filename).open("rb")


def _shards(tmp_path, *labels_per_file):
    files = tuple(f"data/val-{i}.parquet" for i in range(len(labels_per_file)))
    for name, labels in zip(files, labels_per_file, strict=True):
        _write_shard(tmp_path / name, labels)
    return files, _Opener(tmp_path)


def _round_robin(per_class, n_classes=1_000):
    return np.tile(np.arange(n_classes), per_class)


def test_source_is_the_pinned_imagenet_1k_validation_split():
    assert parity.IMAGENET_REPO == "ILSVRC/imagenet-1k"
    assert re.fullmatch(r"[0-9a-f]{40}", parity.IMAGENET_REVISION)
    assert (
        tuple(f"data/validation-{i:05d}-of-00014.parquet" for i in range(14))
        == parity.VALIDATION_FILES
    )
    assert parity.VALIDATION_ROWS == 50_000
    assert parity.IMAGENET_CLASSES == 1_000
    assert parity.PER_CLASS == {1_000: 1, 10_000: 10}


def test_module_has_no_imagenet_v2_source():
    source = inspect.getsource(parity).lower()
    assert not re.search(r"imagenet[\W_]*v2", source)
    assert "matched-frequency" not in source
    assert parity.IMAGENET_REPO.lower() == "ilsvrc/imagenet-1k"
    assert all(
        name.startswith("data/validation-") for name in parity.VALIDATION_FILES
    )


def test_read_labels_follows_file_order_then_row_order(tmp_path):
    files, opener = _shards(tmp_path, [5, 3, 9], [1, 1], [0, 4, 2, 8, 6])

    labels = parity.read_labels(opener, files)

    np.testing.assert_array_equal(labels, [5, 3, 9, 1, 1, 0, 4, 2, 8, 6])
    assert labels.dtype == np.int64
    assert opener.opened == list(files)


def test_iter_validation_yields_index_label_and_bytes_in_order(tmp_path):
    files, opener = _shards(tmp_path, [5, 3, 9], [1, 1])

    rows = list(parity.iter_validation(open_shard=opener, files=files))

    assert [(row.row_index, row.label) for row in rows] == [
        (0, 5),
        (1, 3),
        (2, 9),
        (3, 1),
        (4, 1),
    ]
    assert [row.image for row in rows] == [_png(i) for i in (5, 3, 9, 1, 1)]
    assert all(isinstance(row.row_index, int) for row in rows)
    assert all(isinstance(row.label, int) for row in rows)


def test_iter_validation_keeps_only_requested_rows(tmp_path):
    files, opener = _shards(tmp_path, [5, 3, 9, 7, 2], [1, 4], [0, 6])

    rows = list(
        parity.iter_validation([1, 4, 6], open_shard=opener, files=files)
    )

    assert [(row.row_index, row.label) for row in rows] == [
        (1, 3),
        (4, 2),
        (6, 4),
    ]
    assert [row.image for row in rows] == [_png(3), _png(2), _png(4)]


def test_iter_validation_stops_after_the_last_requested_row(tmp_path):
    files, opener = _shards(tmp_path, [5, 3], [1, 4], [0, 6])

    rows = list(parity.iter_validation([0, 2], open_shard=opener, files=files))

    assert [row.row_index for row in rows] == [0, 2]
    assert opener.opened == list(files[:2])


@pytest.mark.parametrize("indices", [[2, 1], [1, 1], [-1, 2]])
def test_iter_validation_rejects_unordered_or_negative_indices(
    tmp_path, indices
):
    files, opener = _shards(tmp_path, [5, 3, 9])

    with pytest.raises(ValueError, match="strictly increasing"):
        list(parity.iter_validation(indices, open_shard=opener, files=files))


def test_iter_validation_rejects_indices_past_the_split(tmp_path):
    files, opener = _shards(tmp_path, [5, 3, 9])

    with pytest.raises(IndexError, match="3 rows"):
        list(parity.iter_validation([1, 3], open_shard=opener, files=files))


def test_iter_validation_rejects_rows_without_image_bytes(tmp_path):
    name = "data/val-0.parquet"
    table = pa.table(
        {
            "image": pa.array(
                [{"bytes": None, "path": "a.JPEG"}],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "label": pa.array([0], type=pa.int64()),
        }
    )
    (tmp_path / "data").mkdir()
    pq.write_table(table, tmp_path / name)

    with pytest.raises(ValueError, match="row 0 has no image bytes"):
        list(
            parity.iter_validation(open_shard=_Opener(tmp_path), files=(name,))
        )


def test_parity_subset_takes_the_first_rows_of_each_class():
    labels = np.concatenate([_round_robin(12)[::-1], [3, 3]])

    subset = parity.parity_subset(labels, 10)

    assert subset.shape == (10_000,)
    assert np.all(np.diff(subset) > 0)
    counts = np.bincount(labels[subset], minlength=1_000)
    assert np.all(counts == 10)
    for label in (0, 3, 999):
        rows = np.flatnonzero(labels == label)
        np.testing.assert_array_equal(
            subset[labels[subset] == label], rows[:10]
        )


def test_parity_subset_with_one_per_class_is_each_first_occurrence():
    labels = np.array([2, 0, 2, 1, *range(3, 1_000), 0, 1])

    subset = parity.parity_subset(labels, 1)

    assert subset.dtype == np.intp
    np.testing.assert_array_equal(subset, [0, 1, *range(3, 1_001)])
    assert sorted(labels[subset].tolist()) == list(range(1_000))


def test_parity_subset_requires_every_class():
    labels = _round_robin(2)
    labels = labels[labels != 417]

    with pytest.raises(ValueError, match="class 417 has 0 rows, needs 1"):
        parity.parity_subset(labels, 1)


def test_parity_subset_requires_enough_rows_per_class():
    labels = np.concatenate([_round_robin(9), np.arange(999)])

    with pytest.raises(ValueError, match="class 999 has 9 rows, needs 10"):
        parity.parity_subset(labels, 10)


@pytest.mark.parametrize("bad", [-1, 1_000])
def test_parity_subset_rejects_labels_outside_the_classes(bad):
    labels = np.append(_round_robin(1), bad)

    with pytest.raises(ValueError, match=r"labels outside 0\.\.999"):
        parity.parity_subset(labels, 1)


def test_parity_subset_rejects_nonpositive_per_class():
    with pytest.raises(ValueError, match="per_class must be positive"):
        parity.parity_subset(_round_robin(1), 0)


def test_choose_templates_prefers_the_recorded_set():
    choice = parity.choose_templates(["a {}.", "the {}."], ["card {}."])

    assert choice.templates == ("a {}.", "the {}.")
    assert choice.rule is parity.TemplateRule.RECORDED
    assert choice.rule == "recorded"


def test_choose_templates_falls_back_to_the_card():
    choice = parity.choose_templates(None, ["card {}."])

    assert choice.templates == ("card {}.",)
    assert choice.rule is parity.TemplateRule.CARD
    assert choice.rule == "card"


def test_choose_templates_defaults_to_open_clips_openai_templates():
    choice = parity.choose_templates(None, None)

    assert choice.templates == tuple(embed.ENSEMBLE_TEMPLATES)
    assert len(choice.templates) == 80
    assert choice.rule is parity.TemplateRule.OPENAI
    assert choice.rule == "openai-80"


@pytest.mark.parametrize(
    ("recorded", "card", "message"),
    [
        ([], None, "recorded template set is empty"),
        (None, [], "card template set is empty"),
        (["a photo."], None, "template 'a photo.' has 0 '{}'"),
        (None, ["x {} {}"], "template 'x {} {}' has 2 '{}'"),
    ],
)
def test_choose_templates_rejects_unusable_sets(recorded, card, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        parity.choose_templates(recorded, card)


def test_class_names_reuse_open_clips_imagenet_names():
    from open_clip import zero_shot_metadata

    assert parity.CLASS_NAMES is zero_shot_metadata.IMAGENET_CLASSNAMES
    assert len(parity.CLASS_NAMES) == 1_000


class _StubEncoder:
    """Scores image label k as class k, except for listed mistakes."""

    def __init__(self, n_classes, n_templates, mistakes=()):
        self.n_classes = n_classes
        self.n_templates = n_templates
        self.mistakes = set(mistakes)
        self.texts = []
        self.image_count = 0

    def embed_texts(self, texts):
        self.texts.extend(texts)
        rows = []
        for k, _ in enumerate(texts):
            row = np.zeros(self.n_classes + self.n_templates)
            row[k // self.n_templates] = 3.0
            row[self.n_classes + k % self.n_templates] = 1.0 + k % 3
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)

    def embed_images(self, images):
        rows = []
        for image in images:
            self.image_count += 1
            label = _label_of(image)
            if label in self.mistakes:
                label = (label + 1) % self.n_classes
            row = np.zeros(self.n_classes + self.n_templates)
            row[label] = 5.0 + label
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)

    def logit_scale(self):
        return 100.0


def test_classifier_weights_are_the_normalized_mean_of_unit_prompts():
    encoder = _StubEncoder(n_classes=2, n_templates=2)

    weights = parity.classifier_weights(
        encoder, ("a {}.", lambda name: f"the {name}!"), ("cat", "dog")
    )

    assert encoder.texts == ["a cat.", "the cat!", "a dog.", "the dog!"]
    raw = _StubEncoder(2, 2).embed_texts(encoder.texts).astype(np.float64)
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    mean = unit.reshape(2, 2, -1).mean(axis=1)
    expected = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(np.linalg.norm(weights, axis=1), 1.0)


def test_classifier_weights_use_open_clip_class_names_by_default():
    encoder = _StubEncoder(n_classes=1_000, n_templates=1)

    weights = parity.classifier_weights(encoder, ("{}",))

    assert encoder.texts == list(parity.CLASS_NAMES)
    assert weights.shape == (1_000, 1_001)


def test_count_correct_takes_the_argmax_over_cosine():
    weights = np.array([[1.0, 0.0], [0.0, 0.5]])
    images = np.array([[10.0, 1.0], [0.1, 0.2], [3.0, 2.0], [0.45, 0.55]])

    correct = parity.count_correct(images, np.array([0, 1, 1, 1]), weights)

    assert correct == 3


def test_count_correct_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="2 image rows and 3 labels"):
        parity.count_correct(np.ones((2, 2)), np.zeros(3), np.eye(2))


@pytest.mark.parametrize(
    ("published", "n_images", "expected"),
    [
        (75.0, 10_000, 1.5),
        (99.0, 10_000, 1.5),
        (90.0, 1_000, 3.0),
        (5.0, 1_000, 3.0),
        (50.0, 1_000, 2.4 * 100 * math.sqrt(0.25 / 1_000)),
        (80.0, 1_000, 2.4 * 100 * math.sqrt(0.8 * 0.2 / 1_000)),
    ],
)
def test_tolerance_per_subset(published, n_images, expected):
    assert parity.tolerance(published, n_images) == pytest.approx(expected)


def test_tolerance_at_80_percent_is_the_larger_standard_error_term():
    standard_errors = 2.4 * 100 * math.sqrt(0.8 * 0.2 / 1_000)

    assert standard_errors == pytest.approx(3.0358, abs=1e-4)
    assert parity.tolerance(80.0, 1_000) == pytest.approx(standard_errors)
    assert parity.tolerance(80.0, 1_000) > 3.0


def test_tolerance_switches_where_both_terms_are_three_points():
    crossing = 100 * (0.5 + math.sqrt(0.25 - (3 / 240) ** 2 * 1_000))

    assert crossing == pytest.approx(80.619, abs=1e-3)
    assert parity.tolerance(crossing, 1_000) == pytest.approx(3.0)
    assert parity.tolerance(crossing - 0.01, 1_000) > 3.0
    assert parity.tolerance(crossing + 0.01, 1_000) == 3.0


@pytest.mark.parametrize("n_images", [0, 999, 5_000, 50_000])
def test_tolerance_accepts_only_the_two_subset_sizes(n_images):
    with pytest.raises(ValueError, match="1000 or 10000"):
        parity.tolerance(75.0, n_images)


@pytest.mark.parametrize("published", [-0.1, 100.1, math.nan])
def test_tolerance_rejects_published_outside_percent_range(published):
    with pytest.raises(ValueError, match="published top-1"):
        parity.tolerance(published, 1_000)


@pytest.mark.parametrize(
    ("measured", "published", "n_images", "passed"),
    [
        (76.5, 75.0, 10_000, True),
        (73.5, 75.0, 10_000, True),
        (76.51, 75.0, 10_000, False),
        (62.9, 64.4, 10_000, True),
        (87.0, 90.0, 1_000, True),
        (86.9, 90.0, 1_000, False),
        (76.97, 80.0, 1_000, True),
        (76.96, 80.0, 1_000, False),
        (83.03, 80.0, 1_000, True),
    ],
)
def test_parity_passes_at_and_past_the_boundary(
    measured, published, n_images, passed
):
    assert parity.parity_passes(measured, published, n_images) is passed


def test_parity_passes_validates_the_subset_size():
    with pytest.raises(ValueError, match="1000 or 10000"):
        parity.parity_passes(75.0, 75.0, 2_000)


def _rows(labels):
    return [
        parity.ValidationRow(row_index=10 * i, label=label, image=_png(label))
        for i, label in enumerate(labels)
    ]


def test_check_parity_scores_the_rows_and_records_the_result():
    labels = list(range(1_000))
    encoder = _StubEncoder(1_000, 1, mistakes=range(0, 1_000, 25))
    choice = parity.TemplateChoice(("{}",), parity.TemplateRule.CARD)

    result = parity.check_parity(
        encoder, "enc-a", _rows(labels), published=97.0, templates=choice
    )

    assert encoder.image_count == 1_000
    assert result == parity.ParityResult(
        encoder="enc-a",
        subset_size=1_000,
        measured_top1=96.0,
        published_top1=97.0,
        template_rule=parity.TemplateRule.CARD,
        passed=True,
        n_correct=960,
        n_images=1_000,
        imagenet_revision=parity.IMAGENET_REVISION,
    )


def test_check_parity_fails_outside_the_tolerance():
    encoder = _StubEncoder(1_000, 1, mistakes=range(0, 1_000, 10))
    choice = parity.TemplateChoice(("{}",), parity.TemplateRule.RECORDED)

    result = parity.check_parity(
        encoder, "enc-b", _rows(range(1_000)), published=95.0, templates=choice
    )

    assert result.n_correct == 900
    assert result.measured_top1 == 90.0
    assert result.passed is False


def test_check_parity_rejects_a_row_count_off_the_subset_sizes():
    encoder = _StubEncoder(1_000, 1)
    choice = parity.TemplateChoice(("{}",), parity.TemplateRule.CARD)

    with pytest.raises(ValueError, match="999 images, expected 1000 or 10000"):
        parity.check_parity(
            encoder, "enc", _rows(range(999)), published=90.0, templates=choice
        )


def test_parity_result_as_dict_is_json_ready():
    result = parity.ParityResult(
        encoder="enc-a",
        subset_size=10_000,
        measured_top1=81.25,
        published_top1=82.0,
        template_rule=parity.TemplateRule.OPENAI,
        passed=True,
        n_correct=8_125,
        n_images=10_000,
        imagenet_revision=parity.IMAGENET_REVISION,
    )

    record = result.as_dict()

    assert record == {
        "encoder": "enc-a",
        "subset_size": 10_000,
        "measured_top1": 81.25,
        "published_top1": 82.0,
        "template_rule": "openai-80",
        "passed": True,
        "n_correct": 8_125,
        "n_images": 10_000,
        "imagenet_revision": parity.IMAGENET_REVISION,
    }
    assert type(record["template_rule"]) is str
    assert json.loads(json.dumps(record)) == record


def test_subset_rows_stream_the_subset_from_shards(tmp_path):
    first = [2, 0, 2, 1, 0]
    files, opener = _shards(tmp_path, first, [1, 2])
    labels = parity.read_labels(opener, files)

    rows = list(
        parity.iter_validation(
            parity.parity_subset(labels, 1, n_classes=3),
            open_shard=opener,
            files=files,
        )
    )

    assert [(row.row_index, row.label) for row in rows] == [
        (0, 2),
        (1, 0),
        (3, 1),
    ]


@pytest.mark.network
def test_pinned_validation_split_on_the_hub():
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(
        parity.IMAGENET_REPO,
        repo_type="dataset",
        revision=parity.IMAGENET_REVISION,
    )
    assert (
        tuple(sorted(f for f in files if f.startswith("data/validation-")))
        == parity.VALIDATION_FILES
    )

    labels = parity.read_labels()

    assert labels.shape == (parity.VALIDATION_ROWS,)
    assert np.all(np.bincount(labels, minlength=1_000) == 50)
    assert parity.parity_subset(labels, 10).shape == (10_000,)
