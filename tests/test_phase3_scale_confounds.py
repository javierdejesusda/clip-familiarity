"""Tests the R3 confound and R5 scale outputs of the Phase 3 pipeline."""

import dataclasses
import hashlib
import io
import json
import pathlib
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
from pyarrow import parquet
import pytest

from clipfam import captions
from clipfam import captions_wide
from clipfam import covariates
from clipfam import features
from clipfam import phase3_pipeline
from clipfam import phase3_registry as p3
from clipfam import phase3_scale_confounds
from clipfam import realbench
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import number
from clipfam.analysis import phase3_decision
from clipfam.analysis import scale_fixed

_IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
_DIM = 6
_NUMBER_WORDS = {captions.numeral(n, "word"): n for n in range(1, 101)}
_TOKENS = re.compile(r"[a-z]+(?:-[a-z]+)*|\d+")
_SMALL = phase3_pipeline.Settings(
    null_samples=20, bootstrap=40, kshot_draws=4, thinning_subsamples=4
)
_EXISTING_KEYS = (
    "seed",
    "settings",
    "logit_scale",
    "direction",
    "calibrations",
    "synthetic",
    "benchmarks",
    "pool_scan",
    "decision_inputs",
)


def _planted_items(
    score_from: str, seed: int = 0
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Three categories of 60 items; the score follows log N or clutter."""
    rng = np.random.default_rng(seed)
    size = 180
    count = rng.integers(1, 9, size=size)
    columns = {
        "det_count": count.astype(np.float64),
        "item_area": rng.uniform(0.01, 0.2, size=size),
        "n_objects": rng.integers(1, 30, size=size).astype(np.float64),
        "mean_gradient": rng.uniform(0.05, 0.3, size=size),
        "jpeg_bpp": rng.uniform(0.5, 3.0, size=size),
    }
    driver = (
        np.log(count) if score_from == "log_n" else columns["n_objects"] / 10
    )
    items = {
        "score": driver + rng.normal(scale=0.01, size=size),
        "count": count,
        "category": np.repeat(["dog", "car", "person"], 60),
        "image_ids": np.arange(size),
    }
    return items, columns


def test_confound_analyses_label_a_projection_that_follows_log_n() -> None:
    items, columns = _planted_items("log_n")

    result = phase3_scale_confounds.confound_analyses(
        **items,
        columns=columns,
        predictions={},
        transductive=(),
        n_resamples=50,
        seed=0,
    )

    dominance = result["dominance_ols"]
    assert dominance["regressors"][0] == "log_n"
    assert dominance["dominant_fraction"] == 1.0
    assert dominance["n_dominant"] is True
    assert dominance["n_resamples"] == 50
    assert dominance["n_items"] == 180
    assert dominance["coefficients"][0] > 0.9


def test_confound_analyses_do_not_label_a_projection_that_follows_clutter() -> (
    None
):
    items, columns = _planted_items("clutter")

    result = phase3_scale_confounds.confound_analyses(
        **items,
        columns=columns,
        predictions={},
        transductive=(),
        n_resamples=50,
        seed=0,
    )

    dominance = result["dominance_ols"]
    assert dominance["dominant_fraction"] == 0.0
    assert dominance["n_dominant"] is False


def test_n_dominant_needs_the_axis_min_fraction() -> None:
    assert phase3_scale_confounds.DOMINANT_FRACTION == number.AXIS_MIN_FRACTION
    assert phase3_scale_confounds.DOMINANT_FRACTION == 0.95


def test_confound_analyses_stratify_by_item_area_and_n_objects() -> None:
    items, columns = _planted_items("log_n")
    columns["det_count"][:6] = 0.0
    columns["item_area"][:6] = np.nan

    result = phase3_scale_confounds.confound_analyses(
        **items,
        columns=columns,
        predictions={},
        transductive=(),
        n_resamples=5,
        seed=0,
    )

    strata = result["strata"]
    assert set(strata) == {"item_area", "n_objects"}
    assert sum(s["n_items"] for s in strata["item_area"]) == 174
    assert sum(s["n_items"] for s in strata["n_objects"]) == 180
    for by_covariate in strata.values():
        assert [s["index"] for s in by_covariate] == [0, 1, 2]
        for stratum in by_covariate:
            assert stratum["result"]["rho"] > 0.9


def test_differing_counts_score_each_method_on_images_whose_counts_differ() -> (
    None
):
    image_ids = np.array([0, 0, 1, 1, 2])
    counts = np.array([2, 3, 4, 4, 5])
    predictions = {
        "B1": np.array([2, 2, 4, 4, 5]),
        "axiscount_nt_R3": np.array([[2, 3, 1, 1, 1], [3, 3, 1, 1, 1]]),
    }

    result = phase3_scale_confounds.differing_count_accuracy(
        image_ids, counts, predictions, transductive=()
    )

    assert result["n_images"] == 3
    assert result["n_multi_item"] == 2
    assert result["n_differing"] == 1
    assert result["share"] == pytest.approx(1 / 3)
    assert result["n_items"] == 2
    assert result["methods"]["B1"] == {"top1": 0.5, "mae": 0.5}
    assert result["methods"]["axiscount_nt_R3"] == {"top1": 0.75, "mae": 0.25}


def test_differing_counts_leave_accuracy_undefined_without_such_images() -> (
    None
):
    result = phase3_scale_confounds.differing_count_accuracy(
        np.array([0, 0, 1]),
        np.array([2, 2, 3]),
        {"B2": np.array([2, 2, 3])},
        transductive=(),
    )

    assert result["n_differing"] == 0
    assert result["n_items"] == 0
    assert result["methods"]["B2"] == {"top1": None, "mae": None}


def test_differing_count_accuracy_requires_the_transductive_names() -> None:
    with pytest.raises(TypeError, match="transductive"):
        phase3_scale_confounds.differing_count_accuracy(  # type: ignore[call-arg]
            np.array([0, 0]), np.array([2, 3]), {"B1": np.array([2, 3])}
        )


def test_confound_analyses_require_the_transductive_names() -> None:
    items, columns = _planted_items("log_n")

    with pytest.raises(TypeError, match="transductive"):
        phase3_scale_confounds.confound_analyses(  # type: ignore[call-arg]
            **items, columns=columns, predictions={}, n_resamples=5, seed=0
        )


def test_confound_analyses_carry_the_differing_counts() -> None:
    items, columns = _planted_items("log_n")
    items["image_ids"] = np.arange(180) // 2
    predictions = {"B1": items["count"]}

    result = phase3_scale_confounds.confound_analyses(
        **items,
        columns=columns,
        predictions=predictions,
        transductive=(),
        n_resamples=5,
        seed=0,
    )

    expected = phase3_scale_confounds.differing_count_accuracy(
        items["image_ids"], items["count"], predictions, transductive=()
    )
    assert result["differing_counts"] == expected
    assert result["differing_counts"]["methods"]["B1"]["top1"] == 1.0


def _wide_embeddings(wide: list[captions_wide.WideCaption]) -> np.ndarray:
    """Caption embeddings whose first coordinate is log2 N plus noise.

    A large constant second coordinate keeps the norm nearly fixed, so the
    first coordinate stays close to log2 N after normalization.
    """
    rng = np.random.default_rng(3)
    nouns = {noun: i for i, noun in enumerate(captions.OBJECT_NOUNS)}
    x = rng.normal(scale=0.01, size=(len(wide), _DIM))
    x[:, 1] += 100.0
    for row, caption in enumerate(wide):
        x[row, 0] += np.log2(caption.n)
        x[row, 2 + nouns[caption.noun] % (_DIM - 2)] += 0.5
    return x


def _numeral_tokens() -> dict[str, int]:
    return {
        captions.numeral(n, fmt): 1 + n % 3
        for n in captions_wide.WIDE_N_VALUES
        for fmt in captions.FORMATS
    }


def test_caption_scale_reads_numeral_token_counts_and_both_directions() -> None:
    wide = captions_wide.wide_count_captions()
    tokens = _numeral_tokens()

    result = phase3_scale_confounds.caption_scale(
        _wide_embeddings(wide), wide, tokens, n_resamples=30, seed=0
    )

    fixed, control = result["fixed"], result["full_range"]
    assert fixed["fit_max_n"] == scale_fixed.FIT_MAX_N
    assert control["fit_max_n"] == scale_fixed.CONTROL_FIT_MAX_N
    assert fixed["n_values"] == list(range(1, 101))
    for fmt in captions.FORMATS:
        token_column = [row[0] for row in fixed["covariates"][fmt]]
        assert token_column == [
            tokens[captions.numeral(n, fmt)] for n in range(1, 101)
        ]
        assert set(fixed["fits"][fmt]) == set(scale_fixed.RANGES)
        assert fixed["fits"][fmt]["1..100"]["form"] == scale_fixed.LOG
    json.dumps(result)


def test_caption_scale_rejects_a_numeral_without_a_token_count() -> None:
    wide = captions_wide.wide_count_captions()
    tokens = _numeral_tokens()
    tokens.pop("25")

    with pytest.raises(KeyError, match="25"):
        phase3_scale_confounds.caption_scale(
            _wide_embeddings(wide), wide, tokens, n_resamples=2, seed=0
        )


def _dot_arrays(seed: int) -> number.Images:
    rng = np.random.default_rng(seed)
    rows = [
        (n, shape, level)
        for n in (*range(1, 11), 13, 16, 20, 25, 32, 40, 50, 64, 80, 100)
        for shape in ("dot", "square")
        for level in range(3)
    ]
    n = np.array([row[0] for row in rows])
    x = rng.normal(scale=0.01, size=(len(rows), _DIM))
    x[:, 0] += np.log2(n)
    x[:, 1] += 1.0
    return number.Images(
        x=_arrays.unit_rows(x),
        n=n,
        shapes=np.array([row[1] for row in rows]),
        cells=np.array([f"sz{row[2]}-sp0" for row in rows]),
        log_size=np.array([float(row[2]) for row in rows]),
        log_spacing=rng.normal(size=len(rows)),
    )


def test_image_controls_read_every_stimulus_seed_on_the_text_direction() -> (
    None
):
    stimuli = {seed: _dot_arrays(seed) for seed in (0, 1, 2)}
    direction = np.eye(_DIM)[0]

    result = phase3_scale_confounds.image_controls(
        stimuli, direction, n_resamples=20, seed=0
    )

    assert set(result) == {"0", "1", "2"}
    for seed, images in stimuli.items():
        expected = scale_fixed.image_control(
            images.x,
            images.n,
            images.shapes,
            images.log_size,
            images.log_spacing,
            direction,
            n_resamples=20,
            level=phase3_decision.LEVEL,
            seed=0,
        ).to_dict()
        assert result[str(seed)] == expected
        assert set(result[str(seed)]["fits"]) == {"text", "image"}
    json.dumps(result)


def _sha(data: bytes) -> str:
    return p3.image_sha256(data)


def _mirror(
    path: pathlib.Path, rows: list[tuple[bytes, str, int, str]]
) -> pathlib.Path:
    parquet.write_table(
        pa.table(
            {
                "image_url": pa.array(["u"] * len(rows), pa.string()),
                "image_sha256": pa.array([row[1] for row in rows]),
                "count": pa.array([row[2] for row in rows], pa.int32()),
                "label": pa.array([row[3] for row in rows]),
                "image": pa.array(
                    [{"bytes": row[0], "path": None} for row in rows], _IMAGE
                ),
                "question": pa.array(["q"] * len(rows), pa.string()),
                "answer": pa.array(["a"] * len(rows), pa.string()),
            }
        ),
        path,
        row_group_size=2,
    )
    return path


def _png(count: int, shade: int) -> bytes:
    """A small PNG whose red channel encodes the count for the stub."""
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), (count * 20, shade, 0)).save(buffer, "PNG")
    return buffer.getvalue()


def _count_vector(count: int, salt: int) -> np.ndarray:
    """An embedding whose first coordinate grows with log2 of the count."""
    noise = np.random.default_rng(salt).normal(scale=0.05, size=_DIM)
    base = np.array([0.0, 1.0, 0.3, 0.0, 0.0, 0.0])
    base[0] = 0.4 * np.log2(max(count, 1))
    return base + noise


def _number_in(text: str) -> int:
    for token in _TOKENS.findall(text.lower()):
        if token.isdigit():
            return int(token)
        if token in _NUMBER_WORDS:
            return _NUMBER_WORDS[token]
    return 1


class _StubEncoder:
    """Embeds texts and images on a planted count axis, without a model."""

    def __init__(self) -> None:
        self.cache: dict[str, dict[str, np.ndarray]] = {}
        self.caption_calls: list[tuple[str, ...]] = []

    def captions(self, texts: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        self.caption_calls.append(texts)
        return self.embed_texts(texts), np.array([len(t) // 4 for t in texts])

    def stimuli(self, seed: int) -> number.Images:
        rows = [
            (n, shape, level)
            for n in (*range(1, 11), 12, 15)
            for shape in ("circle", "square")
            for level in range(3)
        ]
        x = np.stack(
            [
                _count_vector(n, seed * 1000 + index)
                for index, (n, _, _) in enumerate(rows)
            ]
        )
        return number.Images(
            x=_arrays.unit_rows(x),
            n=np.array([row[0] for row in rows]),
            shapes=np.array([row[1] for row in rows]),
            cells=np.array([f"sz{row[2]}-sp0" for row in rows]),
            log_size=np.array([float(row[2]) for row in rows]),
            log_spacing=np.zeros(len(rows)),
        )

    def cached(
        self, prefix: str, parts: tuple[object, ...], build: Any
    ) -> dict[str, np.ndarray]:
        key = f"{prefix}-{parts!r}"
        if key not in self.cache:
            self.cache[key] = build()
        return self.cache[key]

    def embed_texts(self, texts: Any) -> np.ndarray:
        return np.stack(
            [_count_vector(_number_in(t), i) for i, t in enumerate(texts)]
        )

    def embed_images(self, images: Any) -> np.ndarray:
        return np.stack(
            [
                _count_vector(image.getpixel((0, 0))[0] // 20, 500 + i)
                for i, image in enumerate(images)
            ]
        )

    def logit_scale(self) -> float:
        return 50.0


class _StubDetector:
    """Returns N boxes at score 0.9 and one at 0.15 for an image of N."""

    def detect(
        self,
        images: list[Image.Image],
        queries: list[str],
        *,
        batch_size: int = 8,
    ) -> list[covariates.RawDetections]:
        results = []
        for image in images:
            count = image.getpixel((0, 0))[0] // 20
            boxes = [[i * 1.5, 0.0, i * 1.5 + 1.0, 2.0] for i in range(count)]
            boxes.append([0.0, 6.0, 4.0, 10.0])
            results.append(
                covariates.RawDetections(
                    scores=np.array([0.9] * count + [0.15]),
                    boxes=np.array(boxes),
                    objectness_logits=np.full(count + 1, 5.0),
                    width=image.width,
                    height=image.height,
                )
            )
        return results


def _add_paiss_columns(path: pathlib.Path, rows: list[tuple[int, str]]) -> None:
    """Appends the CountBenchQA caption and count columns to a mirror shard.

    The countbench robustness block reads the Paiss caption `text` and the
    count `number`; every existing column keeps its rows and values.

    Args:
        path: The mirror shard, rewritten in place.
        rows: The (count, noun) of every shard row, in row order.
    """
    table = parquet.read_table(path)
    table = table.append_column(
        "text",
        pa.array(
            [
                f"A photo of {captions.number_word(count)} {noun}."
                for count, noun in rows
            ]
        ),
    ).append_column(
        "number", pa.array([count for count, _ in rows], pa.int64())
    )
    parquet.write_table(table, path, row_group_size=2)


def _bench(
    tmp_path: pathlib.Path,
    key: str,
    rows: list[tuple[int, str]],
    *,
    on_first_image: tuple[tuple[int, str], ...] = (),
) -> phase3_pipeline.Benchmark:
    """A PixMo-layout benchmark with one image per row.

    Args:
        tmp_path: Directory of the shard `<key>.parquet`.
        key: The benchmark key.
        rows: The (count, label) of every item, each on its own image.
        on_first_image: Extra (count, label) items asked about the image of
            the first row, as several TallyQA questions share one image.

    Returns:
        The scanned benchmark.
    """
    mirror_rows = []
    for index, (count, label) in enumerate(rows):
        data = _png(count, index)
        mirror_rows.append((data, _sha(data), count, label))
    for count, label in on_first_image:
        data = mirror_rows[0][0]
        mirror_rows.append((data, _sha(data), count, label))
    path = _mirror(tmp_path / f"{key}.parquet", mirror_rows)
    if key == "countbench":
        _add_paiss_columns(path, rows)
    scan = dataclasses.replace(
        realbench.scan_pixmo([path], "pixmo-test"),
        benchmark=key,
        items=tuple(
            dataclasses.replace(item, benchmark=key)
            for item in realbench.scan_pixmo([path], "pixmo-test").items
        ),
    )
    return phase3_pipeline.Benchmark(key, (path,), scan, {})


def _rows(labels: tuple[str, ...], per_count: int) -> list[tuple[int, str]]:
    return [
        (count, label)
        for label in labels
        for count in range(2, 11)
        for _ in range(per_count)
    ]


@pytest.fixture
def phase3_inputs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Four tiny benchmarks in the PixMo layout and their covariates."""
    table = {"dogs": "dog", "cars": "car"}
    monkeypatch.setattr(
        features,
        "_load_wordnet",
        lambda data_dir: SimpleNamespace(
            morphy=lambda token, pos: table.get(token)
        ),
    )
    reader = realbench.iter_images
    monkeypatch.setattr(
        realbench,
        "iter_images",
        lambda paths, key, wanted=None: reader(
            paths, "pixmo-test", wanted=wanted
        ),
    )
    benchmarks = {
        "countbench": _bench(tmp_path, "countbench", _rows(("dogs",), 3)),
        "pixmo-test": _bench(
            tmp_path, "pixmo-test", _rows(("dogs", "people"), 3)
        ),
        "pixmo-val": _bench(tmp_path, "pixmo-val", _rows(("dogs",), 5)),
        "tallyqa-simple": _bench(
            tmp_path, "tallyqa-simple", _rows(("cars", "people"), 3)
        ),
    }
    found = {
        key: json.loads(
            json.dumps(
                report._json_value(
                    phase3_pipeline.compute_covariates(
                        benchmarks[key], _StubDetector(), batch_size=8
                    )
                )
            )
        )
        for key in phase3_pipeline.COVARIATE_BENCHMARKS
    }
    return SimpleNamespace(benchmarks=benchmarks, covariates=found)


def _leaves(value: object, path: str = "") -> list[tuple[str, object]]:
    if isinstance(value, dict):
        return [
            leaf
            for key in sorted(value)
            for leaf in _leaves(value[key], f"{path}/{key}")
        ]
    if isinstance(value, list):
        return [
            leaf
            for index, item in enumerate(value)
            for leaf in _leaves(item, f"{path}/{index}")
        ]
    return [(path, value)]


def _fingerprint(result: dict[str, object]) -> dict[str, object]:
    """Exact structure and non-float values; float sums for a tolerance."""
    existing = report._json_value({key: result[key] for key in _EXISTING_KEYS})
    leaves = _leaves(existing)
    exact = [
        (path, None if isinstance(value, float) else value)
        for path, value in leaves
    ]
    floats = [
        (index, value)
        for index, (_, value) in enumerate(leaves)
        if isinstance(value, float)
    ]
    return {
        "exact_sha256": hashlib.sha256(
            json.dumps(exact).encode("utf-8")
        ).hexdigest(),
        "n_leaves": len(leaves),
        "n_floats": len(floats),
        "float_sum": sum(value for _, value in floats),
        "float_abs_sum": sum(abs(value) for _, value in floats),
        "float_weighted_sum": sum(
            (index % 97 + 1) * value for index, value in floats
        ),
    }


_BASE_FINGERPRINT: dict[str, object] = {
    "exact_sha256": (
        "36f78cd251c44e6e7c3c5347827759478495ffec99fd90449c69c1e7ae1b5a0c"
    ),
    "n_leaves": 704,
    "n_floats": 465,
    "float_sum": 346.72444687283115,
    "float_abs_sum": 417.8602835863375,
    "float_weighted_sum": 18908.402321726797,
}
"""The fingerprint of the existing keys on main 2091b00, before U8c."""


def test_measure_model_adds_confounds_and_scale_beside_unchanged_keys(
    phase3_inputs: SimpleNamespace,
) -> None:
    encoder = _StubEncoder()

    result = phase3_pipeline.measure_model(
        encoder,
        phase3_inputs.benchmarks,
        phase3_inputs.covariates,
        seed=0,
        settings=_SMALL,
    )

    assert set(result) == {
        *_EXISTING_KEYS,
        "methods",
        "transductive",
        "countbench_robustness",
        "confounds",
        "scale",
    }
    fingerprint = _fingerprint(result)
    expected = dict(_BASE_FINGERPRINT)
    for key in ("float_sum", "float_abs_sum", "float_weighted_sum"):
        expected[key] = pytest.approx(expected[key], rel=1e-9)
    assert fingerprint == expected

    confounds = result["confounds"]
    assert set(confounds) == set(phase3_pipeline.EVAL_BENCHMARKS)
    for key, block in confounds.items():
        assert set(block) == {
            "dominance_ols",
            "strata",
            "differing_counts",
            "noun_overlap",
        }
        assert block["dominance_ols"]["n_resamples"] == _SMALL.null_samples
        n_items = result["benchmarks"][key]["n_items"]
        # The stub detector finds N boxes, so every item enters the fit.
        assert block["dominance_ols"]["n_items"] == n_items
        assert set(block["strata"]) == {"item_area", "n_objects"}
        methods = block["differing_counts"]["methods"]
        assert set(methods) == (
            _NON_TRANSDUCTIVE_METHODS | _TRANSDUCTIVE_METHODS
        )
        overlap = block["noun_overlap"]
        assert set(overlap) == {"object_noun", "other"}
        assert (
            overlap["object_noun"]["n_items"] + overlap["other"]["n_items"]
            <= n_items
        )
    assert confounds["countbench"]["noun_overlap"]["object_noun"][
        "categories"
    ] == ("dogs",)
    assert confounds["tallyqa-simple"]["noun_overlap"]["object_noun"][
        "categories"
    ] == ("cars",)
    assert confounds["tallyqa-simple"]["noun_overlap"]["other"][
        "categories"
    ] == ("people",)

    scale = result["scale"]
    assert set(scale) == {"fixed", "full_range", "image"}
    assert set(scale["image"]) == {"0", "1", "2"}
    numerals = tuple(
        dict.fromkeys(c.numeral for c in captions_wide.wide_count_captions())
    )
    assert ("a", *numerals, *(f"a {n}" for n in numerals)) in (
        encoder.caption_calls
    )
    wide = captions_wide.wide_count_captions()

    def mean_tokens(numeral: str) -> float:
        counts = [
            len(numeral) // 4
            if caption.text.startswith(numeral)
            else len(f"a {numeral}") // 4 - len("a") // 4
            for caption in wide
            if caption.numeral == numeral
        ]
        return sum(counts) / len(counts)

    for fmt in captions.FORMATS:
        assert [row[0] for row in scale["fixed"]["covariates"][fmt]] == [
            pytest.approx(mean_tokens(captions.numeral(n, fmt)))
            for n in range(1, 101)
        ]
    image_seed_1 = scale["image"]["1"]["fits"]["text"]["1..100"]
    assert image_seed_1["n_values"] == (*range(1, 11), 12, 15)
    json.dumps(report._json_value(result))


_NON_TRANSDUCTIVE_METHODS = {
    "B1",
    "B2",
    "B4",
    *(f"axiscount_nt_{rung}" for rung in phase3_decision.RUNGS),
    *(f"axis_only_{rung}" for rung in phase3_decision.RUNGS),
    "kshot_probe_4",
    "kshot_probe_all",
    "logistic_probe",
}
_TRANSDUCTIVE_METHODS = {
    "axiscount_transductive",
    "zs_prior_matched",
    "zs_column_z",
}


def test_measure_model_scores_every_method_on_images_with_differing_counts(
    phase3_inputs: SimpleNamespace, tmp_path: pathlib.Path
) -> None:
    # The first image shows two cars; a second question on it asks for ten
    # people, so its two items differ in count.
    shared = tmp_path / "shared"
    shared.mkdir()
    tally = _bench(
        shared,
        "tallyqa-simple",
        _rows(("cars", "people"), 3),
        on_first_image=((10, "people"),),
    )
    benchmarks = {**phase3_inputs.benchmarks, "tallyqa-simple": tally}
    found = {
        **phase3_inputs.covariates,
        "tallyqa-simple": json.loads(
            json.dumps(
                report._json_value(
                    phase3_pipeline.compute_covariates(
                        tally, _StubDetector(), batch_size=8
                    )
                )
            )
        ),
    }

    result = phase3_pipeline.measure_model(
        _StubEncoder(), benchmarks, found, seed=0, settings=_SMALL
    )

    block = result["confounds"]["tallyqa-simple"]["differing_counts"]
    assert block["n_differing"] == 1
    assert block["n_items"] == 2
    methods = block["methods"]
    assert set(methods) == _NON_TRANSDUCTIVE_METHODS | _TRANSDUCTIVE_METHODS
    # One value per image: every image-only method predicts the image's two
    # for both items, so it misses the ten people by eight.
    for rung in phase3_decision.RUNGS:
        assert methods[f"axis_only_{rung}"] == {"top1": 0.5, "mae": 4.0}
    assert methods["logistic_probe"] == {"top1": 0.5, "mae": 4.0}
    for name in _TRANSDUCTIVE_METHODS:
        assert methods[name]["transductive"] is True
    for name in _NON_TRANSDUCTIVE_METHODS:
        assert set(methods[name]) == {"top1", "mae"}
