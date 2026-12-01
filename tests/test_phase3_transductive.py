"""Tests the transductive tier and the CountBenchQA re-evaluation of Phase 3."""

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
from clipfam import cli
from clipfam import countbench as countbench_data
from clipfam import covariates
from clipfam import features
from clipfam import phase3_pipeline
from clipfam import phase3_registry as p3
from clipfam import phase3_transductive as pt
from clipfam import realbench
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import countbench
from clipfam.analysis import number

_TWO_TO_TEN = np.arange(2, 11)
_ONE_TO_TEN = np.arange(1, 11)


def _balanced(counts: np.ndarray, per_count: int) -> np.ndarray:
    return np.repeat(counts, per_count)


def _skewed(counts: np.ndarray, sizes: list[int]) -> np.ndarray:
    return np.repeat(counts, sizes)


def test_prior_masks_use_the_four_shift_priors_on_two_to_ten() -> None:
    n = _skewed(_TWO_TO_TEN, [9, 8, 7, 6, 5, 6, 7, 8, 9])

    masks = pt.prior_masks(
        n, _TWO_TO_TEN, own_distribution=None, n_subsamples=6, seed=3
    )

    assert list(masks) == ["uniform", "small_heavy", "large_heavy", "tally"]
    for name, prior in axiscount.shift_priors().items():
        expected = axiscount.thinning_masks(
            n, prior, _TWO_TO_TEN, n_subsamples=6, seed=3
        )
        np.testing.assert_array_equal(masks[name], expected)
        assert masks[name].shape == (6, len(n))


def test_prior_masks_keep_every_item_under_the_sample_own_prior() -> None:
    n = _balanced(_TWO_TO_TEN, 4)

    masks = pt.prior_masks(
        n, _TWO_TO_TEN, own_distribution=None, n_subsamples=5, seed=0
    )

    assert masks["uniform"].all()


def test_prior_masks_follow_a9_on_a_benchmark_with_its_own_distribution() -> (
    None
):
    n = _skewed(_ONE_TO_TEN, [40, 20, 9, 5, 3, 3, 2, 2, 2, 2])

    masks = pt.prior_masks(
        n, _ONE_TO_TEN, own_distribution="tally", n_subsamples=7, seed=1
    )

    assert list(masks) == ["uniform", "tally"]
    assert masks["tally"].shape == (1, len(n))
    assert masks["tally"].all()
    np.testing.assert_array_equal(
        masks["uniform"],
        axiscount.thinning_masks(
            n, np.ones(10), _ONE_TO_TEN, n_subsamples=7, seed=1
        ),
    )


def test_prior_masks_refuse_shift_priors_off_two_to_ten() -> None:
    with pytest.raises(ValueError, match=r"2\.\.10"):
        pt.prior_masks(
            _balanced(_ONE_TO_TEN, 3),
            _ONE_TO_TEN,
            own_distribution=None,
            n_subsamples=2,
            seed=0,
        )


def _planted(per_count: int, counts: np.ndarray = _TWO_TO_TEN) -> dict:
    """A perfect axis (p = log2 N) and uninformative zero-shot scores."""
    n = _balanced(counts, per_count)
    return {
        "base_scores": np.zeros((len(n), len(counts))),
        "projections": np.log2(n.astype(float)),
        "n": n,
        "counts": counts,
        "image_ids": np.arange(len(n)),
        "logit_scale": 50.0,
    }


def _block(planted: dict, own: str | None = None) -> dict:
    block, _ = pt.transductive_block(
        **planted,
        own_distribution=own,
        n_subsamples=8,
        n_resamples=200,
        seed=0,
    )
    return block


def test_transductive_block_labels_every_method_as_transductive() -> None:
    block = _block(_planted(6))

    assert block["label"] == "transductive"
    assert set(block["methods"]) == set(axiscount.TRANSDUCTIVE_METHODS)
    for entry in block["methods"].values():
        assert entry["transductive"] is True
    assert block["n_subsamples"] == 8
    assert block["n_resamples"] == 200


def test_a_perfect_axis_gives_t1_mae_zero_on_the_full_and_uniform_samples() -> (
    None
):
    block = _block(_planted(6))

    full = block["methods"]["axiscount_transductive"]["metrics"]
    assert full["mae"] == 0.0
    assert full["top1"] == 1.0
    uniform = block["priors"]["uniform"]
    assert uniform["kept_fraction"] == 1.0
    assert uniform["metrics"]["axiscount_transductive"]["mae"] == 0.0
    assert uniform["metrics"]["axiscount_transductive"]["n_subsamples"] == 8


def test_t2_t3_and_b2_are_scored_on_the_same_masks_as_t1() -> None:
    planted = _planted(6)
    block = _block(planted)
    masks = pt.prior_masks(
        planted["n"], _TWO_TO_TEN, own_distribution=None, n_subsamples=8, seed=0
    )

    for name in ("uniform", "small_heavy", "large_heavy", "tally"):
        metrics = block["priors"][name]["metrics"]
        assert set(metrics) == {
            "axiscount_transductive",
            "zs_prior_matched",
            "zs_column_z",
            "zs_ensemble",
        }
        b2 = axiscount.thinned_metrics(
            lambda idx: np.full(len(idx), 2), planted["n"], masks[name]
        )
        assert metrics["zs_ensemble"] == dataclasses.asdict(b2)


def test_paired_intervals_compare_t1_with_t2_and_b2_on_each_prior() -> None:
    planted = _planted(6)
    block = _block(planted)
    masks = pt.prior_masks(
        planted["n"], _TWO_TO_TEN, own_distribution=None, n_subsamples=8, seed=0
    )

    def t1(idx: np.ndarray) -> np.ndarray:
        scores = axiscount.axiscount_transductive_scores(
            planted["base_scores"][idx],
            planted["projections"][idx],
            _TWO_TO_TEN,
        )
        return axiscount.predict(scores, _TWO_TO_TEN)

    expected = axiscount.thinned_paired_bootstrap(
        t1,
        lambda idx: np.full(len(idx), 2),
        planted["n"],
        planted["image_ids"],
        masks["small_heavy"],
        metric="mae",
        n_resamples=200,
        level=0.95,
        seed=0,
    )
    differences = block["priors"]["small_heavy"]["mae_diff"]
    assert set(differences) == {"t1_minus_t2", "t1_minus_b2"}
    assert differences["t1_minus_b2"] == dataclasses.asdict(expected)


def test_s2_flags_on_a_planted_axis_with_uninformative_text() -> None:
    block = _block(_planted(12))

    uniform = block["priors"]["uniform"]["mae_diff"]["t1_minus_t2"]
    assert uniform["upper"] < 0.0
    assert block["s2"]["survives_matched"] is True
    small = block["priors"]["small_heavy"]["metrics"]
    assert small["axiscount_transductive"]["mae"] > small["zs_ensemble"]["mae"]
    assert block["s2"]["prior_dependent"] is True


def test_s2_prior_dependent_reads_only_tally_on_its_own_distribution() -> None:
    planted = _planted(5, _ONE_TO_TEN)

    block = _block(planted, own="tally")

    assert list(block["priors"]) == ["uniform", "tally"]
    tally = block["priors"]["tally"]
    assert tally["thinned"] is False
    assert tally["metrics"]["axiscount_transductive"]["n_subsamples"] == 1
    expected = axiscount.transductive_comparison(
        axiscount.PairedInterval(
            **block["priors"]["uniform"]["mae_diff"]["t1_minus_t2"]
        ),
        {
            name: axiscount.ThinnedMetrics(
                **block["priors"][name]["metrics"]["axiscount_transductive"]
            )
            for name in block["priors"]
        },
        {
            name: axiscount.ThinnedMetrics(
                **block["priors"][name]["metrics"]["zs_ensemble"]
            )
            for name in block["priors"]
        },
    )
    assert block["s2"] == dataclasses.asdict(expected)


def test_alpha_sweep_uses_the_committed_grid() -> None:
    block = _block(_planted(6))

    sweep = block["alpha_sweep"]
    assert block["alpha_sweep_label"] == "exploratory"
    assert list(sweep) == [f"{alpha:.2f}" for alpha in countbench.ALPHA_GRID]
    assert (
        sweep["0.50"] == block["methods"]["axiscount_transductive"]["metrics"]
    )
    assert sweep["0.00"]["top1"] == pytest.approx(1 / 9)


def _countbench_inputs(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    dim = 8
    caption_n = np.repeat(np.arange(1, 11), 12)
    axis = np.zeros(dim)
    axis[0] = 1.0
    caption_x = rng.normal(scale=0.2, size=(len(caption_n), dim))
    caption_x[:, 0] += np.log2(caption_n)
    captions = number.Captions(
        x=caption_x / np.linalg.norm(caption_x, axis=1, keepdims=True),
        n=caption_n,
        groups=np.array([f"g{i % 4}" for i in range(len(caption_n))]),
        nouns=np.array([f"noun{i % 4}" for i in range(len(caption_n))]),
    )
    image_n = np.repeat(_TWO_TO_TEN, 6)
    image_x = rng.normal(scale=0.2, size=(len(image_n), dim))
    image_x[:, 0] += np.log2(image_n)
    candidate_x = rng.normal(size=(len(image_n), 9, dim))
    plural = rng.normal(size=dim)
    return {
        "captions": captions,
        "plural": plural,
        "image_x": image_x,
        "candidate_x": candidate_x,
        "image_n": image_n,
        "logit_scale": 50.0,
    }


def test_countbench_robustness_reruns_the_committed_margins_at_n_samples() -> (
    None
):
    inputs = _countbench_inputs()

    found = pt.countbench_robustness(**inputs, n_samples=30, seed=2)

    assert found["label"] == "exploratory"
    assert found["n_rows"] == 54
    assert found["n_samples"] == 30
    transfer = countbench.real_image_transfer(
        inputs["captions"],
        inputs["image_x"],
        inputs["image_n"],
        inputs["plural"],
        method="difference_of_means",
        n_directions=30,
        n_permutations=30,
        n_covariance=30,
        seed=2,
    )
    assert found["transfer"] == transfer.to_dict()
    counting = countbench.axis_counting_eval(
        inputs["image_x"],
        inputs["candidate_x"],
        inputs["image_n"],
        number.count_direction(inputs["captions"], "difference_of_means"),
        50.0,
        n_random=30,
        n_resamples=30,
        seed=2,
    )
    assert found["counting"] == counting.to_dict()
    assert found["methods"] == {
        "zs_swap": {"field": "baseline", "transductive": False},
        "zs_gap_centered": {"field": "gap_centered", "transductive": True},
        "axis_log": {"field": "axis_log", "transductive": True},
        "axis_linear": {"field": "axis_linear", "transductive": True},
        "axiscount_transductive_swap": {
            "field": "rerank_log",
            "transductive": True,
        },
        "axiscount_transductive_swap_alpha_sweep": {
            "field": "alpha_sweep",
            "transductive": True,
        },
    }
    method_fields = {entry["field"] for entry in found["methods"].values()}
    scored = {
        name
        for name, value in found["counting"].items()
        if isinstance(value, dict) and name != "methods"
    }
    assert scored <= method_fields


_IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
_DIM = 6
_NUMBER_WORDS = {captions.numeral(n, "word"): n for n in range(1, 101)}
_TOKENS = re.compile(r"[a-z]+(?:-[a-z]+)*|\d+")
_SMALL = phase3_pipeline.Settings(
    null_samples=12, bootstrap=30, kshot_draws=3, thinning_subsamples=4
)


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
        self.cache: dict[str, Any] = {}
        self.cached_calls: list[tuple[str, tuple[object, ...]]] = []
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

    def cached(self, prefix: str, parts: tuple[object, ...], build: Any) -> Any:
        self.cached_calls.append((prefix, parts))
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
        self, images: list[Image.Image], queries: list[str], *, batch_size: int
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


@pytest.fixture
def wordnet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces WordNet with a small morphy table."""
    table = {"dogs": "dog", "cars": "car"}
    monkeypatch.setattr(
        features,
        "_load_wordnet",
        lambda data_dir: SimpleNamespace(
            morphy=lambda token, pos: table.get(token)
        ),
    )


def _countbench_shard(path: pathlib.Path, per_count: int) -> pathlib.Path:
    """A CountBenchQA-layout shard; the last row fails the noun-phrase rule."""
    rows = [
        (count, "how many dogs are there?")
        for count in range(2, 11)
        for _ in range(per_count)
    ]
    rows.append((3, "count the dogs"))
    parquet.write_table(
        pa.table(
            {
                "image": pa.array(
                    [
                        {"bytes": _png(count, index), "path": None}
                        for index, (count, _) in enumerate(rows)
                    ],
                    _IMAGE,
                ),
                "text": pa.array(
                    [
                        f"A photo of {captions.number_word(count)} dogs."
                        for count, _ in rows
                    ]
                ),
                "question": pa.array([question for _, question in rows]),
                "number": pa.array([count for count, _ in rows], pa.int64()),
            }
        ),
        path,
        row_group_size=4,
    )
    return path


def _pixmo_layout(
    path: pathlib.Path, key: str, rows: list[tuple[int, str]]
) -> phase3_pipeline.Benchmark:
    images = [_png(count, index) for index, (count, _) in enumerate(rows)]
    parquet.write_table(
        pa.table(
            {
                "image_sha256": pa.array([p3.image_sha256(d) for d in images]),
                "count": pa.array([count for count, _ in rows], pa.int32()),
                "label": pa.array([label for _, label in rows]),
                "image": pa.array(
                    [{"bytes": data, "path": None} for data in images], _IMAGE
                ),
            }
        ),
        path,
    )
    items = tuple(
        p3.CountItem(p3.image_sha256(data), label, count, label, key)
        for data, (count, label) in zip(images, rows, strict=True)
    )
    scan = realbench.BenchmarkScan(
        key, items, len(rows), len(rows), (), 0, 0, ()
    )
    return phase3_pipeline.Benchmark(key, (path,), scan, {})


def _rows(
    labels: tuple[str, ...], per_count: int, counts: range = range(2, 11)
) -> list[tuple[int, str]]:
    return [
        (count, label)
        for label in labels
        for count in counts
        for _ in range(per_count)
    ]


@pytest.fixture
def phase3_inputs(
    tmp_path: pathlib.Path, wordnet: None, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Four tiny benchmarks, CountBenchQA in its own layout, and covariates."""
    reader = realbench.iter_images
    monkeypatch.setattr(
        realbench,
        "iter_images",
        lambda paths, key, wanted=None: reader(
            paths, "pixmo-test", wanted=wanted
        ),
    )
    shard = _countbench_shard(tmp_path / "countbench.parquet", 3)
    benchmarks = {
        "countbench": phase3_pipeline.Benchmark(
            "countbench", (shard,), realbench.scan_countbench(shard), {}
        ),
        "pixmo-test": _pixmo_layout(
            tmp_path / "pixmo-test.parquet",
            "pixmo-test",
            _rows(("dogs", "people"), 3),
        ),
        "pixmo-val": _pixmo_layout(
            tmp_path / "pixmo-val.parquet", "pixmo-val", _rows(("dogs",), 5)
        ),
        "tallyqa-simple": _pixmo_layout(
            tmp_path / "tallyqa.parquet",
            "tallyqa-simple",
            _rows(("cars", "people"), 3, range(1, 11)),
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
    return SimpleNamespace(benchmarks=benchmarks, covariates=found, shard=shard)


def test_countbench_rows_reuse_the_countbench_command_cache_keys(
    phase3_inputs: SimpleNamespace,
) -> None:
    encoder = _StubEncoder()
    shard = phase3_inputs.shard
    meta = countbench_data.read_countbench_metadata(shard)
    grid = [countbench_data.candidate_captions(t, c) for t, c in meta]

    rows = phase3_pipeline.countbench_rows(
        encoder, phase3_inputs.benchmarks["countbench"]
    )

    assert rows is not None
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert encoder.cached_calls == [("countbench-images", ([digest],))]
    prefix, parts = encoder.cached_calls[0]
    assert cli._key(prefix, *parts) == cli._key("countbench-images", [digest])
    assert encoder.caption_calls == [
        tuple(dict.fromkeys(text for row in grid for text in row))
    ]
    assert rows.image_n.tolist() == [count for _, count in meta]
    assert rows.image_x.shape == (len(meta), _DIM)
    assert rows.candidate_x.shape == (len(meta), 9, _DIM)
    assert rows.logit_scale == 50.0
    np.testing.assert_allclose(np.linalg.norm(rows.image_x, axis=1), 1.0)
    first = rows.candidate_x[0]
    assert [_number_in(text) for text in grid[0]] == list(range(2, 11))
    np.testing.assert_allclose(
        np.linalg.norm(first, axis=1), np.ones(len(first))
    )


def test_countbench_rows_fail_without_the_paiss_caption_column(
    phase3_inputs: SimpleNamespace,
) -> None:
    pixmo = phase3_inputs.benchmarks["pixmo-test"]
    layout = dataclasses.replace(pixmo, key="countbench")

    with pytest.raises(
        ValueError,
        match=r"countbench shard pixmo-test\.parquet has no Paiss caption "
        r"column 'text'",
    ):
        phase3_pipeline.countbench_rows(_StubEncoder(), layout)


def test_measure_model_reports_the_transductive_and_robustness_blocks(
    phase3_inputs: SimpleNamespace,
) -> None:
    result = phase3_pipeline.measure_model(
        _StubEncoder(),
        phase3_inputs.benchmarks,
        phase3_inputs.covariates,
        seed=0,
        settings=_SMALL,
    )

    block = result["transductive"]
    assert list(block) == list(phase3_pipeline.EVAL_BENCHMARKS)
    for found in block.values():
        assert found["label"] == "transductive"
        assert found["n_subsamples"] == _SMALL.thinning_subsamples
        assert found["n_resamples"] == _SMALL.bootstrap
        assert set(found["s2"]) == {"survives_matched", "prior_dependent"}
    assert list(block["tallyqa-simple"]["priors"]) == ["uniform", "tally"]
    assert list(block["pixmo-test"]["priors"]) == list(axiscount.shift_priors())
    assert list(block["countbench"]["priors"]) == list(axiscount.shift_priors())
    robustness = result["countbench_robustness"]
    assert robustness["label"] == "exploratory"
    assert robustness["n_rows"] == 9 * 3 + 1
    assert robustness["n_samples"] == _SMALL.null_samples
    assert robustness["counting"]["n_random"] == _SMALL.null_samples
    assert result["benchmarks"]["countbench"]["n_items"] == 9 * 3
    assert json.loads(json.dumps(report._json_value(result)))


def test_measure_model_fails_without_paiss_captions(
    phase3_inputs: SimpleNamespace,
) -> None:
    benchmarks = dict(phase3_inputs.benchmarks)
    pixmo = benchmarks["pixmo-test"]
    benchmarks["countbench"] = dataclasses.replace(
        pixmo,
        key="countbench",
        scan=dataclasses.replace(
            pixmo.scan,
            benchmark="countbench",
            items=tuple(
                dataclasses.replace(item, benchmark="countbench")
                for item in pixmo.scan.items
            ),
        ),
    )
    found = dict(phase3_inputs.covariates)
    found["countbench"] = found["pixmo-test"]

    with pytest.raises(ValueError, match="has no Paiss caption column"):
        phase3_pipeline.measure_model(
            _StubEncoder(), benchmarks, found, seed=0, settings=_SMALL
        )
