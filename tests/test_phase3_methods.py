"""Tests the Phase 3 methods block on planted arrays and stub towers."""

import dataclasses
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
from clipfam import covariates
from clipfam import features
from clipfam import phase3_methods
from clipfam import phase3_pipeline
from clipfam import phase3_registry as p3
from clipfam import realbench
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import number
from clipfam.analysis import phase3_decision


def test_kshot_grid_is_the_memo_grid_and_holds_the_primary_k() -> None:
    assert phase3_methods.KSHOT_GRID == (1, 2, 4, 8, 16)
    assert phase3_decision.KSHOT in phase3_methods.KSHOT_GRID


def test_own_prior_is_the_count_frequency_with_zero_for_absent_counts() -> None:
    prior = phase3_methods.own_prior([2, 2, 3, 5], [1, 2, 3, 4, 5])

    np.testing.assert_allclose(prior, [0.0, 0.5, 0.25, 0.0, 0.25])


def test_uniform_prior_weights_every_candidate_count_equally() -> None:
    np.testing.assert_allclose(
        phase3_methods.uniform_prior([1, 2, 3, 4]), [0.25] * 4
    )


def test_benchmark_priors_on_two_to_ten_are_the_four_shift_priors() -> None:
    n = np.repeat(np.arange(2, 11), 3)

    priors = phase3_methods.benchmark_priors(n, range(2, 11))

    expected = axiscount.shift_priors()
    assert list(priors) == ["uniform", "small_heavy", "large_heavy", "tally"]
    for name, prior in expected.items():
        np.testing.assert_allclose(priors[name], prior)


def test_benchmark_priors_on_one_to_ten_are_its_own_sample_and_uniform() -> (
    None
):
    n = np.array([1, 1, 1, 2, 2, 3, 10])

    priors = phase3_methods.benchmark_priors(n, range(1, 11))

    assert list(priors) == ["tally", "uniform"]
    np.testing.assert_allclose(
        priors["tally"], phase3_methods.own_prior(n, range(1, 11))
    )
    np.testing.assert_allclose(priors["uniform"], [0.1] * 10)


def test_constant_references_take_the_smallest_mode_and_lower_median() -> None:
    n = np.array([2, 2, 3, 3, 7, 9])

    assert phase3_methods.constant_counts(n) == {
        "const_mode": 2,
        "const_median": 3,
    }


def test_constant_median_is_the_middle_count_of_an_odd_sample() -> None:
    assert phase3_methods.constant_counts([1, 1, 1, 4, 9])["const_median"] == 1


def test_metrics_of_perfect_predictions_are_zero_error_everywhere() -> None:
    n = np.array([2, 3, 4, 4])
    priors = {"uniform": phase3_methods.uniform_prior([2, 3, 4])}

    row = phase3_methods.metrics(n, n, [2, 3, 4], priors)

    assert row == {
        "top1": 1.0,
        "mae": 0.0,
        "macro_mae": 0.0,
        "per_count_mae": {2: 0.0, 3: 0.0, 4: 0.0},
        "prior_mae": {"uniform": 0.0},
    }


def test_uniform_prior_on_a_uniform_sample_equals_the_plain_mae() -> None:
    n = np.array([2, 2, 3, 3, 4, 4])
    predictions = np.array([2, 4, 3, 2, 2, 2])
    counts = [2, 3, 4]

    row = phase3_methods.metrics(
        predictions,
        n,
        counts,
        {"uniform": phase3_methods.uniform_prior(counts)},
    )

    assert row["mae"] == pytest.approx(7 / 6)
    assert row["prior_mae"]["uniform"] == pytest.approx(row["mae"])
    assert row["macro_mae"] == pytest.approx(row["mae"])
    assert row["per_count_mae"] == {2: 1.0, 3: 0.5, 4: 2.0}
    assert row["top1"] == pytest.approx(2 / 6)


def test_own_prior_weighted_mae_equals_the_plain_mae() -> None:
    n = np.array([1, 1, 1, 2, 3, 3])
    predictions = np.array([1, 2, 3, 2, 1, 3])
    counts = [1, 2, 3]

    row = phase3_methods.metrics(
        predictions, n, counts, {"tally": phase3_methods.own_prior(n, counts)}
    )

    assert row["prior_mae"]["tally"] == pytest.approx(row["mae"])
    assert row["mae"] == pytest.approx(5 / 6)


def test_metrics_average_kshot_draws_per_item_before_summarizing() -> None:
    n = np.array([2, 4])
    draws = np.array([[2, 4], [3, 2]])

    row = phase3_methods.metrics(draws, n, [2, 3, 4], {})

    assert row["top1"] == pytest.approx(0.5)
    assert row["mae"] == pytest.approx(0.75)
    assert row["per_count_mae"] == {2: 0.5, 4: 1.0}
    assert row["macro_mae"] == pytest.approx(0.75)


def test_prior_mae_is_nan_when_a_weighted_count_has_no_item() -> None:
    row = phase3_methods.metrics(
        [2, 3],
        [2, 3],
        [1, 2, 3],
        {"uniform": phase3_methods.uniform_prior([1, 2, 3])},
    )

    assert np.isnan(row["prior_mae"]["uniform"])


_RUNGS = ("R0", "R1", "R2", "R3")
_KSHOT_KEYS = ("1", "2", "4", "8", "16", "all")


def _planted(
    counts: tuple[int, ...] = tuple(range(2, 11)),
    per_count: int = 4,
    pool_per_count: int = 16,
    n: np.ndarray | None = None,
) -> dict[str, Any]:
    """A perfect count axis and image features that carry no count.

    The projection p is exactly log2 N, the calibrations are the identity,
    the pool projections are log2 N plus small noise, and the embeddings are
    noise, so every axis method is exact and the probes are not.
    """
    rng = np.random.default_rng(7)
    truth = np.repeat(counts, per_count) if n is None else n
    pool_counts = np.arange(2, 11)
    pool_n = np.repeat(pool_counts, pool_per_count)
    bench = SimpleNamespace(
        n=truth,
        counts=np.asarray(counts),
        image_ids=np.arange(len(truth)),
        x=rng.normal(size=(len(truth), 8)),
        single=rng.normal(size=(len(truth), len(counts))),
        ensemble=np.zeros((len(truth), len(counts))),
        logit_scale=50.0,
    )
    pool = SimpleNamespace(
        n=pool_n,
        counts=pool_counts,
        x=rng.normal(size=(len(pool_n), 8)),
        ensemble=rng.normal(size=(len(pool_n), len(pool_counts))),
    )
    return {
        "bench": bench,
        "pool": pool,
        "p": np.log2(truth.astype(float)),
        "pool_p": np.log2(pool_n.astype(float))
        + rng.normal(scale=0.01, size=len(pool_n)),
        "calibrations": {
            "R0": axiscount.Calibration("text", 1.0, 0.0, 0.2),
            "R1": axiscount.Calibration("synthetic", 1.0, 0.0, 0.2),
            "R2": axiscount.Calibration("pool", 1.0, 0.0, None),
        },
    }


def _methods(planted: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    settings = {"n_draws": 5, "n_resamples": 200, "seed": 0, **kwargs}
    block, _ = phase3_methods.benchmark_methods(
        planted["bench"],
        planted["pool"],
        p=planted["p"],
        pool_p=planted["pool_p"],
        calibrations=planted["calibrations"],
        **settings,
    )
    return block


def _shifted_rows(block: dict[str, Any]) -> list[dict[str, Any]]:
    """The metric rows scored under every prior of the benchmark."""
    rows = [*block["baselines"].values()]
    for rung in block["rungs"].values():
        rows.extend(rung.values())
    for entry in block["kshot"].values():
        rows.extend(entry.values())
    rows.append(block["logistic_probe"])
    return rows


def _own_prior_rows(block: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows built from the benchmark's own count distribution."""
    rows = [*block["references"].values(), block["prior_aware"]["zs_prior"]]
    for name in ("axis_prior", "poe_prior"):
        rows.extend(block["prior_aware"][name].values())
    return rows


def test_a_perfect_axis_counts_exactly_at_every_rung_and_every_k() -> None:
    block = _methods(_planted())

    assert set(block["rungs"]) == set(_RUNGS)
    for rung in _RUNGS:
        for method in ("axis_only", "axiscount_nt"):
            row = block["rungs"][rung][method]
            assert row["mae"] == 0.0, (rung, method)
            assert row["top1"] == 1.0
            assert row["macro_mae"] == 0.0
            assert set(row["prior_mae"]) == set(axiscount.shift_priors())
            assert all(value == 0.0 for value in row["prior_mae"].values())
    assert tuple(block["kshot"]) == _KSHOT_KEYS
    for k in _KSHOT_KEYS:
        entry = block["kshot"][k]
        assert set(entry) == {"axis_only", "axiscount_nt", "kshot_probe"}
        assert entry["axis_only"]["mae"] == 0.0
        assert entry["axiscount_nt"]["mae"] == 0.0
        assert entry["kshot_probe"]["mae"] > 0.0
    assert block["rungs"]["R3"] == {
        "axis_only": block["kshot"]["4"]["axis_only"],
        "axiscount_nt": block["kshot"]["4"]["axiscount_nt"],
    }


def test_kshot_probe_uses_the_draws_of_the_r3_stream() -> None:
    planted = _planted()
    bench, pool = planted["bench"], planted["pool"]
    draws = axiscount.kshot_draws(
        pool.n, 2, counts=pool.counts, n_draws=5, seed=3
    )
    predictions = np.stack(
        [
            axiscount.predict(
                axiscount.ridge_probe_scores(
                    pool.x[draw], pool.n[draw], bench.x, bench.counts
                ),
                bench.counts,
            )
            for draw in draws
        ]
    )

    block = _methods(planted, seed=3)

    assert block["kshot"]["2"]["kshot_probe"] == phase3_methods.metrics(
        predictions, bench.n, bench.counts, axiscount.shift_priors()
    )


def test_full_pool_probes_fit_on_every_pool_image() -> None:
    planted = _planted()
    bench, pool = planted["bench"], planted["pool"]
    counts = bench.counts
    priors = axiscount.shift_priors()

    block = _methods(planted)

    ridge = axiscount.predict(
        axiscount.ridge_probe_scores(pool.x, pool.n, bench.x, counts), counts
    )
    logistic = axiscount.predict(
        axiscount.logistic_probe_scores(pool.x, pool.n, bench.x, counts),
        counts,
    )
    assert block["kshot"]["all"]["kshot_probe"] == phase3_methods.metrics(
        ridge, bench.n, counts, priors
    )
    assert block["logistic_probe"] == phase3_methods.metrics(
        logistic, bench.n, counts, priors
    )


def test_sample_efficiency_flags_an_axis_that_beats_a_blind_probe() -> None:
    block = _methods(_planted())

    efficiency = block["sample_efficiency"]
    assert set(efficiency) == {"axiscount_nt", "axis_only"}
    for method in ("axiscount_nt", "axis_only"):
        intervals = efficiency[method]["intervals"]
        assert tuple(intervals) == _KSHOT_KEYS
        for k in _KSHOT_KEYS:
            assert intervals[k]["difference"] == pytest.approx(
                -block["kshot"][k]["kshot_probe"]["mae"]
            )
            assert intervals[k]["upper"] < 0.0
        assert efficiency[method]["label_efficient"] is True


def test_sample_efficiency_is_not_claimed_when_the_probe_is_better() -> None:
    planted = _planted()
    bench, pool = planted["bench"], planted["pool"]
    rng = np.random.default_rng(3)
    planted["p"] = rng.normal(size=len(bench.n))
    planted["pool_p"] = rng.normal(size=len(pool.n))
    bench.x = np.column_stack([np.log2(bench.n), np.ones(len(bench.n))])
    pool.x = np.column_stack([np.log2(pool.n), np.ones(len(pool.n))])

    block = _methods(planted)

    for method in ("axiscount_nt", "axis_only"):
        efficiency = block["sample_efficiency"][method]
        assert efficiency["intervals"]["4"]["difference"] > 0.0
        assert efficiency["label_efficient"] is False


def test_k_beyond_the_smallest_pool_count_is_reported_as_unavailable() -> None:
    block = _methods(_planted(pool_per_count=5))

    assert block["kshot"]["8"] is None
    assert block["kshot"]["16"] is None
    assert block["kshot"]["4"]["axis_only"]["mae"] == 0.0
    intervals = block["sample_efficiency"]["axis_only"]["intervals"]
    assert intervals["8"] is None
    assert intervals["16"] is None
    assert block["sample_efficiency"]["axis_only"]["label_efficient"] is True


def test_references_and_baselines_carry_the_prior_weighted_mae() -> None:
    planted = _planted()
    bench, pool = planted["bench"], planted["pool"]
    counts = bench.counts
    priors = axiscount.shift_priors()

    block = _methods(planted)

    debiased = axiscount.pool_debiased_scores(
        bench.ensemble,
        axiscount.pool_column_means(pool.ensemble, pool.counts, counts),
    )
    assert block["baselines"] == {
        "zs_single": phase3_methods.metrics(
            axiscount.predict(bench.single, counts), bench.n, counts, priors
        ),
        "zs_ensemble": phase3_methods.metrics(
            axiscount.predict(bench.ensemble, counts), bench.n, counts, priors
        ),
        "zs_pool_debiased": phase3_methods.metrics(
            axiscount.predict(debiased, counts), bench.n, counts, priors
        ),
    }
    assert block["references"]["const_mode"]["count"] == 2
    assert block["references"]["const_median"]["count"] == 6
    assert block["references"]["const_median"]["mae"] == pytest.approx(
        np.abs(bench.n - 6).mean()
    )
    assert block["priors"] == {
        name: prior.tolist() for name, prior in priors.items()
    }


def test_zs_prior_on_flat_scores_predicts_the_mode_of_the_own_prior() -> None:
    n = np.array([2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10])

    block = _methods(_planted(n=n))

    zs_prior = dict(block["prior_aware"]["zs_prior"])
    mode = dict(block["references"]["const_mode"])
    assert mode.pop("count") == 3
    assert zs_prior == mode
    assert block["own_prior"] == (
        phase3_methods.own_prior(n, range(2, 11)).tolist()
    )


def test_prior_aware_tier_covers_the_rungs_with_a_sigma() -> None:
    block = _methods(_planted())

    tier = block["prior_aware"]
    assert set(tier) == {"zs_prior", "axis_prior", "poe_prior"}
    assert set(tier["axis_prior"]) == {"R0", "R1", "R3"}
    assert set(tier["poe_prior"]) == {"R0", "R1", "R3"}
    for rung in ("R0", "R1", "R3"):
        assert tier["axis_prior"][rung]["mae"] == 0.0


def test_tallyqa_range_is_scored_under_its_own_sample_and_uniform() -> None:
    rng = np.random.default_rng(1)
    n = rng.choice(np.arange(1, 11), size=60, p=[0.4] + [0.6 / 9] * 9)
    n[:10] = np.arange(1, 11)

    block = _methods(_planted(counts=tuple(range(1, 11)), n=n))

    assert set(block["priors"]) == {"tally", "uniform"}
    for row in _shifted_rows(block):
        assert set(row["prior_mae"]) == {"tally", "uniform"}
        assert row["prior_mae"]["tally"] == pytest.approx(row["mae"])
        assert row["prior_mae"]["uniform"] == pytest.approx(row["macro_mae"])


def test_own_prior_rows_are_scored_only_under_the_own_prior() -> None:
    uniform_range = _methods(_planted())
    rng = np.random.default_rng(1)
    n = rng.choice(np.arange(1, 11), size=60, p=[0.4] + [0.6 / 9] * 9)
    n[:10] = np.arange(1, 11)
    tally_range = _methods(_planted(counts=tuple(range(1, 11)), n=n))

    for row in _own_prior_rows(uniform_range):
        assert row["prior_mae"] == {}
    for row in _own_prior_rows(tally_range):
        assert set(row["prior_mae"]) == {"tally"}
        assert row["prior_mae"]["tally"] == pytest.approx(row["mae"])


def test_paiss_context_rows_are_the_published_numbers_never_compared() -> None:
    context = phase3_methods.PAISS_CONTEXT

    assert context["context_only"] is True
    assert "2302.12066" in context["source"]
    assert context["rows"] == {
        "clip_b32_official": {"top1_percent": 31.67, "mean_deviation": 1.53},
        "clip_b32_count_finetuned": {
            "top1_percent": 75.93,
            "mean_deviation": 0.49,
        },
    }


_IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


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


def _png(count: int, shade: int) -> bytes:
    """A small PNG whose red channel encodes the count for the stub."""
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), (count * 20, shade, 0)).save(buffer, "PNG")
    return buffer.getvalue()


class _StubDetector:
    """Returns N boxes at score 0.9 and one at 0.15 for an image of N."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def detect(
        self,
        images: list[Image.Image],
        queries: list[str],
        *,
        batch_size: int = 8,
    ) -> list[covariates.RawDetections]:
        self.calls.append((list(queries), batch_size))
        results = []
        for image in images:
            count = image.getpixel((0, 0))[0] // 20
            boxes = [[i * 1.5, 0.0, i * 1.5 + 1.0, 2.0] for i in range(count)]
            boxes.append([0.0, 6.0, 4.0, 10.0])
            scores = [0.9] * count + [0.15]
            results.append(
                covariates.RawDetections(
                    scores=np.array(scores),
                    boxes=np.array(boxes),
                    objectness_logits=np.full(count + 1, 5.0),
                    width=image.width,
                    height=image.height,
                )
            )
        return results


_DIM = 6
_NUMBER_WORDS = {captions.numeral(n, "word"): n for n in range(1, 101)}
_TOKENS = re.compile(r"[a-z]+(?:-[a-z]+)*|\d+")
_SMALL = phase3_pipeline.Settings(
    null_samples=20, bootstrap=40, kshot_draws=4, thinning_subsamples=4
)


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
        self.builds: list[str] = []

    def captions(self, texts: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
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
            self.builds.append(prefix)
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
    tmp_path: pathlib.Path, key: str, rows: list[tuple[int, str]]
) -> phase3_pipeline.Benchmark:
    """A PixMo-layout benchmark with one image per row.

    Args:
        tmp_path: Directory of the shard `<key>.parquet`.
        key: The benchmark key.
        rows: The (count, label) of every item, each on its own image.

    Returns:
        The scanned benchmark.
    """
    mirror_rows = []
    for index, (count, label) in enumerate(rows):
        data = _png(count, index)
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
    tmp_path: pathlib.Path, wordnet: None, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Four tiny benchmarks in the PixMo layout and their covariates."""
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


def test_measure_model_reports_the_methods_block_of_every_benchmark(
    phase3_inputs: SimpleNamespace,
) -> None:
    result = phase3_pipeline.measure_model(
        _StubEncoder(),
        phase3_inputs.benchmarks,
        phase3_inputs.covariates,
        seed=0,
        settings=_SMALL,
    )

    methods = result["methods"]
    assert methods["context"] == phase3_methods.PAISS_CONTEXT
    assert set(methods["benchmarks"]) == set(phase3_pipeline.EVAL_BENCHMARKS)
    for key, block in methods["benchmarks"].items():
        p2 = result["benchmarks"][key]["p2"]
        for rung in _RUNGS:
            assert block["rungs"][rung]["axiscount_nt"]["mae"] == (
                pytest.approx(p2["rungs"][rung]["mae"])
            )
            assert block["rungs"][rung]["axiscount_nt"]["top1"] == (
                pytest.approx(p2["rungs"][rung]["top1"])
            )
        assert block["baselines"]["zs_ensemble"]["mae"] == pytest.approx(
            p2["baselines"]["B2"]["mae"]
        )
        assert tuple(block["kshot"]) == _KSHOT_KEYS
        assert block["kshot"]["16"] is None
        assert set(block["sample_efficiency"]) == {"axiscount_nt", "axis_only"}
    assert set(methods["benchmarks"]["tallyqa-simple"]["priors"]) == {
        "tally",
        "uniform",
    }
    assert set(methods["benchmarks"]["pixmo-test"]["priors"]) == set(
        axiscount.shift_priors()
    )
    json.dumps(report._json_value(result), allow_nan=False)
