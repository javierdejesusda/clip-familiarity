"""Tests the Phase 3 orchestration on tiny local fixtures and stub towers."""

import dataclasses
import io
import json
import pathlib
import re
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pyarrow as pa
from pyarrow import parquet
import pytest
import torch

from clipfam import captions
from clipfam import captions_wide
from clipfam import cli
from clipfam import covariates
from clipfam import features
from clipfam import fetch
from clipfam import phase3_pipeline
from clipfam import phase3_registry as p3
from clipfam import realbench
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import number
from clipfam.analysis import phase3_decision

_IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def _sha(data: bytes) -> str:
    return p3.image_sha256(data)


def _official(
    path: pathlib.Path, rows: list[tuple[str, int, str]]
) -> pathlib.Path:
    parquet.write_table(
        pa.table(
            {
                "image_url": pa.array(["u"] * len(rows), pa.string()),
                "image_sha256": pa.array([row[0] for row in rows]),
                "count": pa.array([row[1] for row in rows], pa.int64()),
                "label": pa.array([row[2] for row in rows]),
            }
        ),
        path,
    )
    return path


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


def _pixmo_rows(
    count: int, offset: int = 0
) -> list[tuple[bytes, str, int, str]]:
    rows = []
    for index in range(count):
        data = f"image {offset + index}".encode()
        rows.append((data, _sha(data), 2 + index % 9, "dogs"))
    return rows


def test_verify_pixmo_rows_accepts_rows_that_match_the_official_table(
    tmp_path: pathlib.Path,
) -> None:
    rows = _pixmo_rows(6)
    mirror = (
        _mirror(tmp_path / "a.parquet", rows[:3]),
        _mirror(tmp_path / "b.parquet", rows[3:]),
    )
    official = _official(
        tmp_path / "official.parquet",
        [(row[1], row[2], row[3]) for row in [*rows, *_pixmo_rows(2, 50)]],
    )

    summary = phase3_pipeline.verify_pixmo_rows(
        mirror, official, expected_rows=6, split="pixmo-test"
    )

    assert summary == {"rows": 6, "matched": 6, "official_rows": 8}


@pytest.mark.parametrize("field", [0, 1, 2], ids=["hash", "count", "label"])
def test_verify_pixmo_rows_rejects_a_row_that_differs_from_the_official_table(
    tmp_path: pathlib.Path, field: int
) -> None:
    rows = _pixmo_rows(4)
    official_rows: list[list[Any]] = [[r[1], r[2], r[3]] for r in rows]
    official_rows[1][field] = ("f" * 64, 10, "cats")[field]
    mirror = (_mirror(tmp_path / "a.parquet", rows),)
    official = _official(
        tmp_path / "official.parquet", [tuple(row) for row in official_rows]
    )

    with pytest.raises(
        ValueError, match="do not match the official table"
    ) as error:
        phase3_pipeline.verify_pixmo_rows(
            mirror, official, expected_rows=4, split="pixmo-test"
        )

    assert "pixmo-test" in str(error.value)
    assert rows[1][1] in str(error.value)


def test_verify_pixmo_rows_rejects_a_row_count_other_than_expected(
    tmp_path: pathlib.Path,
) -> None:
    rows = _pixmo_rows(3)
    mirror = (_mirror(tmp_path / "a.parquet", rows),)
    official = _official(
        tmp_path / "official.parquet", [(r[1], r[2], r[3]) for r in rows]
    )

    with pytest.raises(
        ValueError, match="pixmo-val: 3 mirror rows, expected 464"
    ):
        phase3_pipeline.verify_pixmo_rows(
            mirror, official, expected_rows=464, split="pixmo-val"
        )


def test_verify_pixmo_rows_rejects_duplicate_mirror_rows(
    tmp_path: pathlib.Path,
) -> None:
    rows = _pixmo_rows(3)
    mirror = (_mirror(tmp_path / "a.parquet", [*rows, rows[0]]),)
    official = _official(
        tmp_path / "official.parquet", [(r[1], r[2], r[3]) for r in rows]
    )

    with pytest.raises(ValueError, match="duplicate"):
        phase3_pipeline.verify_pixmo_rows(
            mirror, official, expected_rows=4, split="pixmo-test"
        )


def test_verify_pixmo_rows_reads_only_the_three_identity_columns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _pixmo_rows(2)
    mirror = (_mirror(tmp_path / "a.parquet", rows),)
    official = _official(
        tmp_path / "official.parquet", [(r[1], r[2], r[3]) for r in rows]
    )
    columns: list[Any] = []
    original = parquet.read_table

    def record(source: Any, *args: Any, **kwargs: Any) -> Any:
        columns.append(kwargs.get("columns"))
        return original(source, *args, **kwargs)

    monkeypatch.setattr(parquet, "read_table", record)

    phase3_pipeline.verify_pixmo_rows(
        mirror, official, expected_rows=2, split="pixmo-test"
    )

    assert columns == [["image_sha256", "count", "label"]] * 2


def test_pixmo_gate_expects_the_verified_rows_of_the_design() -> None:
    assert phase3_pipeline.PIXMO_EXPECTED_ROWS == {
        "pixmo-test": 464,
        "pixmo-val": 501,
    }


def _scan(benchmark: str, considered: int = 0) -> realbench.BenchmarkScan:
    return realbench.BenchmarkScan(
        benchmark, (), considered, considered, (), 0, 0, ()
    )


@pytest.fixture
def stub_sources(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Replaces every fetch and scan behind load_benchmarks with stubs."""
    calls: dict[str, Any] = {"datasets": [], "gates": [], "scans": []}

    def asset(name: str) -> pathlib.Path:
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    def dataset_files(key: str) -> tuple[pathlib.Path, ...]:
        calls["datasets"].append(key)
        if key == "pixmo-official":
            return (
                asset("official-test.parquet"),
                asset("official-val.parquet"),
            )
        return (asset(f"{key}-0.parquet"), asset(f"{key}-1.parquet"))

    def gate(
        mirror: Any, official: Any, *, expected_rows: int, split: str
    ) -> dict[str, int]:
        calls["gates"].append((split, official.name, expected_rows))
        return {"rows": expected_rows, "matched": expected_rows}

    def scan_pixmo(paths: Any, benchmark: str, **_: Any) -> Any:
        calls["scans"].append(benchmark)
        return _scan(benchmark)

    def scan_tallyqa(paths: Any, **_: Any) -> Any:
        calls["scans"].append("tallyqa-simple")
        return calls.get("tally", _scan("tallyqa-simple", 22_262))

    def scan_countbench(path: Any, **_: Any) -> Any:
        calls["scans"].append("countbench")
        return _scan("countbench")

    monkeypatch.setattr(p3, "fetch_dataset_files", dataset_files)
    monkeypatch.setattr(
        fetch, "fetch_image_shards", lambda name: (asset(f"{name}.parquet"),)
    )
    monkeypatch.setattr(phase3_pipeline, "verify_pixmo_rows", gate)
    monkeypatch.setattr(realbench, "scan_pixmo", scan_pixmo)
    monkeypatch.setattr(realbench, "scan_tallyqa", scan_tallyqa)
    monkeypatch.setattr(realbench, "scan_countbench", scan_countbench)
    return calls


def test_load_benchmarks_runs_both_integrity_gates_before_returning(
    stub_sources: dict[str, Any],
) -> None:
    loaded = phase3_pipeline.load_benchmarks()

    assert list(loaded) == [
        "countbench",
        "pixmo-test",
        "pixmo-val",
        "tallyqa-simple",
    ]
    assert stub_sources["gates"] == [
        ("pixmo-test", "official-test.parquet", 464),
        ("pixmo-val", "official-val.parquet", 501),
    ]
    assert loaded["tallyqa-simple"].scan.rows_considered == 22_262
    assert loaded["pixmo-test"].paths[0].name == "pixmo-test-0.parquet"


@pytest.mark.parametrize(
    ("considered", "dropped", "message"),
    [
        (22_261, 0, "TallyQA rows considered 22261, expected 22262"),
        (22_262, 2_000, "TallyQA retention 0.9102 is below 0.93"),
    ],
)
def test_load_benchmarks_stops_on_the_tallyqa_gate(
    stub_sources: dict[str, Any], considered: int, dropped: int, message: str
) -> None:
    stub_sources["tally"] = realbench.BenchmarkScan(
        "tallyqa-simple",
        (),
        considered,
        considered,
        (("empty_phrase", dropped),),
        0,
        0,
        (),
    )

    with pytest.raises(ValueError, match=message):
        phase3_pipeline.load_benchmarks()


def test_fetch_phase3_fetches_new_weights_detector_and_benchmarks(
    stub_sources: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetched: list[str] = []

    def model_files(spec: Any) -> tuple[pathlib.Path, ...]:
        fetched.append(spec.name)
        path = tmp_path / spec.name
        path.write_bytes(b"w")
        return (path,)

    detector = tmp_path / "owl"
    detector.mkdir()
    monkeypatch.setattr(p3, "fetch_model_files", model_files)
    monkeypatch.setattr(p3, "fetch_detector", lambda: detector)

    result = phase3_pipeline.fetch_phase3()

    expected = [*p3.PHASE3_MODEL_SPECS, *p3.PHASE3_CONTEXT_SPECS]
    assert fetched == expected
    assert list(result.assets) == [
        *expected,
        "owlv2",
        "countbench",
        "pixmo-test",
        "pixmo-val",
        "tallyqa-simple",
        "pixmo-official",
    ]
    assert result.assets["owlv2"] == tuple(
        detector / pin.filename for pin in p3.DETECTOR_FILES
    )
    assert result.integrity["pixmo-test"] == {
        **_scan("pixmo-test").summary(),
        "rows": 464,
        "matched": 464,
    }
    assert result.integrity["tallyqa-simple"]["rows_considered"] == 22_262


def test_load_benchmarks_keeps_the_pixmo_scan_counts_beside_the_gate(
    stub_sources: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    flagged = dataclasses.replace(_scan("pixmo-test"), hash_mismatches=(0, 3))
    monkeypatch.setattr(
        realbench,
        "scan_pixmo",
        lambda paths, benchmark, **_: (
            flagged if benchmark == "pixmo-test" else _scan(benchmark)
        ),
    )

    loaded = phase3_pipeline.load_benchmarks()

    assert loaded["pixmo-test"].integrity == {
        **flagged.summary(),
        "rows": 464,
        "matched": 464,
    }
    assert loaded["pixmo-test"].integrity["hash_mismatches"] == 2
    assert loaded["pixmo-val"].integrity["hash_mismatches"] == 0
    assert loaded["pixmo-val"].integrity["rows"] == 501
    tally = loaded["tallyqa-simple"]
    assert tally.integrity == tally.scan.summary()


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


def _pixmo_benchmark(
    tmp_path: pathlib.Path, rows: list[tuple[int, str]]
) -> phase3_pipeline.Benchmark:
    mirror_rows = []
    for index, (count, label) in enumerate(rows):
        data = _png(count, index)
        mirror_rows.append((data, _sha(data), count, label))
    path = _mirror(tmp_path / "pixmo.parquet", mirror_rows)
    scan = realbench.scan_pixmo([path], "pixmo-test")
    return phase3_pipeline.Benchmark("pixmo-test", (path,), scan, {})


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


def test_compute_covariates_writes_every_item_at_each_detector_threshold(
    tmp_path: pathlib.Path, wordnet: None
) -> None:
    rows = [(2, "dogs"), (3, "dogs"), (5, "people"), (7, "dogs/cars")]
    benchmark = _pixmo_benchmark(tmp_path, rows)
    detector = _StubDetector()

    result = phase3_pipeline.compute_covariates(
        benchmark, detector, batch_size=3
    )

    assert [len(queries) for queries, _ in detector.calls] == [3, 1]
    assert {size for _, size in detector.calls} == {3}
    assert [q for queries, _ in detector.calls for q in queries] == [
        "a photo of dog",
        "a photo of dog",
        "a photo of person",
        "a photo of dogs or car",
    ]
    assert result["benchmark"] == "pixmo-test"
    assert result["scan"] == benchmark.scan.summary()
    assert result["settings"] == {
        "det_score": phase3_decision.DET_SCORE,
        "nms_iou": phase3_decision.NMS_IOU,
        "objectness": phase3_decision.OBJECTNESS,
        "det_score_sensitivity": [0.1, 0.3],
    }
    images = result["images"]
    assert list(images) == [item.image_sha256 for item in benchmark.scan.items]
    for item in benchmark.scan.items:
        entry = images[item.image_sha256]
        assert set(entry) == {"mean_gradient", "jpeg_bpp", "items"}
        by_threshold = entry["items"][item.noun_phrase]
        assert list(by_threshold) == ["0.2", "0.1", "0.3"]
        assert by_threshold["0.2"]["det_count"] == item.count
        assert by_threshold["0.3"]["det_count"] == item.count
        assert by_threshold["0.1"]["det_count"] == item.count + 1
        assert by_threshold["0.2"]["n_objects"] == item.count + 1
    assert result["queries"] == {
        "dogs": "a photo of dog",
        "dogs or cars": "a photo of dogs or car",
        "people": "a photo of person",
    }
    assert result["instrument"]["spearman"] == pytest.approx(1.0)
    assert result["instrument"]["valid"] is True
    assert result["instrument"]["exact_match"] == 1.0


def test_compute_covariates_fails_when_an_item_image_is_missing(
    tmp_path: pathlib.Path, wordnet: None
) -> None:
    benchmark = _pixmo_benchmark(tmp_path, [(2, "dogs"), (3, "dogs")])
    missing = p3.CountItem("0" * 64, "dogs", 4, "dogs", "pixmo-test")
    scan = benchmark.scan
    broken = phase3_pipeline.Benchmark(
        "pixmo-test",
        benchmark.paths,
        realbench.BenchmarkScan(
            scan.benchmark,
            (*scan.items, missing),
            scan.rows_read,
            scan.rows_considered,
            scan.dropped,
            scan.rows_merged,
            scan.rows_conflicting,
            scan.hash_mismatches,
        ),
        {},
    )

    with pytest.raises(ValueError, match="1 images of pixmo-test"):
        phase3_pipeline.compute_covariates(
            broken, _StubDetector(), batch_size=4
        )


def test_limited_keeps_the_first_images_of_each_count(
    tmp_path: pathlib.Path,
) -> None:
    rows = [(2, "dogs")] * 4 + [(3, "dogs")] * 4
    benchmark = _pixmo_benchmark(tmp_path, rows)

    limited = benchmark.limited(18)

    kept = [item.count for item in limited.scan.items]
    assert kept == [2, 2, 3, 3]
    assert limited.scan.items == tuple(
        item
        for item in benchmark.scan.items
        if item.image_sha256 in {i.image_sha256 for i in limited.scan.items}
    )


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


def _bench(
    tmp_path: pathlib.Path, key: str, rows: list[tuple[int, str]]
) -> phase3_pipeline.Benchmark:
    mirror_rows = []
    for index, (count, label) in enumerate(rows):
        data = _png(count, index)
        mirror_rows.append((data, _sha(data), count, label))
    path = _mirror(tmp_path / f"{key}.parquet", mirror_rows)
    scan = dataclasses.replace(
        realbench.scan_pixmo([path], "pixmo-test"),
        benchmark=key,
        items=tuple(
            dataclasses.replace(item, benchmark=key)
            for item in realbench.scan_pixmo([path], "pixmo-test").items
        ),
    )
    return phase3_pipeline.Benchmark(key, (path,), scan, {})


def _countbench(
    tmp_path: pathlib.Path, rows: list[tuple[int, str]]
) -> phase3_pipeline.Benchmark:
    """A shard in the CountBenchQA layout, with the Paiss caption column."""
    path = tmp_path / "countbench.parquet"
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
                        f"A photo of {captions.number_word(count)} {noun}."
                        for count, noun in rows
                    ]
                ),
                "question": pa.array(
                    [f"how many {noun} are there?" for _, noun in rows]
                ),
                "number": pa.array([count for count, _ in rows], pa.int64()),
            }
        ),
        path,
        row_group_size=2,
    )
    scan = realbench.scan_countbench(path)
    return phase3_pipeline.Benchmark("countbench", (path,), scan, {})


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
    """Four tiny benchmarks and their covariates.

    CountBenchQA has its own layout; the others use the PixMo layout.
    """
    reader = realbench.iter_images
    monkeypatch.setattr(
        realbench,
        "iter_images",
        lambda paths, key, wanted=None: reader(
            paths, "pixmo-test", wanted=wanted
        ),
    )
    benchmarks = {
        "countbench": _countbench(tmp_path, _rows(("dogs",), 3)),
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


def test_measure_model_reports_the_decision_inputs_on_a_planted_axis(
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

    assert result["seed"] == 0
    assert result["settings"] == _SMALL.recorded()
    assert result["logit_scale"] == 50.0
    assert set(result["benchmarks"]) == set(phase3_pipeline.EVAL_BENCHMARKS)
    assert set(result["calibrations"]) == {"R0", "R1", "R2", "R3"}
    assert set(result["synthetic"]["seeds"]) == {"0", "1", "2"}
    inputs = result["decision_inputs"]
    benches = set(phase3_decision.DECISION_BENCHMARKS)
    assert set(inputs["p1"]) == benches
    for bench in benches:
        p1 = phase3_decision.P1Result(**inputs["p1"][bench])
        assert p1.rho_wc is not None
        assert p1.rho_wc > 0.9
        assert set(p1.null_q95) == set(phase3_decision.NULL_BANDS)
        assert p1.rho_wc_many is not None
        assert p1.rho_wc_many > 0.9
        detail = result["benchmarks"][bench]["p1"]
        assert detail["within_category"]["rho"] == p1.rho_wc
        assert detail["partial"]["interval"][0] == p1.partial_lower
    assert set(inputs["p2"]) == set(phase3_decision.RUNGS)
    for rung, by_bench in inputs["p2"].items():
        assert set(by_bench) == benches
        for values in by_bench.values():
            p2 = phase3_decision.P2Result(**values)
            assert set(p2.mae_diff_upper) == set(
                phase3_decision.REQUIRED_BASELINES[rung]
            )
            assert p2.mae is not None
            assert p2.mae_b2 is not None
    p3 = inputs["p3"]
    assert set(p3["halves"]) == set(phase3_decision.HALVES)
    for half in phase3_decision.HALVES:
        assert set(p3["halves"][half]) == benches
        for ranking in p3["halves"][half].values():
            assert ranking["rho_wc"] > 0.9
    assert len(p3["held_out_rho"]) == 2
    assert len(p3["seed_rho_t"]) == 3
    assert len(p3["seed_k3"]) == 3
    assert result["pool_scan"] == (
        phase3_inputs.benchmarks["pixmo-val"].scan.summary()
    )
    assert "hash_mismatches" in result["pool_scan"]


def test_measure_model_caches_images_and_class_embeddings(
    phase3_inputs: SimpleNamespace,
) -> None:
    encoder = _StubEncoder()
    args = (encoder, phase3_inputs.benchmarks, phase3_inputs.covariates)

    first = phase3_pipeline.measure_model(*args, seed=0, settings=_SMALL)
    built = list(encoder.builds)
    second = phase3_pipeline.measure_model(*args, seed=0, settings=_SMALL)

    assert sorted(built) == sorted(
        ["phase3-images"] * 4 + ["phase3-classes"] * 4 + ["countbench-images"]
    )
    assert encoder.builds == built
    assert json.dumps(report._json_value(first), sort_keys=True) == json.dumps(
        report._json_value(second), sort_keys=True
    )
    classes = [
        value
        for key, value in encoder.cache.items()
        if key.startswith("phase3-classes-('pixmo-test'")
    ]
    assert len(classes) == 1
    assert classes[0]["single"].shape == (2, 9, _DIM)
    assert classes[0]["ensemble"].shape == (2, 9, _DIM)


def test_measure_model_fails_when_covariates_lack_an_item(
    phase3_inputs: SimpleNamespace,
) -> None:
    found = phase3_inputs.covariates
    images = found["tallyqa-simple"]["images"]
    images.pop(next(iter(images)))

    with pytest.raises(ValueError, match="covariates of tallyqa-simple lack 1"):
        phase3_pipeline.measure_model(
            _StubEncoder(),
            phase3_inputs.benchmarks,
            found,
            seed=0,
            settings=_SMALL,
        )


def test_measure_model_fails_when_a_benchmark_image_is_missing(
    phase3_inputs: SimpleNamespace,
) -> None:
    benchmark = phase3_inputs.benchmarks["countbench"]
    missing = p3.CountItem("0" * 64, "dogs", 4, "dogs", "countbench")
    broken = dict(phase3_inputs.benchmarks)
    broken["countbench"] = dataclasses.replace(
        benchmark,
        scan=dataclasses.replace(
            benchmark.scan, items=(*benchmark.scan.items, missing)
        ),
    )

    with pytest.raises(ValueError, match="1 images of countbench are absent"):
        phase3_pipeline.measure_model(
            _StubEncoder(),
            broken,
            phase3_inputs.covariates,
            seed=0,
            settings=_SMALL,
        )


def test_missing_image_errors_name_the_count_benchmark_and_first_hash(
    tmp_path: pathlib.Path, phase3_inputs: SimpleNamespace
) -> None:
    absent = ("0" * 64, "1" * 64)
    expected = "2 images of {} are absent from its shards (first: {})"
    pixmo = _pixmo_benchmark(tmp_path, [(2, "dogs"), (3, "dogs")])
    pixmo = dataclasses.replace(
        pixmo,
        scan=dataclasses.replace(
            pixmo.scan,
            items=(
                *pixmo.scan.items,
                *(
                    p3.CountItem(sha, "dogs", 4, "dogs", "pixmo-test")
                    for sha in absent
                ),
            ),
        ),
    )
    countbench = phase3_inputs.benchmarks["countbench"]
    broken = dict(phase3_inputs.benchmarks)
    broken["countbench"] = dataclasses.replace(
        countbench,
        scan=dataclasses.replace(
            countbench.scan,
            items=(
                *countbench.scan.items,
                *(
                    p3.CountItem(sha, "dogs", 4, "dogs", "countbench")
                    for sha in absent
                ),
            ),
        ),
    )

    with pytest.raises(
        ValueError,
        match=f"^{re.escape(expected.format('pixmo-test', absent[0]))}$",
    ):
        phase3_pipeline.compute_covariates(pixmo, _StubDetector(), batch_size=4)
    with pytest.raises(
        ValueError,
        match=f"^{re.escape(expected.format('countbench', absent[0]))}$",
    ):
        phase3_pipeline.measure_model(
            _StubEncoder(),
            broken,
            phase3_inputs.covariates,
            seed=0,
            settings=_SMALL,
        )


def test_settings_default_to_the_preregistered_sample_sizes() -> None:
    assert (
        phase3_pipeline.Settings().recorded()
        == phase3_decision.preregistered_settings()
    )
    assert _SMALL.recorded()["null_samples"] == 20


def test_read_covariates_returns_the_metrics_of_each_evaluated_benchmark(
    tmp_path: pathlib.Path,
) -> None:
    folder = tmp_path / phase3_pipeline.COVARIATES_RUN
    folder.mkdir()
    for key in phase3_pipeline.EVAL_BENCHMARKS:
        (folder / f"{key}.json").write_text(
            json.dumps({"metrics": {"benchmark": key}, "inputs": {}}),
            encoding="utf-8",
        )

    found = phase3_pipeline.read_covariates(tmp_path)

    assert found == {
        key: {"benchmark": key} for key in phase3_pipeline.EVAL_BENCHMARKS
    }


def test_read_covariates_names_the_missing_file(tmp_path: pathlib.Path) -> None:
    with pytest.raises(
        ValueError, match=r"no covariates at .*countbench\.json"
    ):
        phase3_pipeline.read_covariates(tmp_path)


@pytest.fixture
def git_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers the provenance calls of report.write_step without git."""
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **_: "deadbeef" if args[1] == "rev-parse" else "",
    )


def _model_metrics(
    index: int, *, seed: int = 0, partial_lower: float = 0.1
) -> dict[str, object]:
    rho = 0.6 + 0.01 * index
    bands = {band: 0.2 for band in phase3_decision.NULL_BANDS}
    benches = phase3_decision.DECISION_BENCHMARKS
    p1 = phase3_decision.P1Result(rho, bands, rho, 0.1, partial_lower)
    p3 = phase3_decision.P3Result(
        halves={
            half: {
                bench: phase3_decision.Ranking(rho, bands) for bench in benches
            }
            for half in phase3_decision.HALVES
        },
        held_out_rho=(0.8, 0.8),
        seed_rho_t=(0.7, 0.71, 0.72),
        seed_k3=(True, True, True),
    )
    return {
        "seed": seed,
        "settings": phase3_decision.preregistered_settings(),
        "benchmarks": {
            bench: {
                "p1": {"instrument": dict(_INSTRUMENT[bench]["instrument"])}
            }
            for bench in benches
        },
        "decision_inputs": {
            "p1": {bench: dataclasses.asdict(p1) for bench in benches},
            "p2": {
                rung: {
                    bench: dataclasses.asdict(
                        phase3_decision.P2Result(
                            mae=0.8 + 0.005 * index,
                            mae_b2=1.0,
                            perm_mae_q05=1.2,
                            mae_diff_upper={
                                name: -0.05 - 0.001 * index
                                for name in phase3_decision.REQUIRED_BASELINES[
                                    rung
                                ]
                            },
                            top1_diff_upper=0.02,
                        )
                    )
                    for bench in benches
                }
                for rung in phase3_decision.RUNGS
            },
            "p3": dataclasses.asdict(p3),
        },
    }


_INSTRUMENT = {
    "countbench": {"instrument": {"spearman": 0.9}},
    "pixmo-test": {"instrument": {"spearman": 0.8}},
    "tallyqa-simple": {"instrument": {"spearman": 0.3}},
}


def _write_models(
    results: pathlib.Path, names: tuple[str, ...], **options: Any
) -> None:
    for index, name in enumerate(names):
        report.write_step(
            results,
            phase3_pipeline.RUN,
            name,
            _model_metrics(index, **options),
            inputs={},
            model_spec=None,
            count_kind=None,
            seeds={"seed": 0},
        )


def test_update_decision_writes_the_verdict_once_all_18_ran_at_seed_0(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, phase3_pipeline.PHASE3_MODELS)

    decision = phase3_pipeline.update_decision(
        tmp_path, phase3_pipeline.RUN, _INSTRUMENT
    )

    assert decision is not None
    folder = tmp_path / phase3_pipeline.RUN
    body = json.loads((folder / "decision.json").read_text("utf-8"))
    assert body["metrics"] == json.loads(
        json.dumps(report._json_value(decision.to_dict()))
    )
    assert body["metrics"]["decision"] == decision.decision
    assert body["seeds"] == {"seed": 0}
    assert body["inputs"]["models"] == list(phase3_pipeline.DECISION_MODELS)
    assert body["inputs"]["instrument_rho"] == {
        "pixmo-test": 0.8,
        "tallyqa-simple": 0.3,
    }
    summary = (folder / "summary.md").read_text("utf-8")
    assert summary.startswith(
        f"# Run: phase3\n\nDecision: **{decision.decision}**\n"
    )
    assert phase3_decision.summary_text(decision).strip() in summary
    assert "- [decision.json](decision.json)" in summary
    assert "- [b32-openai.json](b32-openai.json)" in summary


def test_update_decision_names_the_instrument_cause_apart_from_the_axis(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, phase3_pipeline.DECISION_MODELS, partial_lower=-0.1)

    decision = phase3_pipeline.update_decision(
        tmp_path, phase3_pipeline.RUN, _INSTRUMENT
    )

    assert decision is not None
    folder = tmp_path / phase3_pipeline.RUN
    body = json.loads((folder / "decision.json").read_text("utf-8"))["metrics"]
    assert "P1_tallyqa-simple_instrument" in body["failed"]
    assert "P1_pixmo-test_instrument" not in body["failed"]
    assert set(body["t4"]["tallyqa-simple"].values()) == {"not_assessable"}
    assert set(body["t4"]["pixmo-test"].values()) == {"fail"}
    summary = (folder / "summary.md").read_text("utf-8")
    cause = "instrument invalid, Spearman(det_count, N) = 0.300"
    assert cause in summary
    assert f"T4 not assessable ({cause})" in summary
    assert "T4 fails on the axis" in summary


def test_update_decision_waits_for_every_decision_checkpoint(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, phase3_pipeline.DECISION_MODELS[:-1])

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )
    assert not (tmp_path / phase3_pipeline.RUN / "decision.json").exists()


def test_update_decision_clears_a_verdict_once_a_checkpoint_is_not_seed_0(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, phase3_pipeline.DECISION_MODELS)
    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)
    _write_models(tmp_path, phase3_pipeline.DECISION_MODELS[:1], seed=1)

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )
    folder = tmp_path / phase3_pipeline.RUN
    assert not (folder / "decision.json").exists()
    summary = (folder / "summary.md").read_text("utf-8")
    assert "Decision:" not in summary
    assert summary.startswith("# Run: phase3\n\n## Step results\n")


def _load_failure(name: str, seed: int = 0) -> dict[str, object]:
    return phase3_pipeline.load_failure(
        name,
        seed,
        phase3_pipeline.CheckpointError("RuntimeError: weights broken"),
    )


def test_load_failure_records_the_error_without_decision_inputs() -> None:
    record = _load_failure("b32-openai")

    assert record == {
        "model": "b32-openai",
        "seed": 0,
        "load_failed": "RuntimeError: weights broken",
    }


def test_update_decision_fails_a_checkpoint_that_could_not_load(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    names = phase3_pipeline.DECISION_MODELS
    _write_models(tmp_path, names)
    broken = names[0]
    report.write_step(
        tmp_path,
        phase3_pipeline.RUN,
        broken,
        _load_failure(broken),
        inputs={},
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )

    decision = phase3_pipeline.update_decision(
        tmp_path, phase3_pipeline.RUN, _INSTRUMENT
    )

    assert decision is not None
    assert not any(decision.models[broken].values())
    assert all(decision.models[name]["P3"] for name in names[1:])
    assert "P3: no result, counts as failing." in decision.failures[broken]
    measured = {
        name: _model_metrics(index)
        for index, name in enumerate(names)
        if name != broken
    }
    p1, p2, p3_inputs = phase3_pipeline._decision_inputs(measured)
    missing = phase3_decision.decide_phase3(
        p1,
        p2,
        p3_inputs,
        {
            bench: _INSTRUMENT[bench]["instrument"]["spearman"]
            for bench in phase3_decision.DECISION_BENCHMARKS
        },
        settings=phase3_decision.preregistered_settings(),
    )
    assert decision.to_dict() == missing.to_dict()
    folder = tmp_path / phase3_pipeline.RUN
    body = json.loads((folder / "decision.json").read_text("utf-8"))
    assert body["inputs"]["load_failed"] == [broken]
    assert body["inputs"]["models"] == list(names)
    assert body["metrics"]["decision"] == decision.decision


def test_update_decision_ignores_a_load_failure_of_another_seed(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    names = phase3_pipeline.DECISION_MODELS
    _write_models(tmp_path, names[1:])
    report.write_step(
        tmp_path,
        phase3_pipeline.RUN,
        names[0],
        _load_failure(names[0], seed=1),
        inputs={},
        model_spec=None,
        count_kind=None,
        seeds={"seed": 1},
    )

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )


def test_update_decision_lists_no_failed_checkpoint_when_all_loaded(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, phase3_pipeline.DECISION_MODELS)

    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)

    folder = tmp_path / phase3_pipeline.RUN
    body = json.loads((folder / "decision.json").read_text("utf-8"))
    assert body["inputs"]["load_failed"] == []


def test_update_decision_refuses_checkpoints_with_differing_settings(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    names = phase3_pipeline.DECISION_MODELS
    _write_models(tmp_path, names)
    metrics = _model_metrics(0)
    metrics["settings"] = {**phase3_decision.preregistered_settings()}
    metrics["settings"]["bootstrap"] = 10
    report.write_step(
        tmp_path,
        phase3_pipeline.RUN,
        names[-1],
        metrics,
        inputs={},
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )

    with pytest.raises(ValueError, match="differ in their settings"):
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )


def test_checkpoint_errors_name_the_type_and_message_of_the_failure() -> None:
    with (
        pytest.raises(phase3_pipeline.CheckpointError) as caught,
        phase3_pipeline.checkpoint_errors(),
    ):
        raise RuntimeError("size mismatch for visual.proj")

    assert str(caught.value) == "RuntimeError: size mismatch for visual.proj"
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_checkpoint_errors_let_a_failing_input_through_unchanged() -> None:
    def images() -> Any:
        yield 1
        raise ValueError("2 images of pixmo-test are unreadable")

    def embed(items: Any) -> list[int]:
        return list(items)

    with (
        pytest.raises(ValueError, match="2 images of pixmo-test"),
        phase3_pipeline.checkpoint_errors(),
    ):
        embed(phase3_pipeline.checkpoint_inputs(images()))


def test_phase3_command_writes_the_verdict_when_a_checkpoint_fails_to_load(
    tmp_path: pathlib.Path,
    git_stub: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    names = phase3_pipeline.DECISION_MODELS
    broken = names[4]
    monkeypatch.setenv("CLIPFAM_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(
        phase3_pipeline, "read_covariates", lambda results_dir: _INSTRUMENT
    )
    monkeypatch.setattr(phase3_pipeline, "load_benchmarks", lambda: {})
    monkeypatch.setattr(p3, "fetch_model_files", lambda spec: ())

    def load(spec: Any, device: str) -> Any:
        if spec.name == broken:
            raise RuntimeError("Error(s) in loading state_dict")
        return SimpleNamespace(logit_scale=50.0)

    def measure(encoder: Any, *args: Any, seed: int, **_: Any) -> Any:
        name = encoder._run.spec.name
        encoder.logit_scale()
        return _model_metrics(names.index(name) if name in names else 0)

    monkeypatch.setattr(cli.models, "load_model", load)
    monkeypatch.setattr(phase3_pipeline, "measure_model", measure)

    assert cli.main(["phase3", "--model", "all", "--device", "cpu"]) == 1

    folder = tmp_path / phase3_pipeline.RUN
    failure = json.loads((folder / f"{broken}.json").read_text("utf-8"))
    assert failure["metrics"]["load_failed"] == (
        "RuntimeError: Error(s) in loading state_dict"
    )
    assert "decision_inputs" not in failure["metrics"]
    body = json.loads((folder / "decision.json").read_text("utf-8"))
    assert body["inputs"]["load_failed"] == [broken]
    assert not any(body["metrics"]["models"][broken].values())
    assert all(body["metrics"]["models"][name]["P3"] for name in names[:4])
    assert (
        "P3: no result, counts as failing."
        in (body["metrics"]["failures"][broken])
    )
    summary = (folder / "summary.md").read_text("utf-8")
    assert summary.startswith(
        f"# Run: phase3\n\nDecision: **{body['metrics']['decision']}**\n"
    )
    assert broken in capsys.readouterr().err


def test_update_decision_refuses_a_checkpoint_measured_with_other_covariates(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    names = phase3_pipeline.DECISION_MODELS
    _write_models(tmp_path, names)
    metrics = _model_metrics(3)
    metrics["benchmarks"]["pixmo-test"]["p1"]["instrument"] = {"spearman": 0.7}
    report.write_step(
        tmp_path,
        phase3_pipeline.RUN,
        names[3],
        metrics,
        inputs={},
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )

    with pytest.raises(
        ValueError,
        match=(
            f"^{names[3]} was measured with other covariates on pixmo-test; "
            "rerun it$"
        ),
    ):
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )

    assert not (tmp_path / phase3_pipeline.RUN / "decision.json").exists()


def test_checkpoint_errors_let_disk_and_memory_errors_through() -> None:
    for error in (
        OSError("No space left on device"),
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
    ):
        with (
            pytest.raises(type(error)) as caught,
            phase3_pipeline.checkpoint_errors(),
        ):
            raise error
        assert caught.value is error


class _WordStartEncoder(_StubEncoder):
    """Counts tokens like a tokenizer without a dummy prefix (SigLIP2).

    A word costs one token, except "thirteen" at the start of a text: it
    lacks the word-start marker it carries inside a caption and splits in
    two.
    """

    def captions(self, texts: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        counts = [
            len(text.split()) + (text.split()[0] == "thirteen")
            for text in texts
        ]
        return self.embed_texts(texts), np.array(counts)


def test_scale_counts_numeral_tokens_in_their_caption_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found: dict[str, int] = {}

    def caption_scale(
        raw: Any, wide: Any, numeral_tokens: dict[str, int], **_: Any
    ) -> dict[str, object]:
        found.update(numeral_tokens)
        return {}

    scale = phase3_pipeline.phase3_scale_confounds
    monkeypatch.setattr(scale, "caption_scale", caption_scale)
    monkeypatch.setattr(scale, "image_controls", lambda *_, **__: {})

    phase3_pipeline._scale(
        _WordStartEncoder(), np.zeros(8), {}, phase3_pipeline.Settings(), 0
    )

    rows = [
        caption
        for caption in captions_wide.wide_count_captions()
        if caption.numeral == "thirteen"
    ]
    opening = sum(caption.text.startswith("thirteen") for caption in rows)
    assert 0 < opening < len(rows)
    assert len(found) == 200
    assert found["thirteen"] == pytest.approx(1 + opening / len(rows))
    assert found["seven"] == 1
    assert found["7"] == 1
