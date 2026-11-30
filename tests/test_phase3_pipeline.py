"""Tests the Phase 3 orchestration on tiny local fixtures and stub towers."""

import pathlib
from typing import Any

import pyarrow as pa
from pyarrow import parquet
import pytest

from clipfam import fetch
from clipfam import phase3_pipeline
from clipfam import phase3_registry as p3
from clipfam import realbench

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
    assert result.integrity["pixmo-test"] == {"rows": 464, "matched": 464}
    assert result.integrity["tallyqa-simple"]["rows_considered"] == 22_262
