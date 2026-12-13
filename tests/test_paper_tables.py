"""Tests for the read-only paper tables built from tracked result files."""

import importlib
import json
import pathlib
import sys
from types import ModuleType

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = ROOT / "scripts" / "paper"
A33 = (
    "Amendment A33: the memo section 7 secondary labels were specified but "
    "not emitted by the pipeline; they are derived here post hoc from "
    "committed fields by the memo's rule text; no verdict depends on them."
)


def _module(name: str) -> ModuleType:
    if str(PAPER) not in sys.path:
        sys.path.insert(0, str(PAPER))
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def data() -> ModuleType:
    return _module("paper_data")


@pytest.fixture(scope="module")
def tables() -> ModuleType:
    return _module("paper_tables")


@pytest.fixture(scope="module")
def built(tables: ModuleType) -> dict[str, object]:
    return {table.name: table for table in tables.build_tables(ROOT)}


def _row(table: object, *keys: str) -> list[str]:
    columns = table.columns  # type: ignore[attr-defined]
    rows = table.rows  # type: ignore[attr-defined]
    matches = [
        row for row in rows if all(key in row[: len(columns)] for key in keys)
    ]
    assert len(matches) == 1, (keys, matches)
    return list(matches[0])


def _cell(table: object, row: list[str], column: str) -> str:
    return row[table.columns.index(column)]  # type: ignore[attr-defined]


def test_tracked_results_lists_the_committed_files(data: ModuleType) -> None:
    tracked = data.tracked_results(ROOT)

    assert len(tracked) == 175
    assert "results/phase4/decision.json" in tracked
    assert "results/phase5-step-a/decision.json" in tracked
    assert "results/phase5-step-b/decision.json" in tracked
    assert "results/phase6-audit/summary.json" in tracked
    assert "results/phase6-casp/casp-r1/confirmatory.json" in tracked
    assert all(path.startswith("results/") for path in tracked)


def test_loader_refuses_an_untracked_path(data: ModuleType) -> None:
    source = data.Results(ROOT)

    with pytest.raises(ValueError, match="not tracked"):
        source.json("results/phase4/missing.json")
    with pytest.raises(ValueError, match="not tracked"):
        source.text("pyproject.toml")


def test_build_tables_returns_t1_to_t8_and_the_labels(
    built: dict[str, object],
) -> None:
    assert set(built) == {
        "t1_phase_history",
        "t2_checkpoints",
        "t3_phase4_conditions",
        "t3_phase4_random_intercepts",
        "t4_benchmark_sets",
        "t5_secondary_summary",
        "t6_pixmo_audit",
        "t7_phase3_conditions",
        "t7_phase3_secondary",
        "t8_number_conditions",
        "t8_number_models",
        "t8_countbench_models",
        "secondary_labels",
    }


@pytest.mark.parametrize(
    ("benchmark", "statistic", "median"),
    [
        ("coco-fresh", "axis rho_wc(p)", "0.263"),
        ("coco-fresh", "largest null q95", "0.210"),
        ("coco-fresh", "S2 zero-shot rho_wc", "0.263"),
        ("coco-fresh", "S1 probe rho_wc", "0.328"),
        ("coco-fresh", "S3 refit rho_wc(w_2to10)", "0.258"),
        ("pixmo-points", "axis rho_wc(p)", "0.151"),
        ("pixmo-points", "S1 probe rho_wc", "0.144"),
        ("pixmo-points", "S2 zero-shot rho_wc", "0.139"),
        ("coco-prominent", "S4 rho_wc(p)", "0.332"),
        ("pixmo-mixed", "S7 rho_wc(p)", "0.366"),
    ],
)
def test_t5_reports_the_published_medians(
    built: dict[str, object], benchmark: str, statistic: str, median: str
) -> None:
    table = built["t5_secondary_summary"]
    row = _row(table, benchmark, statistic)

    assert _cell(table, row, "median") == median
    assert _cell(table, row, "checkpoints") == "18"


def test_t5_reports_the_probe_counts(built: dict[str, object]) -> None:
    table = built["t5_secondary_summary"]
    fresh = _row(table, "coco-fresh", "S1 probe rho_wc")
    points = _row(table, "pixmo-points", "S1 probe rho_wc")

    assert _cell(table, fresh, "count") == "18 of 18 at least 0.30"
    assert _cell(table, points, "count") == "0 of 18 at least 0.30"
    assert table.title.startswith("T5 (secondary)")  # type: ignore[attr-defined]


def test_secondary_labels_follow_the_memo_rules(
    built: dict[str, object],
) -> None:
    table = built["secondary_labels"]
    labels = {
        (_cell(table, row, "rule"), _cell(table, row, "benchmark")): _cell(
            table, row, "label"
        )
        for row in table.rows  # type: ignore[attr-defined]
    }

    assert labels == {
        ("S1", "coco-fresh"): "secondary: axis_fails_probe_passes",
        ("S1", "pixmo-points"): "secondary: no_linear_signal",
        ("S3", "coco-fresh"): "secondary: refit_no_gain",
        ("S3", "pixmo-points"): "secondary: refit_no_gain",
        ("S4", "coco-prominent"): "secondary: prominence_dependent",
    }
    assert A33 in table.notes  # type: ignore[attr-defined]


def test_secondary_label_inputs_name_the_fields_and_counts(
    built: dict[str, object],
) -> None:
    table = built["secondary_labels"]
    s1 = _cell(table, _row(table, "S1", "pixmo-points"), "inputs")
    s3 = _cell(table, _row(table, "S3", "coco-fresh"), "inputs")
    s4 = _cell(table, _row(table, "S4", "coco-prominent"), "inputs")

    assert "q4.probe.rho_wc" in s1
    assert "0 of 18" in s1
    assert "numerically above the probe in 15 of 18" in s1
    assert "q5.difference.low above 0 in 0 of 18" in s3
    assert "w_2to10 passes T1 and T2 in 1 of 18" in s3
    assert "coco-prominent passes T1 and T2 in 17 of 18" in s4
    assert "coco-fresh passes T1 and T2 in 1 of 18" in s4


def test_t1_lists_the_seven_decisions_in_order(
    built: dict[str, object],
) -> None:
    table = built["t1_phase_history"]
    decisions = [
        (row[0], row[table.columns.index("decision")])  # type: ignore[attr-defined]
        for row in table.rows  # type: ignore[attr-defined]
    ]

    assert decisions == [
        ("pilot", "kill"),
        ("gates", "move to P3"),
        ("number", "kill"),
        ("number-replication", "continue"),
        ("countbench", "continue"),
        ("phase3", "kill"),
        ("phase4", "kill"),
    ]


def test_t2_lists_eighteen_checkpoints_in_seven_lineages(
    built: dict[str, object],
) -> None:
    table = built["t2_checkpoints"]
    row = _row(table, "b32-openai")

    assert len(table.rows) == 18  # type: ignore[attr-defined]
    assert len({_cell(table, r, "lineage") for r in table.rows}) == 7  # type: ignore[attr-defined]
    assert _cell(table, row, "architecture") == "ViT-B-32"
    assert _cell(table, row, "revision") == (
        "a6f597a30f7b82c51704746581f9a4e41421e878"
    )


def test_t3_lists_the_fifteen_conditions(built: dict[str, object]) -> None:
    table = built["t3_phase4_conditions"]
    count = _row(table, "P1_coco-fresh_count")
    intercepts = built["t3_phase4_random_intercepts"]
    fresh = _row(intercepts, "P1_coco-fresh")

    assert len(table.rows) == 15  # type: ignore[attr-defined]
    assert _cell(table, count, "passed") == "no"
    assert _cell(intercepts, fresh, "mu") == "0.0544"
    assert _cell(intercepts, fresh, "p") == "6.41e-06"


def test_t4_lists_the_four_sets(built: dict[str, object]) -> None:
    table = built["t4_benchmark_sets"]
    fresh = _row(table, "coco-fresh")

    assert [row[0] for row in table.rows] == [  # type: ignore[attr-defined]
        "coco-fresh",
        "pixmo-points",
        "coco-prominent",
        "pixmo-mixed",
    ]
    assert _cell(table, fresh, "categories") == "24"
    assert _cell(table, fresh, "ranking") == "4635"
    assert _cell(table, fresh, "boundary") == "3090"
    assert _cell(table, fresh, "images") == "6731"
    assert _cell(table, fresh, "status") == "available"


def test_t6_counts_the_audit_items(built: dict[str, object]) -> None:
    table = built["t6_pixmo_audit"]
    audit = json.loads(
        (ROOT / "results" / "phase4-fetch" / "audit.json").read_text("utf-8")
    )
    total = _row(table, "total")

    assert "exploratory, outside every verdict" in table.title  # type: ignore[attr-defined]
    assert _cell(table, total, "items") == str(len(audit["items"]))


def test_t7_lists_the_phase3_conditions(built: dict[str, object]) -> None:
    table = built["t7_phase3_conditions"]
    row = _row(table, "P1_tallyqa-simple_count")

    assert len(table.rows) == 19  # type: ignore[attr-defined]
    assert _cell(table, row, "passed") == "no"


def test_t8_reports_the_earlier_phases(built: dict[str, object]) -> None:
    models = built["t8_number_models"]
    laion = _row(models, "number", "b32-laion400m-e32")
    countbench = built["t8_countbench_models"]
    openai = _row(countbench, "b32-openai")

    assert _cell(models, laion, "rho_T") == "0.516"
    assert _cell(models, laion, "random q95") == "0.616"
    assert len(countbench.rows) == 10  # type: ignore[attr-defined]
    assert _cell(countbench, openai, "rho") == "0.721"
    assert _cell(countbench, openai, "delta MAE") == "-0.218"


def test_tables_are_written_as_markdown_and_csv_under_the_output(
    tables: ModuleType, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "reports" / "paper"

    written = tables.write_tables(tables.build_tables(ROOT), out)

    assert written
    assert all(path.resolve().is_relative_to(out.resolve()) for path in written)
    names = {path.name for path in written}
    assert {"t5_secondary_summary.md", "t5_secondary_summary.csv"} <= names
    assert {"secondary_labels.md", "secondary_labels.csv"} <= names
    on_disk = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert on_disk == set(written)
    assert A33 in (out / "secondary_labels.md").read_text("utf-8")
