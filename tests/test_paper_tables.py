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


def test_build_tables_returns_t1_to_t12_and_the_labels(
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
        "t9_phase5_step_a",
        "t10_phase5_step_b",
        "t11_phase6_stage6a_audit",
        "t12_phase6_casp_confirmatory",
        "t12b_phase6_casp_per_count",
        "t12c_phase6_dev_wise_ft",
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
    assert {
        "t9_phase5_step_a.md",
        "t10_phase5_step_b.md",
        "t11_phase6_stage6a_audit.md",
        "t12_phase6_casp_confirmatory.md",
        "t12b_phase6_casp_per_count.md",
        "t12c_phase6_dev_wise_ft.md",
    } <= names


def test_t9_phase5_step_a_lists_all_26_encoders(
    built: dict[str, object],
) -> None:
    table = built["t9_phase5_step_a"]
    so400m = _row(table, "siglip2-so400m-384")
    base = _row(table, "siglip2-b16-webli")
    vismin = _row(table, "vismin-l14")
    counter = _row(table, "b32-laion2b-countercurate")

    assert len(table.rows) == 26  # type: ignore[attr-defined]
    assert _cell(table, so400m, "group") == "g_frozen"
    assert _cell(table, so400m, "t2_correct") == "378/491"
    assert _cell(table, so400m, "t2_top1_pct") == "76.99"
    assert _cell(table, so400m, "t1_rho_wc") == "0.313"
    assert _cell(table, so400m, "t3_rho_wc") == "0.149"
    assert _cell(table, so400m, "d_probe_rho_wc") == "0.357"
    assert _cell(table, base, "t2_correct") == "287/491"
    assert _cell(table, vismin, "group") == "g_tuned"
    assert _cell(table, vismin, "t2_correct") == "201/491"
    assert _cell(table, counter, "group") == "g_tuned"
    assert _cell(table, counter, "t2_correct") == "167/491"


def test_t10_phase5_step_b_reports_b0_and_tier_c_arms(
    built: dict[str, object],
) -> None:
    table = built["t10_phase5_step_b"]
    b0 = _row(table, "B0 (siglip2-b16-webli)")
    b4a = _row(table, "B4a")
    b4b = _row(table, "B4b")

    assert len(table.rows) == 3  # type: ignore[attr-defined]
    assert _cell(table, b0, "t2_correct") == "287/491"
    assert _cell(table, b0, "in1k_50k_pct") == "78.488"
    assert _cell(table, b0, "flickr_r1_pct") == "79.16"
    assert _cell(table, b4a, "t2_correct") == "230/491"
    assert "(37 vs 94)" in _cell(table, b4a, "h1_mcnemar_p")
    assert _cell(table, b4a, "in1k_drop_pts") == "5.650"
    assert _cell(table, b4a, "flickr_drop_pts") == "10.60"
    assert _cell(table, b4a, "guards_hold") == "no"
    assert _cell(table, b4b, "t2_correct") == "239/491"
    assert "(52 vs 100)" in _cell(table, b4b, "h1_mcnemar_p")
    assert _cell(table, b4b, "t1_rho_wc") == "0.5660"
    assert _cell(table, b4b, "t3_rho_wc") == "0.3563"
    assert _cell(table, b4b, "in1k_drop_pts") == "2.948"
    assert _cell(table, b4b, "flickr_drop_pts") == "7.72"
    assert _cell(table, b4b, "guards_hold") == "no"
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "0.025" in joined_notes


def test_t11_phase6_stage6a_audit_and_transparent_anchor_footnote(
    built: dict[str, object],
) -> None:
    table = built["t11_phase6_stage6a_audit"]
    gopt = _row(table, "siglip2-gopt-384")
    fgclip2 = _row(table, "fg-clip2-so400m")
    anchor = _row(table, "siglip2-so400m-384")

    assert len(table.rows) == 6  # type: ignore[attr-defined]
    assert _cell(table, gopt, "t2_correct") == "407/491"
    assert _cell(table, gopt, "t2_top1_pct") == "82.89"
    assert _cell(table, gopt, "t4_correct") == "118/450"
    assert _cell(table, gopt, "in1k_50k_pct") == "84.976"
    assert _cell(table, gopt, "flickr_r1_pct") == "84.08"
    assert _cell(table, fgclip2, "t2_correct") == "383/491"
    assert _cell(table, fgclip2, "t4_correct") == "129/450"
    assert _cell(table, fgclip2, "flickr_r1_pct") == "85.50"
    assert _cell(table, anchor, "t2_correct") == "378/491*"
    assert _cell(table, anchor, "t4_correct") == "108/450"
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "378/491" in joined_notes
    assert "377/491" in joined_notes
    assert "1 differing prediction out of 491" in joined_notes
    assert "siglip2-so400m-384" in joined_notes


def test_t12_phase6_casp_confirmatory_reports_all_endpoints(
    built: dict[str, object],
) -> None:
    table = built["t12_phase6_casp_confirmatory"]
    t2 = _row(table, "T2 CountBench-491 (vs C**_frozen / base)")
    paiss = _row(table, "T2 CountBench-491 (vs Paiss dominance)")
    t1 = _row(table, "T1 coco-fresh (rho_wc)")
    t3 = _row(table, "T3 pixmo-points (rho_wc)")
    t3_tr = _row(table, "T3 unseen 5-cat transfer (rho_wc)")
    t4_base = _row(table, "T4 sealed TallyQA-VG (vs C**_frozen / base)")
    t4_fg = _row(table, "T4 sealed TallyQA-VG (vs top frozen fg-clip2-so400m)")
    in1k = _row(table, "Guard: ImageNet-1k val (50k top-1)")
    flickr = _row(table, "Guard: Flickr30k 1k (T2I R@1)")

    assert "9 of 9 criteria passed" in table.title  # type: ignore[attr-defined]
    assert "438/491 (89.21%" in _cell(table, t2, "casp_r1")
    assert "Wilson 95% CI [86.15%, 91.65%]" in _cell(table, t2, "casp_r1")
    assert _cell(table, t2, "delta_or_ci") == "+31 items"
    assert "6.53e-05" in _cell(table, t2, "test_statistic")
    assert "+27" in _cell(table, paiss, "delta_or_ci")
    assert "one-sided" in _cell(table, paiss, "test_statistic")
    assert "1.26e-08" in _cell(table, paiss, "test_statistic")
    assert _cell(table, t1, "casp_r1") == "0.4787"
    assert _cell(table, t3, "casp_r1") == "0.3562"
    assert _cell(table, t3_tr, "casp_r1") == "0.2797"
    assert "152/450 (33.78%" in _cell(table, t4_base, "casp_r1")
    assert "Wilson 95% CI [29.56%, 38.27%]" in _cell(table, t4_base, "casp_r1")
    assert _cell(table, t4_base, "delta_or_ci") == "+34 items"
    assert "0.00169" in _cell(table, t4_base, "test_statistic")
    assert "0.0451" in _cell(table, t4_fg, "test_statistic")
    assert _cell(table, t4_fg, "bound_or_probe") == "exploratory, unadjusted"
    assert _cell(table, t4_fg, "passed") == "n/a (exploratory)"
    assert "84.982%" in _cell(table, in1k, "casp_r1")
    assert "-0.006 pts" in _cell(table, in1k, "delta_or_ci")
    assert "83.98%" in _cell(table, flickr, "casp_r1")
    assert "0.10 pts" in _cell(table, flickr, "delta_or_ci")
    pre_reg_rows = [row for row in table.rows if row[0] != t4_fg[0]]  # type: ignore[attr-defined]
    assert len(pre_reg_rows) == 8
    assert all(_cell(table, row, "passed") == "yes" for row in pre_reg_rows)
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "11 of 11 verdict keys" in joined_notes


def test_t12b_phase6_casp_per_count_covers_n2_to_n10_and_total(
    built: dict[str, object],
) -> None:
    table = built["t12b_phase6_casp_per_count"]
    n2 = _row(table, "2")
    n9 = _row(table, "9")
    n10 = _row(table, "10")
    total = _row(table, "total")

    assert len(table.rows) == 10  # type: ignore[attr-defined]
    assert _cell(table, n2, "t2_casp_r1_pct") == "96.30"
    assert _cell(table, n9, "t2_casp_r1_pct") == "90.00"
    assert _cell(table, n10, "t2_casp_r1_pct") == "77.78"
    assert _cell(table, total, "t2_items") == "491"
    assert _cell(table, total, "t2_casp_r1_correct") == "438"
    assert _cell(table, total, "t4_items") == "450"
    assert _cell(table, total, "t4_gopt_base_pct") == "26.22"
    assert _cell(table, total, "t4_fgclip2_pct") == "28.67"
    assert _cell(table, total, "t4_casp_r1_pct") == "33.78"


def test_t12c_phase6_dev_wise_ft_reports_trajectory_and_selection(
    built: dict[str, object],
) -> None:
    table = built["t12c_phase6_dev_wise_ft"]
    base = _row(table, "train", "0")
    raw200 = _row(table, "train", "200")
    selected = _row(table, "wise-ft (selected)", "200")

    assert _cell(table, base, "d_nat_top1_pct") == "28.89"
    assert _cell(table, base, "d_ret_r1_pct") == "73.40"
    assert _cell(table, raw200, "d_nat_top1_pct") == "44.00"
    assert _cell(table, raw200, "d_ret_drop_pts") == "1.10"
    assert _cell(table, selected, "alpha_vis") == "0.90"
    assert _cell(table, selected, "alpha_text") == "1.00"
    assert _cell(table, selected, "d_nat_top1_pct") == "44.00"
    assert _cell(table, selected, "d_b_rho_wc") == "0.5146"
    assert _cell(table, selected, "d_ret_r1_pct") == "73.00"
    assert _cell(table, selected, "d_ret_drop_pts") == "0.40"


def test_exact_mcnemar_p_edge_cases() -> None:
    tables = _module("paper_tables")

    assert tables._exact_mcnemar_p(0, 0) == 1.0
    assert tables._exact_mcnemar_p(5, 5) == 1.0
    assert tables._exact_mcnemar_p(72, 49) == pytest.approx(
        0.045051739725735895, rel=1e-9
    )
    assert tables._exact_mcnemar_p(45, 14) == pytest.approx(
        6.530630444913366e-05, rel=1e-9
    )
    assert tables._exact_mcnemar_p(600, 600) == 1.0
