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

    assert len(tracked) == 352
    assert "results/phase4/decision.json" in tracked
    assert "results/phase5-step-a/decision.json" in tracked
    assert "results/phase5-step-b/decision.json" in tracked
    assert "results/phase6-audit/summary.json" in tracked
    assert "results/phase6-casp/casp-r1/confirmatory.json" in tracked
    assert "results/phase7-audit/summary.json" in tracked
    assert "results/phase7-audit/so400m-frozen-50k.json" in tracked
    assert "results/phase7-diagnostics/merged-parity.json" in tracked
    assert "results/phase7-casp/p7-abl-std-lora/eval_merged.json" in tracked
    assert "results/phase7-casp/p7-abl-no-distill/eval_merged.json" in tracked
    assert "results/phase7-casp/p7-casp-gopt-seed1/eval_merged.json" in tracked
    assert "results/phase7-casp/p7-casp-gopt-seed2/eval_merged.json" in tracked
    assert (
        "results/phase7-casp/p7-casp-so400m-seed0/eval_merged.json" in tracked
    )
    assert "results/phase7-stage7c/decision.json" in tracked
    assert "results/phase7-stage7e/decision.json" in tracked
    assert "results/phase7-stage7e/controls.json" in tracked
    assert "results/phase7-stage7e/gate.json" in tracked
    assert "results/phase7-stage7f/coco-counts.json" in tracked
    assert "results/phase7-stage7f/vismin.json" in tracked
    # The per-item cosines stay out of git; none of them comes from T4.
    assert not any("phase7-stage7c/scores" in path for path in tracked)
    assert not any("phase7-stage7e/scores" in path for path in tracked)
    assert not any("phase7-stage7f/scores" in path for path in tracked)
    assert not any("phase7-stage7f/vectors" in path for path in tracked)
    assert not any(
        path.startswith("results/phase7-stage7e/") and path.endswith(".npz")
        for path in tracked
    )
    assert all(path.startswith("results/") for path in tracked)


def test_loader_refuses_an_untracked_path(data: ModuleType) -> None:
    source = data.Results(ROOT)

    with pytest.raises(ValueError, match="not tracked"):
        source.json("results/phase4/missing.json")
    with pytest.raises(ValueError, match="not tracked"):
        source.text("pyproject.toml")


def test_build_tables_returns_t1_to_t17_and_the_labels(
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
        "t13_phase7_audit",
        "t14_phase7_casp_arms",
        "t15a_phase7_param_accounting",
        "t15b_phase7_merged_parity_and_tied_alpha",
        "t15c_phase7_matched_probes",
        "t15d_phase7_fixed_axis_and_t4_overlap",
        "t16a_stage7c_arms",
        "t16b_stage7c_controls",
        "t16c_stage7c_wordings",
        "t16d_stage7c_decisions",
        "t16e_stage7c_added_encoder",
        "t17a_stage7e_arms",
        "t17b_stage7e_controls",
        "t17c_stage7e_sampling",
        "t17d_stage7e_decisions",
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
        "t13_phase7_audit.md",
        "t14_phase7_casp_arms.md",
        "t15a_phase7_param_accounting.md",
        "t15b_phase7_merged_parity_and_tied_alpha.md",
        "t15c_phase7_matched_probes.md",
        "t15d_phase7_fixed_axis_and_t4_overlap.md",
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
    assert "Family level = 0.050" in joined_notes
    assert "per-arm level = 0.025 (Bonferroni over 2 arms)" in joined_notes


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
    t3_tr = _row(table, "T3 held-out 5-cat transfer (rho_wc)")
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


def test_t13_phase7_audit_lists_six_candidates_and_notes(
    built: dict[str, object],
) -> None:
    table = built["t13_phase7_audit"]
    tulip = _row(table, "tulip-g16-384")
    radio = _row(table, "c-radiov4-h-siglip2g")
    tips = _row(table, "tipsv2-g14")

    assert len(table.rows) == 6  # type: ignore[attr-defined]
    assert [row[0] for row in table.rows] == [  # type: ignore[attr-defined]
        "tulip-g16-384",
        "c-radiov4-h-siglip2g",
        "mobileclip2-s4",
        "tulip-so400m-14-384",
        "tipsv2-so400m14",
        "tipsv2-g14",
    ]
    assert _cell(table, tulip, "corpus") == "SigLIP + generative aug + recon"
    assert _cell(table, tulip, "license") == "mit"
    assert _cell(table, tulip, "params_m") == "1703.5"
    assert _cell(table, tulip, "parity_10k_pct") == "85.36"
    assert _cell(table, tulip, "in1k_50k_pct") == "85.054"
    assert _cell(table, tulip, "flickr_r1_pct") == "84.60"
    assert _cell(table, tulip, "t2_correct") == "407/491"
    assert _cell(table, tulip, "t2_top1_pct") == "82.89"
    assert _cell(table, tulip, "t1_rho_wc") == "0.3227"
    assert _cell(table, tulip, "t3_rho_wc") == "0.2244"
    assert _cell(table, tulip, "t4_correct") == "124/450"
    assert _cell(table, tulip, "t4_top1_pct") == "27.56"
    assert _cell(table, radio, "in1k_50k_pct") == "-"
    assert _cell(table, radio, "t2_correct") == "314/491"
    assert _cell(table, radio, "t4_correct") == "119/450"
    assert _cell(table, tips, "params_m") == "1525.1"
    assert _cell(table, tips, "t2_correct") == "214/491"
    assert _cell(table, tips, "t4_correct") == "99/450"
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "any_beats_frozen_siglip2_gopt_t2 = no" in joined_notes
    assert "any_beats_casp_t2 = no" in joined_notes
    assert "any_beats_casp_t4 = no" in joined_notes
    assert "407/491" in joined_notes
    assert "438/491" in joined_notes
    assert "152/450" in joined_notes
    assert "84.196%" in joined_notes
    assert "42,098/50,000" in joined_notes
    assert "83.74%" in joined_notes
    assert "4,187/5,000" in joined_notes
    assert "25 encoders scored" in joined_notes
    assert "siglip2-l16-256-webli" in joined_notes
    assert "115/450" in joined_notes


def test_t14_phase7_casp_arms_lists_reference_and_tracked_arms(
    built: dict[str, object],
) -> None:
    table = built["t14_phase7_casp_arms"]
    ref = _row(table, "casp-r1")
    std_lora = _row(table, "p7-abl-std-lora")
    no_sp = _row(table, "p7-abl-no-spatial")
    no_comp = _row(table, "p7-abl-no-composites")
    frozen = _row(table, "p7-abl-frozen-pool")
    no_emd = _row(table, "p7-abl-no-emd")
    no_distill = _row(table, "p7-abl-no-distill")
    seed1 = _row(table, "p7-casp-gopt-seed1")
    seed2 = _row(table, "p7-casp-gopt-seed2")
    so400m = _row(table, "p7-casp-so400m-seed0")

    assert [row[0] for row in table.rows] == [  # type: ignore[attr-defined]
        "casp-r1",
        "p7-abl-std-lora",
        "p7-abl-no-spatial",
        "p7-abl-no-composites",
        "p7-abl-frozen-pool",
        "p7-abl-no-emd",
        "p7-abl-no-distill",
        "p7-casp-gopt-seed1",
        "p7-casp-gopt-seed2",
        "p7-casp-so400m-seed0",
    ]
    assert _cell(table, ref, "mode") == "casp"
    assert _cell(table, ref, "base") == "siglip2-gopt-384"
    assert _cell(table, ref, "steps") == "1200"
    assert _cell(table, ref, "ckpt_step") == "200"
    assert _cell(table, ref, "alpha_vis") == "0.90"
    assert _cell(table, ref, "alpha_text") == "1.00"
    assert _cell(table, ref, "t2_correct") == "438/491"
    assert _cell(table, ref, "t2_mcnemar_vs_base_p") == "6.53e-05"
    assert _cell(table, ref, "t2_mcnemar_vs_casp_r1_p") == "ref"
    assert _cell(table, ref, "t4_correct") == "152/450"
    assert _cell(table, ref, "t4_mcnemar_vs_base_p") == "0.00169"
    assert _cell(table, ref, "t4_mcnemar_vs_casp_r1_p") == "ref"
    assert _cell(table, ref, "t1_rho_wc") == "0.4787"
    assert _cell(table, ref, "t3_rho_wc") == "0.3562"
    assert _cell(table, ref, "t3_5cat_rho_wc") == "0.2797"
    assert _cell(table, ref, "in1k_10k_pct") == "85.34"
    assert _cell(table, ref, "in1k_50k_pct") == "84.982"
    assert _cell(table, ref, "flickr_r1_pct") == "83.98"

    assert _cell(table, std_lora, "mode") == "std_lora"
    assert _cell(table, std_lora, "steps") == "400"
    assert _cell(table, std_lora, "ckpt_step") == "200"
    assert _cell(table, std_lora, "alpha_vis") == "0.90"
    assert _cell(table, std_lora, "alpha_text") == "0.90"
    assert _cell(table, std_lora, "t2_correct") == "427/491"
    assert _cell(table, std_lora, "t2_mcnemar_vs_base_p") == "0.0225"
    assert _cell(table, std_lora, "t2_mcnemar_vs_casp_r1_p") == "0.0801"
    assert _cell(table, std_lora, "t4_correct") == "162/450"
    assert _cell(table, std_lora, "t4_mcnemar_vs_base_p") == "8.41e-05"
    assert _cell(table, std_lora, "t4_mcnemar_vs_casp_r1_p") == "0.289"
    assert _cell(table, std_lora, "t1_rho_wc") == "0.4871"
    assert _cell(table, std_lora, "t3_rho_wc") == "0.3597"
    assert _cell(table, std_lora, "t3_5cat_rho_wc") == "0.2833"
    assert _cell(table, std_lora, "in1k_10k_pct") == "85.27"
    assert _cell(table, std_lora, "in1k_50k_pct") == "-"
    assert _cell(table, std_lora, "flickr_r1_pct") == "85.38"

    assert _cell(table, no_sp, "t2_correct") == "446/491"
    assert _cell(table, no_sp, "t4_correct") == "156/450"
    assert _cell(table, no_sp, "alpha_vis") == "1.00"
    assert _cell(table, no_sp, "alpha_text") == "0.75"
    assert _cell(table, no_comp, "t2_correct") == "429/491"
    assert _cell(table, no_comp, "t4_correct") == "148/450"

    assert _cell(table, frozen, "mode") == "casp"
    assert _cell(table, frozen, "ckpt_step") == "400"
    assert _cell(table, frozen, "alpha_vis") == "0.80"
    assert _cell(table, frozen, "alpha_text") == "0.50"
    assert _cell(table, frozen, "t2_correct") == "434/491"
    assert _cell(table, frozen, "t2_mcnemar_vs_casp_r1_p") == "0.523"
    assert _cell(table, frozen, "t4_correct") == "161/450"
    assert _cell(table, frozen, "t4_mcnemar_vs_casp_r1_p") == "0.368"
    assert _cell(table, frozen, "t1_rho_wc") == "0.5039"
    assert _cell(table, frozen, "in1k_10k_pct") == "85.09"
    assert _cell(table, frozen, "flickr_r1_pct") == "83.82"

    assert _cell(table, no_emd, "ckpt_step") == "200"
    assert _cell(table, no_emd, "t2_correct") == "437/491"
    assert _cell(table, no_emd, "t2_mcnemar_vs_casp_r1_p") == "1"
    assert _cell(table, no_emd, "t4_correct") == "152/450"
    assert _cell(table, no_emd, "t4_mcnemar_vs_casp_r1_p") == "1"
    assert _cell(table, no_emd, "t1_rho_wc") == "0.4515"
    assert _cell(table, no_emd, "in1k_10k_pct") == "85.45"

    assert _cell(table, no_distill, "alpha_vis") == "1.00"
    assert _cell(table, no_distill, "alpha_text") == "0.75"
    assert _cell(table, no_distill, "t2_correct") == "437/491"
    assert _cell(table, no_distill, "t4_correct") == "168/450"
    assert _cell(table, no_distill, "t4_mcnemar_vs_casp_r1_p") == "0.0259"
    assert _cell(table, no_distill, "t3_5cat_rho_wc") == "0.2767"
    assert _cell(table, no_distill, "in1k_10k_pct") == "84.31"
    assert _cell(table, no_distill, "in1k_50k_pct") == "-"
    assert _cell(table, no_distill, "flickr_r1_pct") == "83.44"

    assert _cell(table, seed1, "mode") == "casp"
    assert _cell(table, seed1, "base") == "siglip2-gopt-384"
    assert _cell(table, seed1, "steps") == "400"
    assert _cell(table, seed1, "ckpt_step") == "400"
    assert _cell(table, seed1, "alpha_vis") == "0.50"
    assert _cell(table, seed1, "alpha_text") == "0.75"
    assert _cell(table, seed1, "t2_correct") == "435/491"
    assert _cell(table, seed1, "t2_mcnemar_vs_base_p") == "1.51e-05"
    assert _cell(table, seed1, "t2_mcnemar_vs_casp_r1_p") == "0.72"
    assert _cell(table, seed1, "t4_correct") == "150/450"
    assert _cell(table, seed1, "t4_mcnemar_vs_base_p") == "0.00268"
    assert _cell(table, seed1, "t4_mcnemar_vs_casp_r1_p") == "0.912"
    assert _cell(table, seed1, "t1_rho_wc") == "0.4791"
    assert _cell(table, seed1, "t3_rho_wc") == "0.3445"
    assert _cell(table, seed1, "t3_5cat_rho_wc") == "0.2822"
    assert _cell(table, seed1, "in1k_10k_pct") == "85.57"
    assert _cell(table, seed1, "in1k_50k_pct") == "85.074"
    assert _cell(table, seed1, "flickr_r1_pct") == "84.06"

    assert _cell(table, seed2, "mode") == "casp"
    assert _cell(table, seed2, "base") == "siglip2-gopt-384"
    assert _cell(table, seed2, "steps") == "400"
    assert _cell(table, seed2, "ckpt_step") == "400"
    assert _cell(table, seed2, "alpha_vis") == "1.00"
    assert _cell(table, seed2, "alpha_text") == "1.00"
    assert _cell(table, seed2, "t2_correct") == "444/491"
    assert _cell(table, seed2, "t2_mcnemar_vs_base_p") == "1.97e-06"
    assert _cell(table, seed2, "t2_mcnemar_vs_casp_r1_p") == "0.377"
    assert _cell(table, seed2, "t4_correct") == "157/450"
    assert _cell(table, seed2, "t4_mcnemar_vs_base_p") == "0.000832"
    assert _cell(table, seed2, "t4_mcnemar_vs_casp_r1_p") == "0.665"
    assert _cell(table, seed2, "t1_rho_wc") == "0.5377"
    assert _cell(table, seed2, "t3_rho_wc") == "0.3799"
    assert _cell(table, seed2, "t3_5cat_rho_wc") == "0.2920"
    assert _cell(table, seed2, "in1k_10k_pct") == "85.42"
    assert _cell(table, seed2, "in1k_50k_pct") == "84.936"
    assert _cell(table, seed2, "flickr_r1_pct") == "84.10"

    assert _cell(table, so400m, "mode") == "casp"
    assert _cell(table, so400m, "base") == "siglip2-so400m-384"
    assert _cell(table, so400m, "steps") == "1200"
    assert _cell(table, so400m, "ckpt_step") == "800"
    assert _cell(table, so400m, "alpha_vis") == "0.90"
    assert _cell(table, so400m, "alpha_text") == "0.75"
    assert _cell(table, so400m, "t2_correct") == "412/491"
    assert _cell(table, so400m, "t2_mcnemar_vs_base_p") == "0.000103"
    assert _cell(table, so400m, "t2_mcnemar_vs_casp_r1_p") == "-"
    assert _cell(table, so400m, "t4_correct") == "169/450"
    assert _cell(table, so400m, "t4_mcnemar_vs_base_p") == "5.69e-08"
    assert _cell(table, so400m, "t4_mcnemar_vs_casp_r1_p") == "-"
    assert _cell(table, so400m, "t1_rho_wc") == "0.5501"
    assert _cell(table, so400m, "t3_rho_wc") == "0.3551"
    assert _cell(table, so400m, "t3_5cat_rho_wc") == "0.2483"
    assert _cell(table, so400m, "in1k_10k_pct") == "84.07"
    assert _cell(table, so400m, "in1k_50k_pct") == "83.832"
    assert _cell(table, so400m, "flickr_r1_pct") == "82.96"

    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "p7-abl-std-lora" in joined_notes
    assert "p7-abl-no-spatial" in joined_notes
    assert "lambda_sp = 0.0" in joined_notes
    assert "p7-abl-no-composites" in joined_notes
    assert "composite = 0.0" in joined_notes
    assert "p7-abl-frozen-pool: unfreeze_attn_pool = false" in joined_notes
    assert "p7-abl-no-emd: lambda_ord = 0.0" in joined_notes
    assert (
        "p7-abl-no-distill: lambda_emb = 0.0, lambda_sim = 0.0" in joined_notes
    )
    assert (
        "p7-casp-gopt-seed1: full CASP config "
        "(base = siglip2-gopt-384, steps = 400, seed = 1)." in joined_notes
    )
    assert (
        "p7-casp-gopt-seed2: full CASP config "
        "(base = siglip2-gopt-384, steps = 400, seed = 2)." in joined_notes
    )
    assert "p7-casp-gopt-seed1 retention guards vs siglip2-gopt-384" in (
        joined_notes
    )
    assert "IN-1k 50k drop = -0.098 pts" in joined_notes
    assert "p7-casp-gopt-seed2 retention guards vs siglip2-gopt-384" in (
        joined_notes
    )
    assert "IN-1k 50k drop = 0.040 pts" in joined_notes
    assert (
        "p7-casp-so400m-seed0: full CASP config "
        "(base = siglip2-so400m-384, steps = 1200, seed = 0)." in joined_notes
    )
    assert "IN-1k 50k drop = 0.364 pts" in joined_notes
    assert "Flickr30k 1k R@1 drop = 0.78 pts" in joined_notes
    assert "Stage 6A siglip2-so400m-384 (377/491)" in joined_notes
    assert (
        "canonical Phase 5A anchor is 378/491 "
        "(McNemar vs that anchor not recorded for this run)." in joined_notes
    )


def test_t15a_phase7_param_accounting_reports_both_bases(
    built: dict[str, object],
) -> None:
    table = built["t15a_phase7_param_accounting"]
    gopt = _row(table, "siglip2-gopt-384")
    so400m = _row(table, "siglip2-so400m-384")

    assert len(table.rows) == 2  # type: ignore[attr-defined]
    assert _cell(table, gopt, "base_total") == "1,871,885,426"
    assert _cell(table, gopt, "trainable_total") == "55,507,713"
    assert _cell(table, gopt, "trainable_pct") == "2.97"
    assert _cell(table, gopt, "attn_pool") == "28,329,984"
    assert _cell(table, gopt, "vision_lora") == "17,694,720"
    assert _cell(table, gopt, "text_lora") == "8,695,296"
    assert _cell(table, gopt, "density_head") == "787,713"
    assert _cell(table, gopt, "trainable_inference_backbone") == "54,720,000"
    assert _cell(table, gopt, "merged_inference_total") == "1,871,885,426"
    assert _cell(table, so400m, "base_total") == "1,136,039,602"
    assert _cell(table, so400m, "trainable_total") == "33,220,049"
    assert _cell(table, so400m, "attn_pool") == "15,238,352"
    assert _cell(table, so400m, "density_head") == "591,105"


def test_t15b_phase7_merged_parity_and_tied_alpha(
    built: dict[str, object],
) -> None:
    table = built["t15b_phase7_merged_parity_and_tied_alpha"]
    folded = _row(table, "merged_parity", "parametrizations folded")
    pcount = _row(table, "merged_parity", "param count match")
    diff = _row(
        table, "merged_parity", "max abs embed diff (T2 img / T2 txt / T4 img)"
    )
    pred = _row(table, "merged_parity", "prediction parity (T2 / T4)")
    img_lat = _row(table, "merged_parity", "image latency median (batch 32)")
    txt_lat = _row(table, "merged_parity", "text latency median (batch 64)")
    d_nat = _row(table, "tied_alpha", "Dev D_nat top-1 (%)")
    t2 = _row(table, "tied_alpha", "T2 CountBench-491")
    t4 = _row(table, "tied_alpha", "T4 sealed TallyQA-VG")
    t3_5cat = _row(table, "tied_alpha", "T3 held-out 5-cat rho_wc")

    assert _cell(table, t3_5cat, "merged_or_decoupled") == "0.2797"
    assert not any("unseen" in " ".join(row).lower() for row in table.rows)  # type: ignore[attr-defined]

    assert _cell(table, folded, "merged_or_decoupled") == "268"
    assert _cell(table, pcount, "merged_or_decoupled") == "yes (1,871,885,426)"
    assert _cell(table, diff, "merged_or_decoupled") == "0.0 / 0.0 / 0.0"
    assert _cell(table, pred, "merged_or_decoupled") == "yes / yes"
    assert "2674.67 ms" in _cell(table, img_lat, "merged_or_decoupled")
    assert "0.9995" in _cell(table, img_lat, "merged_or_decoupled")
    assert "2675.94 ms" in _cell(table, img_lat, "base_or_tied")
    assert "214.55 ms" in _cell(table, txt_lat, "merged_or_decoupled")
    assert "1.0004" in _cell(table, txt_lat, "merged_or_decoupled")
    assert "44.00" in _cell(table, d_nat, "merged_or_decoupled")
    assert "43.56" in _cell(table, d_nat, "base_or_tied")
    assert "438/491" in _cell(table, t2, "merged_or_decoupled")
    assert "440/491" in _cell(table, t2, "base_or_tied")
    assert "152/450" in _cell(table, t4, "merged_or_decoupled")
    assert "153/450" in _cell(table, t4, "base_or_tied")
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "parametrized (live LoRA) model" in joined_notes
    assert "D_nat 197/450 (decoupled) vs 198/450 (tied)" in joined_notes
    assert "D_ret R@1 72.60 vs 72.70" in joined_notes


def test_t15c_phase7_matched_probes_reports_splits_and_null_h_nl(
    built: dict[str, object],
) -> None:
    table = built["t15c_phase7_matched_probes"]
    p5_lin = _row(table, "phase5_split_19k", "H_lin")
    p5_mid = _row(table, "phase5_split_19k", "H_mid")
    p5_nl = _row(table, "phase5_split_19k", "H_nl")
    p6_lin = _row(table, "phase6_pool_111k", "H_lin")
    p6_nl = _row(table, "phase6_pool_111k", "H_nl")

    assert len(table.rows) == 6  # type: ignore[attr-defined]
    assert _cell(table, p5_lin, "fit_cells") == "19,569"
    assert _cell(table, p5_lin, "t1_rho_wc") == "0.3804"
    assert _cell(table, p5_lin, "t3_rho_wc") == "0.2167"
    assert _cell(table, p5_lin, "t3_5cat_rho_wc") == "0.1348"
    assert _cell(table, p5_mid, "status") == "exploratory"
    assert _cell(table, p5_mid, "t1_rho_wc") == "0.4192"
    assert _cell(table, p5_nl, "t1_rho_wc") == "0.5777"
    assert _cell(table, p5_nl, "t3_rho_wc") == "0.3263"
    assert _cell(table, p5_nl, "t3_5cat_rho_wc") == "0.1868"
    assert _cell(table, p6_lin, "fit_cells") == "111,266"
    assert _cell(table, p6_lin, "t1_rho_wc") == "0.3570"
    assert _cell(table, p6_nl, "t1_rho_wc") == "-"
    assert _cell(table, p6_nl, "t3_rho_wc") == "-"
    assert _cell(table, p6_nl, "t3_5cat_rho_wc") == "-"
    joined_notes = "\n".join(table.notes)  # type: ignore[attr-defined]
    assert "H_mid" in joined_notes
    assert "exploratory" in joined_notes
    assert "H_nl" in joined_notes
    assert "null" in joined_notes


def test_t15d_phase7_fixed_axis_and_t4_overlap(
    built: dict[str, object],
) -> None:
    table = built["t15d_phase7_fixed_axis_and_t4_overlap"]
    cf_rho = _row(table, "fixed_axis_bridge", "coco-fresh", "rho_wc(w)")
    cf_a12 = _row(table, "fixed_axis_bridge", "coco-fresh", "A_12(w)")
    pm_rho = _row(table, "fixed_axis_bridge", "pixmo-points", "rho_wc(w)")
    pm_a12 = _row(table, "fixed_axis_bridge", "pixmo-points", "A_12(w)")
    cb = _row(table, "t4_phase3_overlap", "countbench")
    tqa = _row(table, "t4_phase3_overlap", "tallyqa-simple")
    union = _row(table, "t4_phase3_overlap", "any_benchmark")

    assert "0.3012" in _cell(table, cf_rho, "before_or_exact")
    assert "0.4488" in _cell(table, cf_rho, "after_or_near")
    assert "0.4987" in _cell(table, cf_a12, "before_or_exact")
    assert "0.5511" in _cell(table, cf_a12, "after_or_near")
    assert "0.1764" in _cell(table, pm_rho, "before_or_exact")
    assert "0.2820" in _cell(table, pm_rho, "after_or_near")
    assert _cell(table, pm_a12, "before_or_exact") == "-"
    assert _cell(table, pm_a12, "after_or_near") == "-"
    assert "0/450" in _cell(table, cb, "before_or_exact")
    assert "298/450" in _cell(table, tqa, "before_or_exact")
    assert "353/450" in _cell(table, tqa, "after_or_near")
    assert "298/450" in _cell(table, union, "before_or_exact")
    assert "353/450" in _cell(table, union, "after_or_near")


def test_t14_discovers_future_arms_in_registry_order(
    data: ModuleType, tables: ModuleType
) -> None:
    real = data.Results(ROOT)
    template_ev = real.json(
        "results/phase7-casp/p7-abl-no-spatial/eval_merged.json"
    )
    so400m_ev = json.loads(json.dumps(template_ev))
    so400m_ev["arm"].update(
        {
            "run_name": "p7-casp-so400m-seed0",
            "base_name": "siglip2-so400m-384",
            "lambda_sp": 0.25,
            "steps": 1200,
        }
    )
    so400m_ev["meta"].update(
        {"run_name": "p7-casp-so400m-seed0", "base_name": "siglip2-so400m-384"}
    )
    so400m_ev["scores"]["imagenet_50k"] = {"top1": 84.321}
    so400m_ev["scores"]["paired_tests"] = {
        "t2_mcnemar_vs_base": {
            "other": "siglip2-so400m-384",
            "other_correct": 377,
            "p_value": 1.23e-07,
        },
        "t2_mcnemar_vs_base_phase5a": {
            "other": "siglip2-so400m-384:phase5a",
            "other_correct": 378,
            "p_value": 2.34e-07,
        },
        "t4_mcnemar_vs_base": {
            "other": "siglip2-so400m-384",
            "other_correct": 108,
            "p_value": 0.00456,
        },
    }
    so400m_ev["retention_guards"] = {
        "base_in50k_top1": 84.196,
        "arm_in50k_top1": 84.321,
        "in50k_drop": -0.125,
        "max_in50k_drop": 1.0,
        "passes_in50k_guard": True,
        "base_flickr_r1": 83.74,
        "arm_flickr_r1": 83.60,
        "flickr_drop": 0.14,
        "max_flickr_drop": 2.0,
        "passes_flickr_guard": True,
        "passes_both_guards": True,
    }

    extra = {
        "results/phase7-casp/p7-casp-so400m-seed0/eval_merged.json": so400m_ev,
        # A Stage 7C arm belongs to T16 and must not add a row here.
        "results/phase7-casp/p7c-std-lora-seed1/eval_merged.json": template_ev,
    }

    class _StubResults:
        tracked = real.tracked | frozenset(extra)

        def json(self, relative: str) -> object:
            if relative in extra:
                return extra[relative]
            return real.json(relative)

    table = tables.t14_phase7_casp_arms(_StubResults())
    assert [row[0] for row in table.rows] == [
        "casp-r1",
        "p7-abl-std-lora",
        "p7-abl-no-spatial",
        "p7-abl-no-composites",
        "p7-abl-frozen-pool",
        "p7-abl-no-emd",
        "p7-abl-no-distill",
        "p7-casp-gopt-seed1",
        "p7-casp-gopt-seed2",
        "p7-casp-so400m-seed0",
    ]
    so_row = _row(table, "p7-casp-so400m-seed0")
    assert _cell(table, so_row, "in1k_50k_pct") == "84.321"
    assert _cell(table, so_row, "in1k_10k_pct") != "-"
    assert _cell(table, so_row, "t2_mcnemar_vs_base_p") == "1.23e-07"
    assert _cell(table, so_row, "t4_mcnemar_vs_base_p") == "0.00456"
    assert _cell(table, so_row, "t2_mcnemar_vs_casp_r1_p") == "-"
    assert _cell(table, so_row, "t4_mcnemar_vs_casp_r1_p") == "-"
    joined_notes = "\n".join(table.notes)
    assert "unfreeze_attn_pool = false" in joined_notes
    assert "p7-casp-so400m-seed0: full CASP config" in joined_notes
    assert "p7-casp-so400m-seed0 retention guards vs siglip2-so400m-384" in (
        joined_notes
    )
    assert "IN-1k 50k drop = -0.125 pts" in joined_notes
    assert "377/491" in joined_notes
    assert "378/491" in joined_notes
    assert "2.34e-07" in joined_notes


def test_t14_handles_confirmatory_with_mcnemar_vs_base_only(
    data: ModuleType, tables: ModuleType
) -> None:
    real = data.Results(ROOT)
    conf = json.loads(
        json.dumps(real.json("results/phase6-casp/casp-r1/confirmatory.json"))
    )
    conf["t2"]["mcnemar_vs_base"] = conf["t2"].pop("mcnemar_vs_c_star")
    conf["t4"]["mcnemar_vs_base"] = conf["t4"].pop("mcnemar_vs_c_star")

    class _StubResults:
        tracked = real.tracked

        def json(self, relative: str) -> object:
            if relative == "results/phase6-casp/casp-r1/confirmatory.json":
                return conf
            return real.json(relative)

    table = tables.t14_phase7_casp_arms(_StubResults())
    ref = _row(table, "casp-r1")
    assert _cell(table, ref, "t2_mcnemar_vs_base_p") == "6.53e-05"
    assert _cell(table, ref, "t4_mcnemar_vs_base_p") == "0.00169"
