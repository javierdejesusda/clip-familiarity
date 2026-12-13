"""Tests for the paper figures and the single build entry point."""

import importlib
import os
import pathlib
import sys
from types import ModuleType

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = ROOT / "scripts" / "paper"
SKIPPED = {".git", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _module(name: str) -> ModuleType:
    if str(PAPER) not in sys.path:
        sys.path.insert(0, str(PAPER))
    return importlib.import_module(name)


def _snapshot(root: pathlib.Path) -> dict[str, tuple[int, int]]:
    state: dict[str, tuple[int, int]] = {}
    for directory, names, files in os.walk(root):
        names[:] = [
            name
            for name in names
            if name not in SKIPPED and name != "__pycache__"
        ]
        for name in files:
            path = pathlib.Path(directory, name)
            stat = path.stat()
            state[str(path.relative_to(root))] = (
                stat.st_mtime_ns,
                stat.st_size,
            )
    return state


def test_figures_are_written_as_pdf_and_png(tmp_path: pathlib.Path) -> None:
    figures = _module("paper_figures")
    out = tmp_path / "reports" / "paper"

    written = figures.write_figures(ROOT, out)

    stems = {path.stem for path in written}
    assert stems == {
        "f1_phase_map",
        "f2_phase4_primary",
        "f3_one_vs_many",
        "f4_secondary_references",
        "f5_benchmark_construction",
        "f7_sota_frontier",
        "f8_casp_per_count",
        "f9_casp_dev_wise_ft",
    }
    for stem in stems:
        png = out / f"{stem}.png"
        pdf = out / f"{stem}.pdf"
        assert png.read_bytes().startswith(b"\x89PNG")
        assert pdf.read_bytes().startswith(b"%PDF")
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == set(written)


def test_build_writes_only_under_the_output_directory(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build = _module("build")
    out = tmp_path / "reports" / "paper"
    before = _snapshot(ROOT)

    status = build.main(["--root", str(ROOT), "--out", str(out)])

    assert status == 0
    assert _snapshot(ROOT) == before
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    assert all(p.resolve().is_relative_to(out.resolve()) for p in files)
    assert {p.suffix for p in files} == {".md", ".csv", ".pdf", ".png"}
    printed = capsys.readouterr().out
    assert "secondary S1 coco-fresh: axis_fails_probe_passes" in printed
    assert "secondary S4 coco-prominent: prominence_dependent" in printed
    assert "Amendment A33" in printed


def test_default_output_is_reports_paper() -> None:
    build = _module("build")

    assert pathlib.Path("reports", "paper") == build.DEFAULT_OUT


def test_phase6_figures_have_expected_panels_and_labels() -> None:
    paper_data = _module("paper_data")
    figures = _module("paper_figures")
    results = paper_data.Results(ROOT)

    f7 = figures.f7_sota_frontier(results)
    assert len(f7.axes) == 2
    f7b_legend = [t.get_text() for t in f7.axes[1].get_legend().get_texts()]
    assert any("Paiss dominance" in label for label in f7b_legend)

    f8 = figures.f8_casp_per_count(results)
    assert len(f8.axes) == 2
    f8b_legend = [t.get_text() for t in f8.axes[1].get_legend().get_texts()]
    assert any("89.2%" in label for label in f8b_legend)
    assert any("33.8%" in label for label in f8b_legend)

    f9 = figures.f9_casp_dev_wise_ft(results)
    assert len(f9.axes) == 4  # panel A, panel A twinx, panel B, colorbar
    f9a_legend = [t.get_text() for t in f9.axes[0].get_legend().get_texts()]
    assert any("D_ret drop cap" in label for label in f9a_legend)
    assert "rho_wc" in f9.axes[0].get_ylabel()
