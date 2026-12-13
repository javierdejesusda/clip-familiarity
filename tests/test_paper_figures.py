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
