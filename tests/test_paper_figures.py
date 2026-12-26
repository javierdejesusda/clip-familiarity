"""Tests for the paper figures and the single build entry point."""

import importlib
import json
import os
import pathlib
import sys
from types import ModuleType

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.text import Text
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
        "f10_phase7_casp_arms",
        "f11_phase7_stage7c",
        "f12_phase7_stage7e",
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

    f5 = figures.f5_benchmark_construction(results)
    fresh_axes = [
        ax for ax in f5.axes if ax.get_title(loc="left").startswith("Freshness")
    ]
    assert len(fresh_axes) == 1
    fresh_title = fresh_axes[0].get_title(loc="left")
    assert "14,341 manifest vs 19,434 reference images" in fresh_title
    assert "of 19,434 reference images checked" not in fresh_title

    f7 = figures.f7_sota_frontier(results)
    assert len(f7.axes) == 2
    f7a_title = f7.axes[0].get_title(loc="left")
    assert f7a_title == "A. Single-embedding frontier (35 frozen)"
    assert "SOTA" not in f7.get_suptitle()
    f7a_legend = [t.get_text() for t in f7.axes[0].get_legend().get_texts()]
    assert any("Phase 7A frozen (6)" in label for label in f7a_legend)
    assert any("CASP seeds" in label for label in f7a_legend)
    f7b_legend = [t.get_text() for t in f7.axes[1].get_legend().get_texts()]
    assert any("Paiss dominance" in label for label in f7b_legend)
    f7b_texts = [t.get_text() for t in f7.axes[1].texts]
    assert any("seed1" in text for text in f7b_texts)
    assert any("seed2" in text for text in f7b_texts)

    f8 = figures.f8_casp_per_count(results)
    assert len(f8.axes) == 2
    f8a_xticks = [t.get_text() for t in f8.axes[0].get_xticklabels()]
    assert any(
        "5 held-out cats" in label and "(secondary)" in label
        for label in f8a_xticks
    )
    assert all("unseen" not in label.lower() for label in f8a_xticks)
    f8b_legend = [t.get_text() for t in f8.axes[1].get_legend().get_texts()]
    assert any("89.2%" in label for label in f8b_legend)
    assert any("33.8%" in label for label in f8b_legend)
    assert any(
        "fg-clip2-so400m (28.7%, expl.)" in label for label in f8b_legend
    )

    f9 = figures.f9_casp_dev_wise_ft(results)
    assert len(f9.axes) == 4  # panel A, panel A twinx, panel B, colorbar
    f9a_legend = [t.get_text() for t in f9.axes[0].get_legend().get_texts()]
    assert any("D_ret drop cap" in label for label in f9a_legend)
    assert "rho_wc" in f9.axes[0].get_ylabel()


def test_f10_phase7_casp_arms_bars_and_reference_lines() -> None:
    paper_data = _module("paper_data")
    figures = _module("paper_figures")
    results = paper_data.Results(ROOT)

    f10 = figures.f10_phase7_casp_arms(results)
    assert len(f10.axes) == 2
    assert f10.get_figwidth() <= 9.5
    ax_t2, ax_t4 = f10.axes
    expected_labels = [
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
    assert [t.get_text() for t in ax_t2.get_xticklabels()] == expected_labels
    assert [t.get_text() for t in ax_t4.get_xticklabels()] == expected_labels
    assert len(ax_t2.containers) == 1
    assert len(ax_t4.containers) == 1
    t2_heights = [patch.get_height() for patch in ax_t2.containers[0]]
    t4_heights = [patch.get_height() for patch in ax_t4.containers[0]]
    assert t2_heights[0] == pytest.approx(100.0 * 427 / 491, abs=1e-4)
    assert t4_heights[0] == pytest.approx(100.0 * 162 / 450, abs=1e-4)
    assert t2_heights[1] == pytest.approx(100.0 * 446 / 491, abs=1e-4)
    assert t4_heights[1] == pytest.approx(100.0 * 156 / 450, abs=1e-4)
    assert t2_heights[5] == pytest.approx(100.0 * 437 / 491, abs=1e-4)
    assert t4_heights[5] == pytest.approx(100.0 * 168 / 450, abs=1e-4)
    assert t2_heights[6] == pytest.approx(100.0 * 435 / 491, abs=1e-4)
    assert t4_heights[6] == pytest.approx(100.0 * 150 / 450, abs=1e-4)
    assert t2_heights[7] == pytest.approx(100.0 * 444 / 491, abs=1e-4)
    assert t4_heights[7] == pytest.approx(100.0 * 157 / 450, abs=1e-4)
    assert t2_heights[8] == pytest.approx(100.0 * 412 / 491, abs=1e-4)
    assert t4_heights[8] == pytest.approx(100.0 * 169 / 450, abs=1e-4)
    t2_legend = [t.get_text() for t in ax_t2.get_legend().get_texts()]
    t4_legend = [t.get_text() for t in ax_t4.get_legend().get_texts()]
    assert any("casp-r1 T2 (89.2%)" in text for text in t2_legend)
    assert any("siglip2-gopt-384 T2 (82.9%)" in text for text in t2_legend)
    assert any("siglip2-so400m-384 T2 (77.0%)" in text for text in t2_legend)
    assert any("casp-r1 T4 (33.8%)" in text for text in t4_legend)
    assert any("siglip2-gopt-384 T4 (26.2%)" in text for text in t4_legend)
    assert any("siglip2-so400m-384 T4 (24.0%)" in text for text in t4_legend)


def test_f11_shows_every_seed_and_the_image_blind_gain() -> None:
    results = _module("paper_data").Results(ROOT)

    f11 = _module("paper_figures").f11_phase7_stage7c(results)

    def heights(panel: int) -> list[list[float]]:
        return [
            [float(y) for _, y in dots.get_offsets()]
            for dots in f11.axes[panel].collections
            if isinstance(dots, PathCollection)
        ]

    t2 = [[434, 434, 441], [426, 441, 442], [438, 435, 444]]
    pixmo = [[567, 593, 587], [507, 558, 528], [561]]
    for panel, counts, items in ((0, t2, 491), (1, pixmo, 962)):
        for drawn, expected in zip(heights(panel), counts, strict=True):
            assert drawn == pytest.approx([100 * n / items for n in expected])
    seen, blind = f11.axes[2].containers
    assert [b.get_height() for b in seen] == [44, 47, 53, 27, 45, 38, 34]
    assert [b.get_height() for b in blind] == [25, 14, 13, 21, 13, 10, 17]


def test_f7_and_f10_include_so400m_arm() -> None:
    paper_data = _module("paper_data")
    figures = _module("paper_figures")
    real = paper_data.Results(ROOT)
    template_ev = real.json(
        "results/phase7-casp/p7-casp-gopt-seed1/eval_merged.json"
    )
    so400m_ev = json.loads(json.dumps(template_ev))
    so400m_ev["arm"].update(
        {
            "run_name": "p7-casp-so400m-seed0",
            "base_name": "siglip2-so400m-384",
            "steps": 1200,
            "seed": 0,
        }
    )
    so400m_ev["meta"].update(
        {
            "run_name": "p7-casp-so400m-seed0",
            "base_name": "siglip2-so400m-384",
        }
    )
    so400m_ev["scores"]["t2"]["correct"] = 420
    so400m_ev["scores"]["t2"]["top1"] = 420 / 491
    so400m_ev["scores"]["t4"]["correct"] = 140
    so400m_ev["scores"]["t4"]["top1"] = 140 / 450
    so400m_ev["retention_guards"] = {
        "base_in50k_top1": 84.196,
        "arm_in50k_top1": 84.100,
        "in50k_drop": 0.096,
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
    }

    class _StubResults:
        tracked = real.tracked | frozenset(extra)

        def json(self, relative: str) -> object:
            if relative in extra:
                return extra[relative]
            return real.json(relative)

    stub = _StubResults()
    for source in (stub, real):
        with matplotlib.rc_context(figures.STYLE):
            f7 = figures.f7_sota_frontier(source)
            f7.set_dpi(200)
            FigureCanvasAgg(f7)
            f7.canvas.draw()
            r7 = f7.canvas.get_renderer()
            f7a_legend = [
                t.get_text() for t in f7.axes[0].get_legend().get_texts()
            ]
            assert any("CASP so400m" in label for label in f7a_legend)
            ax_b = f7.axes[1]
            f7b_texts = [t.get_text() for t in ax_b.texts]
            assert any("so400m" in text for text in f7b_texts)
            cap_x = float(ax_b.transData.transform((1.0, 80.0))[0])
            so_lbl = next(
                txt for txt in ax_b.texts if txt.get_text() == "CASP so400m"
            )
            so_bbox = so_lbl.get_window_extent(r7)
            assert so_bbox.x1 < cap_x or so_bbox.x0 > cap_x
            for other_name in ("CASP casp-r1", "C**_frozen", "so400m base"):
                other_lbl = next(
                    txt for txt in ax_b.texts if other_name in txt.get_text()
                )
                assert not so_bbox.overlaps(other_lbl.get_window_extent(r7))

    f10 = figures.f10_phase7_casp_arms(stub)
    assert len(f10.axes) == 2
    assert f10.get_figwidth() <= 9.5
    labels = [t.get_text() for t in f10.axes[0].get_xticklabels()]
    assert labels[-1] == "p7-casp-so400m-seed0"
    t2_heights = [patch.get_height() for patch in f10.axes[0].containers[0]]
    t4_heights = [patch.get_height() for patch in f10.axes[1].containers[0]]
    assert t2_heights[-1] == pytest.approx(100.0 * 420 / 491, abs=1e-4)
    assert t4_heights[-1] == pytest.approx(100.0 * 140 / 450, abs=1e-4)


def test_f7_seed_legend_uses_actual_seed_identifiers() -> None:
    paper_data = _module("paper_data")
    figures = _module("paper_figures")
    real = paper_data.Results(ROOT)

    seed1_path = "results/phase7-casp/p7-casp-gopt-seed1/eval_merged.json"

    class _OnlySeed2Results:
        tracked = real.tracked - {seed1_path}

        def json(self, relative: str) -> object:
            return real.json(relative)

    f7_single = figures.f7_sota_frontier(_OnlySeed2Results())
    single_legend = [
        t.get_text() for t in f7_single.axes[0].get_legend().get_texts()
    ]
    assert any("CASP seed 2 (90.4%)" in label for label in single_legend)
    assert not any("CASP seeds 1-1" in label for label in single_legend)
    assert (
        figures._seed_legend_label([1, 3], [88.6, 90.4])
        == "CASP seeds 1,3 (88.6-90.4%)"
    )
    assert (
        figures._seed_legend_label([1, 2], [88.6, 90.4])
        == "CASP seeds 1-2 (88.6-90.4%)"
    )


def test_f5_f7_f10_layout_has_no_clipped_titles_or_legend_collisions() -> None:
    paper_data = _module("paper_data")
    figures = _module("paper_figures")
    results = paper_data.Results(ROOT)

    with matplotlib.rc_context(figures.STYLE):
        f5 = figures.f5_benchmark_construction(results)
        f5.set_dpi(200)
        FigureCanvasAgg(f5)
        f5.canvas.draw()
        r5 = f5.canvas.get_renderer()
        fresh_ax = next(
            ax
            for ax in f5.axes
            if ax.get_title(loc="left").startswith("Freshness")
        )
        fresh_text = fresh_ax.get_title(loc="left")
        title_artist = next(
            child
            for child in fresh_ax.get_children()
            if isinstance(child, Text) and child.get_text() == fresh_text
        )
        assert title_artist.get_window_extent(r5).x1 <= f5.bbox.x1

        f7 = figures.f7_sota_frontier(results)
        f7.set_dpi(200)
        FigureCanvasAgg(f7)
        f7.canvas.draw()
        r7 = f7.canvas.get_renderer()
        ax_a = f7.axes[0]
        leg_a = ax_a.get_legend().get_window_extent(r7)
        for coll in ax_a.collections:
            if not isinstance(coll, PathCollection):
                continue
            disp = ax_a.transData.transform(coll.get_offsets())
            for dx, dy in disp:
                assert not leg_a.contains(float(dx), float(dy))
        ax_b = f7.axes[1]
        paiss_dom_y = float(
            ax_b.transData.transform((0.0, 100.0 * 411 / 491))[1]
        )
        c_star_lbl = next(
            txt for txt in ax_b.texts if "C**_frozen" in txt.get_text()
        )
        assert c_star_lbl.get_window_extent(r7).y1 < paiss_dom_y

        f10 = figures.f10_phase7_casp_arms(results)
        f10.set_dpi(200)
        FigureCanvasAgg(f10)
        f10.canvas.draw()
        r10 = f10.canvas.get_renderer()
        for ax in f10.axes:
            leg_bbox = ax.get_legend().get_window_extent(r10)
            assert leg_bbox.x1 <= f10.bbox.x1
            for patch in ax.containers[0]:
                assert not patch.get_window_extent(r10).overlaps(leg_bbox)
            assert ax.texts
            for txt in ax.texts:
                assert txt.get_path_effects()
                assert not txt.get_window_extent(r10).overlaps(leg_bbox)
