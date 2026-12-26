"""Tests for Stage 7E paper tables (T17a to T17d) and figure (F12)."""

from collections.abc import Mapping
import importlib
import json
import pathlib
import sys
from types import ModuleType
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection

from clipfam import phase4_run
from clipfam.analysis import phase7e_decision as rules_e
from clipfam.phase7e_lora import STAGE7E_ARMS
from clipfam.phase7e_run import RULES_COMMIT

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_PAPER = ROOT / "scripts" / "paper"
PREFIX = "results/phase7-stage7e"


def _paper_module(name: str) -> ModuleType:
    if str(SCRIPTS_PAPER) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_PAPER))
    return importlib.import_module(name)


def _fake_base_eval(
    base_name: str,
    *,
    t2_ok: int,
    t4_ok: int,
    in10k: float,
    in50k: float,
    flickr: float,
) -> dict[str, Any]:
    return {
        "post_hoc": True,
        "base_name": base_name,
        "scores": {
            "t2": {"correct": t2_ok, "items": 491, "top1": t2_ok / 491},
            "t4": {"correct": t4_ok, "items": 450, "top1": t4_ok / 450},
            "t1_rho_wc": 0.2500,
            "t3_rho_wc": 0.1450,
            "t3_5cat_rho_wc": 0.1100,
            "imagenet_10k": {"top1": in10k},
            "imagenet_50k": {"top1": in50k},
            "flickr_1k": {"r1": flickr},
        },
    }


def _fake_arm_eval(
    arm_name: str,
    *,
    base_name: str,
    family: str,
    seed: int,
    t2_ok: int,
    t4_ok: int,
    base_in10k: float,
    base_in50k: float,
    base_flickr: float,
    in10k: float,
    in50k: float | None,
    flickr: float,
) -> dict[str, Any]:
    pass_10 = (base_in10k - in10k) <= 1.0 and (base_flickr - flickr) <= 2.0
    rg50 = None
    if in50k is not None:
        pass_50 = (base_in50k - in50k) <= 1.0 and (base_flickr - flickr) <= 2.0
        rg50 = {
            "base_in50k_top1": base_in50k,
            "arm_in50k_top1": in50k,
            "in50k_drop": base_in50k - in50k,
            "max_in50k_drop": 1.0,
            "passes_in50k_guard": (base_in50k - in50k) <= 1.0,
            "base_flickr_r1": base_flickr,
            "arm_flickr_r1": flickr,
            "flickr_drop": base_flickr - flickr,
            "max_flickr_drop": 2.0,
            "passes_flickr_guard": (base_flickr - flickr) <= 2.0,
            "passes_both_guards": pass_50,
        }
    return {
        "post_hoc": True,
        "arm": {
            "run_name": arm_name,
            "base_name": base_name,
            "arm_family": family,
            "seed": seed,
            "steps": 400,
        },
        "meta": {
            "run_name": arm_name,
            "base_name": base_name,
            "checkpoint_step": 400,
            "alpha_vis": 0.9,
            "alpha_text": 0.5,
        },
        "scores": {
            "t2": {"correct": t2_ok, "items": 491, "top1": t2_ok / 491},
            "t4": {"correct": t4_ok, "items": 450, "top1": t4_ok / 450},
            "t1_rho_wc": 0.4321,
            "t3_rho_wc": 0.3123,
            "t3_5cat_rho_wc": 0.2211,
            "imagenet_10k": {"top1": in10k},
            "imagenet_50k": None if in50k is None else {"top1": in50k},
            "flickr_1k": {"r1": flickr},
            "paired_tests": {
                "t2_mcnemar_vs_base_phase5a": {"p_value": 1.23e-12},
            },
        },
        "retention_guards": rg50,
        "retention_guards_10k": {
            "passes_10k_and_flickr": pass_10,
            "in10k_drop": base_in10k - in10k,
            "flickr_drop": base_flickr - flickr,
        },
    }


def _fake_control_entry(
    *,
    base_name: str,
    t2_ok: int,
    t2_dev: int,
    t2_cv: int,
    px_ok: int,
    px_dev: int,
    px_cv: int,
    t4_ok: int,
    t4_blind: int,
    is_arm: bool,
) -> dict[str, Any]:
    t2_block: dict[str, Any] = {
        "items": 491,
        "correct": t2_ok,
        "top1": t2_ok / 491,
        "mae": 0.412 if is_arm else 1.125,
        "within_1": 0.920 if is_arm else 0.710,
        "with_dev_offsets": t2_dev,
        "with_cv_offsets": t2_cv,
    }
    px_block: dict[str, Any] = {
        "items": 962,
        "primary_wording": "shows",
        "primary_metrics": {
            "items": 962,
            "correct": px_ok,
            "top1": px_ok / 962,
            "mae": 0.910 if is_arm else 1.850,
            "within_1": 0.790 if is_arm else 0.560,
        },
        "with_dev_offsets": px_dev,
        "with_cv_offsets": px_cv,
        "correct": {"shows": px_ok},
    }
    if is_arm:
        t2_block.update(
            {
                "vision_only": t2_ok - 4,
                "text_only": t2_ok - 50,
                "step200": t2_ok - 8,
                "step400": t2_ok + 1,
            }
        )
        px_block.update(
            {
                "vision_only": px_ok - 5,
                "text_only": px_ok - 100,
                "step200": px_ok - 15,
                "step400": px_ok + 2,
            }
        )
    return {
        "base_name": base_name,
        "adapter": {"run_name": "arm"} if is_arm else None,
        "t2": t2_block,
        "pixmo_count": px_block,
        "image_blind": {
            "T2": {
                "seen_correct": t2_ok,
                "mean_image_correct": 52,
                "shuffle_mean_correct": 54.0,
                "threshold": 67,
                "items": 491,
            },
            "T4": {
                "seen_correct": t4_ok,
                "mean_image_correct": t4_blind,
                "shuffle_mean_correct": 50.0,
                "threshold": 62,
                "items": 450,
            },
        },
        "ranking": {
            "T1": {"exact_acc": 0.2100, "count_aware_mrr": 0.4400},
            "T3": {"exact_acc": 0.1700, "count_aware_mrr": 0.3600},
        },
    }


def _fake_sampling(arm_name: str, *, balanced: bool) -> dict[str, Any]:
    counts = [str(n) for n in range(2, 11)]
    if balanced:
        slots_total = {c: 1600 for c in counts}
    else:
        raw = [4200, 2900, 2100, 1500, 1100, 900, 700, 550, 450]
        slots_total = dict(zip(counts, raw, strict=True))
    return {
        "run_name": arm_name,
        "count_sampling": "balanced" if balanced else "natural",
        "seed": 1,
        "steps": 400,
        "slots": sum(slots_total.values()),
        "pool_items": {
            "coco_grounded": {c: 1000 * (12 - int(c)) for c in counts},
            "natural": {c: 1500 * (12 - int(c)) for c in counts},
        },
        "slots_total": slots_total,
    }


class _StubResults:
    def __init__(self, files: Mapping[str, Any]) -> None:
        self._files = {
            path: json.loads(phase4_run._canonical(value))
            for path, value in files.items()
        }
        self.tracked = frozenset(self._files)

    def json(self, relative: str) -> Any:
        if relative not in self._files:
            raise ValueError(f"{relative} is not tracked under results/")
        return self._files[relative]


def _seed1_bundle() -> dict[str, Any]:
    base = rules_e.BaseAnchors(
        base_name=rules_e.L14_OPENAI,
        t2_correct=155,
        in10k_pct=75.80,
        in50k_pct=75.54,
        flickr_pct=65.00,
        pixmo_correct=220,
        t4_correct=90,
    )
    ep1 = rules_e.SeedEndpoints(
        t2_correct=275,
        t2_with_dev_offsets=272,
        t2_with_cv_offsets=277,
        pixmo_correct=445,
        pixmo_with_cv_offsets=450,
        in10k_pct=75.50,
        flickr_pct=64.60,
    )
    gate = rules_e.check_seed1_gate(ep1, base=base, seed1_in50k_pct=75.20)
    return {
        f"{PREFIX}/base/{rules_e.L14_OPENAI}.json": _fake_base_eval(
            rules_e.L14_OPENAI,
            t2_ok=155,
            t4_ok=90,
            in10k=75.80,
            in50k=75.54,
            flickr=65.00,
        ),
        f"{PREFIX}/arms/p7e-l14-core-seed1/eval_merged.json": _fake_arm_eval(
            "p7e-l14-core-seed1",
            base_name=rules_e.L14_OPENAI,
            family="core",
            seed=1,
            t2_ok=275,
            t4_ok=125,
            base_in10k=75.80,
            base_in50k=75.54,
            base_flickr=65.00,
            in10k=75.50,
            in50k=75.20,
            flickr=64.60,
        ),
        f"{PREFIX}/arms/p7e-l14-core-seed1/sampling.json": _fake_sampling(
            "p7e-l14-core-seed1", balanced=True
        ),
        f"{PREFIX}/controls.json": {
            "post_hoc": True,
            "replicates": 2000,
            "models": {
                rules_e.L14_OPENAI: _fake_control_entry(
                    base_name=rules_e.L14_OPENAI,
                    t2_ok=155,
                    t2_dev=158,
                    t2_cv=162,
                    px_ok=220,
                    px_dev=225,
                    px_cv=228,
                    t4_ok=90,
                    t4_blind=51,
                    is_arm=False,
                ),
                "p7e-l14-core-seed1": _fake_control_entry(
                    base_name=rules_e.L14_OPENAI,
                    t2_ok=275,
                    t2_dev=272,
                    t2_cv=277,
                    px_ok=445,
                    px_dev=448,
                    px_cv=450,
                    t4_ok=125,
                    t4_blind=70,
                    is_arm=True,
                ),
            },
        },
        f"{PREFIX}/decision.json": {
            "post_hoc": True,
            "rules_commit": RULES_COMMIT,
            "present_models": [rules_e.L14_OPENAI, "p7e-l14-core-seed1"],
            "seed1_gate": gate,
            "l14_openai": None,
            "l14_openai_balance": None,
            "l14_openai_replay": None,
            "dfn_l14": None,
        },
    }


def _full_12arm_bundle() -> dict[str, Any]:
    l14_base = rules_e.BaseAnchors(
        base_name=rules_e.L14_OPENAI,
        t2_correct=155,
        in10k_pct=75.80,
        in50k_pct=75.54,
        flickr_pct=65.00,
        pixmo_correct=220,
        t4_correct=90,
    )
    dfn_base = rules_e.BaseAnchors(
        base_name=rules_e.DFN_L14,
        t2_correct=309,
        in10k_pct=81.40,
        in50k_pct=81.41,
        flickr_pct=75.00,
        pixmo_correct=350,
        t4_correct=110,
    )
    files: dict[str, Any] = {
        f"{PREFIX}/base/{rules_e.L14_OPENAI}.json": _fake_base_eval(
            rules_e.L14_OPENAI,
            t2_ok=155,
            t4_ok=90,
            in10k=75.80,
            in50k=75.54,
            flickr=65.00,
        ),
        f"{PREFIX}/base/{rules_e.DFN_L14}.json": _fake_base_eval(
            rules_e.DFN_L14,
            t2_ok=309,
            t4_ok=110,
            in10k=81.40,
            in50k=81.41,
            flickr=75.00,
        ),
    }
    models_ctrl: dict[str, Any] = {
        rules_e.L14_OPENAI: _fake_control_entry(
            base_name=rules_e.L14_OPENAI,
            t2_ok=155,
            t2_dev=158,
            t2_cv=162,
            px_ok=220,
            px_dev=225,
            px_cv=228,
            t4_ok=90,
            t4_blind=51,
            is_arm=False,
        ),
        rules_e.DFN_L14: _fake_control_entry(
            base_name=rules_e.DFN_L14,
            t2_ok=309,
            t2_dev=306,
            t2_cv=312,
            px_ok=350,
            px_dev=352,
            px_cv=355,
            t4_ok=110,
            t4_blind=52,
            is_arm=False,
        ),
    }

    ep_by_group: dict[tuple[str, str], list[rules_e.SeedEndpoints]] = {}
    spec_scores = {
        (rules_e.L14_OPENAI, "core"): (274, 440, 75.50, 75.20, 64.50),
        (rules_e.L14_OPENAI, "nat"): (240, 380, 75.40, None, 64.40),
        (rules_e.L14_OPENAI, "norep"): (273, 438, 73.00, 72.90, 60.00),
        (rules_e.DFN_L14, "core"): (360, 510, 81.10, 81.00, 74.40),
    }
    for arm in STAGE7E_ARMS:
        t2_0, px_0, in10, in50_s1, fl = spec_scores[
            (arm.base_name, arm.arm_family)
        ]
        b = l14_base if arm.base_name == rules_e.L14_OPENAI else dfn_base
        t2_ok = t2_0 + 2 * (arm.seed - 1)
        px_ok = px_0 + 3 * (arm.seed - 1)
        in50 = in50_s1 if arm.seed == 1 else None
        files[f"{PREFIX}/arms/{arm.run_name}/eval_merged.json"] = (
            _fake_arm_eval(
                arm.run_name,
                base_name=arm.base_name,
                family=arm.arm_family,
                seed=arm.seed,
                t2_ok=t2_ok,
                t4_ok=130,
                base_in10k=b.in10k_pct,
                base_in50k=b.in50k_pct,
                base_flickr=b.flickr_pct,
                in10k=in10,
                in50k=in50,
                flickr=fl,
            )
        )
        files[f"{PREFIX}/arms/{arm.run_name}/sampling.json"] = _fake_sampling(
            arm.run_name, balanced=arm.arm_family != "nat"
        )
        models_ctrl[arm.run_name] = _fake_control_entry(
            base_name=arm.base_name,
            t2_ok=t2_ok,
            t2_dev=t2_ok - 2,
            t2_cv=t2_ok + 1,
            px_ok=px_ok,
            px_dev=px_ok + 2,
            px_cv=px_ok + 4,
            t4_ok=130,
            t4_blind=72,
            is_arm=True,
        )
        ep_by_group.setdefault((arm.base_name, arm.arm_family), []).append(
            rules_e.SeedEndpoints(
                t2_correct=t2_ok,
                t2_with_dev_offsets=t2_ok - 2,
                t2_with_cv_offsets=t2_ok + 1,
                pixmo_correct=px_ok,
                pixmo_with_cv_offsets=px_ok + 4,
                in10k_pct=in10,
                flickr_pct=fl,
            )
        )

    l14_core = ep_by_group[(rules_e.L14_OPENAI, "core")]
    l14_nat = ep_by_group[(rules_e.L14_OPENAI, "nat")]
    l14_norep = ep_by_group[(rules_e.L14_OPENAI, "norep")]
    dfn_core = ep_by_group[(rules_e.DFN_L14, "core")]

    files[f"{PREFIX}/controls.json"] = {
        "post_hoc": True,
        "replicates": 2000,
        "models": models_ctrl,
    }
    files[f"{PREFIX}/decision.json"] = {
        "post_hoc": True,
        "rules_commit": RULES_COMMIT,
        "present_models": list(models_ctrl),
        "seed1_gate": rules_e.check_seed1_gate(
            l14_core[0], base=l14_base, seed1_in50k_pct=75.20
        ),
        "l14_openai": {
            "transfer_gain": rules_e.decide_transfer_gain(
                l14_core,
                base=l14_base,
                seed1_in50k_pct=75.20,
                comparator_t2_correct=rules_e.VISMIN_L14_T2_CORRECT,
            ),
            "calibration_dev_offsets": rules_e.decide_calibration(
                158, [e.t2_correct for e in l14_core], base_t2_correct=155
            ),
            "calibration_cv_offsets": rules_e.decide_calibration(
                162, [e.t2_correct for e in l14_core], base_t2_correct=155
            ),
            "outside_set": {
                "mean_gain_items": 223.0,
                "ci95_items": [215.5, 230.5],
                "verdict": "transfers",
            },
            "t4_headline_shared": "t4_leaves_abstract",
            "wordings_shared": {"T1": "robust", "T3": "robust"},
        },
        "l14_openai_balance": rules_e.decide_balance_ablation(
            l14_core, l14_nat, base=l14_base
        ),
        "l14_openai_replay": rules_e.decide_replay_ablation(
            l14_core,
            l14_norep,
            base=l14_base,
            core_seed1_in50k_pct=75.20,
            norep_seed1_in50k_pct=72.90,
        ),
        "dfn_l14": {
            "transfer_gain": rules_e.decide_transfer_gain(
                dfn_core, base=dfn_base, seed1_in50k_pct=81.00
            ),
            "calibration_dev_offsets": rules_e.decide_calibration(
                306, [e.t2_correct for e in dfn_core], base_t2_correct=309
            ),
            "calibration_cv_offsets": rules_e.decide_calibration(
                312, [e.t2_correct for e in dfn_core], base_t2_correct=309
            ),
            "outside_set": {
                "mean_gain_items": 163.0,
                "ci95_items": [155.5, 170.5],
                "verdict": "transfers",
            },
            "t4_headline_shared": "t4_leaves_abstract",
            "wordings_shared": {"T1": "robust", "T3": "robust"},
        },
    }
    return files


def test_t17_stage7e_works_on_seed1_only_bundle() -> None:
    tables_mod = _paper_module("paper_tables")
    stub = _StubResults(_seed1_bundle())
    built = {t.name: t for t in tables_mod.t17_phase7_stage7e(stub)}
    assert set(built) == {
        "t17a_stage7e_arms",
        "t17b_stage7e_controls",
        "t17c_stage7e_sampling",
        "t17d_stage7e_decisions",
    }
    t17a = built["t17a_stage7e_arms"]
    assert [r[0] for r in t17a.rows] == [
        rules_e.L14_OPENAI,
        "p7e-l14-core-seed1",
    ]
    assert t17a.rows[1][-1] == "yes"

    t17b = built["t17b_stage7e_controls"]
    assert [r[0] for r in t17b.rows] == [
        rules_e.L14_OPENAI,
        "p7e-l14-core-seed1",
    ]
    idx_dev = t17b.columns.index("t2_dev_offsets")
    idx_cv = t17b.columns.index("t2_cv_offsets")
    assert t17b.rows[0][idx_dev] == "158"
    assert t17b.rows[0][idx_cv] == "162"
    assert t17b.rows[1][idx_cv] == "277"

    t17c = built["t17c_stage7e_sampling"]
    assert [r[0] for r in t17c.rows] == [str(n) for n in range(2, 11)]
    assert t17c.rows[0][-1] == "11.11"

    t17d = built["t17d_stage7e_decisions"]
    by_rule = {r[0]: r[2] for r in t17d.rows}
    assert by_rule["seed-1 stop gate on l14-openai"] == "go"
    assert by_rule["l14-openai: core transfer and controls"] == "not tested"
    assert by_rule["l14-openai balance ablation"] == "not tested"
    assert by_rule["l14-openai replay ablation"] == "not tested"
    assert by_rule["dfn-l14-dfn2b: core transfer and controls"] == "not tested"


def test_t17_stage7e_full_12arm_bundle_formats_all_verdicts_and_caps() -> None:
    tables_mod = _paper_module("paper_tables")
    stub = _StubResults(_full_12arm_bundle())
    built = {t.name: t for t in tables_mod.t17_phase7_stage7e(stub)}
    t17a = built["t17a_stage7e_arms"]
    assert len(t17a.rows) == 14
    by_model = {r[0]: r for r in t17a.rows}
    assert by_model["p7e-l14-core-seed1"][-1] == "yes"
    assert by_model["p7e-l14-norep-seed1"][-1] == "no"
    assert by_model["p7e-dfn-core-seed1"][-1] == "yes"

    t17c = built["t17c_stage7e_sampling"]
    assert [r[0] for r in t17c.rows] == [str(n) for n in range(2, 11)]
    assert "drawn_pct_p7e-l14-nat-seed1" in t17c.columns
    assert "drawn_pct_p7e-l14-core-seed1" not in t17c.columns
    assert float(t17c.rows[0][-1]) > float(t17c.rows[-1][-1])

    t17d = built["t17d_stage7e_decisions"]
    by_rule = {r[0]: r[2] for r in t17d.rows}
    assert by_rule["l14-openai: primary T2 gain over frozen base"] == (
        "gain_within_caps"
    )
    assert by_rule["l14-openai: margin over VisMin ViT-L/14 (201)"] == (
        "beats_comparator"
    )
    assert by_rule["l14-openai: 10-fold CV offsets on frozen base"] == (
        "gain_exceeds_calibration"
    )
    assert by_rule["balance: overall verdict"] == "balance_helps_beyond_prior"
    assert by_rule["replay: overall verdict"] == "replay_protects_retention"
    assert by_rule["dfn-l14-dfn2b: primary T2 gain over frozen base"] == (
        "gain_within_caps"
    )
    assert RULES_COMMIT in "\n".join(t17d.notes)
    # Every table renders cleanly as Markdown and CSV without em dashes.
    for table in built.values():
        md = table.markdown()
        csv_text = table.csv()
        assert "\u2014" not in md
        assert "\u2014" not in csv_text


def test_f12_stage7e_draws_cleanly_for_seed1_and_full_12arm() -> None:
    figures_mod = _paper_module("paper_figures")
    for bundle, expected_groups in (
        (_seed1_bundle(), 1),
        (_full_12arm_bundle(), 4),
    ):
        with matplotlib.rc_context(figures_mod.STYLE):
            fig = figures_mod.f12_phase7_stage7e(_StubResults(bundle))
            fig.set_dpi(200)
            FigureCanvasAgg(fig)
            fig.canvas.draw()
            assert len(fig.axes) == 3
            dots_t2 = [
                c
                for c in fig.axes[0].collections
                if isinstance(c, PathCollection)
            ]
            dots_px = [
                c
                for c in fig.axes[1].collections
                if isinstance(c, PathCollection)
            ]
            assert len(dots_t2) == expected_groups
            assert len(dots_px) == expected_groups
            in_bars, fl_bars = fig.axes[2].containers
            assert len(in_bars) == expected_groups
            assert len(fl_bars) == expected_groups
            seed_dots = [
                c
                for c in fig.axes[2].collections
                if isinstance(c, PathCollection)
            ]
            assert len(seed_dots) == 2 * expected_groups
            if expected_groups == 4:
                # No-replay group (index 2) has larger drops than core (0).
                assert in_bars[2].get_height() > in_bars[0].get_height()
                assert fl_bars[2].get_height() > fl_bars[0].get_height()
            assert fig.get_figwidth() <= 9.5
            for ax in fig.axes:
                ticks = ax.get_yticks()
                assert all(abs(t - round(t)) < 1e-6 for t in ticks)


def test_stage7e_handles_l14_only_fallbacks_and_outlier_seed_cap() -> None:
    tables_mod = _paper_module("paper_tables")
    figures_mod = _paper_module("paper_figures")
    bundle = _full_12arm_bundle()
    # Keep only l14-openai artifacts and exercise fallbacks and outlier drop.
    l14_files = {k: v for k, v in bundle.items() if "dfn" not in k}
    l14_files[f"{PREFIX}/decision.json"] = {
        **l14_files[f"{PREFIX}/decision.json"],
        "dfn_l14": None,
        "l14_openai": {
            **l14_files[f"{PREFIX}/decision.json"]["l14_openai"],
            "calibration_dev_offsets": rules_e.decide_calibration(
                150, [150, 150, 150], base_t2_correct=155
            ),
        },
    }
    arm1_ev = l14_files[f"{PREFIX}/arms/p7e-l14-core-seed1/eval_merged.json"]
    arm1_ev["scores"]["paired_tests"] = {
        "t2_mcnemar_vs_base": {"p_value": 2.5e-08}
    }
    # Outlier seed 3 drops 1.5 pt (> 1.0 cap) while mean stays below 1.0.
    arm3_ev = l14_files[f"{PREFIX}/arms/p7e-l14-core-seed3/eval_merged.json"]
    arm3_ev["scores"]["imagenet_10k"]["top1"] = 74.30
    ctrl_models = {
        k: {key: val for key, val in v.items() if key != "ranking"}
        for k, v in l14_files[f"{PREFIX}/controls.json"]["models"].items()
        if "dfn" not in k
    }
    l14_files[f"{PREFIX}/controls.json"] = {
        "post_hoc": True,
        "replicates": 2000,
        "models": ctrl_models,
    }

    stub = _StubResults(l14_files)
    built = {t.name: t for t in tables_mod.t17_phase7_stage7e(stub)}
    t17a = built["t17a_stage7e_arms"]
    row_s1 = next(r for r in t17a.rows if r[0] == "p7e-l14-core-seed1")
    assert row_s1[t17a.columns.index("t2_vs_base_p")] == "2.5e-08"
    t17b = built["t17b_stage7e_controls"]
    assert t17b.rows[0][t17b.columns.index("t1_exact_acc")] == "-"
    t17d = built["t17d_stage7e_decisions"]
    by_rule = {r[0]: r for r in t17d.rows}
    dev_rule = by_rule["l14-openai: Dev number offsets on frozen base"]
    assert dev_rule[2] == "no_gain"
    assert "share = -" in dev_rule[1]
    assert by_rule["dfn-l14-dfn2b: core transfer and controls"][2] == (
        "not tested"
    )

    with matplotlib.rc_context(figures_mod.STYLE):
        fig = figures_mod.f12_phase7_stage7e(stub)
        fig.set_dpi(200)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        # Core group IN-1k seed dots include the 1.5 pt outlier above 1.0 cap.
        core_in_dots = fig.axes[2].collections[0]
        assert isinstance(core_in_dots, PathCollection)
        ys = [float(y) for _, y in core_in_dots.get_offsets()]
        assert max(ys) > 1.0
        assert fig.axes[2].get_ylim()[1] >= max(ys)


def test_t17_and_f12_on_tracked_stage7e_results() -> None:
    data_mod = _paper_module("paper_data")
    tables_mod = _paper_module("paper_tables")
    figures_mod = _paper_module("paper_figures")
    results = data_mod.Results(ROOT)

    built = {t.name: t for t in tables_mod.t17_phase7_stage7e(results)}
    t17a = built["t17a_stage7e_arms"]
    assert len(t17a.rows) == 14
    by_model = {r[0]: r for r in t17a.rows}
    assert by_model["l14-openai"][t17a.columns.index("t2_correct")] == "155/491"
    assert (
        by_model["p7e-l14-core-seed1"][t17a.columns.index("t2_correct")]
        == "227/491"
    )
    assert by_model["p7e-l14-core-seed1"][-1] == "yes"
    assert by_model["p7e-l14-norep-seed1"][-1] == "no"
    assert by_model["dfn-l14-dfn2b"][t17a.columns.index("t2_correct")] == (
        "309/491"
    )
    assert by_model["p7e-dfn-core-seed1"][-1] == "no"

    t17b = built["t17b_stage7e_controls"]
    assert len(t17b.rows) == 14
    t17b_by_model = {r[0]: r for r in t17b.rows}
    assert (
        t17b_by_model["l14-openai"][t17b.columns.index("t2_cv_offsets")]
        == "160"
    )
    assert (
        t17b_by_model["p7e-l14-core-seed1"][t17b.columns.index("pixmo_correct")]
        == "349/962"
    )

    t17c = built["t17c_stage7e_sampling"]
    assert [r[0] for r in t17c.rows] == [str(n) for n in range(2, 11)]
    assert "drawn_pct_p7e-l14-nat-seed1" in t17c.columns

    t17d = built["t17d_stage7e_decisions"]
    by_rule = {r[0]: r[2] for r in t17d.rows}
    assert by_rule["seed-1 stop gate on l14-openai"] == "go"
    assert (
        by_rule["l14-openai: primary T2 gain over frozen base"]
        == "gain_within_caps"
    )
    assert (
        by_rule["l14-openai: margin over VisMin ViT-L/14 (201)"]
        == "beats_comparator"
    )
    assert by_rule["l14-openai: PixMo-Count gain over frozen base"] == (
        "transfers"
    )
    assert by_rule["l14-openai: T4 image-blind headline rule (all seeds)"] == (
        "t4_stays"
    )
    assert (
        by_rule["balance: overall verdict"]
        == "balance_helps_raw_only_unresolved"
    )
    assert by_rule["replay: overall verdict"] == "replay_protects_retention"
    assert (
        by_rule["dfn-l14-dfn2b: primary T2 gain over frozen base"]
        == "no_gain_shown"
    )
    assert (
        by_rule["dfn-l14-dfn2b: PixMo-Count gain over frozen base"]
        == "transfers"
    )
    for table in built.values():
        assert "\u2014" not in table.markdown()
        assert "\u2014" not in table.csv()

    with matplotlib.rc_context(figures_mod.STYLE):
        fig = figures_mod.f12_phase7_stage7e(results)
        fig.set_dpi(200)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        assert len(fig.axes) == 3
        assert fig.get_figwidth() <= 9.5
        for ax in fig.axes:
            ticks = ax.get_yticks()
            assert all(abs(t - round(t)) < 1e-6 for t in ticks)


def test_f12_keeps_mean_labels_and_low_drops_clear() -> None:
    figures_mod = _paper_module("paper_figures")
    bundle = _full_12arm_bundle()
    # A 9.99 pt Flickr30k gain sits next to a whole-number axis limit.
    seed1 = bundle[f"{PREFIX}/arms/p7e-l14-core-seed1/eval_merged.json"]
    base = bundle[f"{PREFIX}/base/l14-openai.json"]
    seed1["scores"]["flickr_1k"]["r1"] = (
        base["scores"]["flickr_1k"]["r1"] + 9.99
    )

    with matplotlib.rc_context(figures_mod.STYLE):
        fig = figures_mod.f12_phase7_stage7e(_StubResults(bundle))
        fig.set_dpi(200)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        assert fig.axes[2].get_ylim()[0] <= -10.5
        for ax in fig.axes[:2]:
            dots = [c for c in ax.collections if isinstance(c, PathCollection)]
            assert len(ax.texts) == len(dots)
            for label, group in zip(ax.texts, dots, strict=True):
                top = max(float(y) for _, y in group.get_offsets())
                box = label.get_window_extent()
                assert box.y0 > ax.transData.transform((0.0, top))[1]
