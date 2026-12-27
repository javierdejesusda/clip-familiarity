"""Paper figures F1 to F5 and Phase 5/6/7 figures F7 to F12.

F6 (context across phases) is left out until the owner asks for it
(plan section 11, R9). Each figure is written as PDF and PNG.
"""

from collections import Counter
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import math
import pathlib
from typing import Any

import matplotlib
from matplotlib import patheffects
from matplotlib import ticker
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType
import paper_data
from paper_data import Checkpoint
from paper_data import Results
import paper_tables

from clipfam.analysis.phase4_decision import CHANCE
from clipfam.analysis.phase4_decision import EQUIVALENCE_MARGIN
from clipfam.analysis.phase4_decision import MIN_RHO
from clipfam.analysis.phase7c_decision import CASP_T2_CORRECT
from clipfam.analysis.phase7e_decision import DFN_L14
from clipfam.analysis.phase7e_decision import L14_OPENAI
from clipfam.analysis.phase7e_decision import MAX_FLICKR_DROP
from clipfam.analysis.phase7e_decision import MAX_IMAGENET_DROP
from clipfam.analysis.phase7e_decision import VISMIN_L14_T2_CORRECT
from clipfam.phase4_registry import PRIMARY_SETS
from clipfam.phase7e_lora import STAGE7E_ARMS

INK = "#1f2933"
MUTED = "#7b8794"
AXIS = "#2b6cb0"
PLURAL = "#c05621"
KILL = "#9b2c2c"
CASP = "#2f855a"
NULLS = (
    ("random", "x", "#5a67d8"),
    ("permuted_text", "+", "#2f855a"),
    ("covariance_matched", "_", "#b7791f"),
)
REFERENCES = (
    ("axis p", AXIS, "o", lambda s: s["directions"]["w"]["rho_wc"]),
    ("zero-shot", "#2f855a", "s", lambda s: s["q4"]["zero_shot"]["rho_wc"]),
    ("probe", PLURAL, "^", lambda s: s["q4"]["probe"]["rho_wc"]),
    ("refit w_2to10", "#6b46c1", "D", lambda s: s["q5"]["rho_wc"]["value"]),
)


STYLE: dict[RcKeyType, Any] = {
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _checkpoint_axis(ax: Axes, checkpoints: Sequence[Checkpoint]) -> None:
    ax.set_xticks(range(len(checkpoints)))
    ax.set_xticklabels([c.name for c in checkpoints], rotation=90)
    ax.set_xlim(-0.6, len(checkpoints) - 0.4)
    for index in range(1, len(checkpoints)):
        if checkpoints[index].lineage != checkpoints[index - 1].lineage:
            ax.axvline(index - 0.5, color=MUTED, linewidth=0.5, alpha=0.5)


def f1_phase_map(results: Results) -> Figure:
    """Draws F1: the seven decision points in order with verdicts.

    Args:
        results: The tracked result reader.

    Returns:
        The figure.
    """
    runs = paper_tables.DECIDED_RUNS
    figure = Figure(figsize=(7.2, 1.6), layout="constrained")
    ax = figure.subplots()
    ax.set_axis_off()
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_ylim(-0.6, 0.6)
    for index, run in enumerate(runs):
        decision = str(results.decision_line(run))
        color = KILL if decision == "kill" else INK
        ax.text(
            index,
            0,
            "\n".join((*run.split("-"), decision)),
            ha="center",
            va="center",
            color=color,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "edgecolor": color,
            },
        )
        if index:
            ax.annotate(
                "",
                xy=(index - 0.42, 0),
                xytext=(index - 0.58, 0),
                arrowprops={"arrowstyle": "->", "color": MUTED},
            )
    ax.set_title("F1. Phase map: decided runs in order", loc="left")
    return figure


def f2_phase4_primary(results: Results) -> Figure:
    """Draws F2: rho_wc of w with its interval and the three null q95.

    Args:
        results: The tracked result reader.

    Returns:
        The figure, one panel per primary benchmark.
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    figure = Figure(figsize=(7.2, 3.4), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    x = range(len(checkpoints))
    for ax, benchmark in zip(axes, PRIMARY_SETS, strict=True):
        sets = [c.set(benchmark) for c in checkpoints]
        rho = [float(s["directions"]["w"]["rho_wc"]) for s in sets]
        low = [
            r - float(s["q1"]["rho_wc"]["low"])
            for r, s in zip(rho, sets, strict=True)
        ]
        high = [
            float(s["q1"]["rho_wc"]["high"]) - r
            for r, s in zip(rho, sets, strict=True)
        ]
        ax.errorbar(
            x,
            rho,
            yerr=[low, high],
            fmt="o",
            color=AXIS,
            markersize=3,
            capsize=2,
            label="rho_wc(p), 95% interval",
        )
        for band, marker, color in NULLS:
            ax.scatter(
                x,
                [float(s["directions"]["w"]["null_q95"][band]) for s in sets],
                marker=marker,
                color=color,
                s=16,
                label=f"{band} q95",
            )
        ax.axhline(MIN_RHO, color=MUTED, linestyle="--", linewidth=0.8)
        _checkpoint_axis(ax, checkpoints)
        ax.set_title(benchmark, loc="left")
    axes[0].set_ylabel("within-category Spearman rho_wc")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
    )
    figure.suptitle("F2. Phase 4 primary: the axis against its null bands")
    return figure


def f3_one_vs_many(results: Results) -> Figure:
    """Draws F3: A12 of the axis and of the plural direction.

    Args:
        results: The tracked result reader.

    Returns:
        The figure, one panel per primary benchmark.
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    decision = results.json(paper_data.PHASE4_DECISION)
    figure = Figure(figsize=(7.2, 3.4), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, benchmark in zip(axes, PRIMARY_SETS, strict=True):
        q2 = [c.set(benchmark)["q2"] for c in checkpoints]
        for key, offset, color, name in (
            ("a12", -0.15, AXIS, "A12(p)"),
            ("a12_plural", 0.15, PLURAL, "A12(p_pl)"),
        ):
            value = [float(q[key]["value"]) for q in q2]
            ax.errorbar(
                [i + offset for i in range(len(q2))],
                value,
                yerr=[
                    [
                        v - float(q[key]["low"])
                        for v, q in zip(value, q2, strict=True)
                    ],
                    [
                        float(q[key]["high"]) - v
                        for v, q in zip(value, q2, strict=True)
                    ],
                ],
                fmt="o",
                color=color,
                markersize=3,
                capsize=2,
                label=name,
            )
        ax.axhline(CHANCE, color=MUTED, linewidth=0.8)
        ax.axhline(
            CHANCE + EQUIVALENCE_MARGIN,
            color=MUTED,
            linestyle="--",
            linewidth=0.8,
        )
        _checkpoint_axis(ax, checkpoints)
        sub = decision["sub_labels"][benchmark]
        label = decision["labels"][benchmark] + (f" ({sub})" if sub else "")
        ax.set_title(f"{benchmark}\n{label}", loc="left")
    axes[0].set_ylabel("A12, 95% interval")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
    )
    figure.suptitle(f"F3. One versus many (verdict: {decision['one_vs_many']})")
    return figure


def f4_secondary_references(results: Results) -> Figure:
    """Draws F4: the axis next to the secondary reference estimates.

    Args:
        results: The tracked result reader.

    Returns:
        The figure, labeled secondary, one panel per primary benchmark.
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    figure = Figure(figsize=(7.2, 3.4), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, benchmark in zip(axes, PRIMARY_SETS, strict=True):
        for name, color, marker, read in REFERENCES:
            ax.scatter(
                range(len(checkpoints)),
                paper_data.values(checkpoints, benchmark, read),
                color=color,
                marker=marker,
                s=14,
                label=name,
            )
        ax.axhline(MIN_RHO, color=MUTED, linestyle="--", linewidth=0.8)
        _checkpoint_axis(ax, checkpoints)
        ax.set_title(benchmark, loc="left")
    axes[0].set_ylabel("rho_wc (points; no interval committed)")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
    )
    figure.suptitle("F4 (secondary). Axis, zero-shot, probe and refit")
    return figure


def _heatmap(ax: Axes, name: str, items: Sequence[Mapping[str, Any]]) -> None:
    cells = Counter((item["category"], int(item["count"])) for item in items)
    categories = sorted({category for category, _ in cells})
    counts = sorted({count for _, count in cells})
    grid = [[cells[(cat, n)] for n in counts] for cat in categories]
    image = ax.imshow(grid, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([str(n) for n in counts])
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories, fontsize=5)
    ax.set_xlabel("count N")
    ax.set_title(f"{name}: items by category and N", loc="left", fontsize=7)
    ax.figure.colorbar(image, ax=ax, shrink=0.8)


def f5_benchmark_construction(results: Results) -> Figure:
    """Draws F5: balance, ranking and boundary sets, freshness drops.

    Args:
        results: The tracked result reader.

    Returns:
        The figure.
    """
    freshness = results.json("results/phase4-fetch/freshness.json")
    figure = Figure(figsize=(10.0, 7.5), layout="constrained")
    axes = figure.subplots(2, 3)
    flat = list(axes.flat)
    sets = paper_data.phase4_sets()
    roles: dict[str, tuple[int, int]] = {}
    for ax, name in zip(flat, sets, strict=False):
        items = results.json(f"results/phase4-fetch/manifest-{name}.json")[
            "items"
        ]
        _heatmap(ax, name, items)
        roles[name] = (
            sum(bool(item["ranking"]) for item in items),
            sum(bool(item["boundary"]) for item in items),
        )
    ax = flat[4]
    positions = range(len(sets))
    ax.bar(
        [p - 0.2 for p in positions],
        [roles[s][0] for s in sets],
        0.4,
        color=AXIS,
        label="ranking",
    )
    ax.bar(
        [p + 0.2 for p in positions],
        [roles[s][1] for s in sets],
        0.4,
        color=PLURAL,
        label="boundary",
    )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(sets, rotation=20)
    ax.set_ylabel("manifest items")
    ax.legend()
    ax.set_title("Ranking and boundary items", loc="left", fontsize=7)
    ax = flat[5]
    drops = freshness["drops"]
    names = sorted(drops)
    bars = ax.barh(names, [drops[n] for n in names], color=MUTED)
    ax.bar_label(bars, labels=[f"{drops[n]:,}" for n in names], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, max(drops.values()) * 1.25)
    ax.set_xlabel("dropped candidates")
    images = freshness["images"]
    ax.set_title(
        f"Freshness drops\n({images['checked']:,} manifest vs "
        f"{images['inventory']:,} reference images)",
        loc="left",
        fontsize=7,
    )
    figure.suptitle(f"F5. Benchmark construction ({freshness['statement']})")
    return figure


def _seed_legend_label(seeds: Sequence[int], t2s: Sequence[float]) -> str:
    ordered = sorted(set(seeds))
    if len(ordered) == 1:
        return f"CASP seed {ordered[0]} ({t2s[0]:.1f}%)"
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        span = f"{ordered[0]}-{ordered[-1]}"
    else:
        span = ",".join(str(s) for s in ordered)
    return f"CASP seeds {span} ({min(t2s):.1f}-{max(t2s):.1f}%)"


def _is_full_casp_arm(arm_cfg: Mapping[str, Any]) -> bool:
    return (
        str(arm_cfg["mode"]) == "casp"
        and bool(arm_cfg["unfreeze_attn_pool"])
        and float(arm_cfg["lambda_sp"]) > 0.0
        and float(arm_cfg["lambda_ord"]) > 0.0
        and float(arm_cfg["lambda_emb"]) > 0.0
        and float(arm_cfg["lambda_sim"]) > 0.0
        and float(arm_cfg["source_weights"].get("composite", 0.0)) > 0.0
    )


def f7_sota_frontier(results: Results) -> Figure:
    """Draws F7: single-embedding frontier and retention Pareto.

    Args:
        results: The tracked result reader.

    Returns:
        Two-panel figure comparing 35 frozen encoders (Phases 5A, 6A, and 7A),
        prior counting fine-tunes, Phase 5 Step B Tier C arms, Phase 6 CASP,
        and tracked Phase 7B full-CASP replications.
    """
    p5a = results.json("results/phase5-step-a/decision.json")
    p5b = results.json("results/phase5-step-b/decision.json")
    b0 = results.json("results/phase5-step-b/b0.json")
    p6a = results.json("results/phase6-audit/summary.json")
    p7a = results.json("results/phase7-audit/summary.json")
    param_acc = results.json("results/phase7-diagnostics/param-accounting.json")
    conf = results.json("results/phase6-casp/casp-r1/confirmatory.json")
    t2_n = float(conf["t2"]["items"])
    paiss = conf["t2"]["paiss"]
    paiss_pub = 100.0 * paiss["paiss"]["correct"] / paiss["paiss"]["items"]
    paiss_dom = 100.0 * paiss["dominance_bound"] / t2_n
    arms_by_name = {str(a["name"]): a for a in p5b["arms"]}

    p7_frozen_params: list[float] = []
    p7_frozen_t2: list[float] = []
    for row in p7a["rows"]:
        enc = str(row["encoder"])
        detail = results.json(f"results/phase7-audit/{enc}.json")
        p7_frozen_params.append(float(detail["params"]["total"]) / 1e6)
        p7_frozen_t2.append(100.0 * int(row["t2_correct"]) / t2_n)

    gopt_seeds: list[tuple[str, int, float, float | None]] = []
    other_reps: list[tuple[str, str, float, float | None]] = []
    for arm_name in paper_tables.tracked_phase7_casp_arms(results):
        ev = results.json(f"results/phase7-casp/{arm_name}/eval_merged.json")
        if not _is_full_casp_arm(ev["arm"]):
            continue
        t2_pct = 100.0 * float(ev["scores"]["t2"]["top1"])
        rg = ev.get("retention_guards")
        in50k_drop = (
            float(rg["in50k_drop"]) if isinstance(rg, Mapping) else None
        )
        base_name = str(ev["meta"]["base_name"])
        if base_name == str(conf["base_name"]):
            gopt_seeds.append(
                (arm_name, int(ev["arm"]["seed"]), t2_pct, in50k_drop)
            )
        else:
            other_reps.append((arm_name, base_name, t2_pct, in50k_drop))

    figure = Figure(figsize=(8.6, 3.8), layout="constrained")
    axes = figure.subplots(1, 2)

    ax = axes[0]
    p5_frozen = [r for r in p5a["records"] if r["group"] == "g_frozen"]
    p5_tuned = [r for r in p5a["records"] if r["group"] == "g_tuned"]
    p6_new = [r for r in p6a["rows"] if r["source"] == "phase6-audit"]

    ax.scatter(
        [r["total_params"] / 1e6 for r in p5_frozen],
        [100.0 * r["t2_correct"] / t2_n for r in p5_frozen],
        color=MUTED,
        marker="o",
        s=22,
        alpha=0.85,
        label=f"Phase 5A frozen ({len(p5_frozen)})",
    )
    ax.scatter(
        [r["total_params"] / 1e6 for r in p5_tuned],
        [100.0 * r["t2_correct"] / t2_n for r in p5_tuned],
        color=PLURAL,
        marker="s",
        s=28,
        label=f"Prior counting fine-tunes ({len(p5_tuned)})",
    )
    ax.scatter(
        [r["total_params"] / 1e6 for r in p6_new],
        [100.0 * r["t2_correct"] / t2_n for r in p6_new],
        color=AXIS,
        marker="^",
        s=36,
        label=f"Phase 6A frozen ({len(p6_new)})",
    )
    ax.scatter(
        p7_frozen_params,
        p7_frozen_t2,
        color="#6b46c1",
        marker="D",
        s=30,
        alpha=0.9,
        label=f"Phase 7A frozen ({len(p7_frozen_params)})",
    )
    b0_params = next(
        r["total_params"]
        for r in p5_frozen
        if r["name"] == p5a["base"]["choice"]
    )
    ax.scatter(
        [b0_params / 1e6 for _ in p5b["arms"]],
        [100.0 * a["t2_correct"] / t2_n for a in p5b["arms"]],
        color=KILL,
        marker="x",
        s=36,
        label="Phase 5B Tier C (B4a, B4b)",
    )
    gopt_params = next(
        r["total_params"] for r in p6_new if r["encoder"] == conf["base_name"]
    )
    casp_t2 = 100.0 * conf["t2"]["correct"] / t2_n
    ax.scatter(
        [gopt_params / 1e6],
        [casp_t2],
        color=CASP,
        marker="*",
        s=110,
        zorder=6,
        label=f"CASP {conf['arm_name']} ({casp_t2:.1f}%)",
    )
    if gopt_seeds:
        seed_ids = [seed_id for _, seed_id, _, _ in gopt_seeds]
        seed_t2s = [t2_pct for _, _, t2_pct, _ in gopt_seeds]
        ax.scatter(
            [gopt_params / 1e6 for _ in gopt_seeds],
            seed_t2s,
            color=CASP,
            marker="P",
            s=48,
            edgecolors=INK,
            linewidths=0.5,
            zorder=5,
            label=_seed_legend_label(seed_ids, seed_t2s),
        )
    for _, base_name, t2_pct, _ in other_reps:
        base_m = float(param_acc[base_name]["base_total"]) / 1e6
        short = "so400m" if "so400m" in base_name else base_name
        ax.scatter(
            [base_m],
            [t2_pct],
            color=CASP,
            marker="D",
            s=52,
            edgecolors=INK,
            linewidths=0.6,
            zorder=5,
            label=f"CASP {short} ({t2_pct:.1f}%)",
        )
    ax.axhline(
        paiss_pub,
        color=MUTED,
        linestyle=":",
        linewidth=0.9,
        label=f"Paiss published ({paiss_pub:.1f}%)",
    )
    ax.axhline(
        paiss_dom,
        color=INK,
        linestyle="--",
        linewidth=0.9,
        label=f"Paiss dominance ({paiss_dom:.1f}%)",
    )
    ax.set_xscale("log")
    ax.set_xticks([150, 300, 600, 1200, 2400])
    ax.set_xticklabels(["150", "300", "600", "1200", "2400"])
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("total parameters (M, log scale)")
    ax.set_ylabel("CountBench-491 (T2) top-1 (%)")
    ax.set_ylim(25, 97)
    ax.set_title("A. Single-embedding frontier (35 frozen)", loc="left")
    ax.legend(
        fontsize=5.4,
        loc="upper left",
        labelspacing=0.26,
        handletextpad=0.35,
        borderpad=0.3,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    ax = axes[1]
    b0_t2 = 100.0 * int(b0["t2"]["correct"]) / t2_n
    c_star_t2 = 100.0 * int(p6a["c_star_frozen"]["t2_correct"]) / t2_n
    in1k_cap = float(conf["guards"]["imagenet_max_drop"])
    pareto_points: list[
        tuple[float, float, str, str, str, tuple[int, int], str]
    ] = [
        (
            0.0,
            b0_t2,
            "B0\n(SigLIP2-B/16)",
            MUTED,
            "o",
            (-6, -4),
            "right",
        ),
        (
            float(p5b["guards"]["B4a"]["imagenet_drop"]),
            100.0 * arms_by_name["B4a"]["t2_correct"] / t2_n,
            "B4a",
            KILL,
            "x",
            (-8, 6),
            "right",
        ),
        (
            float(p5b["guards"]["B4b"]["imagenet_drop"]),
            100.0 * arms_by_name["B4b"]["t2_correct"] / t2_n,
            "B4b",
            KILL,
            "x",
            (6, 4),
            "left",
        ),
        (
            0.0,
            c_star_t2,
            "C**_frozen\n(gopt-384)",
            AXIS,
            "^",
            (-6, -12),
            "right",
        ),
        (
            float(conf["guards"]["imagenet_drop"]),
            casp_t2,
            f"CASP {conf['arm_name']}",
            CASP,
            "*",
            (-8, 1),
            "right",
        ),
    ]
    for arm_name, _, t2_pct, in50k_drop in gopt_seeds:
        if in50k_drop is None:
            continue
        short_lbl = arm_name.rsplit("-", 1)[-1]
        if t2_pct >= casp_t2:
            offset, ha = (7, 3), "left"
        else:
            offset, ha = (7, -6), "left"
        pareto_points.append(
            (in50k_drop, t2_pct, short_lbl, CASP, "P", offset, ha)
        )
    if other_reps:
        so_ref = results.json("results/phase7-audit/so400m-frozen-50k.json")
        so_base_t2 = 100.0 * float(so_ref["t2_phase5a_anchor"]["top1"])
        pareto_points.append(
            (0.0, so_base_t2, "so400m base", AXIS, "v", (-6, -4), "right")
        )
        for arm_name, base_name, t2_pct, in50k_drop in other_reps:
            if in50k_drop is None:
                continue
            short = "so400m" if "so400m" in base_name else arm_name
            pareto_points.append(
                (in50k_drop, t2_pct, "", CASP, "D", (0, 0), "left")
            )
            # The gap left of the cap line is too narrow for this label, so it
            # sits past the line with a leader back to its marker.
            label_x, label_y = in1k_cap + 0.2, t2_pct + 1.2
            ax.plot(
                [in50k_drop, label_x - 0.06],
                [t2_pct, label_y + 0.5],
                color=CASP,
                linewidth=0.6,
                zorder=3,
            )
            ax.text(
                label_x,
                label_y,
                f"CASP {short}",
                fontsize=6.6,
                color=CASP,
                ha="left",
                va="bottom",
            )
    for drop, acc, label, color, marker, offset, ha in pareto_points:
        size = 110 if marker == "*" else (50 if marker in {"P", "D"} else 40)
        edge = INK if marker in {"P", "D"} else None
        lw = 0.5 if marker in {"P", "D"} else None
        ax.scatter(
            [drop],
            [acc],
            color=color,
            marker=marker,
            s=size,
            edgecolors=edge,
            linewidths=lw,
            zorder=5 if marker in {"*", "P", "D"} else 4,
        )
        ax.annotate(
            label,
            (drop, acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.6,
            color=color,
            ha=ha,
        )
    ax.axvline(
        in1k_cap,
        color=KILL,
        linestyle="--",
        linewidth=0.8,
        label=f"IN-1k drop cap ({in1k_cap:.1f} pt)",
    )
    ax.axhline(
        paiss_dom,
        color=INK,
        linestyle="--",
        linewidth=0.8,
        label=f"Paiss dominance ({paiss_dom:.1f}%)",
    )
    ax.set_xlabel("ImageNet-1k 50k top-1 drop vs base (pts, lower is better)")
    ax.set_ylabel("CountBench-491 (T2) top-1 (%)")
    ax.set_xlim(-2.6, 6.5)
    ax.set_ylim(42, 95)
    ax.set_title("B. Counting vs zero-shot retention", loc="left")
    ax.legend(fontsize=6.3, loc="lower left")

    figure.suptitle(
        "F7. Single-embedding dual-encoder frontier "
        "(35 frozen encoders and CASP)"
    )
    return figure


def f8_casp_per_count(results: Results) -> Figure:
    """Draws F8: confirmatory rho_wc gains and per-count N=2..10 accuracy.

    Args:
        results: The tracked result reader.

    Returns:
        Two-panel figure for T1/T3 rho_wc and T2/T4 per-count accuracy.
    """
    conf = results.json("results/phase6-casp/casp-r1/confirmatory.json")
    gopt = results.json("results/phase6-audit/siglip2-gopt-384.json")
    fg = results.json("results/phase6-audit/fg-clip2-so400m.json")
    manifest = results.json("results/phase6-audit/t4-manifest.json")
    t4_truth = [int(item["count"]) for item in manifest["items"]]

    figure = Figure(figsize=(8.6, 3.6), layout="constrained")
    axes = figure.subplots(1, 2)

    ax = axes[0]
    benchmarks = (
        "T1\ncoco-fresh",
        "T3\npixmo-points",
        "T3\n5 held-out cats\n(secondary)",
    )
    base_vals = [
        float(conf["t1"]["base_rho_wc"]),
        float(conf["t3"]["base_rho_wc"]),
        float(conf["t3"]["transfer_5cat"]["base_rho_wc"]),
    ]
    probe_vals = [
        float(conf["t1"]["base_probe_rho_wc"]),
        float(conf["t3"]["base_probe_rho_wc"]),
        float(conf["t3"]["transfer_5cat"]["base_probe_rho_wc"]),
    ]
    casp_vals = [
        float(conf["t1"]["arm_rho_wc"]),
        float(conf["t3"]["arm_rho_wc"]),
        float(conf["t3"]["transfer_5cat"]["arm_rho_wc"]),
    ]
    x = [0.0, 1.0, 2.0]
    width = 0.25
    ax.bar(
        [p - width for p in x],
        base_vals,
        width,
        color=MUTED,
        label="Frozen base (gopt-384)",
    )
    ax.bar(
        x,
        probe_vals,
        width,
        color=AXIS,
        label="Frozen linear probe",
    )
    ax.bar(
        [p + width for p in x],
        casp_vals,
        width,
        color=CASP,
        label="CASP casp-r1",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks)
    ax.set_ylabel("item-weighted Spearman rho_wc")
    ax.set_ylim(0.0, 0.56)
    ax.set_title("A. Balanced T1 and T3 ordering", loc="left")
    ax.legend(fontsize=6.5, loc="upper right")

    ax = axes[1]
    counts = list(range(2, 11))
    t2_casp = [
        100.0 * float(conf["t2"]["per_count"][str(n)]["top1"]) for n in counts
    ]
    t4_casp = [
        100.0 * float(conf["t4"]["per_count"][str(n)]["top1"]) for n in counts
    ]
    gopt_preds = [int(p) for p in gopt["t4"]["predictions"]]
    fg_preds = [int(p) for p in fg["t4"]["predictions"]]
    t4_base = []
    t4_fg = []
    for n in counts:
        idx = [i for i, t in enumerate(t4_truth) if t == n]
        t4_base.append(100.0 * sum(gopt_preds[i] == n for i in idx) / len(idx))
        t4_fg.append(100.0 * sum(fg_preds[i] == n for i in idx) / len(idx))
    ax.plot(
        counts,
        t2_casp,
        color=CASP,
        marker="o",
        linewidth=1.5,
        label=f"T2 CASP {conf['arm_name']} ({100.0 * conf['t2']['top1']:.1f}%)",
    )
    ax.plot(
        counts,
        t4_casp,
        color=CASP,
        linestyle="--",
        marker="^",
        linewidth=1.3,
        label=f"T4 CASP {conf['arm_name']} ({100.0 * conf['t4']['top1']:.1f}%)",
    )
    ax.plot(
        counts,
        t4_fg,
        color=PLURAL,
        linestyle=":",
        marker="s",
        linewidth=1.1,
        label=f"T4 fg-clip2-so400m ({100.0 * fg['t4']['top1']:.1f}%, expl.)",
    )
    ax.plot(
        counts,
        t4_base,
        color=AXIS,
        linestyle=":",
        marker="v",
        linewidth=1.1,
        label=f"T4 gopt-384 base ({100.0 * gopt['t4']['top1']:.1f}%)",
    )
    ax.set_xticks(counts)
    ax.set_xlabel("ground-truth count N")
    ax.set_ylabel("9-way top-1 accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Per-count accuracy (T2 and sealed T4)", loc="left")
    ax.legend(
        fontsize=6.2,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.74),
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="none",
    )

    figure.suptitle(
        "F8. Phase 6 confirmatory and secondary gains across benchmarks and N"
    )
    return figure


def f9_casp_dev_wise_ft(results: Results) -> Figure:
    """Draws F9: Stage 6B Dev Suite trajectory and decoupled WiSE-FT sweep.

    Args:
        results: The tracked result reader.

    Returns:
        Two-panel figure for Dev Suite dynamics and step-200 WiSE-FT trade-off.
    """
    train_sum = results.json("results/phase6-casp/casp-r1/train_summary.json")
    wise_ft = results.json("results/phase6-casp/casp-r1/wise_ft.json")
    base_ret = float(wise_ft["base_d_ret"])
    sel_step = int(wise_ft["selected_checkpoint_step"])

    figure = Figure(figsize=(8.6, 3.6), layout="constrained")
    axes = figure.subplots(1, 2)

    ax = axes[0]
    steps = [int(e["step"]) for e in train_sum["dev_history"]]
    d_nat = [
        100.0 * float(e["metrics"]["d_nat_top1"])
        for e in train_sum["dev_history"]
    ]
    d_b_rho = [
        100.0 * float(e["metrics"]["d_b_rho"]) for e in train_sum["dev_history"]
    ]
    d_ret_drop = [
        base_ret - float(e["metrics"]["d_ret_r1"])
        for e in train_sum["dev_history"]
    ]
    ax.plot(steps, d_nat, color=CASP, marker="o", label="D_nat top-1 (%)")
    ax.plot(
        steps,
        d_b_rho,
        color=AXIS,
        marker="s",
        label="D_b rho_wc (x100)",
    )
    ret_cap = float(wise_ft["max_ret_drop"])
    ax.axvline(sel_step, color=MUTED, linestyle="--", linewidth=0.8)
    ax.set_xlabel("training step")
    ax.set_ylabel("D_nat top-1 (%) / D_b rho_wc (x100)")
    ax.set_ylim(24, 70)
    ax.set_title("A. Stage 6B Dev Suite trajectory", loc="left")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(
        steps,
        d_ret_drop,
        color=KILL,
        linestyle=":",
        marker="^",
        label="D_ret R@1 drop (pts)",
    )
    ax_r.axhline(
        ret_cap,
        color=KILL,
        linestyle="--",
        linewidth=0.7,
        alpha=0.7,
        label=f"D_ret drop cap ({ret_cap:.1f} pt)",
    )
    ax_r.set_ylabel("D_ret R@1 drop (pts)", color=KILL)
    ax_r.set_ylim(-0.2, 2.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.0, loc="lower right")

    ax = axes[1]
    sweep_200 = next(
        s for s in wise_ft["sweeps"] if int(s["checkpoint_step"]) == sel_step
    )
    drops = [
        base_ret - float(g["metrics"]["d_ret_r1"]) for g in sweep_200["grid"]
    ]
    nats = [
        100.0 * float(g["metrics"]["d_nat_top1"]) for g in sweep_200["grid"]
    ]
    a_vis = [float(g["alpha_vis"]) for g in sweep_200["grid"]]
    sc = ax.scatter(
        drops,
        nats,
        c=a_vis,
        cmap="viridis",
        s=26,
        alpha=0.85,
    )
    sel = sweep_200["selected"]
    raw_pt = next(
        g
        for g in sweep_200["grid"]
        if float(g["alpha_vis"]) == 1.0 and float(g["alpha_text"]) == 1.0
    )
    ax.scatter(
        [base_ret - float(raw_pt["metrics"]["d_ret_r1"])],
        [100.0 * float(raw_pt["metrics"]["d_nat_top1"])],
        color=KILL,
        marker="x",
        s=65,
        zorder=5,
        label=f"Raw step {sel_step} (1.0, 1.0)",
    )
    ax.scatter(
        [base_ret - float(sel["d_ret_r1"])],
        [100.0 * float(sel["d_nat_top1"])],
        color=CASP,
        marker="*",
        s=120,
        zorder=6,
        label=(
            f"Selected WiSE-FT ({float(sel['alpha_vis']):.1f}, "
            f"{float(sel['alpha_text']):.1f})"
        ),
    )
    ax.axvline(
        ret_cap,
        color=KILL,
        linestyle="--",
        linewidth=0.8,
        label=f"D_ret drop cap ({ret_cap:.1f} pt)",
    )
    figure.colorbar(sc, ax=ax, shrink=0.85, label="alpha_vis")
    ax.set_xlabel("D_ret R@1 drop vs base (pts)")
    ax.set_ylabel("D_nat 9-way top-1 (%)")
    ax.set_title("B. Step-200 decoupled WiSE-FT grid", loc="left")
    ax.legend(
        fontsize=6.2,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    figure.suptitle(
        "F9. Stage 6B Dev Suite dynamics and decoupled WiSE-FT selection"
    )
    return figure


def f10_phase7_casp_arms(results: Results) -> Figure:
    """Draws F10: two-panel T2 and sealed T4 top-1 per tracked Stage 7B arm.

    Args:
        results: The tracked result reader.

    Returns:
        Compact two-panel bar figure comparing tracked Stage 7B arms against
        `casp-r1`, frozen `siglip2-gopt-384`, and frozen `siglip2-so400m-384`
        horizontal reference lines.
    """
    arms = paper_tables.tracked_phase7_casp_arms(results)
    conf = results.json("results/phase6-casp/casp-r1/confirmatory.json")
    gopt = results.json("results/phase6-audit/siglip2-gopt-384.json")
    so400m = results.json("results/phase7-audit/so400m-frozen-50k.json")
    casp_t2 = 100.0 * float(conf["t2"]["top1"])
    casp_t4 = 100.0 * float(conf["t4"]["top1"])
    gopt_t2 = 100.0 * float(gopt["t2"]["top1"])
    gopt_t4 = 100.0 * float(gopt["t4"]["top1"])
    so_t2 = 100.0 * float(so400m["t2_phase5a_anchor"]["top1"])
    so_t4 = 100.0 * float(so400m["t4_stage6a"]["top1"])

    t2_vals: list[float] = []
    t4_vals: list[float] = []
    bar_colors: list[str] = []
    for arm in arms:
        ev = results.json(f"results/phase7-casp/{arm}/eval_merged.json")
        scores = ev["scores"]
        t2_vals.append(100.0 * float(scores["t2"]["top1"]))
        t4_vals.append(100.0 * float(scores["t4"]["top1"]))
        if str(ev["meta"]["base_name"]) == "siglip2-so400m-384":
            bar_colors.append(PLURAL)
        elif _is_full_casp_arm(ev["arm"]):
            bar_colors.append(CASP)
        else:
            bar_colors.append(AXIS)

    x = list(range(len(arms)))
    width = 0.62
    figure = Figure(figsize=(8.8, 3.9), layout="constrained")
    ax_t2, ax_t4 = figure.subplots(1, 2)

    label_halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]

    t2_bars = ax_t2.bar(x, t2_vals, width, color=bar_colors, zorder=2)
    t2_labels = ax_t2.bar_label(
        t2_bars, fmt="%.1f", fontsize=5.8, padding=2, zorder=6
    )
    for txt in t2_labels:
        txt.set_path_effects(label_halo)
    ax_t2.axhline(
        casp_t2,
        color=CASP,
        linestyle="--",
        linewidth=1.0,
        zorder=3,
        label=f"casp-r1 T2 ({casp_t2:.1f}%)",
    )
    ax_t2.axhline(
        gopt_t2,
        color=MUTED,
        linestyle=":",
        linewidth=1.0,
        zorder=3,
        label=f"siglip2-gopt-384 T2 ({gopt_t2:.1f}%)",
    )
    ax_t2.axhline(
        so_t2,
        color=PLURAL,
        linestyle="-.",
        linewidth=1.0,
        zorder=3,
        label=f"siglip2-so400m-384 T2 ({so_t2:.1f}%)",
    )
    ax_t2.set_xticks(x)
    ax_t2.set_xticklabels(arms, rotation=32, ha="right", fontsize=6.4)
    ax_t2.set_ylabel("9-way top-1 accuracy (%)")
    ax_t2.set_ylim(
        min(70.0, min(t2_vals, default=so_t2) - 4.0),
        max(98.5, max(t2_vals, default=casp_t2) + 7.5),
    )
    ax_t2.set_title("A. CountBench-491 (T2)", loc="left")
    ax_t2.legend(
        fontsize=5.4,
        loc="upper left",
        ncols=2,
        columnspacing=0.8,
        handlelength=1.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    t4_bars = ax_t4.bar(x, t4_vals, width, color=bar_colors, zorder=2)
    t4_labels = ax_t4.bar_label(
        t4_bars, fmt="%.1f", fontsize=5.8, padding=2, zorder=6
    )
    for txt in t4_labels:
        txt.set_path_effects(label_halo)
    ax_t4.axhline(
        casp_t4,
        color=CASP,
        linestyle="--",
        linewidth=1.0,
        zorder=3,
        label=f"casp-r1 T4 ({casp_t4:.1f}%)",
    )
    ax_t4.axhline(
        gopt_t4,
        color=MUTED,
        linestyle=":",
        linewidth=1.0,
        zorder=3,
        label=f"siglip2-gopt-384 T4 ({gopt_t4:.1f}%)",
    )
    ax_t4.axhline(
        so_t4,
        color=PLURAL,
        linestyle="-.",
        linewidth=1.0,
        zorder=3,
        label=f"siglip2-so400m-384 T4 ({so_t4:.1f}%)",
    )
    ax_t4.set_xticks(x)
    ax_t4.set_xticklabels(arms, rotation=32, ha="right", fontsize=6.4)
    ax_t4.set_ylabel("9-way top-1 accuracy (%)")
    ax_t4.set_ylim(
        min(18.0, min(t4_vals, default=so_t4) - 4.0),
        max(45.5, max(t4_vals, default=casp_t4) + 8.0),
    )
    ax_t4.set_title("B. Sealed TallyQA-VG (T4)", loc="left")
    ax_t4.legend(
        fontsize=5.4,
        loc="upper left",
        ncols=2,
        columnspacing=0.8,
        handlelength=1.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    figure.suptitle("F10. Phase 7 Stage 7B arms: T2 and sealed T4 top-1")
    return figure


def _seed_panel(
    ax: Axes, groups: Sequence[tuple[str, Sequence[float]]], base: float
) -> None:
    """Draws one dot per training seed, the group mean and the base line."""
    for x, (_, values) in enumerate(groups):
        spread = 0.09 * (len(values) - 1)
        offsets = [0.18 * index - spread for index in range(len(values))]
        ax.scatter(
            [x + offset for offset in offsets],
            values,
            s=26,
            color=(AXIS, PLURAL, CASP)[x],
            zorder=3,
        )
        mean = sum(values) / len(values)
        ax.hlines(mean, x - 0.32, x + 0.32, color=INK, linewidth=1.2, zorder=2)
        ax.annotate(
            f"{mean:.1f}",
            (x + 0.34, mean),
            fontsize=6.6,
            va="center",
        )
    ax.axhline(base, color=MUTED, linestyle=":", linewidth=1.0)
    ax.annotate(
        f"frozen base {base:.1f}",
        (-0.45, base),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=6.6,
        color=MUTED,
    )
    ax.set_xticks(range(len(groups)), [name for name, _ in groups])
    ax.set_xlim(-0.5, len(groups) - 0.25)
    ax.set_ylabel("9-way top-1 accuracy (%)")


def f11_phase7_stage7c(results: Results) -> Figure:
    """Draws F11: the Stage 7C recipes per seed and the image-blind check.

    Args:
        results: The tracked result reader.

    Returns:
        Three panels: CountBench-491 and PixMo-Count accuracy per training
        seed of each recipe, and the T4 gain over the frozen base with the
        real images and with the average image in their place.
    """
    models = results.json("results/phase7-stage7c/controls.json")["models"]
    base = models["siglip2-gopt-384"]
    recipes = (
        ("standard\nLoRA", [m for m in models if "std-lora" in m]),
        ("one wrong\nnumber", [m for m in models if "single-neg" in m]),
        ("CASP", ["casp-r1"]),
    )

    def pixmo(model: Mapping[str, Any]) -> float:
        record = model["pixmo_count"]
        correct = record["correct"][record["primary_wording"]]
        return 100.0 * int(correct) / int(record["items"])

    items = int(base["t2"]["items"])
    t2 = [
        (name, [100.0 * int(models[m]["t2"]["correct"]) / items for m in arms])
        for name, arms in recipes[:2]
    ]
    t2.append(("CASP", [100.0 * n / items for n in CASP_T2_CORRECT]))

    figure = Figure(figsize=(8.8, 3.0), layout="constrained")
    ax_t2, ax_pixmo, ax_blind = figure.subplots(1, 3)
    _seed_panel(ax_t2, t2, 100.0 * int(base["t2"]["correct"]) / items)
    ax_t2.set_ylim(81.0, 92.0)
    ax_t2.set_title("A. CountBench-491 (T2)", loc="left")
    _seed_panel(
        ax_pixmo,
        [(name, [pixmo(models[m]) for m in arms]) for name, arms in recipes],
        pixmo(base),
    )
    ax_pixmo.set_ylim(42.0, 65.0)
    ax_pixmo.set_title("B. PixMo-Count", loc="left")

    blind = [
        model["image_blind"]["T4"]
        for model in (base, *(models[m] for _, a in recipes for m in a))
    ]
    seen = [r["seen_correct"] - blind[0]["seen_correct"] for r in blind[1:]]
    mean_image = [
        r["mean_image_correct"] - blind[0]["mean_image_correct"]
        for r in blind[1:]
    ]
    x = list(range(len(seen)))
    ax_blind.bar(
        [i - 0.2 for i in x], seen, 0.38, color=AXIS, label="real image"
    )
    ax_blind.bar(
        [i + 0.2 for i in x],
        mean_image,
        0.38,
        color=MUTED,
        label="average image",
    )
    ax_blind.set_xticks(
        x,
        [
            f"{prefix}{seed}"
            for prefix, (_, arms) in zip(("L", "W", "C"), recipes, strict=True)
            for seed in (range(1, 4) if len(arms) > 1 else (0,))
        ],
    )
    ax_blind.set_xlabel(
        "L = standard LoRA, W = one wrong\nnumber, C = CASP; digit = seed"
    )
    ax_blind.set_ylabel("T4 items gained over the base")
    ax_blind.set_ylim(0, 68)
    ax_blind.legend(loc="upper left", ncols=2, fontsize=6.6)
    ax_blind.set_title("C. T4 gain, real and average image", loc="left")
    figure.suptitle("F11. Phase 7 Stage 7C (post hoc): recipes and controls")
    return figure


def f12_phase7_stage7e(results: Results) -> Figure:
    """Draws F12: Stage 7E CLIP ViT-L/14 transfer, ablations, and retention.

    Works with seed-1-only, `l14-openai`-only, or full 12-arm tracked
    Stage 7E outputs under `results/phase7-stage7e/`.

    Args:
        results: The tracked result reader.

    Returns:
        Three-panel landscape figure: CountBench-491 (T2), PixMo-Count, and
        zero-shot retention drops (ImageNet-1k 10k and Flickr30k 1k) against
        preset drop caps.
    """
    prefix = "results/phase7-stage7e"
    models = results.json(f"{prefix}/controls.json")["models"]
    group_specs = (
        ("L/14\ncore", L14_OPENAI, "core", AXIS),
        ("L/14\nnat", L14_OPENAI, "nat", PLURAL),
        ("L/14\nno-rep", L14_OPENAI, "norep", KILL),
        ("DFN\ncore", DFN_L14, "core", CASP),
    )

    present_groups: list[tuple[str, str, list[str], str]] = []
    for label, base_name, family, color in group_specs:
        arms = [
            arm.run_name
            for arm in STAGE7E_ARMS
            if arm.base_name == base_name
            and arm.arm_family == family
            and arm.run_name in models
        ]
        if arms:
            present_groups.append((label, base_name, arms, color))

    def _t2_pct(model: Mapping[str, Any]) -> float:
        return 100.0 * int(model["t2"]["correct"]) / int(model["t2"]["items"])

    def _pixmo_pct(model: Mapping[str, Any]) -> float:
        rec = model["pixmo_count"]
        primary = str(rec["primary_wording"])
        return 100.0 * int(rec["correct"][primary]) / int(rec["items"])

    def _draw_dots(
        ax: Axes,
        metric_fn: Callable[[Mapping[str, Any]], float],
    ) -> list[float]:
        all_vals: list[float] = []
        for idx, (_, _, arms, color) in enumerate(present_groups):
            vals = [metric_fn(models[name]) for name in arms]
            all_vals.extend(vals)
            spread = 0.09 * (len(vals) - 1)
            offsets = [0.18 * i - spread for i in range(len(vals))]
            ax.scatter(
                [idx + off for off in offsets],
                vals,
                s=28,
                color=color,
                zorder=3,
            )
            mean = sum(vals) / len(vals)
            ax.hlines(
                mean, idx - 0.30, idx + 0.30, color=INK, linewidth=1.2, zorder=2
            )
            ax.annotate(
                f"{mean:.1f}",
                (idx, max(vals)),
                xytext=(0, 5),
                textcoords="offset points",
                fontsize=6.5,
                ha="center",
                va="bottom",
            )
        ax.set_xticks(
            range(len(present_groups)), [g[0] for g in present_groups]
        )
        ax.set_xlim(-0.5, max(0.5, len(present_groups) - 0.2))
        ax.set_ylabel("9-way top-1 accuracy (%)")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
        return all_vals

    figure = Figure(figsize=(9.2, 3.2), layout="constrained")
    ax_t2, ax_px, ax_ret = figure.subplots(1, 3)

    t2_vals = _draw_dots(ax_t2, _t2_pct)
    if L14_OPENAI in models:
        l14_t2 = _t2_pct(models[L14_OPENAI])
        t2_vals.append(l14_t2)
        ax_t2.axhline(
            l14_t2,
            color=MUTED,
            linestyle=":",
            linewidth=1.0,
            label=f"L/14 base ({l14_t2:.1f}%)",
        )
        vismin_pct = (
            100.0
            * VISMIN_L14_T2_CORRECT
            / int(models[L14_OPENAI]["t2"]["items"])
        )
        t2_vals.append(vismin_pct)
        ax_t2.axhline(
            vismin_pct,
            color=PLURAL,
            linestyle="--",
            linewidth=0.9,
            label=f"VisMin, preset score ({vismin_pct:.1f}%)",
        )
    if DFN_L14 in models:
        dfn_t2 = _t2_pct(models[DFN_L14])
        t2_vals.append(dfn_t2)
        ax_t2.axhline(
            dfn_t2,
            color=CASP,
            linestyle="-.",
            linewidth=0.9,
            label=f"DFN base ({dfn_t2:.1f}%)",
        )
    t2_lo = max(0.0, 10.0 * int((min(t2_vals, default=20.0) - 5.0) // 10))
    t2_hi = min(100.0, 10.0 * int((max(t2_vals, default=80.0) + 14.0) // 10))
    ax_t2.set_ylim(t2_lo, t2_hi)
    ax_t2.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax_t2.set_title("A. CountBench-491 (T2)", loc="left")
    ax_t2.legend(fontsize=5.8, loc="lower right")

    px_vals = _draw_dots(ax_px, _pixmo_pct)
    if L14_OPENAI in models:
        l14_px = _pixmo_pct(models[L14_OPENAI])
        px_vals.append(l14_px)
        ax_px.axhline(
            l14_px,
            color=MUTED,
            linestyle=":",
            linewidth=1.0,
            label=f"L/14 base ({l14_px:.1f}%)",
        )
    if DFN_L14 in models:
        dfn_px = _pixmo_pct(models[DFN_L14])
        px_vals.append(dfn_px)
        ax_px.axhline(
            dfn_px,
            color=CASP,
            linestyle="-.",
            linewidth=0.9,
            label=f"DFN base ({dfn_px:.1f}%)",
        )
    px_lo = max(0.0, 10.0 * int((min(px_vals, default=10.0) - 5.0) // 10))
    px_hi = min(100.0, 10.0 * int((max(px_vals, default=65.0) + 14.0) // 10))
    ax_px.set_ylim(px_lo, px_hi)
    ax_px.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax_px.set_title("B. PixMo-Count", loc="left")
    ax_px.legend(fontsize=5.8, loc="lower right")

    base_scores: dict[str, Mapping[str, Any]] = {}
    for base_name in (L14_OPENAI, DFN_L14):
        bpath = f"{prefix}/base/{base_name}.json"
        if bpath in results.tracked:
            base_scores[base_name] = results.json(bpath)["scores"]

    in_means: list[float] = []
    fl_means: list[float] = []
    in_seeds: list[list[float]] = []
    fl_seeds: list[list[float]] = []
    ret_labels: list[str] = []
    for label, base_name, arms, _ in present_groups:
        if base_name not in base_scores:
            continue
        b_in = float(base_scores[base_name]["imagenet_10k"]["top1"])
        b_fl = float(base_scores[base_name]["flickr_1k"]["r1"])
        arm_in: list[float] = []
        arm_fl: list[float] = []
        for arm_name in arms:
            epath = f"{prefix}/arms/{arm_name}/eval_merged.json"
            if epath in results.tracked:
                sc = results.json(epath)["scores"]
                arm_in.append(b_in - float(sc["imagenet_10k"]["top1"]))
                arm_fl.append(b_fl - float(sc["flickr_1k"]["r1"]))
        if arm_in:
            ret_labels.append(label)
            in_means.append(sum(arm_in) / len(arm_in))
            fl_means.append(sum(arm_fl) / len(arm_fl))
            in_seeds.append(arm_in)
            fl_seeds.append(arm_fl)

    x_ret = list(range(len(ret_labels)))
    ax_ret.bar(
        [i - 0.19 for i in x_ret],
        in_means,
        0.36,
        color=AXIS,
        alpha=0.75,
        label="IN-1k 10k drop",
        zorder=2,
    )
    ax_ret.bar(
        [i + 0.19 for i in x_ret],
        fl_means,
        0.36,
        color=PLURAL,
        alpha=0.75,
        label="Flickr30k 1k drop",
        zorder=2,
    )
    for idx, (s_in, s_fl) in enumerate(zip(in_seeds, fl_seeds, strict=True)):
        spread = 0.05 * (len(s_in) - 1)
        offs = [0.10 * j - spread for j in range(len(s_in))]
        ax_ret.scatter(
            [idx - 0.19 + off for off in offs],
            s_in,
            s=16,
            color=INK,
            zorder=4,
        )
        ax_ret.scatter(
            [idx + 0.19 + off for off in offs],
            s_fl,
            s=16,
            color=INK,
            zorder=4,
        )
    ax_ret.axhline(0.0, color=INK, linewidth=0.7, zorder=2)
    ax_ret.axhline(
        MAX_IMAGENET_DROP,
        color=AXIS,
        linestyle="--",
        linewidth=0.9,
        label=f"IN-1k cap ({MAX_IMAGENET_DROP:.1f} pt)",
    )
    ax_ret.axhline(
        MAX_FLICKR_DROP,
        color=PLURAL,
        linestyle=":",
        linewidth=1.0,
        label=f"Flickr cap ({MAX_FLICKR_DROP:.1f} pts)",
    )
    ax_ret.set_xticks(x_ret, ret_labels)
    ax_ret.set_ylabel("drop vs base (pts, bars=mean, dots=seeds)")
    ax_ret.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    all_seed_drops = [v for grp in (*in_seeds, *fl_seeds) for v in grp]
    ret_vals = [*in_means, *fl_means, *all_seed_drops, 0.0, MAX_FLICKR_DROP]
    r_lo = min(-1.0, float(math.floor(min(ret_vals) - 1.0)))
    r_hi = max(3.0, float(int(max(ret_vals) + 2.0)))
    ret_span = r_hi - r_lo
    ret_step = 5 if ret_span > 12.0 else (2 if ret_span > 6.0 else 1)
    ax_ret.set_ylim(r_lo, r_hi)
    ax_ret.yaxis.set_major_locator(ticker.MultipleLocator(ret_step))
    ax_ret.set_title("C. Zero-shot retention drops", loc="left")
    ax_ret.legend(fontsize=5.6, loc="upper left")

    figure.suptitle(
        "F12. Phase 7 Stage 7E (post hoc): CLIP ViT-L/14 transfer and ablations"
    )
    return figure


FIGURES: tuple[tuple[str, Callable[[Results], Figure]], ...] = (
    ("f1_phase_map", f1_phase_map),
    ("f2_phase4_primary", f2_phase4_primary),
    ("f3_one_vs_many", f3_one_vs_many),
    ("f4_secondary_references", f4_secondary_references),
    ("f5_benchmark_construction", f5_benchmark_construction),
    ("f7_sota_frontier", f7_sota_frontier),
    ("f8_casp_per_count", f8_casp_per_count),
    ("f9_casp_dev_wise_ft", f9_casp_dev_wise_ft),
    ("f10_phase7_casp_arms", f10_phase7_casp_arms),
    ("f11_phase7_stage7c", f11_phase7_stage7c),
    ("f12_phase7_stage7e", f12_phase7_stage7e),
)


def write_figures(root: pathlib.Path, out: pathlib.Path) -> list[pathlib.Path]:
    """Draws F1 to F5 and F7 to F12 and writes each as PDF and PNG.

    Args:
        root: The repository root.
        out: The output directory, created when missing.

    Returns:
        The written paths.
    """
    results = Results(root)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context(STYLE):
        for stem, draw in FIGURES:
            figure = draw(results)
            for suffix in (".pdf", ".png"):
                path = out / f"{stem}{suffix}"
                figure.savefig(path, dpi=200, metadata=_metadata(suffix))
                written.append(path)
    return written


def _metadata(suffix: str) -> dict[str, str | None]:
    if suffix == ".pdf":
        return {"CreationDate": None, "Creator": None, "Producer": None}
    return {"Software": None}
