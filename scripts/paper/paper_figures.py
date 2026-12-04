"""Paper figures F1 to F5 from the tracked result files.

F6 (context across phases) is left out until the owner asks for it
(plan section 11, R9). Each figure is written as PDF and PNG.
"""

from collections import Counter
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import pathlib
from typing import Any

import matplotlib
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
from clipfam.phase4_registry import PRIMARY_SETS

INK = "#1f2933"
MUTED = "#7b8794"
AXIS = "#2b6cb0"
PLURAL = "#c05621"
KILL = "#9b2c2c"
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
    ax.set_title("Ranking and boundary items", loc="left")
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
        f"Freshness drops\n({images['checked']:,} of "
        f"{images['inventory']:,} reference images checked)",
        loc="left",
    )
    figure.suptitle(f"F5. Benchmark construction ({freshness['statement']})")
    return figure


FIGURES: tuple[tuple[str, Callable[[Results], Figure]], ...] = (
    ("f1_phase_map", f1_phase_map),
    ("f2_phase4_primary", f2_phase4_primary),
    ("f3_one_vs_many", f3_one_vs_many),
    ("f4_secondary_references", f4_secondary_references),
    ("f5_benchmark_construction", f5_benchmark_construction),
)


def write_figures(root: pathlib.Path, out: pathlib.Path) -> list[pathlib.Path]:
    """Draws F1 to F5 and writes each as PDF and PNG.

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
