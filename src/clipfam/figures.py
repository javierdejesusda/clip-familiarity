"""Deterministic publication figure generator from committed result JSONs.

Builds five journal-ready figures (300-DPI PNG and vector PDF) directly from
the committed JSON artifacts under ``results/number/``,
``results/number-replication/``, ``results/countbench/``, and
``results/diagnostics/``.
"""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from clipfam import captions

FIGURE_NAMES: tuple[str, ...] = (
    "fig1_shared_axis_transfer",
    "fig2_scale_dissociation",
    "fig3_confounds_and_geometry",
    "fig4_countbench_repair",
    "fig5_quantifier_readout",
)

MODEL_ORDER: tuple[str, ...] = (
    "b32-laion400m-e32",
    "b32-openai",
    "b32-400m-3b",
    "b32-400m-13b",
    "b32-400m-34b",
    "b16-laion400m-e32",
    "b16-openai",
    "l14-laion400m-e32",
    "l14-openai",
    "siglip-b16-webli",
)

SHORT_LABELS: dict[str, str] = {
    "b32-laion400m-e32": "B/32 L400M",
    "b32-openai": "B/32 OpenAI",
    "b32-400m-3b": "B/32 3B",
    "b32-400m-13b": "B/32 13B",
    "b32-400m-34b": "B/32 34B",
    "b16-laion400m-e32": "B/16 L400M",
    "b16-openai": "B/16 OpenAI",
    "l14-laion400m-e32": "L/14 L400M",
    "l14-openai": "L/14 OpenAI",
    "siglip-b16-webli": "SigLIP B/16",
}

FAMILY_COLORS: dict[str, str] = {
    "b32": "#0072B2",
    "b16": "#009E73",
    "l14": "#D55E00",
    "siglip": "#CC79A7",
}

LADDER_MODELS: tuple[tuple[str, float], ...] = (
    ("b32-400m-3b", 3.0),
    ("b32-400m-13b", 13.0),
    ("b32-400m-34b", 34.0),
)


def _family_of(model_name: str) -> str:
    if model_name.startswith("siglip"):
        return "siglip"
    return model_name.split("-", maxsplit=1)[0]


def _load_step_dir(folder: Path) -> dict[str, dict[str, Any]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing results folder: {folder}")
    loaded: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.glob("*.json")):
        if path.stem == "decision":
            continue
        loaded[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    if not loaded:
        raise FileNotFoundError(f"No model results JSON found in {folder}")
    return loaded


def _ordered_models(available: Mapping[str, Any]) -> list[str]:
    ordered = [name for name in MODEL_ORDER if name in available]
    extras = sorted(name for name in available if name not in MODEL_ORDER)
    return ordered + extras


def _opt_float(value: Any) -> float:
    return float("nan") if value is None else float(value)


def _finite_max(values: list[Any]) -> float:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return max(finite) if finite else float("nan")


def _finite_min(values: list[Any]) -> float:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return min(finite) if finite else float("nan")


def _style_axis(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, linewidth=0.8)
    ax.set_axisbelow(True)


def _save_figure(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    FigureCanvasAgg(fig)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    return paths


def _fig1_shared_axis_transfer(
    number_data: Mapping[str, dict[str, Any]], out_dir: Path
) -> list[Path]:
    models = _ordered_models(number_data)
    fig = Figure(figsize=(11.5, 4.4))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1.0]})

    ax = axes[0]
    x = np.arange(len(models))
    rho_t = [
        _opt_float(number_data[m]["metrics"]["primary"]["rho_T"])
        for m in models
    ]
    tau = [
        _opt_float(number_data[m]["metrics"]["primary"]["tau"]) for m in models
    ]
    max_null = []
    for name in models:
        t = number_data[name]["metrics"]["transfer"]["difference_of_means"]
        max_null.append(
            _finite_max(
                [
                    t["random_band"]["within_group"]["mean"],
                    t["permuted_text_band"]["within_group"]["mean"],
                    t["covariance_band"]["within_group"]["mean"],
                ]
            )
        )
    colors = [FAMILY_COLORS.get(_family_of(m), "#555555") for m in models]
    ax.bar(
        x,
        rho_t,
        width=0.58,
        color=colors,
        alpha=0.88,
        label=r"Caption transfer $\rho_T$",
    )
    ax.scatter(
        x,
        tau,
        color="#111111",
        marker="D",
        s=32,
        zorder=4,
        label=r"Transfer ratio $\tau$",
    )
    ax.plot(
        x,
        max_null,
        color="#E69F00",
        linestyle="--",
        marker="_",
        markersize=10,
        linewidth=1.5,
        label="Max null q95",
    )
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax.axhline(0.30, color="#999999", linestyle="-.", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models], rotation=35, ha="right"
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Within-shape Spearman / ratio")
    ax.set_title("A. Cross-modal transfer across 10 checkpoints")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(ax)

    ax2 = axes[1]
    ladder = [(m, b) for m, b in LADDER_MODELS if m in number_data]
    if ladder:
        bx = [b for _, b in ladder]
        l_rho = [
            _opt_float(number_data[m]["metrics"]["primary"]["rho_T"])
            for m, _ in ladder
        ]
        l_tau = [
            _opt_float(number_data[m]["metrics"]["primary"]["tau"])
            for m, _ in ladder
        ]
        l_c = [
            _opt_float(number_data[m]["metrics"]["primary"]["c"])
            for m, _ in ladder
        ]
        l_zs = [
            _opt_float(
                number_data[m]["metrics"]["zero_shot"]["pooled"][
                    "within_shape_spearman"
                ]
            )
            for m, _ in ladder
        ]
        ax2.plot(bx, l_rho, marker="o", color="#0072B2", label=r"$\rho_T$")
        ax2.plot(bx, l_tau, marker="D", color="#111111", label=r"$\tau$")
        ax2.plot(bx, l_zs, marker="s", color="#009E73", label="Zero-shot")
        ax2.plot(bx, l_c, marker="^", color="#D55E00", label=r"Cosine $c$")
        ax2.set_xscale("log")
        ax2.set_xticks(bx)
        ax2.set_xticklabels([f"{int(b)}B" for b in bx])
        ax2.set_ylim(0.0, 1.05)
        ax2.set_xlabel("LAION-400M samples seen")
        ax2.set_title("B. Exposure scaling ladder")
        ax2.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(ax2)

    fig.tight_layout()
    return _save_figure(fig, out_dir, FIGURE_NAMES[0])


def _fig2_scale_dissociation(
    number_data: Mapping[str, dict[str, Any]],
    diag_data: Mapping[str, dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    models = _ordered_models(number_data)
    fig = Figure(figsize=(13.0, 4.3))
    axes = fig.subplots(1, 3)

    ax = axes[0]
    series = [
        ("Image 1..10", "image", "primary", "#0072B2", "o"),
        ("Image 1..100", "image", "wide", "#56B4E9", "s"),
        ("Text 1..10", "text", "primary", "#D55E00", "^"),
        ("Text 1..100", "text", "wide", "#CC79A7", "D"),
    ]
    x = np.arange(len(models))
    for idx, (label, tower, span, color, marker) in enumerate(series):
        offset = (idx - 1.5) * 0.16
        vals = []
        lo_err = []
        hi_err = []
        for m in models:
            p = number_data[m]["metrics"]["scale"][tower][span]["power"]
            k = _opt_float(p["exponent"])
            lo, hi = p["interval"]
            vals.append(k)
            lo_err.append(max(0.0, k - float(lo)) if lo is not None else 0.0)
            hi_err.append(max(0.0, float(hi) - k) if hi is not None else 0.0)
        ax.errorbar(
            x + offset,
            vals,
            yerr=[lo_err, hi_err],
            fmt=marker,
            color=color,
            markersize=4.5,
            elinewidth=0.9,
            capsize=2,
            label=label,
        )
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models],
        rotation=40,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Power-law exponent k")
    ax.set_title("A. Image vs text scale exponent")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    _style_axis(ax)

    ax2 = axes[1]
    n_grid = np.asarray(
        number_data[models[0]]["metrics"]["scale"]["image"]["wide"]["n_values"],
        dtype=np.float64,
    )
    for label, tower, color in (
        ("Image tower", "image", "#0072B2"),
        ("Text tower", "text", "#D55E00"),
    ):
        curves = []
        for m in models:
            pos = np.asarray(
                number_data[m]["metrics"]["scale"][tower]["wide"]["positions"],
                dtype=np.float64,
            )
            span_val = float(pos.max() - pos.min())
            norm = (pos - pos.min()) / span_val if span_val > 0 else pos * 0.0
            curves.append(norm)
        arr = np.vstack(curves)
        med = np.median(arr, axis=0)
        q25 = np.percentile(arr, 25, axis=0)
        q75 = np.percentile(arr, 75, axis=0)
        ax2.plot(n_grid, med, color=color, linewidth=2.0, label=label)
        ax2.fill_between(n_grid, q25, q75, color=color, alpha=0.2)
    log_n = np.log2(n_grid)
    log_ref = (log_n - log_n[0]) / (log_n[-1] - log_n[0])
    lin_ref = (n_grid - n_grid[0]) / (n_grid[-1] - n_grid[0])
    ax2.plot(n_grid, log_ref, color="#333333", linestyle="--", label="Log ref")
    ax2.plot(
        n_grid, lin_ref, color="#888888", linestyle=":", label="Linear ref"
    )
    ax2.set_xlabel("Count N (wide range)")
    ax2.set_ylabel("Normalized axis position")
    ax2.set_title("B. Median normalized curves (1..100)")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    _style_axis(ax2)

    ax3 = axes[2]
    diag_models = [m for m in models if m in diag_data]
    dx = np.arange(len(diag_models))
    fmt_series = [
        ("Digit 1..10", "primary", "digit", "#D55E00", "^"),
        ("Word 1..10", "primary", "word", "#E69F00", "v"),
        ("Digit 1..100", "wide", "digit", "#0072B2", "o"),
        ("Word 1..100", "wide", "word", "#009E73", "s"),
    ]
    for idx, (label, span, fmt, color, marker) in enumerate(fmt_series):
        offset = (idx - 1.5) * 0.16
        vals = [
            float(
                diag_data[m]["metrics"]["format_scale"][span][fmt]["power"][
                    "exponent"
                ]
            )
            for m in diag_models
        ]
        ax3.scatter(
            dx + offset, vals, color=color, marker=marker, s=28, label=label
        )
    ax3.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9)
    ax3.set_xticks(dx)
    ax3.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in diag_models],
        rotation=40,
        ha="right",
        fontsize=8,
    )
    ax3.set_ylabel("Power-law exponent k")
    ax3.set_title("C. Text format split (digit vs word)")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper right")
    _style_axis(ax3)

    fig.tight_layout()
    return _save_figure(fig, out_dir, FIGURE_NAMES[1])


def _fig3_confounds_and_geometry(
    number_data: Mapping[str, dict[str, Any]],
    diag_data: Mapping[str, dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    models = _ordered_models(number_data)
    fig = Figure(figsize=(11.5, 4.4))
    axes = fig.subplots(1, 2)

    ax = axes[0]
    x = np.arange(len(models))
    num_angle = []
    nearest_confound = []
    for m in models:
        angles = number_data[m]["metrics"]["transfer"]["difference_of_means"][
            "axis"
        ]["angles"]
        num_angle.append(_opt_float(angles["number"]))
        nearest_confound.append(
            _finite_min([v for k, v in angles.items() if k != "number"])
        )
    ax.bar(
        x - 0.18, num_angle, width=0.35, color="#0072B2", label="Number axis"
    )
    ax.bar(
        x + 0.18,
        nearest_confound,
        width=0.35,
        color="#D55E00",
        label="Nearest visual confound",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models], rotation=35, ha="right"
    )
    ax.set_ylabel("Angle in (log N, log Sz, log Sp) space (deg)")
    ax.set_title("A. DeWind confound separation of transferred axis")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style_axis(ax)

    ax2 = axes[1]
    dom_rho = [
        _opt_float(
            number_data[m]["metrics"]["transfer"]["difference_of_means"]["rho"]
        )
        for m in models
    ]
    ridge_rho = [
        _opt_float(number_data[m]["metrics"]["transfer"]["ridge"]["rho"])
        for m in models
    ]
    ax2.bar(
        x - 0.18,
        dom_rho,
        width=0.35,
        color="#009E73",
        label=r"Diff-of-means $\rho_T$",
    )
    ax2.bar(
        x + 0.18,
        ridge_rho,
        width=0.35,
        color="#CC79A7",
        label=r"Ridge $\rho_T$",
    )
    handles, labels = ax2.get_legend_handles_labels()
    if all(m in diag_data for m in models):
        dom_var = [
            _opt_float(
                diag_data[m]["metrics"]["method_geometry"][
                    "text_dom_in_image_var_frac"
                ]
            )
            for m in models
        ]
        ridge_var = [
            _opt_float(
                diag_data[m]["metrics"]["method_geometry"][
                    "text_ridge_in_image_var_frac"
                ]
            )
            for m in models
        ]
        ax2_r = ax2.twinx()
        ax2_r.plot(
            x,
            dom_var,
            color="#00553E",
            marker="o",
            markersize=4,
            linewidth=1.2,
            linestyle="--",
            label="Dom img var frac",
        )
        ax2_r.plot(
            x,
            ridge_var,
            color="#7A325C",
            marker="s",
            markersize=4,
            linewidth=1.2,
            linestyle=":",
            label="Ridge img var frac",
        )
        ax2_r.set_ylabel("Image variance fraction")
        ax2_r.spines["top"].set_visible(False)
        r_handles, r_labels = ax2_r.get_legend_handles_labels()
        handles.extend(r_handles)
        labels.extend(r_labels)
    ax2.axhline(0.0, color="#333333", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models], rotation=35, ha="right"
    )
    ax2.set_ylabel(r"Cross-modal transfer $\rho_T$")
    ax2.set_title("B. Difference-of-means vs ridge transfer")
    ax2.legend(handles, labels, frameon=False, fontsize=7.5, loc="lower left")
    _style_axis(ax2)

    fig.tight_layout()
    return _save_figure(fig, out_dir, FIGURE_NAMES[2])


def _fig4_countbench_repair(
    cb_data: Mapping[str, dict[str, Any]], out_dir: Path
) -> list[Path]:
    models = _ordered_models(cb_data)
    fig = Figure(figsize=(11.5, 4.5))
    axes = fig.subplots(1, 2)

    ax = axes[0]
    x = np.arange(len(models))
    rho_cb = [
        _opt_float(
            cb_data[m]["metrics"]["transfer"]["difference_of_means"]["rho"]
        )
        for m in models
    ]
    plural_cb = [
        _opt_float(
            cb_data[m]["metrics"]["transfer"]["difference_of_means"][
                "plural_rho"
            ]
        )
        for m in models
    ]
    max_null = []
    for m in models:
        tr = cb_data[m]["metrics"]["transfer"]["difference_of_means"]
        max_null.append(
            _finite_max(
                [
                    tr["random_q95"],
                    tr["permuted_text_q95"],
                    tr["covariance_q95"],
                ]
            )
        )
    colors = [FAMILY_COLORS.get(_family_of(m), "#555555") for m in models]
    ax.bar(
        x,
        rho_cb,
        width=0.58,
        color=colors,
        alpha=0.88,
        label=r"Real-photo transfer $\rho_{CB}$",
    )
    ax.scatter(
        x,
        plural_cb,
        color="#111111",
        marker="x",
        s=36,
        zorder=4,
        label="Plural control",
    )
    ax.plot(
        x,
        max_null,
        color="#E69F00",
        linestyle="--",
        linewidth=1.4,
        label="Max null q95",
    )
    ax.axhline(0.30, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models], rotation=35, ha="right"
    )
    ax.set_ylabel("Spearman on CountBenchQA (n=491)")
    ax.set_title("A. Zero-leakage transfer to real photographs")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style_axis(ax)

    ax2 = axes[1]
    base_mae = [
        float(cb_data[m]["metrics"]["counting"]["baseline"]["mae"])
        for m in models
    ]
    rerank_mae = [
        float(cb_data[m]["metrics"]["counting"]["rerank_log"]["mae"])
        for m in models
    ]
    axis_log_mae = [
        float(cb_data[m]["metrics"]["counting"]["axis_log"]["mae"])
        for m in models
    ]
    rand_q05 = [
        _opt_float(cb_data[m]["metrics"]["counting"]["random_mae_q05"])
        for m in models
    ]
    ax2.bar(
        x - 0.24,
        base_mae,
        width=0.24,
        color="#999999",
        label="Zero-shot CLIP",
    )
    ax2.bar(
        x,
        axis_log_mae,
        width=0.24,
        color="#56B4E9",
        label="1D axis (log)",
    )
    ax2.bar(
        x + 0.24,
        rerank_mae,
        width=0.24,
        color="#009E73",
        label=r"AxisCount ($\alpha=0.5$)",
    )
    ax2.scatter(
        x + 0.24,
        rand_q05,
        color="#D55E00",
        marker="_",
        s=90,
        linewidths=2.0,
        zorder=5,
        label="Random-axis q05",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [SHORT_LABELS.get(m, m) for m in models], rotation=35, ha="right"
    )
    ax2.set_ylabel("Mean absolute count error (lower is better)")
    ax2.set_title("B. Training-free counting repair on CountBenchQA")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    _style_axis(ax2)

    fig.tight_layout()
    return _save_figure(fig, out_dir, FIGURE_NAMES[3])


def _fig5_quantifier_readout(
    number_data: Mapping[str, dict[str, Any]], out_dir: Path
) -> list[Path]:
    models = _ordered_models(number_data)
    phrases = list(captions.READOUT_PHRASES)
    fig = Figure(figsize=(8.8, 4.4))
    ax = fig.subplots(1, 1)

    y = np.arange(len(phrases))
    by_phrase: list[list[float]] = [[] for _ in phrases]
    for m in models:
        arm = number_data[m]["metrics"]["readout"]["arms"]["centered_zscored"]
        color = FAMILY_COLORS.get(_family_of(m), "#555555")
        vals = [float(arm["phrases"][p]["position"]) for p in phrases]
        for idx, val in enumerate(vals):
            by_phrase[idx].append(val)
        ax.scatter(vals, y, color=color, alpha=0.55, s=26)

    medians = [float(np.median(vals)) for vals in by_phrase]
    ax.plot(
        medians,
        y,
        color="#111111",
        marker="D",
        markersize=5,
        linewidth=1.5,
        label="10-model median",
    )
    ax.axvline(0.0, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(phrases)
    ax.set_xlabel("Centered z-scored projection on caption number axis")
    ax.set_title("Approximate quantifier readout along the shared number axis")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style_axis(ax)

    fig.tight_layout()
    return _save_figure(fig, out_dir, FIGURE_NAMES[4])


def generate_figures(results_dir: Path, out_dir: Path) -> list[Path]:
    """Generates all five publication figures from committed result JSONs.

    Args:
        results_dir: Root results directory containing ``number``,
            ``number-replication``, ``countbench``, and ``diagnostics`` runs.
        out_dir: Output directory where 300-DPI PNG and PDF files are written.

    Returns:
        List of written file paths (10 files: PNG and PDF for each figure).

    Raises:
        FileNotFoundError: If any required results subdirectory is missing or
            empty.
    """
    number_primary = _load_step_dir(results_dir / "number")
    number_rep = _load_step_dir(results_dir / "number-replication")
    number_all = {**number_primary, **number_rep}
    cb_data = _load_step_dir(results_dir / "countbench")
    diag_data = _load_step_dir(results_dir / "diagnostics")

    written: list[Path] = []
    written.extend(_fig1_shared_axis_transfer(number_all, out_dir))
    written.extend(_fig2_scale_dissociation(number_all, diag_data, out_dir))
    written.extend(_fig3_confounds_and_geometry(number_all, diag_data, out_dir))
    written.extend(_fig4_countbench_repair(cb_data, out_dir))
    written.extend(_fig5_quantifier_readout(number_all, out_dir))
    return written
