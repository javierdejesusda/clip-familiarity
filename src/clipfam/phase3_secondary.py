"""Cross-model secondary labels of the Phase 3 study (memo section 7).

Pure functions over the per-checkpoint metrics that `measure_model` wrote,
as read back from JSON. They count per-checkpoint flags across the 18
decision checkpoints and never re-derive a flag. None of them enters the
decision: S1 and S2 carry labels at MIN_MODELS of 18, S4 and S5 are tallies
without a threshold, S6 is `strong_share` of the decision, and the
CounterCurate pair is exploratory. A checkpoint without a result (absent,
or a `load_failed` record) counts as failing every condition (memo section
6).
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import math
from typing import Any

from clipfam import captions
from clipfam import phase3_registry
from clipfam import phase3_transductive
from clipfam.analysis import crossmodel
from clipfam.analysis import phase3_decision
from clipfam.analysis import scale_fixed

FINE_TUNE = "b32-laion2b-countercurate"
"""The public counting fine-tune of CLIP (memo section 2.3)."""
BASE = "b32-laion2b-s34b"
"""Its exact starting point, the paired control."""

S1_LABEL = "axis more label-efficient"
S1_METHODS = ("axiscount_nt", "axis_only")
S2_LABELS = {
    "survives_matched": "survives the matched baseline",
    "prior_dependent": "prior-dependent",
}
S2_PRIORS = ("small_heavy", "tally")
"""Priors whose thinned MAE sets "prior-dependent" (memo section 7)."""
S5_LABEL = "N-dominant"
SCALE_ANALYSIS = "fixed"
SCALE_LABELS = (
    scale_fixed.LOG,
    scale_fixed.LINEAR,
    scale_fixed.INDETERMINATE,
    scale_fixed.MAGNITUDE,
)
_BASELINES = ("zs_single", "zs_ensemble", "zs_pool_debiased")
_STEP = "secondary.json"


def _lookup(found: Mapping[str, Any] | None, *path: str) -> Any:
    node: Any = found
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def _passing(
    models: Mapping[str, Mapping[str, Any]], *path: str
) -> tuple[str, ...]:
    return crossmodel.count_passing(
        {name: _lookup(found, *path) for name, found in models.items()}
    ).passing


def _count(passing: Sequence[str]) -> dict[str, object]:
    return {"count": len(passing), "models": list(passing)}


def _label(
    models: Mapping[str, Mapping[str, Any]], label: str, *path: str
) -> dict[str, object]:
    passing = _passing(models, *path)
    holds = len(passing) >= phase3_decision.MIN_MODELS
    return {"label": label, "holds": holds, **_count(passing)}


def _s1(models: Mapping[str, Mapping[str, Any]]) -> dict[str, object]:
    methods: dict[str, object] = {}
    for method in S1_METHODS:
        by_bench = {
            bench: _passing(
                models,
                "methods",
                "benchmarks",
                bench,
                "sample_efficiency",
                method,
                "label_efficient",
            )
            for bench in phase3_decision.DECISION_BENCHMARKS
        }
        methods[method] = {
            "holds": all(
                len(passing) >= phase3_decision.MIN_MODELS
                for passing in by_bench.values()
            ),
            "count": {
                bench: len(passing) for bench, passing in by_bench.items()
            },
            "models": {
                bench: list(passing) for bench, passing in by_bench.items()
            },
        }
    return {"label": S1_LABEL, "methods": methods}


def _s2(models: Mapping[str, Mapping[str, Any]]) -> dict[str, object]:
    benchmarks: dict[str, object] = {}
    for bench in phase3_decision.DECISION_BENCHMARKS:
        own = phase3_transductive.OWN_DISTRIBUTIONS.get(bench)
        benchmarks[bench] = {
            **{
                flag: _label(models, label, "transductive", bench, "s2", flag)
                for flag, label in S2_LABELS.items()
            },
            "prior_dependent_priors": [own] if own else list(S2_PRIORS),
        }
    return {"label": phase3_transductive.LABEL, "benchmarks": benchmarks}


def _s4(models: Mapping[str, Mapping[str, Any]]) -> dict[str, object]:
    tallies: dict[str, dict[str, dict[str, int]]] = {}
    for fmt in captions.FORMATS:
        for name in scale_fixed.RANGES:
            cell = dict.fromkeys(SCALE_LABELS, 0)
            cell["no_result"] = len(phase3_registry.PHASE3_LINEAGES)
            for found in models.values():
                labels = _lookup(
                    found, "scale", SCALE_ANALYSIS, "fits", fmt, name, "labels"
                )
                if labels is None:
                    continue
                cell["no_result"] -= 1
                for label in labels:
                    cell[label] += 1
            tallies.setdefault(fmt, {})[name] = cell
    return {"analysis": SCALE_ANALYSIS, "tallies": tallies}


def _s5(models: Mapping[str, Mapping[str, Any]]) -> dict[str, object]:
    benchmarks: dict[str, object] = {}
    for bench in phase3_decision.DECISION_BENCHMARKS:
        path = ("confounds", bench, "dominance_ols", "n_dominant")
        with_result = sum(
            _lookup(found, *path) is not None for found in models.values()
        )
        benchmarks[bench] = {
            **_count(_passing(models, *path)),
            "no_result": len(phase3_registry.PHASE3_LINEAGES) - with_result,
        }
    return {"label": S5_LABEL, "benchmarks": benchmarks}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _pair(fine: object, base: object) -> dict[str, float | None]:
    a, b = _number(fine), _number(base)
    difference = None if a is None or b is None else a - b
    return {"fine_tune": a, "base": b, "difference": difference}


def _method_paths(bench: str) -> dict[str, tuple[bool, tuple[str, ...]]]:
    paths: dict[str, tuple[bool, tuple[str, ...]]] = {
        name: (False, ("methods", "benchmarks", bench, "baselines", name))
        for name in _BASELINES
    }
    for rung in phase3_decision.RUNGS:
        paths[f"axiscount_nt_{rung}"] = (
            False,
            ("methods", "benchmarks", bench, "rungs", rung, "axiscount_nt"),
        )
    paths[phase3_transductive.T1] = (
        True,
        ("transductive", bench, "methods", phase3_transductive.T1, "metrics"),
    )
    return paths


def _countercurate(
    context: Mapping[str, Mapping[str, Any] | None], benchmarks: Sequence[str]
) -> dict[str, object]:
    pair: dict[str, object] = {
        "label": "exploratory",
        "fine_tune": FINE_TUNE,
        "base": BASE,
    }
    fine, base = context.get(FINE_TUNE), context.get(BASE)
    missing = [
        name
        for name, found in ((FINE_TUNE, fine), (BASE, base))
        if found is None or "load_failed" in found
    ]
    if missing:
        return {**pair, "status": "missing", "missing": missing}

    def paired(*path: str) -> dict[str, float | None]:
        return _pair(_lookup(fine, *path), _lookup(base, *path))

    by_bench: dict[str, object] = {}
    for bench in benchmarks:
        methods = {
            name: {
                "transductive": transductive,
                "mae": paired(*path, "mae"),
                "top1": paired(*path, "top1"),
            }
            for name, (transductive, path) in _method_paths(bench).items()
        }
        by_bench[bench] = {
            "rho_wc": paired(
                "benchmarks", bench, "p1", "within_category", "rho"
            ),
            "methods": methods,
        }
    return {
        **pair,
        "status": "reported",
        "rho_t": paired("synthetic", "seeds", "0", "rho_t"),
        "benchmarks": by_bench,
    }


def secondary_labels(
    models: Mapping[str, Mapping[str, Any]],
    context: Mapping[str, Mapping[str, Any] | None],
    *,
    benchmarks: Sequence[str],
) -> dict[str, object]:
    """Counts the secondary labels S1, S2, S4 and S5 and the exploratory pair.

    Args:
        models: Metrics per decision checkpoint at seed 0, as read from
            `<run>/<model>.json`; a `load_failed` record has no flags, and
            a checkpoint absent from the mapping is listed as missing. Both
            count as failing every condition.
        context: Metrics of the context checkpoints at seed 0, by name;
            an absent name, None or a `load_failed` record makes the
            CounterCurate pair `missing`.
        benchmarks: Benchmarks of the exploratory pair, in report order.

    Returns:
        A JSON-ready mapping: `missing` and `load_failed` checkpoints, S1
        per axis method (counts per decision benchmark, label at MIN_MODELS
        on both), S2 per decision benchmark (labeled transductive), the S4
        and S5 tallies, and the CounterCurate pair under `exploratory`.

    Raises:
        ValueError: A checkpoint of `models` is not a decision checkpoint.
    """
    names = phase3_registry.PHASE3_LINEAGES
    return {
        "label": "secondary, no gate",
        "n_models": len(names),
        "min_models": phase3_decision.MIN_MODELS,
        "missing": [name for name in names if name not in models],
        "load_failed": [
            name for name, found in models.items() if "load_failed" in found
        ],
        "s1": _s1(models),
        "s2": _s2(models),
        "s4": _s4(models),
        "s5": _s5(models),
        "exploratory": {"countercurate": _countercurate(context, benchmarks)},
    }


def _of(count: object) -> str:
    return f"{count} of {len(phase3_registry.PHASE3_LINEAGES)}"


def _holds(holds: object) -> str:
    return "holds" if holds else "does not hold"


def _joined(parts: Iterable[str]) -> str:
    return ", ".join(parts)


def summary_text(
    labels: Mapping[str, Any], strong_share: Mapping[str, float]
) -> str:
    """Formats the secondary labels and S6 as a Markdown section.

    Args:
        labels: The output of `secondary_labels`.
        strong_share: S6 per decision benchmark, from the decision.

    Returns:
        The section, starting with its heading and ending with a newline.
    """
    benches = phase3_decision.DECISION_BENCHMARKS
    lines = [
        "## Secondary (no gate)",
        "",
        "Labels across the 18 decision checkpoints; none enters the verdict. "
        "A missing or unloadable checkpoint counts as failing.",
        "",
    ]
    for method, entry in labels["s1"]["methods"].items():
        counts = _joined(
            f"{bench} {_of(entry['count'][bench])}" for bench in benches
        )
        lines.append(
            f"- S1 {S1_LABEL}, {method}: {counts}; label "
            f"{_holds(entry['holds'])}."
        )
    s2 = labels["s2"]["benchmarks"]
    for flag, label in S2_LABELS.items():
        parts = []
        for bench in benches:
            entry = s2[bench][flag]
            part = f"{bench} {_of(entry['count'])}, {_holds(entry['holds'])}"
            own = phase3_transductive.OWN_DISTRIBUTIONS.get(bench)
            if flag == "prior_dependent" and own:
                part += f" ({own} only, A9)"
            parts.append(part)
        lines.append(f"- S2 {label} (transductive): {'; '.join(parts)}.")
    for fmt, by_range in labels["s4"]["tallies"].items():
        for name, cell in by_range.items():
            tally = _joined(
                f"{label.replace('_', ' ')} {value}"
                for label, value in cell.items()
            )
            lines.append(f"- S4 scale labels, {fmt} {name}: {tally}.")
    s5 = labels["s5"]["benchmarks"]
    counts = _joined(f"{bench} {_of(s5[bench]['count'])}" for bench in benches)
    lines.append(f"- S5 {S5_LABEL}: {counts}.")
    shares = _joined(f"{bench} {strong_share[bench]:.3f}" for bench in benches)
    lines.append(
        "- S6 share of checkpoints with rho_wc at least "
        f"{phase3_decision.STRONG_RHO:.2f}: {shares}."
    )
    pair = labels["exploratory"]["countercurate"]
    if pair["status"] == "missing":
        detail = f"missing ({_joined(pair['missing'])})"
    else:
        detail = f"fine-tune minus base in {_STEP}"
    lines.append(f"- CounterCurate pair (exploratory, no label): {detail}.")
    return "\n".join(lines) + "\n"
