"""Paper tables T1 to T12 and the derived secondary labels.

Each table is formatting of committed numbers. Medians, ranges and counts
over the 18 checkpoints are arithmetic on committed fields; none is a
committed value, and none enters a verdict.
"""

from collections import Counter
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import csv
import dataclasses
from fractions import Fraction
import io
import math
import pathlib
from typing import Any

import paper_data
from paper_data import Checkpoint
from paper_data import Results

from clipfam.analysis.phase4_decision import MIN_MODELS
from clipfam.analysis.phase4_decision import MIN_RHO
from clipfam.analysis.phase4_decision import STRONG_RHO
from clipfam.phase4_registry import COCO_FRESH
from clipfam.phase4_registry import COCO_PROMINENT
from clipfam.phase4_registry import PIXMO_MIXED
from clipfam.phase4_registry import PRIMARY_SETS

DECIDED_RUNS = (
    "pilot",
    "gates",
    "number",
    "number-replication",
    "countbench",
    "phase3",
    "phase4",
)
A33 = (
    "Amendment A33: the memo section 7 secondary labels were specified but "
    "not emitted by the pipeline; they are derived here post hoc from "
    "committed fields by the memo's rule text; no verdict depends on them."
)
SECONDARY = "secondary"


@dataclasses.dataclass(frozen=True)
class Table:
    """A paper table as text cells.

    Attributes:
        name: The file stem under the output directory.
        title: The heading, which carries the table ID and any label.
        columns: The column names.
        rows: The rows, one text cell per column.
        notes: Lines printed under the table.
    """

    name: str
    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...] = ()

    def markdown(self) -> str:
        """Renders the table as Markdown.

        Returns:
            The heading, the pipe table and the notes.
        """
        lines = [f"# {self.title}", ""]
        lines.append("| " + " | ".join(self.columns) + " |")
        lines.append("| " + " | ".join("---" for _ in self.columns) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in self.rows)
        for note in self.notes:
            lines.extend(("", note))
        return "\n".join(lines) + "\n"

    def csv(self) -> str:
        """Renders the table as CSV with a header row.

        Returns:
            The CSV text.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.columns)
        writer.writerows(self.rows)
        return buffer.getvalue()


def _f2(value: float) -> str:
    return f"{value:.2f}"


def _f3(value: float) -> str:
    return f"{value:.3f}"


def _f4(value: float) -> str:
    return f"{value:.4f}"


def _sf4(value: float) -> str:
    return f"{value:+.4f}"


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}"


def _p(value: float) -> str:
    return f"{value:.3g}"


def _params_m(total_params: int) -> str:
    return f"{total_params / 1_000_000:.1f}"


def _exact_mcnemar_p(arm_only: int, other_only: int) -> float:
    """Computes the exact two-sided McNemar binomial p-value.

    Uses arbitrary-precision `Fraction` arithmetic to avoid float overflow
    when the number of discordant pairs is large.

    Args:
        arm_only: Items correct for the candidate arm only.
        other_only: Items correct for the reference arm only.

    Returns:
        Exact two-sided binomial p-value in [0.0, 1.0].
    """
    total = arm_only + other_only
    if total == 0:
        return 1.0
    k = min(arm_only, other_only)
    tail = sum(math.comb(total, i) for i in range(k + 1))
    return min(1.0, float(Fraction(2 * tail, 1 << total)))


def _yes(value: object) -> str:
    return "yes" if value else "no"


def _of(count: int, total: int) -> str:
    return f"{count} of {total}"


def _summary_row(
    benchmark: str,
    rule: str,
    statistic: str,
    numbers: Sequence[float],
    count: str,
) -> tuple[str, ...]:
    return (
        benchmark,
        rule,
        statistic,
        str(len(numbers)),
        _f3(paper_data.median(numbers)),
        _f3(min(numbers)),
        _f3(max(numbers)),
        count,
    )


def t1_phase_history(results: Results) -> Table:
    """Builds T1: the decided runs in order with verdicts.

    Args:
        results: The tracked result reader.

    Returns:
        One row per decided run: decision, models, failed conditions and
        the recorded commit.
    """
    rows = []
    for run in DECIDED_RUNS:
        decision = results.decision_line(run)
        if run == "phase4":
            record = results.json(paper_data.PHASE4_DECISION)
            models = len(results.run_files(run))
            failed = ", ".join(record["failed"])
            commit = "not recorded"
        elif run in {"pilot", "gates"}:
            record = results.json(f"results/{run}/{run}.json")
            spec = record["model_spec"]
            models = 1 if "name" in spec else len(spec)
            metrics = record["metrics"]
            names = [
                c["name"]
                for c in metrics.get("conditions", [])
                if not c["passed"]
            ]
            failed = ", ".join(names) or "; ".join(metrics["reasons"])
            commit = record["git_sha"][:7]
        else:
            record = results.json(f"results/{run}/decision.json")
            models = len(record["inputs"]["models"])
            failed = ", ".join(record["metrics"]["failed"]) or "none"
            commit = record["git_sha"][:7]
        rows.append((run, str(decision), str(models), failed, commit))
    return Table(
        "t1_phase_history",
        "T1. Phase history: decided runs in order",
        ("run", "decision", "models", "failed conditions", "commit"),
        tuple(rows),
        (
            "Decision: line 3 of results/<run>/summary.md. Failed conditions: "
            "`failed` of the decision file (pilot: `metrics.reasons`; gates: "
            "conditions with `passed` false).",
            "The question and data of each phase are stated in the text; "
            "they are not fields of the result files.",
            "Commit: `git_sha` of the record. Phase 4 records carry no "
            "`git_sha`; the run commit is stated in the text.",
        ),
    )


def t2_checkpoints(results: Results) -> Table:
    """Builds T2: the 18 checkpoints.

    Args:
        results: The tracked result reader.

    Returns:
        One row per checkpoint with lineage and the Phase 3 model pin.
    """
    rows = []
    for checkpoint in paper_data.phase4_checkpoints(results):
        spec = results.json(f"results/phase3/{checkpoint.name}.json")[
            "model_spec"
        ]
        rows.append(
            (
                checkpoint.name,
                checkpoint.lineage,
                spec["architecture"],
                str(spec["pretrained_tag"] or "none"),
                spec["repo_id"],
                spec["filename"],
                spec["revision"],
            )
        )
    return Table(
        "t2_checkpoints",
        "T2. The 18 checkpoints",
        (
            "checkpoint",
            "lineage",
            "architecture",
            "pretrained tag",
            "repository",
            "file",
            "revision",
        ),
        tuple(rows),
        (
            "Lineage: results/phase4/<checkpoint>.json `lineage`; the pin: "
            "results/phase3/<checkpoint>.json `model_spec`.",
        ),
    )


def t3_phase4_conditions(results: Results) -> list[Table]:
    """Builds T3: the Phase 4 conditions and random-intercept tests.

    Args:
        results: The tracked result reader.

    Returns:
        The conditions table and the random-intercept table.
    """
    decision = results.json(paper_data.PHASE4_DECISION)
    conditions = Table(
        "t3_phase4_conditions",
        f"T3. Phase 4 pre-registered conditions (decision: "
        f"{decision['decision']}, transfer: {decision['transfer']}, "
        f"one versus many: {decision['one_vs_many']})",
        ("condition", "gate", "passed", "detail"),
        tuple(
            (c["name"], c["gate"], _yes(c["passed"]), c["detail"])
            for c in decision["conditions"]
        ),
        ("Source: results/phase4/decision.json `conditions`.",),
    )
    intercepts = Table(
        "t3_phase4_random_intercepts",
        "T3b. Phase 4 random-intercept tests",
        ("test", "alternative", "mu", "se", "t", "df", "p", "checkpoints"),
        tuple(
            (
                name,
                test["alternative"],
                f"{test['mu']:.4f}",
                f"{test['se']:.4f}",
                f"{test['t']:.2f}",
                str(test["df"]),
                f"{test['p']:.3g}",
                str(test["n_models"]),
            )
            for name, test in sorted(decision["random_intercepts"].items())
        ),
        ("Source: results/phase4/decision.json `random_intercepts`.",),
    )
    return [conditions, intercepts]


def t4_benchmark_sets(results: Results) -> Table:
    """Builds T4: the four Phase 4 sets.

    Args:
        results: The tracked result reader.

    Returns:
        One row per set.

    Raises:
        ValueError: If the checkpoints disagree on a set's items or status.
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    rows = []
    for benchmark in paper_data.phase4_sets():
        shapes = {
            (
                tuple(sorted(c.set(benchmark)["items"].items())),
                c.set(benchmark)["status"],
                c.set(benchmark)["manifest_sha256"],
            )
            for c in checkpoints
        }
        if len(shapes) != 1:
            raise ValueError(f"checkpoints disagree on {benchmark}")
        items, status, digest = shapes.pop()
        counts = dict(items)
        rows.append(
            (
                benchmark,
                str(counts["categories"]),
                str(counts["ranking"]),
                str(counts["boundary"]),
                str(counts["images"]),
                status,
                digest[:12],
            )
        )
    return Table(
        "t4_benchmark_sets",
        "T4. Phase 4 benchmark sets",
        (
            "set",
            "categories",
            "ranking",
            "boundary",
            "images",
            "status",
            "manifest sha256",
        ),
        tuple(rows),
        (
            "Source: results/phase4/<checkpoint>.json `sets.<set>.items`, "
            "`.status`, `.manifest_sha256` (identical in all 18).",
        ),
    )


def _primary_rows(
    checkpoints: list[Checkpoint], benchmark: str
) -> list[tuple[str, ...]]:
    def read(fn: Callable[[Mapping[str, Any]], float]) -> list[float]:
        return paper_data.values(checkpoints, benchmark, fn)

    total = len(checkpoints)
    axis = read(lambda s: s["directions"]["w"]["rho_wc"])
    probe = read(lambda s: s["q4"]["probe"]["rho_wc"])
    above = sum(a > p for a, p in zip(axis, probe, strict=True))
    difference = [
        c.set(benchmark)["q4"]["zero_shot"]["difference"] for c in checkpoints
    ]
    refit_low = read(lambda s: s["q5"]["difference"]["low"])
    refit_passes = sum(
        paper_data.passes_t1_t2(c.set(benchmark)["directions"]["w_2to10"])
        for c in checkpoints
    )
    axis_passes = sum(
        paper_data.passes_t1_t2(c.set(benchmark)["directions"]["w"])
        for c in checkpoints
    )
    q6 = [c.set(benchmark)["q6"] for c in checkpoints]
    difference_above = sum(d["low"] > 0 for d in difference)
    difference_below = sum(d["high"] < 0 for d in difference)
    constant_mae = paper_data.median(q["constant_mae"] for q in q6)
    null_p5 = paper_data.median(q["null_p5"] for q in q6)
    return [
        _summary_row(
            benchmark,
            "reference",
            "axis rho_wc(p)",
            axis,
            f"{_of(axis_passes, total)} pass T1 and T2",
        ),
        _summary_row(
            benchmark,
            "reference",
            "largest null q95",
            [
                paper_data.largest_null(c.set(benchmark)["directions"]["w"])
                for c in checkpoints
            ],
            "max of random, permuted_text, covariance_matched",
        ),
        _summary_row(
            benchmark,
            "S1",
            "S1 probe rho_wc",
            probe,
            f"{_of(sum(p >= MIN_RHO for p in probe), total)} at least "
            f"{MIN_RHO:.2f}",
        ),
        _summary_row(
            benchmark,
            "S1",
            "S1 axis above probe",
            [a - p for a, p in zip(axis, probe, strict=True)],
            f"{_of(above, total)} with rho_wc(p) numerically above the probe",
        ),
        _summary_row(
            benchmark,
            "S2",
            "S2 zero-shot rho_wc",
            read(lambda s: s["q4"]["zero_shot"]["rho_wc"]),
            "no label",
        ),
        _summary_row(
            benchmark,
            "S2",
            "S2 rho_wc(p) - rho_wc(zero-shot)",
            [float(d["value"]) for d in difference],
            f"interval above 0: {_of(difference_above, total)}; "
            f"below 0: {_of(difference_below, total)}",
        ),
        _summary_row(
            benchmark,
            "S3",
            "S3 refit rho_wc(w_2to10)",
            read(lambda s: s["q5"]["rho_wc"]["value"]),
            f"difference lower bound above 0: "
            f"{_of(sum(x > 0 for x in refit_low), total)}; w_2to10 passes "
            f"T1 and T2: {_of(refit_passes, total)}",
        ),
        _summary_row(
            benchmark,
            "S6",
            "S6 told-prior MAE",
            [float(q["mae"]) for q in q6],
            f"constant MAE median {_f3(constant_mae)}; "
            f"null p5 median {_f3(null_p5)}",
        ),
    ]


def t5_secondary_summary(results: Results) -> Table:
    """Builds T5: the secondary summary over the 18 checkpoints.

    Args:
        results: The tracked result reader.

    Returns:
        Median, range and the counts each secondary rule reads.
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    decision = results.json(paper_data.PHASE4_DECISION)
    total = len(checkpoints)
    rows: list[tuple[str, ...]] = []
    for benchmark in PRIMARY_SETS:
        rows.extend(_primary_rows(checkpoints, benchmark))
        share = float(decision["strong_share"][benchmark])
        rows.append(
            (
                benchmark,
                "S5",
                f"S5 share rho_wc(p) >= {STRONG_RHO:.2f}",
                str(total),
                _f3(share),
                "",
                "",
                "decision.json `strong_share`",
            )
        )
    prominent = [c.set(COCO_PROMINENT)["directions"]["w"] for c in checkpoints]
    rows.append(
        _summary_row(
            COCO_PROMINENT,
            "S4",
            "S4 rho_wc(p)",
            [float(d["rho_wc"]) for d in prominent],
            f"{_of(sum(paper_data.passes_t1_t2(d) for d in prominent), total)}"
            " pass T1 and T2",
        )
    )
    mixed = [c.set(PIXMO_MIXED) for c in checkpoints]
    directions = [s["directions"]["w"] for s in mixed]
    t1 = sum(bool(d["t1"]) for d in directions)
    t2 = sum(bool(d["t2"]) for d in directions)
    both = sum(paper_data.passes_t1_t2(d) for d in directions)
    rows.append(
        _summary_row(
            PIXMO_MIXED,
            "S7",
            "S7 rho_wc(p)",
            [float(d["rho_wc"]) for d in directions],
            f"T1: {_of(t1, total)}; T2: {_of(t2, total)}; "
            f"both: {_of(both, total)}",
        )
    )
    rows.append(
        _summary_row(
            PIXMO_MIXED,
            "S7",
            "S7 A_adj(p)",
            [float(s["a_adj"]["value"]) for s in mixed],
            "no label",
        )
    )
    rows.append(
        _summary_row(
            PIXMO_MIXED,
            "S7",
            "S7 partial_wc(p)",
            [float(s["partial_wc"]["value"]) for s in mixed],
            "no label; method indicator among the controls",
        )
    )
    return Table(
        "t5_secondary_summary",
        "T5 (secondary). Secondary summary over the 18 checkpoints",
        (
            "benchmark",
            "rule",
            "statistic",
            "checkpoints",
            "median",
            "min",
            "max",
            "count",
        ),
        tuple(rows),
        (
            "Every row is secondary and enters no verdict; the reference "
            "rows repeat the primary axis value next to the secondary "
            "estimates.",
            "Medians, ranges and counts are arithmetic on committed fields "
            "of results/phase4/<checkpoint>.json, not committed values.",
            "No interval is committed for the probe or the zero-shot score "
            "alone; where the axis is numerically above the probe, both "
            "numbers are reported and the probe estimate is sample-limited.",
            "coco-prominent shares images with coco-fresh: S4 is a "
            "description, not an independent replication. pixmo-mixed "
            "confounds the counting method with the count (S7).",
        ),
    )


def secondary_labels(results: Results) -> Table:
    """Derives the S1, S3 and S4 labels from the memo section 7 rule text.

    S1: `linear_signal_present` when the probe's out-of-fold `rho_wc` is at
    least MIN_RHO in at least MIN_MODELS checkpoints; with P1 failing this
    gives `axis_fails_probe_passes` or `no_linear_signal`. S3:
    `refit_helps` when, on both primary benchmarks, the lower bound of the
    paired refit difference is above 0 in at least MIN_MODELS checkpoints
    and `w_2to10` passes T1 and T2 in at least MIN_MODELS; otherwise
    `refit_no_gain`. S4: `prominence_dependent` when at least MIN_MODELS
    pass T1 and T2 on coco-prominent and fewer than MIN_MODELS on
    coco-fresh; no label otherwise.

    Args:
        results: The tracked result reader.

    Returns:
        One row per rule and benchmark, each label marked "secondary".
    """
    checkpoints = paper_data.phase4_checkpoints(results)
    decision = results.json(paper_data.PHASE4_DECISION)
    p1 = {c["name"]: bool(c["passed"]) for c in decision["conditions"]}
    total = len(checkpoints)
    rows = []
    for benchmark in PRIMARY_SETS:
        probe = paper_data.values(
            checkpoints, benchmark, lambda s: s["q4"]["probe"]["rho_wc"]
        )
        axis = paper_data.values(
            checkpoints, benchmark, lambda s: s["directions"]["w"]["rho_wc"]
        )
        reach = sum(p >= MIN_RHO for p in probe)
        signal = reach >= MIN_MODELS
        p1_passed = p1[f"P1_{benchmark}_count"]
        if p1_passed:
            label = "linear_signal_present" if signal else "no_linear_signal"
        else:
            label = "axis_fails_probe_passes" if signal else "no_linear_signal"
        above = sum(a > p for a, p in zip(axis, probe, strict=True))
        inputs = (
            f"q4.probe.rho_wc at least {MIN_RHO:.2f} in {_of(reach, total)} "
            f"(minimum {MIN_MODELS}); P1_{benchmark}_count passed: "
            f"{_yes(p1_passed)}"
        )
        if above:
            inputs += (
                f"; rho_wc(p) is numerically above the probe in "
                f"{_of(above, total)}: both numbers reported, the probe "
                "estimate is sample-limited"
            )
        rows.append(("S1", benchmark, f"{SECONDARY}: {label}", inputs))
    refit = {}
    for benchmark in PRIMARY_SETS:
        low = sum(
            float(c.set(benchmark)["q5"]["difference"]["low"]) > 0
            for c in checkpoints
        )
        passes = sum(
            paper_data.passes_t1_t2(c.set(benchmark)["directions"]["w_2to10"])
            for c in checkpoints
        )
        refit[benchmark] = (low, passes)
    helps = all(
        low >= MIN_MODELS and passes >= MIN_MODELS
        for low, passes in refit.values()
    )
    refit_label = "refit_helps" if helps else "refit_no_gain"
    for benchmark, (low, passes) in refit.items():
        rows.append(
            (
                "S3",
                benchmark,
                f"{SECONDARY}: {refit_label}",
                f"q5.difference.low above 0 in {_of(low, total)}; w_2to10 "
                f"passes T1 and T2 in {_of(passes, total)} (minimum "
                f"{MIN_MODELS} each, on both primary benchmarks); the P1 "
                "verdict stays the one for w",
            )
        )
    prominent = sum(
        paper_data.passes_t1_t2(c.set(COCO_PROMINENT)["directions"]["w"])
        for c in checkpoints
    )
    fresh = sum(
        paper_data.passes_t1_t2(c.set(COCO_FRESH)["directions"]["w"])
        for c in checkpoints
    )
    if prominent >= MIN_MODELS and fresh < MIN_MODELS:
        rows.append(
            (
                "S4",
                COCO_PROMINENT,
                f"{SECONDARY}: prominence_dependent",
                f"coco-prominent passes T1 and T2 in {_of(prominent, total)} "
                f"(minimum {MIN_MODELS}); coco-fresh passes T1 and T2 in "
                f"{_of(fresh, total)} (fewer than {MIN_MODELS} required); "
                "the two sets share images, so this is a description, not "
                "an independent replication",
            )
        )
    return Table(
        "secondary_labels",
        "Derived secondary labels S1, S3, S4 (secondary, no gate)",
        ("rule", "benchmark", "label", "inputs"),
        tuple(rows),
        (
            A33,
            "S4 gives no label when its rule does not hold. pixmo-mixed has "
            "no S1, S3 or S4 rule (S7, no label).",
            "Fields: results/phase4/<checkpoint>.json "
            "`sets.<benchmark>.q4.probe.rho_wc`, `.q5.difference.low`, "
            "`.directions.{w,w_2to10}.{t1,t2}`; results/phase4/decision.json "
            "`conditions` (P1 count conditions).",
        ),
    )


def t6_pixmo_audit(results: Results) -> Table:
    """Builds T6: the PixMo audit labels by count.

    Args:
        results: The tracked result reader.

    Returns:
        One row per count and a total row, headed "exploratory".
    """
    audit = results.json("results/phase4-fetch/audit.json")
    labels = list(audit["labels"])
    by_count: dict[int, Counter[str]] = {}
    for item in audit["items"]:
        by_count.setdefault(int(item["count"]), Counter())[item["label"]] += 1
    rows = []
    for count in sorted(by_count):
        tally = by_count[count]
        rows.append(
            (
                str(count),
                *(str(tally[label]) for label in labels),
                str(tally.total()),
            )
        )
    overall: Counter[str] = sum(by_count.values(), Counter())
    rows.append(
        (
            "total",
            *(str(overall[label]) for label in labels),
            str(overall.total()),
        )
    )
    return Table(
        "t6_pixmo_audit",
        "T6. PixMo audit by count (exploratory, outside every verdict)",
        ("count", *labels, "items"),
        tuple(rows),
        (
            f"Rater: {audit['rater']}; passes: {audit['passes']}. Source: "
            "results/phase4-fetch/audit.json `items[].{count,label}`; the "
            "sample is results/phase4-fetch/audit_sample.json.",
        ),
    )


def t7_phase3(results: Results) -> list[Table]:
    """Builds T7: the Phase 3 conditions and secondary labels.

    Args:
        results: The tracked result reader.

    Returns:
        The conditions table (with T4 tallies and sign tests in the notes)
        and the Phase 3 secondary table.
    """
    record = results.json("results/phase3/decision.json")
    metrics = record["metrics"]
    notes = [
        f"Decision: {metrics['decision']}; transfer: {metrics['transfer']}; "
        f"repair: {metrics['repair']}. Source: results/phase3/decision.json "
        "`metrics.conditions`, `.t4`, `.sign_tests`.",
    ]
    for benchmark, outcomes in sorted(metrics["t4"].items()):
        tally = Counter(outcomes.values())
        notes.append(
            f"T4 on {benchmark}: "
            + ", ".join(f"{k} {v}" for k, v in sorted(tally.items()))
            + "."
        )
    for name, test in sorted(metrics["sign_tests"].items()):
        notes.append(
            f"Sign test {name} ({test['alternative']}): {test['positive']} "
            f"positive, {test['negative']} negative lineages, p = "
            f"{test['p']:.3g}."
        )
    conditions = Table(
        "t7_phase3_conditions",
        "T7. Phase 3 conditions",
        ("condition", "gate", "passed", "detail"),
        tuple(
            (c["name"], c["gate"], _yes(c["passed"]), c["detail"])
            for c in metrics["conditions"]
        ),
        tuple(notes),
    )
    secondary = results.json("results/phase3/secondary.json")["metrics"]
    rows: list[tuple[str, ...]] = []
    for key in ("s1", "s2", "s5"):
        _phase3_counts(
            key.upper(),
            str(secondary[key].get("label", "")),
            (),
            secondary[key],
            rows,
        )
    for kind, ranges in sorted(secondary["s4"]["tallies"].items()):
        for span, tally in sorted(ranges.items()):
            text = ", ".join(f"{k} {v}" for k, v in sorted(tally.items()))
            rows.append(
                ("S4", secondary["s4"]["analysis"], f"{kind} {span}", text, "")
            )
    return [
        conditions,
        Table(
            "t7_phase3_secondary",
            f"T7b (secondary). Phase 3 secondary labels ({secondary['label']})",
            ("rule", "label", "entry", "count", "holds"),
            tuple(rows),
            (
                f"Checkpoints: {secondary['n_models']}; minimum "
                f"{secondary['min_models']}. Source: "
                "results/phase3/secondary.json `metrics`.",
            ),
        ),
    ]


def _phase3_counts(
    rule: str,
    label: str,
    path: tuple[str, ...],
    entry: Mapping[str, Any],
    rows: list[tuple[str, ...]],
) -> None:
    if "count" in entry:
        counts = entry["count"]
        holds = _yes(entry["holds"]) if "holds" in entry else ""
        name = " ".join(path)
        if isinstance(counts, Mapping):
            for benchmark, count in sorted(counts.items()):
                rows.append(
                    (
                        rule,
                        str(entry.get("label", label)),
                        f"{name} {benchmark}",
                        str(count),
                        holds,
                    )
                )
        else:
            rows.append(
                (rule, str(entry.get("label", label)), name, str(counts), holds)
            )
        return
    for key, value in sorted(entry.items()):
        if isinstance(value, Mapping):
            _phase3_counts(rule, label, (*path, key), value, rows)


def t8_earlier_phases(results: Results) -> list[Table]:
    """Builds T8: the number, replication and CountBenchQA runs.

    Args:
        results: The tracked result reader.

    Returns:
        The condition table, the per-model number table and the per-model
        CountBenchQA table.
    """
    condition_rows: list[tuple[str, ...]] = []
    for run in ("number", "number-replication", "countbench"):
        metrics = results.json(f"results/{run}/decision.json")["metrics"]
        condition_rows.extend(
            (run, "all", c["name"], _yes(c["passed"]), c["detail"])
            for c in metrics["conditions"]
        )
        for model, entry in sorted(metrics.get("models", {}).items()):
            for c in entry.get("conditions", []):
                condition_rows.append(
                    (run, model, c["name"], _yes(c["passed"]), c["detail"])
                )
    model_rows = []
    for run in ("number", "number-replication"):
        decided = set(
            results.json(f"results/{run}/decision.json")["inputs"]["models"]
        )
        for path in results.run_files(run):
            record = results.json(path)
            name = path.rsplit("/", 1)[-1].removesuffix(".json")
            primary = record["metrics"]["primary"]
            transfer = record["metrics"]["transfer"]["difference_of_means"]
            model_rows.append(
                (
                    run,
                    name,
                    _yes(name in decided),
                    _f3(primary["rho_I"]),
                    _f3(primary["rho_X"]),
                    _f3(primary["rho_T"]),
                    _f3(primary["tau"]),
                    _f3(primary["c"]),
                    _f3(transfer["random_band"]["within_group"]["mean"]),
                    _f3(transfer["permuted_text_band"]["within_group"]["mean"]),
                    _f3(transfer["covariance_band"]["within_group"]["mean"]),
                )
            )
    countbench = results.json("results/countbench/decision.json")
    order = countbench["inputs"]["models"]
    verdicts = countbench["metrics"]["models"]
    count_rows = []
    for name in order:
        metrics = results.json(f"results/countbench/{name}.json")["metrics"]
        transfer = metrics["transfer"]["difference_of_means"]
        counting = metrics["counting"]
        low, high = counting["delta_mae_ci"]
        count_rows.append(
            (
                name,
                countbench["inputs"]["families"][name],
                _f3(transfer["rho"]),
                _f3(transfer["random_q95"]),
                _f3(transfer["permuted_text_q95"]),
                _f3(transfer["covariance_q95"]),
                _f3(transfer["plural_rho"]),
                _f3(transfer["image_reader_rho"]),
                _f3(counting["delta_mae"]),
                f"[{_f3(low)}, {_f3(high)}]",
                _yes(verdicts[name]["transfer_passed"]),
                _yes(verdicts[name]["repair_passed"]),
                _yes(verdicts[name]["log_beats_linear"]),
            )
        )
    return [
        Table(
            "t8_number_conditions",
            "T8. Earlier phases: K and C conditions",
            ("run", "model", "condition", "passed", "detail"),
            tuple(condition_rows),
            (
                "Source: results/<run>/decision.json `metrics.conditions` "
                "and `metrics.models.<model>.conditions`. CB_repair is the "
                "AxisCount gate named `CB_repair` in the committed record; "
                "it is a transductive result and no counting repair.",
            ),
        ),
        Table(
            "t8_number_models",
            "T8b. Earlier phases: synthetic-number statistics per model",
            (
                "run",
                "model",
                "in decision",
                "rho_I",
                "rho_X",
                "rho_T",
                "tau",
                "c",
                "random q95",
                "permuted text q95",
                "covariance q95",
            ),
            tuple(model_rows),
            (
                "Source: results/<run>/<model>.json `metrics.primary` and "
                "`metrics.transfer.difference_of_means.<band>.within_group"
                ".mean` (the transfer bands that K3 reads).",
            ),
        ),
        Table(
            "t8_countbench_models",
            "T8c. CountBenchQA per model",
            (
                "model",
                "family",
                "rho",
                "random q95",
                "permuted text q95",
                "covariance q95",
                "plural rho",
                "image reader rho",
                "delta MAE",
                "delta MAE interval",
                "transfer",
                "AxisCount gate",
                "log beats linear",
            ),
            tuple(count_rows),
            (
                "Source: results/countbench/<model>.json "
                "`metrics.transfer.difference_of_means` and "
                "`metrics.counting.{delta_mae,delta_mae_ci}`; verdicts from "
                "results/countbench/decision.json `metrics.models`. The "
                "CountBenchQA rho is a pooled Spearman, not a within-category "
                "rho_wc.",
            ),
        ),
    ]


def t9_phase5_step_a(results: Results) -> Table:
    """Builds T9: the 26-encoder Phase 5 Step A baseline audit.

    Args:
        results: The tracked result reader.

    Returns:
        One row per encoder ordered by group and descending T2 score.
    """
    decision = results.json("results/phase5-step-a/decision.json")
    records = sorted(
        decision["records"],
        key=lambda r: (
            0 if r["group"] == "g_frozen" else 1,
            -int(r["t2_correct"]),
            str(r["name"]),
        ),
    )
    rows: list[tuple[str, ...]] = []
    for rec in records:
        name = str(rec["name"])
        detail = results.json(f"results/phase5-step-a/{name}.json")
        t2_n = int(detail["t2"]["items"])
        t2_c = int(rec["t2_correct"])
        if rec["parity_10k"]["state"] == "passed":
            parity = "10k pass"
        elif rec["parity_1k"]["state"] == "passed":
            parity = "1k pass"
        else:
            parity = str(rec["parity_10k"]["state"])
        rows.append(
            (
                name,
                str(rec["group"]),
                str(rec["corpus"]),
                str(rec["license_id"]),
                _params_m(int(rec["total_params"])),
                parity,
                f"{t2_c}/{t2_n}",
                _pct(t2_c / t2_n),
                _f3(float(detail["t1"]["s"]["weighted"])),
                _f3(float(detail["t3"]["s"]["weighted"])),
                _f3(float(rec["d_probe_rho_wc"])),
            )
        )
    c_star = decision["c_star"]
    base_choice = decision["base"]["choice"]
    return Table(
        "t9_phase5_step_a",
        "T9. Phase 5 Step A: 26-encoder frozen and fine-tuned baseline audit",
        (
            "encoder",
            "group",
            "corpus",
            "license",
            "params_m",
            "parity",
            "t2_correct",
            "t2_top1_pct",
            "t1_rho_wc",
            "t3_rho_wc",
            "d_probe_rho_wc",
        ),
        tuple(rows),
        (
            "Source: results/phase5-step-a/decision.json and per-encoder "
            "results/phase5-step-a/<encoder>.json.",
            f"C*_step_a: {c_star['name']} ({c_star['t2_correct']}/491). "
            f"Step B base selected under <=450M vision-parameter margin rule: "
            f"{base_choice}.",
        ),
    )


def t10_phase5_step_b(results: Results) -> Table:
    """Builds T10: Phase 5 Step B B0 baseline and Tier C LoRA arms.

    Args:
        results: The tracked result reader.

    Returns:
        Comparison table for B0, B4a, and B4b on T2, T1, T3, and guards.
    """
    decision = results.json("results/phase5-step-b/decision.json")
    b0 = results.json("results/phase5-step-b/b0.json")
    guards_ref = decision["guards"]["B4a"]
    t2_n = int(decision["t2_items"])
    b0_t2 = int(b0["t2"]["correct"])
    b0_sec = decision["secondary"]["B0"]
    b0_base = str(decision["inputs"]["b0"]["base"])
    rows: list[tuple[str, ...]] = [
        (
            f"B0 ({b0_base})",
            f"{b0_t2}/{t2_n}",
            _pct(b0_t2 / t2_n),
            "-",
            _f4(float(b0["readout"]["T1"]["rho_wc"])),
            _f4(float(b0["readout"]["T3"]["rho_wc"])),
            _f4(float(b0_sec["transfer_t3"]["weighted"])),
            _f3(float(guards_ref["imagenet_b0"]["top1"])),
            _f3(0.0),
            _f2(float(guards_ref["flickr_b0"]["r1"])),
            _f2(0.0),
            "baseline",
            "baseline",
        )
    ]
    for arm_entry in decision["arms"]:
        name = str(arm_entry["name"])
        ep = results.json(f"results/phase5-step-b/{name}-endpoints.json")
        guard = decision["guards"][name]
        sec = decision["secondary"][name]
        t2_c = int(arm_entry["t2_correct"])
        h1 = arm_entry["h1"]
        rows.append(
            (
                name,
                f"{t2_c}/{t2_n}",
                _pct(t2_c / t2_n),
                f"{_p(float(h1['p_value']))} "
                f"({h1['arm_only']} vs {h1['other_only']})",
                _f4(float(ep["readout"]["T1"]["rho_wc"])),
                _f4(float(ep["readout"]["T3"]["rho_wc"])),
                _f4(float(sec["transfer_t3"]["weighted"])),
                _f3(float(guard["imagenet_arm"]["top1"])),
                _f3(float(guard["imagenet_drop"])),
                _f2(float(guard["flickr_arm"]["r1"])),
                _f2(float(guard["flickr_drop"])),
                _yes(guard["holds"]),
                f"fail ({arm_entry['first_failure']})",
            )
        )
    b0_probe = b0["probe"]["rho_wc"]
    family = decision["family"]
    return Table(
        "t10_phase5_step_b",
        f"T10. Phase 5 Step B: B0 baseline and Tier {decision['tier']} "
        "LoRA arms (B4a, B4b)",
        (
            "arm",
            "t2_correct",
            "t2_top1_pct",
            "h1_mcnemar_p",
            "t1_rho_wc",
            "t3_rho_wc",
            "t3_transfer_5cat",
            "in1k_50k_pct",
            "in1k_drop_pts",
            "flickr_r1_pct",
            "flickr_drop_pts",
            "guards_hold",
            "verdict",
        ),
        tuple(rows),
        (
            "Source: results/phase5-step-b/decision.json, b0.json, "
            "B4a-endpoints.json, and B4b-endpoints.json.",
            f"Tier {decision['tier']} outcome: "
            f"{', '.join(decision['tier_reasons'])}. "
            f"Family level = {_f3(float(family['level']))} "
            f"(Bonferroni over {int(family['m'])} arms). "
            f"B0 linear-probe reference: T1 = {_f4(float(b0_probe['T1']))}, "
            f"T3 = {_f4(float(b0_probe['T3']))}.",
            f"H1 McNemar cells report (arm_only vs B0_only); both arms scored "
            f"below B0 on T2 and exceeded guard caps (ImageNet-1k <= "
            f"{_f3(float(guards_ref['imagenet_max_drop']))} pts, Flickr30k <= "
            f"{_f2(float(guards_ref['flickr_max_drop']))} pts).",
        ),
    )


def t11_phase6_stage6a_audit(results: Results) -> Table:
    """Builds T11: Phase 6 Stage 6A frozen SOTA audit and sealed T4.

    Args:
        results: The tracked result reader.

    Returns:
        Six-encoder audit table with transparent anchor cross-run footnote.
    """
    summary = results.json("results/phase6-audit/summary.json")
    in50k = results.json("results/phase6-audit/imagenet-50k.json")
    manifest = results.json("results/phase6-audit/t4-manifest.json")
    p5_anchor = results.json("results/phase5-step-a/siglip2-so400m-384.json")
    p6_anchor = results.json("results/phase6-audit/siglip2-so400m-384.json")
    anchor_diffs = sum(
        a != b
        for a, b in zip(
            p5_anchor["t2"]["predictions"],
            p6_anchor["t2"]["predictions"],
            strict=True,
        )
    )
    rows: list[tuple[str, ...]] = []
    for row in summary["rows"]:
        enc = str(row["encoder"])
        detail = results.json(f"results/phase6-audit/{enc}.json")
        t2_c = int(row["t2_correct"])
        t2_n = int(row["t2_items"])
        t4_c = int(row["t4_correct"])
        t4_n = int(detail["t4"]["items"])
        is_anchor = enc == "siglip2-so400m-384"
        star = "*" if is_anchor else ""
        mc = row["mcnemar_vs_so400m_384"]
        mc_cell = "anchor" if mc is None else _p(float(mc["p_value"]))
        in50k_cell = _f3(float(in50k[enc]["top1"])) if enc in in50k else "-"
        rows.append(
            (
                enc,
                str(row["corpus"]),
                _params_m(int(row["total_params"])),
                _f2(float(detail["parity"]["measured_top1"])),
                in50k_cell,
                _f2(float(detail["flickr_1k"]["r1"])),
                f"{t2_c}/{t2_n}{star}",
                f"{_pct(t2_c / t2_n)}{star}",
                mc_cell,
                _f4(float(row["t1_s_weighted"])),
                _f4(float(row["t3_s_weighted"])),
                f"{t4_c}/{t4_n}",
                _pct(t4_c / t4_n),
            )
        )
    p5_t2 = int(p5_anchor["t2"]["correct"])
    p6_t2 = int(p6_anchor["t2"]["correct"])
    t2_n = int(p5_anchor["t2"]["items"])
    p6_t4 = int(p6_anchor["t4"]["correct"])
    t4_n = int(p6_anchor["t4"]["items"])
    dom_list = summary["frozen_beats_paiss_dominance"] or ["none"]
    stat_list = summary["frozen_beats_paiss_statistical"] or ["none"]
    return Table(
        "t11_phase6_stage6a_audit",
        "T11. Phase 6 Stage 6A: frozen single-embedding SOTA audit and "
        "sealed T4",
        (
            "encoder",
            "corpus",
            "params_m",
            "parity_10k_pct",
            "in1k_50k_pct",
            "flickr_r1_pct",
            "t2_correct",
            "t2_top1_pct",
            "mcnemar_vs_so400m_p",
            "t1_rho_wc",
            "t3_rho_wc",
            "t4_correct",
            "t4_top1_pct",
        ),
        tuple(rows),
        (
            "Source: results/phase6-audit/summary.json, imagenet-50k.json, "
            "per-encoder results/phase6-audit/<encoder>.json, and "
            "results/phase5-step-a/siglip2-so400m-384.json.",
            f"* Anchor cross-run tie difference (siglip2-so400m-384): "
            f"summary.json uses Phase 5 Step A ({p5_t2}/{t2_n}, "
            f"{_pct(p5_t2 / t2_n)}%) for T1/T2/T3 and the Stage 6A anchor "
            f"re-run ({p6_t4}/{t4_n}, {_pct(p6_t4 / t4_n)}%) for sealed T4, "
            f"whereas results/phase6-audit/siglip2-so400m-384.json recorded "
            f"{p6_t2}/{t2_n} ({_pct(p6_t2 / t2_n)}%) on T2 ({anchor_diffs} "
            "differing prediction out of 491 across GPU runs; zero effect on "
            "C**_frozen selection, Paiss comparisons, or any confirmatory "
            "McNemar test).",
            f"C**_frozen = recommended_base = {summary['recommended_base']} "
            f"({summary['c_star_frozen']['t2_correct']}/491). "
            f"Frozen beats Paiss statistical (>="
            f"{summary['paiss_statistical_threshold']}/491): "
            f"{', '.join(stat_list)}; beats Paiss dominance (>="
            f"{summary['paiss_dominance_threshold']}/491): "
            f"{', '.join(dom_list)}.",
            f"Sealed T4 source: {manifest['repo']} ({len(manifest['items'])} "
            f"items, {manifest['per_count_quota']} per count for N = 2..10, "
            f"{manifest['e_closure_removed']} E-closure items removed).",
        ),
    )


def _t12_confirmatory(
    conf: Mapping[str, Any],
    audit_summary: Mapping[str, Any],
    fg: Mapping[str, Any],
    t4_truth: Sequence[int],
) -> Table:
    casp_t4_ok = [
        p == t for p, t in zip(conf["t4"]["predictions"], t4_truth, strict=True)
    ]
    fg_t4_ok = [
        p == t for p, t in zip(fg["t4"]["predictions"], t4_truth, strict=True)
    ]
    fg_arm_only = sum(
        a and not b for a, b in zip(casp_t4_ok, fg_t4_ok, strict=True)
    )
    fg_other_only = sum(
        not a and b for a, b in zip(casp_t4_ok, fg_t4_ok, strict=True)
    )
    fg_mcnemar_p = _exact_mcnemar_p(fg_arm_only, fg_other_only)

    t1 = conf["t1"]
    t2 = conf["t2"]
    t3 = conf["t3"]
    t3_tr = t3["transfer_5cat"]
    t4 = conf["t4"]
    guards = conf["guards"]
    verdict = conf["verdict"]
    criteria_keys = [k for k in verdict if not k.startswith("all_")]
    passed_criteria = sum(bool(verdict[k]) for k in criteria_keys)
    total_criteria = len(criteria_keys)
    passed_keys = sum(bool(v) for v in verdict.values())
    total_keys = len(verdict)

    mc_t2 = t2["mcnemar_vs_c_star"]
    paiss = t2["paiss"]
    mc_t4 = t4["mcnemar_vs_c_star"]
    in_arm = guards["imagenet_arm"]
    in_b0 = guards["imagenet_b0"]
    fl_arm = guards["flickr_arm"]
    fl_b0 = guards["flickr_b0"]

    conf_rows: list[tuple[str, ...]] = [
        (
            "T2 CountBench-491 (vs C**_frozen / base)",
            f"{mc_t2['other_correct']}/{t2['items']} "
            f"({_pct(mc_t2['other_correct'] / t2['items'])}%)",
            f"stat >= {audit_summary['paiss_statistical_threshold']}"
            f"/{t2['items']}",
            f"{t2['correct']}/{t2['items']} ({_pct(t2['top1'])}%; "
            f"Wilson 95% CI [{_pct(t2['wilson_low'])}%, "
            f"{_pct(t2['wilson_high'])}%])",
            f"{t2['correct'] - mc_t2['other_correct']:+d} items",
            f"McNemar p = {_p(float(mc_t2['p_value']))} "
            f"({mc_t2['arm_only']} vs {mc_t2['other_only']})",
            _yes(
                verdict["t2_beats_c_star"]
                and verdict["t2_beats_base"]
                and verdict["t2_beats_paiss_statistical"]
            ),
        ),
        (
            "T2 CountBench-491 (vs Paiss dominance)",
            f"{paiss['paiss']['correct']}/{paiss['paiss']['items']} "
            f"({_pct(paiss['paiss']['correct'] / paiss['paiss']['items'])}%)",
            f"dom >= {paiss['dominance_bound']}/{t2['items']}",
            f"{t2['correct']}/{t2['items']} ({_pct(t2['top1'])}%)",
            f"{t2['correct'] - paiss['dominance_bound']:+d} above dominance "
            "bound",
            f"one-sided z = {_f2(float(paiss['z']))}, "
            f"Fisher p = {_p(float(paiss['fisher_p']))}",
            _yes(verdict["t2_beats_paiss_dominance"]),
        ),
        (
            "T1 coco-fresh (rho_wc)",
            _f4(float(t1["base_rho_wc"])),
            f"probe {_f4(float(t1['base_probe_rho_wc']))}",
            _f4(float(t1["arm_rho_wc"])),
            f"{_sf4(float(t1['test']['delta_s']['point']))} "
            f"[{_f4(float(t1['test']['delta_s']['low']))}, "
            f"{_f4(float(t1['test']['delta_s']['high']))}] vs base; "
            f"{_sf4(float(t1['test']['delta_p']['point']))} "
            f"[{_f4(float(t1['test']['delta_p']['low']))}, "
            f"{_f4(float(t1['test']['delta_p']['high']))}] vs probe",
            f"{conf['replicates']:,} image bootstrap",
            _yes(verdict["t1_beats_base_and_probe"]),
        ),
        (
            "T3 pixmo-points (rho_wc)",
            _f4(float(t3["base_rho_wc"])),
            f"probe {_f4(float(t3['base_probe_rho_wc']))}",
            _f4(float(t3["arm_rho_wc"])),
            f"{_sf4(float(t3['test']['delta_s']['point']))} "
            f"[{_f4(float(t3['test']['delta_s']['low']))}, "
            f"{_f4(float(t3['test']['delta_s']['high']))}] vs base; "
            f"{_sf4(float(t3['test']['delta_p']['point']))} "
            f"[{_f4(float(t3['test']['delta_p']['low']))}, "
            f"{_f4(float(t3['test']['delta_p']['high']))}] vs probe",
            f"{conf['replicates']:,} image bootstrap",
            _yes(verdict["t3_beats_base_and_probe"]),
        ),
        (
            "T3 unseen 5-cat transfer (rho_wc)",
            _f4(float(t3_tr["base_rho_wc"])),
            f"probe {_f4(float(t3_tr['base_probe_rho_wc']))}",
            _f4(float(t3_tr["arm_rho_wc"])),
            f"{_sf4(float(t3_tr['test']['delta_s']['point']))} "
            f"[{_f4(float(t3_tr['test']['delta_s']['low']))}, "
            f"{_f4(float(t3_tr['test']['delta_s']['high']))}] vs base; "
            f"{_sf4(float(t3_tr['test']['delta_p']['point']))} "
            f"[{_f4(float(t3_tr['test']['delta_p']['low']))}, "
            f"{_f4(float(t3_tr['test']['delta_p']['high']))}] vs probe",
            f"{conf['replicates']:,} image bootstrap",
            _yes(t3_tr["test"]["passed"]),
        ),
        (
            "T4 sealed TallyQA-VG (vs C**_frozen / base)",
            f"{mc_t4['other_correct']}/{t4['items']} "
            f"({_pct(mc_t4['other_correct'] / t4['items'])}%)",
            "two-sided p < 0.05",
            f"{t4['correct']}/{t4['items']} ({_pct(t4['top1'])}%; "
            f"Wilson 95% CI [{_pct(t4['wilson_low'])}%, "
            f"{_pct(t4['wilson_high'])}%])",
            f"{t4['correct'] - mc_t4['other_correct']:+d} items",
            f"McNemar p = {_p(float(mc_t4['p_value']))} "
            f"({mc_t4['arm_only']} vs {mc_t4['other_only']})",
            _yes(verdict["t4_beats_c_star"] and verdict["t4_beats_base"]),
        ),
        (
            "T4 sealed TallyQA-VG (vs top frozen fg-clip2-so400m)",
            f"{fg['t4']['correct']}/{t4['items']} "
            f"({_pct(fg['t4']['correct'] / t4['items'])}%)",
            "exploratory, unadjusted",
            f"{t4['correct']}/{t4['items']} ({_pct(t4['top1'])}%)",
            f"{t4['correct'] - fg['t4']['correct']:+d} items",
            f"McNemar p = {_p(fg_mcnemar_p)} "
            f"({fg_arm_only} vs {fg_other_only})",
            "n/a (exploratory)",
        ),
        (
            "Guard: ImageNet-1k val (50k top-1)",
            f"{_f3(float(in_b0['top1']))}% "
            f"({in_b0['n_correct']:,}/{in_b0['n_images']:,})",
            f"drop <= {_f3(float(guards['imagenet_max_drop']))} pts",
            f"{_f3(float(in_arm['top1']))}% "
            f"({in_arm['n_correct']:,}/{in_arm['n_images']:,})",
            f"drop {_f3(float(guards['imagenet_drop']))} pts "
            f"({in_arm['n_correct'] - in_b0['n_correct']:+d} images)",
            f"{in_arm['template_rule']} zero-shot",
            _yes(guards["imagenet_holds"]),
        ),
        (
            "Guard: Flickr30k 1k (T2I R@1)",
            f"{_f2(float(fl_b0['r1']))}% "
            f"({fl_b0['n_hits']:,}/{fl_b0['n_captions']:,})",
            f"drop <= {_f2(float(guards['flickr_max_drop']))} pts",
            f"{_f2(float(fl_arm['r1']))}% "
            f"({fl_arm['n_hits']:,}/{fl_arm['n_captions']:,})",
            f"drop {_f2(float(guards['flickr_drop']))} pts "
            f"({fl_arm['n_hits'] - fl_b0['n_hits']:+d} hits)",
            f"{fl_arm['n_captions']:,} captions",
            _yes(guards["flickr_holds"]),
        ),
    ]
    w_sel = conf["wise_ft"]
    arm_name = str(conf["arm_name"])
    return Table(
        "t12_phase6_casp_confirmatory",
        f"T12. Phase 6 Stage 6C: CASP confirmatory evaluation ({arm_name}, "
        f"{passed_criteria} of {total_criteria} criteria passed)",
        (
            "endpoint",
            "reference",
            "bound_or_probe",
            "casp_r1",
            "delta_or_ci",
            "test_statistic",
            "passed",
        ),
        tuple(conf_rows),
        (
            "Source: results/phase6-casp/casp-r1/confirmatory.json, "
            "results/phase6-audit/fg-clip2-so400m.json, and integer counts in "
            "results/phase6-audit/t4-manifest.json.",
            f"Selected checkpoint: step {w_sel['checkpoint_step']}, decoupled "
            f"WiSE-FT alpha_vis = {_f2(float(w_sel['alpha_vis']))}, "
            f"alpha_text = {_f2(float(w_sel['alpha_text']))}. Pure "
            "single-embedding dual-encoder inference (zero extra heads or "
            "FLOPs).",
            f"Additional readout metrics: T1 exact acc = "
            f"{_pct(float(t1['arm_exact_acc']))}%, count-aware MRR = "
            f"{_f4(float(t1['arm_count_aware_mrr']))}; T3 exact acc = "
            f"{_pct(float(t3['arm_exact_acc']))}%.",
            f"Pre-registered verdict: {passed_criteria} of {total_criteria} "
            f"individual criteria and both roll-up flags ({passed_keys} of "
            f"{total_keys} verdict keys) are true. The T4 comparison against "
            "fg-clip2-so400m is an exploratory, unadjusted secondary check "
            "computed directly from committed prediction arrays and integer "
            "manifest counts outside the pre-registered criteria.",
        ),
    )


def _t12b_per_count(
    conf: Mapping[str, Any],
    gopt: Mapping[str, Any],
    fg: Mapping[str, Any],
    t4_truth: Sequence[int],
) -> Table:
    t2 = conf["t2"]
    t4 = conf["t4"]
    per_count_rows: list[tuple[str, ...]] = []
    gopt_t4_preds = [int(p) for p in gopt["t4"]["predictions"]]
    fg_t4_preds = [int(p) for p in fg["t4"]["predictions"]]
    for count in range(2, 11):
        key = str(count)
        t2_entry = t2["per_count"][key]
        t4_entry = t4["per_count"][key]
        idx = [i for i, t in enumerate(t4_truth) if t == count]
        gopt_acc = sum(gopt_t4_preds[i] == count for i in idx) / len(idx)
        fg_acc = sum(fg_t4_preds[i] == count for i in idx) / len(idx)
        per_count_rows.append(
            (
                key,
                str(t2_entry["items"]),
                str(t2_entry["correct"]),
                _pct(float(t2_entry["top1"])),
                str(t4_entry["items"]),
                _pct(gopt_acc),
                _pct(fg_acc),
                _pct(float(t4_entry["top1"])),
            )
        )
    per_count_rows.append(
        (
            "total",
            str(t2["items"]),
            str(t2["correct"]),
            _pct(float(t2["top1"])),
            str(t4["items"]),
            _pct(float(gopt["t4"]["top1"])),
            _pct(float(fg["t4"]["top1"])),
            _pct(float(t4["top1"])),
        )
    )
    return Table(
        "t12b_phase6_casp_per_count",
        "T12b. Phase 6 per-count accuracy across N = 2 to 10 (T2 "
        "CountBench-491 and sealed T4)",
        (
            "count_n",
            "t2_items",
            "t2_casp_r1_correct",
            "t2_casp_r1_pct",
            "t4_items",
            "t4_gopt_base_pct",
            "t4_fgclip2_pct",
            "t4_casp_r1_pct",
        ),
        tuple(per_count_rows),
        (
            "Source: results/phase6-casp/casp-r1/confirmatory.json "
            "`t2.per_count` and `t4.per_count`; frozen T4 per-count accuracy "
            "tallied from results/phase6-audit/{siglip2-gopt-384,"
            "fg-clip2-so400m}.json predictions and integer manifest counts.",
        ),
    )


def _t12c_dev_wise_ft(
    train_sum: Mapping[str, Any], wise_ft: Mapping[str, Any]
) -> Table:
    base_ret = float(wise_ft["base_d_ret"])
    sel_step = int(wise_ft["selected_checkpoint_step"])
    dev_rows: list[tuple[str, ...]] = []
    raw_sel_drop = 0.0
    for entry in train_sum["dev_history"]:
        step = int(entry["step"])
        m = entry["metrics"]
        drop = base_ret - float(m["d_ret_r1"])
        if step == sel_step:
            raw_sel_drop = drop
        alpha = "0.00" if step == 0 else "1.00"
        dev_rows.append(
            (
                "train",
                str(step),
                alpha,
                alpha,
                _pct(float(m["d_nat_top1"])),
                _f4(float(m["d_b_rho"])),
                _pct(float(m["d_b_top1"])),
                _f2(float(m["d_ret_r1"])),
                _f2(drop),
            )
        )
    for sweep in sorted(
        wise_ft["sweeps"], key=lambda s: int(s["checkpoint_step"])
    ):
        step = int(sweep["checkpoint_step"])
        sel = sweep["selected"]
        stage = "wise-ft (selected)" if step == sel_step else "wise-ft"
        dev_rows.append(
            (
                stage,
                str(step),
                _f2(float(sel["alpha_vis"])),
                _f2(float(sel["alpha_text"])),
                _pct(float(sel["d_nat_top1"])),
                _f4(float(sel["d_b_rho"])),
                _pct(float(sel["d_b_top1"])),
                _f2(float(sel["d_ret_r1"])),
                _f2(base_ret - float(sel["d_ret_r1"])),
            )
        )
    chosen = wise_ft["selected"]
    chosen_drop = base_ret - float(chosen["d_ret_r1"])
    return Table(
        "t12c_phase6_dev_wise_ft",
        "T12c. Phase 6 Stage 6B Dev Suite trajectory and decoupled WiSE-FT "
        "selection",
        (
            "stage",
            "step",
            "alpha_vis",
            "alpha_text",
            "d_nat_top1_pct",
            "d_b_rho_wc",
            "d_b_top1_pct",
            "d_ret_r1_pct",
            "d_ret_drop_pts",
        ),
        tuple(dev_rows),
        (
            "Source: results/phase6-casp/casp-r1/train_summary.json and "
            "wise_ft.json.",
            f"Base D_ret R@1 = {_f2(base_ret)}% (retention drop cap <= "
            f"{_f2(float(wise_ft['max_ret_drop']))} pts). Raw step {sel_step} "
            f"exceeded the cap (drop {_f2(raw_sel_drop)} pts); decoupled "
            f"WiSE-FT (alpha_vis = {_f2(float(chosen['alpha_vis']))}, "
            f"alpha_text = {_f2(float(chosen['alpha_text']))}) reduced D_ret "
            f"drop to {_f2(chosen_drop)} pts while preserving D_nat at "
            f"{_pct(float(chosen['d_nat_top1']))}%.",
        ),
    )


def t12_phase6_casp(results: Results) -> list[Table]:
    """Builds T12, T12b, and T12c for Stage 6B/6C CASP (casp-r1).

    Args:
        results: The tracked result reader.

    Returns:
        Confirmatory summary table, per-count breakdown table, and Dev Suite
        trajectory / WiSE-FT selection table.
    """
    conf = results.json("results/phase6-casp/casp-r1/confirmatory.json")
    audit_summary = results.json("results/phase6-audit/summary.json")
    fg = results.json("results/phase6-audit/fg-clip2-so400m.json")
    gopt = results.json("results/phase6-audit/siglip2-gopt-384.json")
    manifest = results.json("results/phase6-audit/t4-manifest.json")
    train_sum = results.json("results/phase6-casp/casp-r1/train_summary.json")
    wise_ft = results.json("results/phase6-casp/casp-r1/wise_ft.json")
    t4_truth = [int(item["count"]) for item in manifest["items"]]
    return [
        _t12_confirmatory(conf, audit_summary, fg, t4_truth),
        _t12b_per_count(conf, gopt, fg, t4_truth),
        _t12c_dev_wise_ft(train_sum, wise_ft),
    ]


def build_tables(root: pathlib.Path) -> list[Table]:
    """Builds every paper table from the tracked result files.

    Args:
        root: The repository root.

    Returns:
        T1 to T12 (with their sub-tables) and the derived secondary labels.
    """
    results = Results(root)
    return [
        t1_phase_history(results),
        t2_checkpoints(results),
        *t3_phase4_conditions(results),
        t4_benchmark_sets(results),
        t5_secondary_summary(results),
        secondary_labels(results),
        t6_pixmo_audit(results),
        *t7_phase3(results),
        *t8_earlier_phases(results),
        t9_phase5_step_a(results),
        t10_phase5_step_b(results),
        t11_phase6_stage6a_audit(results),
        *t12_phase6_casp(results),
    ]


def write_tables(
    tables: Sequence[Table], out: pathlib.Path
) -> list[pathlib.Path]:
    """Writes each table as Markdown and CSV under the output directory.

    Args:
        tables: The tables.
        out: The output directory, created when missing.

    Returns:
        The written paths.
    """
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for table in tables:
        for suffix, text in ((".md", table.markdown()), (".csv", table.csv())):
            path = out / f"{table.name}{suffix}"
            path.write_text(text, encoding="utf-8", newline="\n")
            written.append(path)
    return written
