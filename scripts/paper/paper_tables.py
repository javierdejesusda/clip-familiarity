"""Paper tables T1 to T15 and the derived secondary labels.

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
from clipfam.phase7_casp import STAGE7B_ARMS
from clipfam.phase7_casp import STAGE7C_ARMS
from clipfam.phase7e_lora import STAGE7E_ARMS
from clipfam.phase7e_lora import SUPPORTED_BASES as STAGE7E_BASES
from clipfam.phase7e_run import ALL_MODELS as STAGE7E_MODELS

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
            f"Family level = {_f3(float(family['alpha']))}, "
            f"per-arm level = {_f3(float(family['level']))} "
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
            "T3 held-out 5-cat transfer (rho_wc)",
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


_PHASE7_AUDIT_COLUMNS = (
    "encoder",
    "corpus",
    "license",
    "params_m",
    "parity_10k_pct",
    "in1k_50k_pct",
    "flickr_r1_pct",
    "t2_correct",
    "t2_top1_pct",
    "t1_rho_wc",
    "t3_rho_wc",
    "t4_correct",
    "t4_top1_pct",
)


def _phase7_audit_row(detail: Mapping[str, Any]) -> tuple[str, ...]:
    in50k = detail.get("imagenet_50k")
    t2, t4 = detail["t2"], detail["t4"]
    return (
        str(detail["encoder"]),
        str(detail["corpus"]),
        str(detail["license_id"]),
        _params_m(int(detail["params"]["total"])),
        _f2(float(detail["parity"]["measured_top1"])),
        "-" if in50k is None else _f3(float(in50k["top1"])),
        _f2(float(detail["flickr_1k"]["r1"])),
        f"{t2['correct']}/{t2['items']}",
        _pct(int(t2["correct"]) / int(t2["items"])),
        _f4(float(detail["t1"]["s"]["weighted"])),
        _f4(float(detail["t3"]["s"]["weighted"])),
        f"{t4['correct']}/{t4['items']}",
        _pct(int(t4["correct"]) / int(t4["items"])),
    )


def t13_phase7_audit(results: Results) -> Table:
    """Builds T13: Phase 7 Stage 7A 2025-2026 audit and sealed T4.

    Args:
        results: The tracked result reader.

    Returns:
        Six-candidate audit table with summary flags, frozen SO400M 50k
        reference, and aggregate Phase 5A T4 backfill summary in the notes.
    """
    summary = results.json("results/phase7-audit/summary.json")
    so400m = results.json("results/phase7-audit/so400m-frozen-50k.json")
    t4_p5a = results.json("results/phase7-audit/t4-phase5a.json")
    rows: list[tuple[str, ...]] = []
    for row in summary["rows"]:
        enc = str(row["encoder"])
        rows.append(
            _phase7_audit_row(results.json(f"results/phase7-audit/{enc}.json"))
        )
    so_in = so400m["imagenet_50k"]
    so_fl = so400m["flickr_1k"]
    so_t2_a = so400m["t2_phase5a_anchor"]
    so_t2_6 = so400m["t2_stage6a_audit"]
    so_t4 = so400m["t4_stage6a"]
    p5a_encs = t4_p5a["encoders"]
    p5a_ranked = sorted(
        (
            (
                str(name),
                int(entry["t4"]["correct"]),
                int(entry["t4"]["items"]),
            )
            for name, entry in p5a_encs.items()
        ),
        key=lambda item: (-item[1], item[0]),
    )
    top_name, top_c, top_n = p5a_ranked[0]
    low_name, low_c, low_n = p5a_ranked[-1]
    t2_ref_n = int(summary["rows"][0]["t2_items"])
    t4_ref_n = int(summary["rows"][0]["t4_items"])
    return Table(
        "t13_phase7_audit",
        "T13. Phase 7 Stage 7A: 2025-2026 frozen dual-encoder audit and "
        "sealed T4",
        _PHASE7_AUDIT_COLUMNS,
        tuple(rows),
        (
            "Source: results/phase7-audit/summary.json, per-encoder "
            "results/phase7-audit/<encoder>.json, so400m-frozen-50k.json, "
            "and t4-phase5a.json.",
            f"Reference counts: frozen_leader_t2_ref = "
            f"{summary['frozen_leader_t2_ref']}/{t2_ref_n}, "
            f"casp_r1_t2_ref = {summary['casp_r1_t2_ref']}/{t2_ref_n}, "
            f"casp_r1_t4_ref = {summary['casp_r1_t4_ref']}/{t4_ref_n}. "
            f"Flags: any_beats_frozen_siglip2_gopt_t2 = "
            f"{_yes(summary['any_beats_frozen_siglip2_gopt_t2'])}, "
            f"any_beats_casp_t2 = {_yes(summary['any_beats_casp_t2'])}, "
            f"any_beats_casp_t4 = {_yes(summary['any_beats_casp_t4'])}.",
            f"Frozen {so400m['encoder']} full-50k reference "
            f"(so400m-frozen-50k.json): ImageNet-1k 50k = "
            f"{_f3(float(so_in['top1']))}% "
            f"({so_in['n_correct']:,}/{so_in['n_images']:,}), "
            f"Flickr30k 1k R@1 = {_f2(float(so_fl['r1']))}% "
            f"({so_fl['n_hits']:,}/{so_fl['n_captions']:,}), "
            f"T2 = {so_t2_a['correct']}/{so_t2_a['items']} (Phase 5A anchor) "
            f"/ {so_t2_6['correct']}/{so_t2_6['items']} (Stage 6A audit), "
            f"T4 = {so_t4['correct']}/{so_t4['items']} "
            f"({_pct(float(so_t4['top1']))}%).",
            f"Phase 5A sealed T4 backfill (t4-phase5a.json, aggregate only): "
            f"{int(t4_p5a['count'])} encoders scored; top encoder = "
            f"{top_name} ({top_c}/{top_n}, {_pct(top_c / top_n)}%), lowest = "
            f"{low_name} ({low_c}/{low_n}, {_pct(low_c / low_n)}%).",
        ),
    )


def tracked_phase7_casp_arms(results: Results) -> list[str]:
    """Lists tracked Phase 7 Stage 7B CASP arm names in registry order.

    Args:
        results: The tracked result reader.

    Returns:
        Arm names whose `results/phase7-casp/<arm>/eval_merged.json` is
        tracked, ordered by `STAGE7B_ARMS` followed by any extra tracked arms.
        Stage 7C arms have their own table and are left out.
    """
    prefix = "results/phase7-casp/"
    suffix = "/eval_merged.json"
    present = {
        path[len(prefix) : -len(suffix)]
        for path in results.tracked
        if path.startswith(prefix)
        and path.endswith(suffix)
        and "/" not in path[len(prefix) : -len(suffix)]
    }
    present -= {arm.run_name for arm in STAGE7C_ARMS}
    ordered = [arm.run_name for arm in STAGE7B_ARMS if arm.run_name in present]
    extra = sorted(present - set(ordered))
    return [*ordered, *extra]


def _phase7_arm_note(arm_name: str, cfg: Mapping[str, Any]) -> str:
    mode = str(cfg["mode"])
    unfreeze_pool = bool(cfg["unfreeze_attn_pool"])
    l_ord = float(cfg["lambda_ord"])
    l_sp = float(cfg["lambda_sp"])
    l_emb = float(cfg["lambda_emb"])
    l_sim = float(cfg["lambda_sim"])
    l_rep = float(cfg["lambda_rep"])
    comp_w = float(cfg["source_weights"].get("composite", 0.0))
    if mode == "std_lora":
        return (
            f"{arm_name}: mode = {mode}, unfreeze_attn_pool = false, "
            f"lambda_ord = {l_ord}, lambda_sp = {l_sp}, lambda_emb = {l_emb}, "
            f"lambda_sim = {l_sim}, source_weights.composite = {comp_w}, "
            f"lambda_rep = {l_rep} (standard LoRA baseline removing "
            "attn_pool unfreezing, spatial density head, EMD ordinal loss, "
            "distillation, and composite scenes)."
        )
    removed: list[str] = []
    if l_sp == 0.0:
        removed.append(
            f"lambda_sp = {l_sp} (removes spatial density head loss)"
        )
    if comp_w == 0.0:
        removed.append(
            f"source_weights.composite = {comp_w} (removes composite scenes)"
        )
    if not unfreeze_pool:
        removed.append("unfreeze_attn_pool = false (keeps attn_pool frozen)")
    if l_ord == 0.0:
        removed.append(f"lambda_ord = {l_ord} (removes EMD ordinal loss)")
    if l_emb == 0.0 and l_sim == 0.0:
        removed.append(
            f"lambda_emb = {l_emb}, lambda_sim = {l_sim} "
            "(removes anchor and similarity distillation)"
        )
    if removed:
        return f"{arm_name}: {'; '.join(removed)}."
    return (
        f"{arm_name}: full CASP config (base = {cfg['base_name']}, "
        f"steps = {int(cfg['steps'])}, seed = {int(cfg['seed'])})."
    )


_PHASE7_ARM_COLUMNS = (
    "arm",
    "mode",
    "base",
    "steps",
    "ckpt_step",
    "alpha_vis",
    "alpha_text",
    "t2_correct",
    "t2_mcnemar_vs_base_p",
    "t2_mcnemar_vs_casp_r1_p",
    "t4_correct",
    "t4_mcnemar_vs_base_p",
    "t4_mcnemar_vs_casp_r1_p",
    "t1_rho_wc",
    "t3_rho_wc",
    "t3_5cat_rho_wc",
    "in1k_10k_pct",
    "in1k_50k_pct",
    "flickr_r1_pct",
)


def _phase7_arm_row(ev: Mapping[str, Any]) -> tuple[str, ...]:
    arm_cfg, meta, scores = ev["arm"], ev["meta"], ev["scores"]
    paired = scores.get("paired_tests", {})
    in50k = scores.get("imagenet_50k")

    def p_of(test: str) -> str:
        entry = paired.get(test)
        return "-" if entry is None else _p(float(entry["p_value"]))

    return (
        str(meta["run_name"]),
        str(arm_cfg["mode"]),
        str(meta["base_name"]),
        str(int(arm_cfg["steps"])),
        str(int(meta["checkpoint_step"])),
        _f2(float(meta["alpha_vis"])),
        _f2(float(meta["alpha_text"])),
        f"{scores['t2']['correct']}/{scores['t2']['items']}",
        p_of("t2_mcnemar_vs_base"),
        p_of("t2_mcnemar_vs_casp_r1"),
        f"{scores['t4']['correct']}/{scores['t4']['items']}",
        p_of("t4_mcnemar_vs_base"),
        p_of("t4_mcnemar_vs_casp_r1"),
        _f4(float(scores["t1_rho_wc"])),
        _f4(float(scores["t3_rho_wc"])),
        _f4(float(scores["t3_5cat_rho_wc"])),
        _f2(float(scores["imagenet_10k"]["top1"])),
        "-" if in50k is None else _f3(float(in50k["top1"])),
        _f2(float(scores["flickr_1k"]["r1"])),
    )


def t14_phase7_casp_arms(results: Results) -> Table:
    """Builds T14: Phase 6 casp-r1 reference and tracked Phase 7 Stage 7B arms.

    Args:
        results: The tracked result reader.

    Returns:
        Comparison table ordered by `casp-r1` reference followed by tracked
        Stage 7B arms in `STAGE7B_ARMS` registry order.
    """
    conf = results.json("results/phase6-casp/casp-r1/confirmatory.json")
    train_sum = results.json("results/phase6-casp/casp-r1/train_summary.json")
    wise_ft = results.json("results/phase6-casp/casp-r1/wise_ft.json")
    tied_alpha = results.json(
        "results/phase7-diagnostics/tied-alpha-control.json"
    )
    ref_in10k = tied_alpha["decoupled_0.9_1.0"]["endpoints"]["imagenet_10k"]
    sel_wf = wise_ft["selected"]
    ref_t2_vs_base = (
        conf["t2"]["mcnemar_vs_base"]
        if "mcnemar_vs_base" in conf["t2"]
        else conf["t2"]["mcnemar_vs_c_star"]
    )
    ref_t4_vs_base = (
        conf["t4"]["mcnemar_vs_base"]
        if "mcnemar_vs_base" in conf["t4"]
        else conf["t4"]["mcnemar_vs_c_star"]
    )
    rows: list[tuple[str, ...]] = [
        (
            str(conf["arm_name"]),
            "casp",
            str(conf["base_name"]),
            str(int(train_sum["final_step"])),
            str(int(wise_ft["selected_checkpoint_step"])),
            _f2(float(sel_wf["alpha_vis"])),
            _f2(float(sel_wf["alpha_text"])),
            f"{conf['t2']['correct']}/{conf['t2']['items']}",
            _p(float(ref_t2_vs_base["p_value"])),
            "ref",
            f"{conf['t4']['correct']}/{conf['t4']['items']}",
            _p(float(ref_t4_vs_base["p_value"])),
            "ref",
            _f4(float(conf["t1"]["arm_rho_wc"])),
            _f4(float(conf["t3"]["arm_rho_wc"])),
            _f4(float(conf["t3"]["transfer_5cat"]["arm_rho_wc"])),
            _f2(float(ref_in10k["top1"])),
            _f3(float(conf["guards"]["imagenet_arm"]["top1"])),
            _f2(float(conf["guards"]["flickr_arm"]["r1"])),
        )
    ]
    notes: list[str] = [
        "Source: results/phase6-casp/casp-r1/{confirmatory,train_summary,"
        "wise_ft}.json and results/phase7-casp/<arm>/{config,eval_merged}."
        "json.",
        "The casp-r1 in1k_10k_pct cell is the merged casp-r1 model at its "
        "locked (0.90, 1.00) WiSE-FT point on the same 10k ImageNet-1k "
        "subset as the arms (results/phase7-diagnostics/"
        "tied-alpha-control.json, decoupled endpoints); in1k_50k_pct is "
        "the full 50k validation set and is reported only where it was "
        "run.",
    ]
    for arm_name in tracked_phase7_casp_arms(results):
        ev = results.json(f"results/phase7-casp/{arm_name}/eval_merged.json")
        cfg_path = f"results/phase7-casp/{arm_name}/config.json"
        cfg = (
            results.json(cfg_path) if cfg_path in results.tracked else ev["arm"]
        )
        meta = ev["meta"]
        paired = ev["scores"].get("paired_tests", {})
        rows.append(_phase7_arm_row(ev))
        notes.append(_phase7_arm_note(arm_name, cfg))
        rg = ev.get("retention_guards")
        if isinstance(rg, Mapping):
            notes.append(
                f"{arm_name} retention guards vs {meta['base_name']}: "
                f"IN-1k 50k drop = {_f3(float(rg['in50k_drop']))} pts "
                f"({_f3(float(rg['arm_in50k_top1']))}% vs "
                f"{_f3(float(rg['base_in50k_top1']))}%, cap <= "
                f"{_f3(float(rg['max_in50k_drop']))} pts, pass = "
                f"{_yes(rg['passes_in50k_guard'])}); "
                f"Flickr30k 1k R@1 drop = {_f2(float(rg['flickr_drop']))} pts "
                f"({_f2(float(rg['arm_flickr_r1']))}% vs "
                f"{_f2(float(rg['base_flickr_r1']))}%, cap <= "
                f"{_f2(float(rg['max_flickr_drop']))} pts, pass = "
                f"{_yes(rg['passes_flickr_guard'])}); "
                f"both = {_yes(rg['passes_both_guards'])}."
            )
        if str(meta["base_name"]) == "siglip2-so400m-384":
            so_ref = results.json("results/phase7-audit/so400m-frozen-50k.json")
            so_t2_6 = so_ref["t2_stage6a_audit"]
            so_t2_5 = so_ref["t2_phase5a_anchor"]
            mc_t2_p5a = paired.get("t2_mcnemar_vs_base_phase5a")
            p5a_suffix = (
                f"; McNemar vs Phase 5A anchor p = "
                f"{_p(float(mc_t2_p5a['p_value']))}"
                if mc_t2_p5a is not None
                else " (McNemar vs that anchor not recorded for this run)"
            )
            notes.append(
                f"{arm_name} T2 anchor note: t2_mcnemar_vs_base_p compares "
                f"against Stage 6A siglip2-so400m-384 "
                f"({so_t2_6['correct']}/{so_t2_6['items']}); canonical "
                f"Phase 5A anchor is {so_t2_5['correct']}/{so_t2_5['items']}"
                f"{p5a_suffix}."
            )
    return Table(
        "t14_phase7_casp_arms",
        "T14. Phase 7 Stage 7B: CASP ablations and replications vs casp-r1",
        _PHASE7_ARM_COLUMNS,
        tuple(rows),
        tuple(notes),
    )


def _fmt_diff(value: float) -> str:
    return "0.0" if value == 0.0 else f"{value:.3g}"


def _fmt_boot(entry: Mapping[str, Any] | None) -> str:
    if entry is None or entry.get("value") is None:
        return "-"
    return (
        f"{_f4(float(entry['value']))} "
        f"[{_f4(float(entry['low']))}, {_f4(float(entry['high']))}]"
    )


def _t15a_param_accounting(param_doc: Mapping[str, Any]) -> Table:
    rows: list[tuple[str, ...]] = []
    base_splits: list[str] = []
    for base, entry in param_doc.items():
        base_total = int(entry["base_total"])
        trainable_total = int(entry["trainable_total"])
        rows.append(
            (
                str(base),
                f"{base_total:,}",
                f"{trainable_total:,}",
                _f2(100.0 * trainable_total / base_total),
                f"{int(entry['attn_pool']):,}",
                f"{int(entry['vision_lora']):,}",
                f"{int(entry['text_lora']):,}",
                f"{int(entry['density_head']):,}",
                f"{int(entry['trainable_inference_backbone']):,}",
                f"{int(entry['merged_inference_total']):,}",
            )
        )
        base_splits.append(
            f"{base}: vision_base = {int(entry['vision_base']):,}, "
            f"text_base = {int(entry['text_base']):,}"
        )
    return Table(
        "t15a_phase7_param_accounting",
        "T15a. Phase 7 diagnostic: CASP component parameter accounting",
        (
            "base",
            "base_total",
            "trainable_total",
            "trainable_pct",
            "attn_pool",
            "vision_lora",
            "text_lora",
            "density_head",
            "trainable_inference_backbone",
            "merged_inference_total",
        ),
        tuple(rows),
        (
            "Source: results/phase7-diagnostics/param-accounting.json.",
            "Base tower splits: " + "; ".join(base_splits) + ".",
            "The spatial density head is training-only and discarded after "
            "weight merging, leaving merged_inference_total equal to "
            "base_total.",
        ),
    )


def _t15b_merged_parity_and_tied_alpha(
    mp: Mapping[str, Any], ta: Mapping[str, Any]
) -> Table:
    lat = mp["latency"]
    mp_meta = mp["meta"]
    dec = ta["decoupled_0.9_1.0"]
    tied = ta["tied_0.9_0.9"]
    dec_m = dec["meta"]
    tied_m = tied["meta"]
    dec_d = dec["dev_suite"]
    tied_d = tied["dev_suite"]
    dec_dm = dec["dev_suite_merged"]
    tied_dm = tied["dev_suite_merged"]
    dec_ep = dec["endpoints"]
    tied_ep = tied["endpoints"]
    tied_pt = tied_ep["paired_tests"]
    rows: list[tuple[str, ...]] = [
        (
            "merged_parity",
            "parametrizations folded",
            str(int(mp_meta["removed_parametrizations"])),
            "0",
        ),
        (
            "merged_parity",
            "param count match",
            f"{_yes(mp['param_count_exact_match'])} "
            f"({int(mp_meta['merged_param_count']):,})",
            f"{int(mp['base_param_count']):,}",
        ),
        (
            "merged_parity",
            "max abs embed diff (T2 img / T2 txt / T4 img)",
            f"{_fmt_diff(float(mp['max_abs_image_embed_diff']))} / "
            f"{_fmt_diff(float(mp['max_abs_text_embed_diff']))} / "
            f"{_fmt_diff(float(mp['max_abs_t4_image_embed_diff']))}",
            f"{int(mp['n_t2_images_checked'])} / "
            f"{int(mp['n_t2_unique_texts_checked'])} / "
            f"{int(mp['n_t4_images_checked'])}",
        ),
        (
            "merged_parity",
            "prediction parity (T2 / T4)",
            f"{_yes(mp['t2_predictions_exact_match'])} / "
            f"{_yes(mp['t4_predictions_exact_match'])}",
            "exact match",
        ),
        (
            "merged_parity",
            f"image latency median (batch {int(lat['batch_images'])})",
            f"{_f2(float(lat['image_merged']['median_ms']))} ms "
            f"(ratio {_f4(float(lat['image_ratio_median']))})",
            f"{_f2(float(lat['image_base']['median_ms']))} ms",
        ),
        (
            "merged_parity",
            f"text latency median (batch {int(lat['batch_texts'])})",
            f"{_f2(float(lat['text_merged']['median_ms']))} ms "
            f"(ratio {_f4(float(lat['text_ratio_median']))})",
            f"{_f2(float(lat['text_base']['median_ms']))} ms",
        ),
        (
            "tied_alpha",
            "alpha (vis, text)",
            f"({_f2(float(dec_m['alpha_vis']))}, "
            f"{_f2(float(dec_m['alpha_text']))})",
            f"({_f2(float(tied_m['alpha_vis']))}, "
            f"{_f2(float(tied_m['alpha_text']))})",
        ),
        (
            "tied_alpha",
            "Dev D_nat top-1 (%)",
            f"{_pct(float(dec_d['d_nat_top1']))} "
            f"({dec_d['d_nat_correct']}/{dec_d['d_nat_items']})",
            f"{_pct(float(tied_d['d_nat_top1']))} "
            f"({tied_d['d_nat_correct']}/{tied_d['d_nat_items']})",
        ),
        (
            "tied_alpha",
            "Dev D_b rho_wc",
            _f4(float(dec_d["d_b_rho"])),
            _f4(float(tied_d["d_b_rho"])),
        ),
        (
            "tied_alpha",
            "Dev D_ret R@1 (%)",
            f"{_f2(float(dec_d['d_ret_r1']))} "
            f"({dec_d['d_ret_hits']}/{dec_d['d_ret_items']})",
            f"{_f2(float(tied_d['d_ret_r1']))} "
            f"({tied_d['d_ret_hits']}/{tied_d['d_ret_items']})",
        ),
        (
            "tied_alpha",
            "T2 CountBench-491",
            f"{dec_ep['t2']['correct']}/{dec_ep['t2']['items']} "
            f"({_pct(float(dec_ep['t2']['top1']))}%)",
            f"{tied_ep['t2']['correct']}/{tied_ep['t2']['items']} "
            f"({_pct(float(tied_ep['t2']['top1']))}%; vs casp-r1 p = "
            f"{_p(float(tied_pt['t2_mcnemar_vs_casp_r1']['p_value']))})",
        ),
        (
            "tied_alpha",
            "T4 sealed TallyQA-VG",
            f"{dec_ep['t4']['correct']}/{dec_ep['t4']['items']} "
            f"({_pct(float(dec_ep['t4']['top1']))}%)",
            f"{tied_ep['t4']['correct']}/{tied_ep['t4']['items']} "
            f"({_pct(float(tied_ep['t4']['top1']))}%; vs casp-r1 p = "
            f"{_p(float(tied_pt['t4_mcnemar_vs_casp_r1']['p_value']))})",
        ),
        (
            "tied_alpha",
            "T1 coco-fresh rho_wc",
            _f4(float(dec_ep["t1_rho_wc"])),
            _f4(float(tied_ep["t1_rho_wc"])),
        ),
        (
            "tied_alpha",
            "T3 pixmo-points rho_wc",
            _f4(float(dec_ep["t3_rho_wc"])),
            _f4(float(tied_ep["t3_rho_wc"])),
        ),
        (
            "tied_alpha",
            "T3 held-out 5-cat rho_wc",
            _f4(float(dec_ep["t3_5cat_rho_wc"])),
            _f4(float(tied_ep["t3_5cat_rho_wc"])),
        ),
        (
            "tied_alpha",
            "ImageNet-1k 10k top-1 (%)",
            _f2(float(dec_ep["imagenet_10k"]["top1"])),
            _f2(float(tied_ep["imagenet_10k"]["top1"])),
        ),
        (
            "tied_alpha",
            "Flickr30k 1k T2I R@1 (%)",
            _f2(float(dec_ep["flickr_1k"]["r1"])),
            _f2(float(tied_ep["flickr_1k"]["r1"])),
        ),
    ]
    return Table(
        "t15b_phase7_merged_parity_and_tied_alpha",
        "T15b. Phase 7 diagnostic: merged-weight parity and tied-alpha control",
        ("section", "metric", "merged_or_decoupled", "base_or_tied"),
        tuple(rows),
        (
            "Source: results/phase7-diagnostics/merged-parity.json and "
            "results/phase7-diagnostics/tied-alpha-control.json.",
            f"Latency protocol: {int(lat['iters'])} timed iterations after "
            f"{int(lat['warmup'])} warmup iterations on "
            f"{mp_meta['base_name']} ({mp_meta['run_name']} step "
            f"{int(mp_meta['checkpoint_step'])}).",
            f"Tied-alpha control compares decoupled (0.90, 1.00) against tied "
            f"(0.90, 0.90) on {dec_m['run_name']} step "
            f"{int(dec_m['checkpoint_step'])}; locked Dev Suite reference "
            f"verified: decoupled = {_yes(dec['locked_ref_verified'])}, "
            f"tied = {_yes(tied['locked_ref_verified'])}.",
            "The Dev Suite rows use the parametrized (live LoRA) model on "
            "which the WiSE-FT point was locked; the merged model gives "
            f"D_nat {dec_dm['d_nat_correct']}/{dec_dm['d_nat_items']} "
            f"(decoupled) vs {tied_dm['d_nat_correct']}/"
            f"{tied_dm['d_nat_items']} (tied), D_b rho_wc "
            f"{_f4(float(dec_dm['d_b_rho']))} vs "
            f"{_f4(float(tied_dm['d_b_rho']))}, D_ret R@1 "
            f"{_f2(float(dec_dm['d_ret_r1']))} vs "
            f"{_f2(float(tied_dm['d_ret_r1']))}; the endpoint rows below "
            "the Dev rows are merged-model scores.",
        ),
    )


def _t15c_matched_probes(probes_doc: Mapping[str, Any]) -> Table:
    rows: list[tuple[str, ...]] = []
    null_entries: list[str] = []
    exploratory_labels: list[str] = []
    for split_key in ("phase5_split_19k", "phase6_pool_111k"):
        split = probes_doc[split_key]
        fit_cells = f"{int(split['n_fit_cells']):,}"
        fit_images = f"{int(split['n_fit_images']):,}"
        for probe_key, label in (
            ("h_lin", "H_lin"),
            ("h_mid", "H_mid"),
            ("h_nl", "H_nl"),
        ):
            rec = split.get(probe_key)
            if rec is None:
                null_entries.append(f"{split_key} {label}")
                rows.append(
                    (
                        split_key,
                        fit_cells,
                        fit_images,
                        label,
                        "not run",
                        "-",
                        "-",
                        "-",
                        "-",
                    )
                )
                continue
            is_exp = bool(rec.get("exploratory", False))
            if is_exp and label not in exploratory_labels:
                exploratory_labels.append(label)
            ev = rec["eval"]
            rows.append(
                (
                    split_key,
                    fit_cells,
                    fit_images,
                    label,
                    "exploratory" if is_exp else "pre-registered",
                    _f4(float(rec["d_a_rho_wc"])),
                    _f4(float(ev["T1"]["rho_wc"])),
                    _f4(float(ev["T3"]["rho_wc"])),
                    _f4(float(ev["T3_5cat"]["rho_wc"])),
                )
            )
    notes = [
        f"Source: results/phase7-diagnostics/matched-probes-gopt.json "
        f"(base: {probes_doc['base_name']}).",
    ]
    if exploratory_labels:
        notes.append(
            f"Exploratory probes marked `exploratory: true` in JSON: "
            f"{', '.join(exploratory_labels)}."
        )
    if null_entries:
        notes.append(
            f"Entries reported as null in JSON (shown as '-'): "
            f"{', '.join(null_entries)}."
        )
    return Table(
        "t15c_phase7_matched_probes",
        "T15c. Phase 7 diagnostic: matched-data probes on frozen "
        f"{probes_doc['base_name']}",
        (
            "split",
            "fit_cells",
            "fit_images",
            "probe",
            "status",
            "d_a_rho_wc",
            "t1_rho_wc",
            "t3_rho_wc",
            "t3_5cat_rho_wc",
        ),
        tuple(rows),
        tuple(notes),
    )


def _t15d_fixed_axis_and_t4_overlap(
    bridge: Mapping[str, Any], overlap: Mapping[str, Any]
) -> Table:
    before_sets = bridge["frozen_siglip2_gopt_384"]["sets"]
    after_sets = bridge["merged_casp_r1"]["sets"]
    rows: list[tuple[str, ...]] = []
    null_a12_sets: list[str] = []
    for bench in ("coco-fresh", "pixmo-points"):
        b_rec = before_sets[bench]
        a_rec = after_sets[bench]
        rows.append(
            (
                "fixed_axis_bridge",
                bench,
                "rho_wc(w)",
                _fmt_boot(b_rec["rho_wc_w"]),
                _fmt_boot(a_rec["rho_wc_w"]),
            )
        )
        b_a12 = _fmt_boot(b_rec.get("a12_w"))
        a_a12 = _fmt_boot(a_rec.get("a12_w"))
        if b_a12 == "-" or a_a12 == "-":
            null_a12_sets.append(bench)
        rows.append(("fixed_axis_bridge", bench, "A_12(w)", b_a12, a_a12))
    t4_n = int(overlap["t4_count"])
    for bench, rec in sorted(overlap["by_benchmark"].items()):
        rows.append(
            (
                "t4_phase3_overlap",
                str(bench),
                f"dhash overlap (ref {int(rec['reference_count']):,})",
                f"{int(rec['exact_d0'])}/{t4_n} "
                f"({_pct(float(rec['exact_fraction']))}%)",
                f"{int(rec['near_le_max'])}/{t4_n} "
                f"({_pct(float(rec['near_fraction']))}%)",
            )
        )
    rows.append(
        (
            "t4_phase3_overlap",
            "any_benchmark",
            "dhash overlap (union)",
            f"{int(overlap['any_benchmark_exact_d0'])}/{t4_n} "
            f"({_pct(float(overlap['any_benchmark_exact_fraction']))}%)",
            f"{int(overlap['any_benchmark_near_le_max'])}/{t4_n} "
            f"({_pct(float(overlap['any_benchmark_near_fraction']))}%)",
        )
    )
    notes = [
        "Source: results/phase7-diagnostics/fixed-axis-bridge.json and "
        "results/phase7-diagnostics/t4-phase3-overlap.json.",
        "Fixed-axis bridge compares frozen_siglip2_gopt_384 (before) against "
        "merged_casp_r1 (after) with 95% bootstrap intervals; null A_12(w) "
        f"entries shown as '-' ({', '.join(null_a12_sets) or 'none'}).",
        f"T4 Phase 3 overlap reports aggregate 64-bit dhash counts over "
        f"{t4_n} sealed T4 hashes: exact is Hamming distance d = 0, near is "
        f"d <= {int(overlap['max_distance'])} (no per-item data).",
    ]
    return Table(
        "t15d_phase7_fixed_axis_and_t4_overlap",
        "T15d. Phase 7 diagnostic: fixed-axis bridge and T4 Phase 3 overlap",
        (
            "diagnostic",
            "benchmark",
            "metric",
            "before_or_exact",
            "after_or_near",
        ),
        tuple(rows),
        tuple(notes),
    )


def t15_phase7_diagnostics(results: Results) -> list[Table]:
    """Builds T15a to T15d for Phase 7 diagnostics.

    Args:
        results: The tracked result reader.

    Returns:
        Parameter accounting, merged-weight parity and tied-alpha control,
        matched probes, and fixed-axis bridge plus T4 overlap tables.
    """
    return [
        _t15a_param_accounting(
            results.json("results/phase7-diagnostics/param-accounting.json")
        ),
        _t15b_merged_parity_and_tied_alpha(
            results.json("results/phase7-diagnostics/merged-parity.json"),
            results.json("results/phase7-diagnostics/tied-alpha-control.json"),
        ),
        _t15c_matched_probes(
            results.json("results/phase7-diagnostics/matched-probes-gopt.json")
        ),
        _t15d_fixed_axis_and_t4_overlap(
            results.json("results/phase7-diagnostics/fixed-axis-bridge.json"),
            results.json("results/phase7-diagnostics/t4-phase3-overlap.json"),
        ),
    ]


_STAGE7C = "results/phase7-stage7c"
_STAGE7C_ADDED_ENCODER = "qwen3-vl-embedding-2b"
_STAGE7C_WORDINGS = (
    "readout",
    "shows",
    "image_of",
    "i_count",
    "number_is",
    "exactly",
    "digits",
)


def _in_model_order(by_model: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Orders the base, `casp-r1` and the arms; the files sort by name."""
    order = (
        "siglip2-gopt-384",
        "casp-r1",
        *(arm.run_name for arm in STAGE7C_ARMS),
    )
    return sorted(by_model.items(), key=lambda pair: order.index(pair[0]))


def _t16a_arms(results: Results) -> Table:
    rows = [
        _phase7_arm_row(
            results.json(f"results/phase7-casp/{arm.run_name}/eval_merged.json")
        )
        for arm in STAGE7C_ARMS
    ]
    return Table(
        "t16a_stage7c_arms",
        "T16a. Phase 7 Stage 7C (post hoc): LoRA recipes, three seeds each",
        _PHASE7_ARM_COLUMNS,
        tuple(rows),
        (
            "Source: results/phase7-casp/<arm>/eval_merged.json.",
            "p7c-std-lora-seed<N>: standard LoRA with the 9-way count loss. "
            "p7c-single-neg-seed<N>: the same recipe with a loss that "
            "contrasts one wrong number. Seeds 1 to 3 are new; the replay "
            "order follows the seed. The full ImageNet-1k validation set ran "
            "on standard-LoRA seed 1 only.",
        ),
    )


def _t16b_controls(models: Mapping[str, Any]) -> Table:
    rows = []
    for name, model in _in_model_order(models):
        t2, pixmo = model["t2"], model["pixmo_count"]
        blind2, blind4 = model["image_blind"]["T2"], model["image_blind"]["T4"]
        t1, t3 = model["ranking"]["T1"], model["ranking"]["T3"]
        pixmo_items = int(pixmo["items"])
        primary = str(pixmo["primary_wording"])

        def cell(record: Mapping[str, Any], key: str) -> str:
            return str(record[key]) if key in record else "-"

        rows.append(
            (
                name,
                f"{t2['correct']}/{t2['items']}",
                str(t2["with_offsets"]),
                cell(t2, "vision_only"),
                cell(t2, "text_only"),
                cell(t2, "step200"),
                str(blind2["mean_image_correct"]),
                f"{float(blind2['shuffle_mean_correct']):.1f}",
                f"{blind4['seen_correct']}/{blind4['items']}",
                str(blind4["mean_image_correct"]),
                f"{float(blind4['shuffle_mean_correct']):.1f}",
                f"{pixmo['correct'][primary]}/{pixmo_items}",
                _pct(int(pixmo["correct"][primary]) / pixmo_items),
                cell(pixmo, "vision_only"),
                cell(pixmo, "text_only"),
                cell(pixmo, "step200"),
                _f4(float(t1["exact_acc"])),
                _f4(float(t1["count_aware_mrr"])),
                _f4(float(t3["exact_acc"])),
                _f4(float(t3["count_aware_mrr"])),
            )
        )
    blind = next(iter(models.values()))["image_blind"]
    return Table(
        "t16b_stage7c_controls",
        "T16b. Phase 7 Stage 7C (post hoc): controls of the counting gain",
        (
            "model",
            "t2_correct",
            "t2_with_offsets",
            "t2_vision_only",
            "t2_text_only",
            "t2_step200",
            "t2_mean_image",
            "t2_shuffled_mean",
            "t4_correct",
            "t4_mean_image",
            "t4_shuffled_mean",
            "pixmo_correct",
            "pixmo_top1_pct",
            "pixmo_vision_only",
            "pixmo_text_only",
            "pixmo_step200",
            "t1_exact_acc",
            "t1_count_aware_mrr",
            "t3_exact_acc",
            "t3_count_aware_mrr",
        ),
        tuple(rows),
        (
            f"Source: {_STAGE7C}/controls.json.",
            "with_offsets adds one offset per number, fitted on the natural "
            "Dev items of the same model. vision_only and text_only merge "
            "the adapter into one tower. mean_image replaces every image by "
            "the average image embedding, shuffled gives each item the image "
            "of another one. An image-blind score shows a text prior from "
            f"{blind['T2']['threshold']}/{blind['T2']['items']} on T2 and "
            f"{blind['T4']['threshold']}/{blind['T4']['items']} on T4.",
            "PixMo-Count uses the first unseen wording and leaves out the "
            "images near a training or Dev image "
            f"({_STAGE7C}/pixmo-overlap.json).",
        ),
    )


def _t16c_wordings(models: Mapping[str, Any]) -> Table:
    rows = []
    for name, model in _in_model_order(models):
        pixmo = model["pixmo_count"]
        for wording in _STAGE7C_WORDINGS:
            cells = [name, wording]
            for set_name in ("T1", "T3"):
                ranking = model["ranking"][set_name]
                cells.append(_f4(float(ranking["rho_wc"][wording])))
                cells.append(_fmt_boot(ranking["gain_over_base"].get(wording)))
            cells.append(f"{pixmo['correct'][wording]}/{pixmo['items']}")
            rows.append(tuple(cells))
    return Table(
        "t16c_stage7c_wordings",
        "T16c. Phase 7 Stage 7C (post hoc): results under other wordings",
        (
            "model",
            "wording",
            "t1_rho_wc",
            "t1_gain_over_base",
            "t3_rho_wc",
            "t3_gain_over_base",
            "pixmo_correct",
        ),
        tuple(rows),
        (
            f"Source: {_STAGE7C}/controls.json. Gains carry the paired 95% "
            "image-bootstrap interval.",
            "readout is the registered wording and a training wording; "
            "digits is the same wording with digits; no training batch uses "
            "the other five.",
        ),
    )


def _seed_gain(rule: Mapping[str, Any]) -> str:
    low, high = rule["ci95_items"]
    mean = rule.get("mean_gain_items", rule.get("mean_difference_items"))
    return f"{float(mean):+.1f} [{float(low):+.1f}, {float(high):+.1f}]"


def _t16d_decisions(decision: Mapping[str, Any]) -> Table:
    gain, outside = decision["primary_gain"], decision["outside_set"]
    calibration = decision["calibration"]
    rows = [
        (
            "primary: T2 gain of standard LoRA over the base",
            f"{_seed_gain(gain)} items; caps held: "
            + ", ".join(f"{k} {_yes(v)}" for k, v in gain["caps"].items()),
            str(gain["verdict"]),
        )
    ]
    for name, entry in decision["recipes"].items():
        low, high = entry["ci90_items"]
        rows.append(
            (
                f"secondary: {name.replace('_', ' ')} on T2",
                f"{_seed_gain(entry)} items; 90% interval "
                f"[{float(low):+.1f}, {float(high):+.1f}]; Holm p = "
                f"{_p(float(entry['p_holm']))}",
                str(entry["verdict"]),
            )
        )
    share = calibration["share_explained"]
    rows += [
        (
            "number offsets on the base",
            f"T2 = {calibration['base_offset_t2']} against a mean of "
            f"{float(calibration['recipe_mean_t2']):.1f}; share of the gain = "
            + ("-" if share is None else f"{_pct(float(share))}%"),
            str(calibration["verdict"]),
        ),
        (
            "PixMo-Count gain of standard LoRA over the base",
            f"{_seed_gain(outside)} items",
            str(outside["verdict"]),
        ),
    ]
    for name, entry in _in_model_order(decision["t4_headline"]):
        rows.append(
            (
                f"T4 text prior: {name}",
                f"gain {entry['gain_items']:+d} items; with the mean image "
                f"{entry['blind_gain_items']:+d}",
                str(entry["verdict"]),
            )
        )
    rows.append(
        (
            "T4 text prior: standard LoRA, all seeds",
            "-",
            str(decision["t4_headline_std_lora"]),
        )
    )
    for name, sets in _in_model_order(decision["wordings"]):
        for set_name, entry in sets.items():
            failing = ", ".join(entry["failing"]) or "none"
            rows.append(
                (
                    f"{set_name} under unseen wordings: {name}",
                    f"failing: {failing}; digits: {entry['digits_verdict']}",
                    str(entry["verdict"]),
                )
            )
    for set_name, verdict in decision["wordings_std_lora"].items():
        rows.append(
            (
                f"{set_name} under unseen wordings: standard LoRA, all seeds",
                "-",
                str(verdict),
            )
        )
    return Table(
        "t16d_stage7c_decisions",
        "T16d. Phase 7 Stage 7C (post hoc): committed rules and verdicts",
        ("rule", "result", "verdict"),
        tuple(rows),
        (
            f"Source: {_STAGE7C}/decision.json. The rules were committed as "
            f"{decision['rules_commit']} before the first run. Intervals are "
            "95% over training seeds unless stated.",
        ),
    )


def t16_phase7_stage7c(results: Results) -> list[Table]:
    """Builds T16a to T16e for the post hoc Stage 7C controls.

    Args:
        results: The tracked result reader.

    Returns:
        The six arms, the controls, the wordings, the decisions, and the
        audit of the encoder added after Stage 7A.
    """
    models = results.json(f"{_STAGE7C}/controls.json")["models"]
    added = results.json(f"results/phase7-audit/{_STAGE7C_ADDED_ENCODER}.json")
    return [
        _t16a_arms(results),
        _t16b_controls(models),
        _t16c_wordings(models),
        _t16d_decisions(results.json(f"{_STAGE7C}/decision.json")),
        Table(
            "t16e_stage7c_added_encoder",
            "T16e. Phase 7 Stage 7C (post hoc): audit of an added encoder",
            _PHASE7_AUDIT_COLUMNS,
            (_phase7_audit_row(added),),
            (
                f"Source: results/phase7-audit/{_STAGE7C_ADDED_ENCODER}.json. "
                "The encoder is not part of the Stage 7A summary (T13).",
            ),
        ),
    ]


_STAGE7E = "results/phase7-stage7e"


def _stage7e_caps_cell(ev: Mapping[str, Any]) -> str:
    rg50 = ev.get("retention_guards")
    rg10 = ev.get("retention_guards_10k")
    checks: list[bool] = []
    if isinstance(rg10, Mapping) and "passes_10k_and_flickr" in rg10:
        checks.append(bool(rg10["passes_10k_and_flickr"]))
    if isinstance(rg50, Mapping) and "passes_both_guards" in rg50:
        checks.append(bool(rg50["passes_both_guards"]))
    if not checks:
        return "-"
    return _yes(all(checks))


def _t17a_stage7e_arms(results: Results) -> Table:
    rows: list[tuple[str, ...]] = []
    for base_name in STAGE7E_BASES:
        base_path = f"{_STAGE7E}/base/{base_name}.json"
        if base_path in results.tracked:
            rec = results.json(base_path)
            sc = rec["scores"]
            in50 = sc.get("imagenet_50k")
            rows.append(
                (
                    base_name,
                    base_name,
                    "frozen_base",
                    "-",
                    "-",
                    "-",
                    "-",
                    f"{sc['t2']['correct']}/{sc['t2']['items']}",
                    _pct(float(sc["t2"]["top1"])),
                    "ref",
                    f"{sc['t4']['correct']}/{sc['t4']['items']}",
                    _f4(float(sc["t1_rho_wc"])),
                    _f4(float(sc["t3_rho_wc"])),
                    _f4(float(sc["t3_5cat_rho_wc"])),
                    _f2(float(sc["imagenet_10k"]["top1"])),
                    "-" if in50 is None else _f3(float(in50["top1"])),
                    _f2(float(sc["flickr_1k"]["r1"])),
                    "ref",
                )
            )
        for arm in STAGE7E_ARMS:
            if arm.base_name != base_name:
                continue
            ev_path = f"{_STAGE7E}/arms/{arm.run_name}/eval_merged.json"
            if ev_path not in results.tracked:
                continue
            ev = results.json(ev_path)
            cfg, meta, sc = ev["arm"], ev["meta"], ev["scores"]
            paired = sc.get("paired_tests", {})
            mc = paired.get("t2_mcnemar_vs_base_phase5a") or paired.get(
                "t2_mcnemar_vs_base"
            )
            in50 = sc.get("imagenet_50k")
            rows.append(
                (
                    str(meta["run_name"]),
                    str(meta["base_name"]),
                    str(cfg["arm_family"]),
                    str(int(cfg["seed"])),
                    str(int(meta["checkpoint_step"])),
                    _f2(float(meta["alpha_vis"])),
                    _f2(float(meta["alpha_text"])),
                    f"{sc['t2']['correct']}/{sc['t2']['items']}",
                    _pct(float(sc["t2"]["top1"])),
                    "-" if mc is None else _p(float(mc["p_value"])),
                    f"{sc['t4']['correct']}/{sc['t4']['items']}",
                    _f4(float(sc["t1_rho_wc"])),
                    _f4(float(sc["t3_rho_wc"])),
                    _f4(float(sc["t3_5cat_rho_wc"])),
                    _f2(float(sc["imagenet_10k"]["top1"])),
                    "-" if in50 is None else _f3(float(in50["top1"])),
                    _f2(float(sc["flickr_1k"]["r1"])),
                    _stage7e_caps_cell(ev),
                )
            )
    return Table(
        "t17a_stage7e_arms",
        "T17a. Phase 7 Stage 7E (post hoc): CLIP ViT-L/14 transfer and "
        "ablations",
        (
            "model",
            "base",
            "family",
            "seed",
            "ckpt_step",
            "alpha_vis",
            "alpha_text",
            "t2_correct",
            "t2_pct",
            "t2_vs_base_p",
            "t4_correct",
            "t1_rho_wc",
            "t3_rho_wc",
            "t3_5cat_rho_wc",
            "in1k_10k_pct",
            "in1k_50k_pct",
            "flickr_r1_pct",
            "caps_held",
        ),
        tuple(rows),
        (
            f"Source: {_STAGE7E}/base/<base>.json and "
            f"{_STAGE7E}/arms/<arm>/eval_merged.json (merged weights).",
            "Families: core (balanced counts + CC3M InfoNCE replay), nat "
            "(natural count frequencies + replay), norep (balanced counts "
            "without replay). Full 50k ImageNet-1k runs on frozen bases and "
            "seed 1 of core and norep.",
        ),
    )


def _t17b_stage7e_controls(models: Mapping[str, Any]) -> Table:
    rows: list[tuple[str, ...]] = []
    ordered = [m for m in STAGE7E_MODELS if m in models]
    for name in ordered:
        model = models[name]
        t2, pixmo = model["t2"], model["pixmo_count"]
        pm = pixmo["primary_metrics"]
        primary = str(pixmo["primary_wording"])
        blind2 = model["image_blind"]["T2"]
        blind4 = model["image_blind"]["T4"]
        ranking = model.get("ranking", {})
        t1 = ranking.get("T1")
        t3 = ranking.get("T3")

        def cell(rec: Mapping[str, Any], key: str) -> str:
            return str(rec[key]) if key in rec else "-"

        rows.append(
            (
                name,
                str(model["base_name"]),
                f"{t2['correct']}/{t2['items']}",
                _f3(float(t2["mae"])),
                _pct(float(t2["within_1"])),
                str(t2["with_dev_offsets"]),
                str(t2["with_cv_offsets"]),
                cell(t2, "vision_only"),
                cell(t2, "text_only"),
                cell(t2, "step200"),
                cell(t2, "step400"),
                str(blind2["mean_image_correct"]),
                f"{pixmo['correct'][primary]}/{pixmo['items']}",
                _pct(float(pm["top1"])),
                _f3(float(pm["mae"])),
                _pct(float(pm["within_1"])),
                str(pixmo["with_dev_offsets"]),
                str(pixmo["with_cv_offsets"]),
                cell(pixmo, "vision_only"),
                cell(pixmo, "text_only"),
                cell(pixmo, "step200"),
                cell(pixmo, "step400"),
                f"{blind4['seen_correct']}/{blind4['items']}",
                str(blind4["mean_image_correct"]),
                "-" if t1 is None else _f4(float(t1["exact_acc"])),
                "-" if t1 is None else _f4(float(t1["count_aware_mrr"])),
                "-" if t3 is None else _f4(float(t3["exact_acc"])),
                "-" if t3 is None else _f4(float(t3["count_aware_mrr"])),
            )
        )
    return Table(
        "t17b_stage7e_controls",
        "T17b. Phase 7 Stage 7E (post hoc): controls, MAE, within-1, and "
        "CV offsets",
        (
            "model",
            "base",
            "t2_correct",
            "t2_mae",
            "t2_within1_pct",
            "t2_dev_offsets",
            "t2_cv_offsets",
            "t2_vision_only",
            "t2_text_only",
            "t2_step200",
            "t2_step400",
            "t2_mean_image",
            "pixmo_correct",
            "pixmo_pct",
            "pixmo_mae",
            "pixmo_within1_pct",
            "pixmo_dev_offsets",
            "pixmo_cv_offsets",
            "pixmo_vision_only",
            "pixmo_text_only",
            "pixmo_step200",
            "pixmo_step400",
            "t4_correct",
            "t4_mean_image",
            "t1_exact_acc",
            "t1_mrr",
            "t3_exact_acc",
            "t3_mrr",
        ),
        tuple(rows),
        (
            f"Source: {_STAGE7E}/controls.json.",
            "dev_offsets fits nine per-number offsets on D_nat; cv_offsets "
            "fits 10-fold stratified out-of-fold offsets directly on each "
            "benchmark. step200 and step400 are unscaled checkpoints.",
        ),
    )


def _t17c_stage7e_sampling(results: Results) -> Table:
    nat_records: dict[str, Mapping[str, Any]] = {}
    fallback_records: dict[str, Mapping[str, Any]] = {}
    for arm in STAGE7E_ARMS:
        path = f"{_STAGE7E}/arms/{arm.run_name}/sampling.json"
        if path not in results.tracked:
            continue
        rec = results.json(path)
        if arm.arm_family == "nat":
            nat_records[arm.run_name] = rec
        else:
            fallback_records[arm.run_name] = rec
    chosen = nat_records or fallback_records
    if not chosen:
        return Table(
            "t17c_stage7e_sampling",
            "T17c. Phase 7 Stage 7E (post hoc): counts in training batches",
            ("count",),
            (),
            (f"No {_STAGE7E}/arms/<arm>/sampling.json files tracked yet.",),
        )
    first = next(iter(chosen.values()))
    sources = tuple(sorted(first["pool_items"]))
    counts = tuple(sorted(first["slots_total"], key=int))
    rows = tuple(
        (
            count,
            *(str(first["pool_items"][src][count]) for src in sources),
            *(
                _pct(int(rec["slots_total"][count]) / int(rec["slots"]))
                for rec in chosen.values()
            ),
        )
        for count in counts
    )
    return Table(
        "t17c_stage7e_sampling",
        "T17c. Phase 7 Stage 7E (post hoc): counts in training batches",
        (
            "count",
            *(f"pool_{src}" for src in sources),
            *(f"drawn_pct_{name}" for name in chosen),
        ),
        rows,
        (
            f"Source: {_STAGE7E}/arms/<arm>/sampling.json. Each balanced arm "
            f"draws every count N = 2 to 10 at {_pct(1 / 9)}% "
            f"({int(first['slots'])} total count slots over "
            f"{int(first['steps'])} steps).",
        ),
    )


def _fmt_7e_compare(entry: Mapping[str, Any]) -> str:
    low90, high90 = entry["ci90_items"]
    return (
        f"{_seed_gain(entry)} items; 90% [{float(low90):+.1f}, "
        f"{float(high90):+.1f}]; Holm p = {_p(float(entry['p_holm']))}"
    )


def _fmt_7e_retention(entry: Mapping[str, Any]) -> str:
    low, high = entry["ci95_pp"]
    return (
        f"{float(entry['mean_difference_pp']):+.2f} pp "
        f"[{float(low):+.2f}, {float(high):+.2f}]; "
        f"Holm p = {_p(float(entry['p_holm']))}"
    )


def _append_backbone_decision_rows(
    rows: list[tuple[str, str, str]],
    label: str,
    group: Mapping[str, Any] | None,
) -> None:
    if group is None:
        rows.append((f"{label}: core transfer and controls", "-", "not tested"))
        return
    tg = group["transfer_gain"]
    caps_str = ", ".join(f"{k} {_yes(v)}" for k, v in tg["caps"].items())
    rows.append(
        (
            f"{label}: primary T2 gain over frozen base",
            f"{_seed_gain(tg)} items (mean {float(tg['mean_t2_correct']):.1f} "
            f"vs {tg['base_t2_correct']}); caps: {caps_str}",
            str(tg["verdict"]),
        )
    )
    comp = tg.get("vs_comparator")
    if isinstance(comp, Mapping):
        c_low, c_high = comp["ci95_items"]
        comp_verdict = (
            "beats_comparator" if comp["beats_comparator"] else "not_above"
        )
        rows.append(
            (
                f"{label}: margin over VisMin ViT-L/14 "
                f"({comp['comparator_t2_correct']})",
                f"{float(comp['mean_margin_items']):+.1f} "
                f"[{float(c_low):+.1f}, {float(c_high):+.1f}] items",
                comp_verdict,
            )
        )
    for key, cal_lbl in (
        ("calibration_dev_offsets", "Dev number offsets on frozen base"),
        ("calibration_cv_offsets", "10-fold CV offsets on frozen base"),
    ):
        cal = group[key]
        share = cal["share_explained"]
        rows.append(
            (
                f"{label}: {cal_lbl}",
                f"base+offsets = {cal['base_offset_t2']} vs mean "
                f"{float(cal['recipe_mean_t2']):.1f}; share = "
                + ("-" if share is None else f"{_pct(float(share))}%"),
                str(cal["verdict"]),
            )
        )
    out_set = group["outside_set"]
    rows.append(
        (
            f"{label}: PixMo-Count gain over frozen base",
            f"{_seed_gain(out_set)} items",
            str(out_set["verdict"]),
        )
    )
    rows.append(
        (
            f"{label}: T4 image-blind headline rule (all seeds)",
            "-",
            str(group["t4_headline_shared"]),
        )
    )
    for set_name, verdict in sorted(group["wordings_shared"].items()):
        rows.append(
            (
                f"{label}: {set_name} unseen wordings (all seeds)",
                "-",
                str(verdict),
            )
        )


def _t17d_stage7e_decisions(decision: Mapping[str, Any]) -> Table:
    rows: list[tuple[str, str, str]] = []
    gate = decision.get("seed1_gate")
    if gate is None:
        rows.append(("seed-1 stop gate on l14-openai", "-", "not tested"))
    else:
        caps_str = ", ".join(f"{k} {_yes(v)}" for k, v in gate["caps"].items())
        rows.append(
            (
                "seed-1 stop gate on l14-openai",
                f"T2 = {gate['seed1_t2_correct']} vs base "
                f"{gate['base_t2_correct']} (threshold > "
                f"{gate['min_t2_exclusive']}); caps: {caps_str}",
                str(gate["advice"]),
            )
        )

    _append_backbone_decision_rows(rows, "l14-openai", decision["l14_openai"])

    bal = decision["l14_openai_balance"]
    if bal is None:
        rows.append(("l14-openai balance ablation", "-", "not tested"))
    else:
        for key, lbl in (
            ("t2_raw", "co-primary T2 raw (core minus nat)"),
            ("t2_with_cv_offsets", "co-primary T2 10-fold CV offsets"),
        ):
            entry = bal["co_primary"][key]
            rows.append(
                (
                    f"balance: {lbl}",
                    _fmt_7e_compare(entry),
                    str(entry["verdict"]),
                )
            )
        for key, lbl in (
            ("t2_with_dev_offsets", "secondary T2 Dev offsets"),
            ("pixmo_raw", "secondary PixMo-Count raw"),
            ("pixmo_with_cv_offsets", "secondary PixMo-Count 10-fold CV"),
        ):
            entry = bal["secondary"][key]
            rows.append(
                (
                    f"balance: {lbl}",
                    _fmt_7e_compare(entry),
                    str(entry["verdict"]),
                )
            )
        share = bal["share_of_t2_gain"]
        caps_str = ", ".join(
            f"{k} {_yes(v)}" for k, v in bal["natural_caps"].items()
        )
        rows.append(
            (
                "balance: overall verdict",
                "share of T2 gain = "
                + ("-" if share is None else f"{_pct(float(share))}%")
                + f"; natural caps: {caps_str}",
                str(bal["verdict"]),
            )
        )

    rep = decision["l14_openai_replay"]
    if rep is None:
        rows.append(("l14-openai replay ablation", "-", "not tested"))
    else:
        for key, lbl in (
            ("in10k", "retention IN-1k 10k (core minus norep)"),
            ("flickr", "retention Flickr30k 1k (core minus norep)"),
        ):
            entry = rep["retention"][key]
            rows.append(
                (
                    f"replay: {lbl}",
                    _fmt_7e_retention(entry),
                    str(entry["verdict"]),
                )
            )
        for key, lbl in (
            ("t2_raw", "counting T2 raw (core minus norep)"),
            ("pixmo_raw", "counting PixMo-Count raw (core minus norep)"),
        ):
            entry = rep["counting"][key]
            rows.append(
                (
                    f"replay: {lbl}",
                    _fmt_7e_compare(entry),
                    str(entry["verdict"]),
                )
            )
        core_caps = ", ".join(
            f"{k} {_yes(v)}" for k, v in rep["core_caps"].items()
        )
        norep_caps = ", ".join(
            f"{k} {_yes(v)}" for k, v in rep["norep_caps"].items()
        )
        rows.append(
            (
                "replay: overall verdict",
                f"core caps: {core_caps}; norep caps: {norep_caps}",
                str(rep["verdict"]),
            )
        )

    _append_backbone_decision_rows(rows, "dfn-l14-dfn2b", decision["dfn_l14"])
    return Table(
        "t17d_stage7e_decisions",
        "T17d. Phase 7 Stage 7E (post hoc): pre-launch rules and verdicts",
        ("rule", "result", "verdict"),
        tuple(rows),
        (
            f"Source: {_STAGE7E}/decision.json. Pre-launch rules commit: "
            f"{decision['rules_commit']}. Intervals are 95% over training "
            "seeds unless stated.",
        ),
    )


def t17_phase7_stage7e(results: Results) -> list[Table]:
    """Builds T17a to T17d for the post hoc Stage 7E CLIP ViT-L/14 study.

    Works with seed-1-only, `l14-openai`-only, or full 12-arm tracked
    artifacts. Not wired into `build_tables` until Stage 7E results are
    tracked under `results/phase7-stage7e/`.

    Args:
        results: The tracked result reader.

    Returns:
        The Stage 7E arms, controls, batch sampling, and decision tables.
    """
    models = results.json(f"{_STAGE7E}/controls.json")["models"]
    decision = results.json(f"{_STAGE7E}/decision.json")
    return [
        _t17a_stage7e_arms(results),
        _t17b_stage7e_controls(models),
        _t17c_stage7e_sampling(results),
        _t17d_stage7e_decisions(decision),
    ]


def build_tables(root: pathlib.Path) -> list[Table]:
    """Builds every paper table from the tracked result files.

    Args:
        root: The repository root.

    Returns:
        T1 to T16 (with their sub-tables) and the derived secondary labels.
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
        t13_phase7_audit(results),
        t14_phase7_casp_arms(results),
        *t15_phase7_diagnostics(results),
        *t16_phase7_stage7c(results),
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
