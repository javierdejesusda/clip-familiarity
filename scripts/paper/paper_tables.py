"""Paper tables T1 to T8 and the derived secondary labels.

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
import io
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


def _f3(value: float) -> str:
    return f"{value:.3f}"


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


def build_tables(root: pathlib.Path) -> list[Table]:
    """Builds every paper table from the tracked result files.

    Args:
        root: The repository root.

    Returns:
        T1 to T8 (with their sub-tables) and the derived secondary labels.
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
