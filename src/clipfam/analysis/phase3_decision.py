"""The pre-registered Phase 3 decision rule and its constants.

Section 7 of the Phase 3 design, applied to per-checkpoint statistics that
other modules compute. Every constant of that section lives here and nowhere
else; other modules take them as required keyword arguments. Undefined
values fail every comparison, and a checkpoint without a result counts as
failing every condition with the thresholds unchanged.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from types import MappingProxyType

from clipfam import phase3_registry
from clipfam.analysis import countbench
from clipfam.analysis import crossmodel
from clipfam.analysis import gates

MIN_RHO = 0.30
STRONG_RHO = 0.50
NULL_SAMPLES = 1000
MIN_MODELS = 12
MIN_LINEAGES = 5
ALPHA = countbench.PRIMARY_ALPHA
KSHOT = 4
KSHOT_DRAWS = 100
BOOTSTRAP = 2000
LEVEL = 0.95
P_MAX = 0.05
MIN_CATEGORY = 20
MIN_DISTINCT = 3
DET_SCORE = 0.2
NMS_IOU = 0.5
OBJECTNESS = 0.3
INSTRUMENT_MIN_RHO = 0.50
HELD_OUT_TEXT_RHO = 0.50
SEED_RANGE_MAX = 0.05
CONSTANTS = (
    "MIN_RHO",
    "STRONG_RHO",
    "NULL_SAMPLES",
    "MIN_MODELS",
    "MIN_LINEAGES",
    "ALPHA",
    "KSHOT",
    "KSHOT_DRAWS",
    "BOOTSTRAP",
    "LEVEL",
    "P_MAX",
    "MIN_CATEGORY",
    "MIN_DISTINCT",
    "DET_SCORE",
    "NMS_IOU",
    "OBJECTNESS",
    "INSTRUMENT_MIN_RHO",
    "HELD_OUT_TEXT_RHO",
    "SEED_RANGE_MAX",
)
"""Every constant of section 7, in the order of the design."""
_SETTINGS = (
    "NULL_SAMPLES",
    "ALPHA",
    "KSHOT",
    "KSHOT_DRAWS",
    "BOOTSTRAP",
    "LEVEL",
    "MIN_CATEGORY",
    "MIN_DISTINCT",
    "DET_SCORE",
    "NMS_IOU",
    "OBJECTNESS",
)

DECISION_BENCHMARKS = ("pixmo-test", "tallyqa-simple")
RUNGS = ("R0", "R1", "R2", "R3")
NULL_BANDS = ("random", "permuted_text", "covariance_matched")
HALVES = ("w_AA", "w_BB")
SEEDS = (0, 1, 2)
REQUIRED_BASELINES = MappingProxyType(
    {
        "R0": ("B1", "B2"),
        "R1": ("B1", "B2"),
        "R2": ("B1", "B2", "B4"),
        "R3": ("B1", "B2"),
    }
)
GENERAL = "general"
CURATED_ONLY = "curated_only"
NOT_REPLICATED = "not_replicated"
REPAIR_VERDICTS = MappingProxyType(
    {
        "R0": "text_calibrated",
        "R1": "synthetic_calibrated",
        "R2": "pool_calibrated",
        "R3": "few_shot_calibrated",
    }
)
NO_REPAIR = "none"
CONTINUE = "continue"
HOLD = "hold"
KILL = "kill"
T4_PASS = "pass"
T4_FAIL = "fail"
T4_NOT_ASSESSABLE = "not_assessable"
T4_MISSING = "missing"


@dataclasses.dataclass(frozen=True)
class P1Result:
    """P1 statistics of one checkpoint on one decision benchmark.

    Attributes:
        rho_wc: within_category_rho(p, N, category) with the direction w.
        null_q95: 95th percentile of the absolute statistic per null band,
            keyed by NULL_BANDS.
        rho_wc_many: rho_wc of w on the items with N at least 2.
        plural_rho_wc: rho_wc of the plural direction on the same items.
        partial_lower: Lower bound of the 95 percent interval of the
            within-category partial Spearman.
    """

    rho_wc: float | None
    null_q95: Mapping[str, float | None]
    rho_wc_many: float | None
    plural_rho_wc: float | None
    partial_lower: float | None


@dataclasses.dataclass(frozen=True)
class P2Result:
    """P2 statistics of one checkpoint, benchmark and rung.

    Attributes:
        mae: MAE of axiscount_nt(rung) under the benchmark's own counts.
        mae_b2: MAE of B2 on the same items.
        perm_mae_q05: 5th percentile of the permuted-projection null MAE.
        mae_diff_upper: Upper bound of the paired 95 percent interval of
            MAE(F) minus MAE(baseline), keyed by baseline (B1, B2, B4).
        top1_diff_upper: Upper bound of the paired 95 percent interval of
            top1(F) minus top1(B2).
    """

    mae: float | None
    mae_b2: float | None
    perm_mae_q05: float | None
    mae_diff_upper: Mapping[str, float | None]
    top1_diff_upper: float | None


@dataclasses.dataclass(frozen=True)
class Ranking:
    """rho_wc of a split-half direction with its null bands.

    Attributes:
        rho_wc: within_category_rho of the direction.
        null_q95: 95th percentile of the absolute statistic per null band.
    """

    rho_wc: float | None
    null_q95: Mapping[str, float | None]


@dataclasses.dataclass(frozen=True)
class P3Result:
    """P3 statistics of one checkpoint.

    Attributes:
        halves: Ranking per split-half direction (HALVES) and decision
            benchmark.
        held_out_rho: The two held-out text readings: B captions on w_AA,
            then A captions on w_BB.
        seed_rho_t: Synthetic rho_T for stimulus seeds 0, 1 and 2.
        seed_k3: K3 answer against the 1,000-sample bands per seed.
    """

    halves: Mapping[str, Mapping[str, Ranking]]
    held_out_rho: Sequence[float | None]
    seed_rho_t: Sequence[float | None]
    seed_k3: Sequence[bool | None]


@dataclasses.dataclass(frozen=True)
class Phase3Decision:
    """The Phase 3 verdicts and the conditions behind them.

    Attributes:
        decision: Overall verdict: CONTINUE, HOLD or KILL.
        transfer: GENERAL, CURATED_ONLY or NOT_REPLICATED.
        repair: The lowest holding rung's verdict, or NO_REPAIR.
        reasons: "name: detail" for every failed condition, every condition
            on CONTINUE, and the TallyQA P1 conditions when a TallyQA pass
            meets a PixMo fail.
        conditions: Every aggregate condition, P1, then P2, then P3.
        models: Pass flags per checkpoint: P1 per benchmark, P2 per rung
            and benchmark, and P3.
        failures: Every failed per-checkpoint test with its numbers.
        t4: T4 state per benchmark and checkpoint.
        strong_share: Share of the 18 checkpoints with rho_wc at least
            STRONG_RHO per benchmark (secondary S6, no gate).
        sign_tests: Exact one-sided sign test on lineage medians of the
            random-intercept value, per P1 benchmark (mu > 0) and per P2
            rung and benchmark (mu < 0); reported, never decisive.
        settings: The recorded settings the inputs were computed with.
    """

    decision: str
    transfer: str
    repair: str
    reasons: tuple[str, ...]
    conditions: tuple[gates.Condition, ...]
    models: Mapping[str, Mapping[str, bool]]
    failures: Mapping[str, tuple[str, ...]]
    t4: Mapping[str, Mapping[str, str]]
    strong_share: Mapping[str, float]
    sign_tests: Mapping[str, crossmodel.SignTest]
    settings: Mapping[str, float]

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of every failed condition, in condition order."""
        return tuple(item.name for item in self.conditions if not item.passed)

    def to_dict(self) -> dict[str, object]:
        """Returns the verdicts, conditions and per-checkpoint results."""
        return {
            "decision": self.decision,
            "transfer": self.transfer,
            "repair": self.repair,
            "reasons": list(self.reasons),
            "failed": list(self.failed),
            "conditions": [
                dataclasses.asdict(item) for item in self.conditions
            ],
            "models": {
                name: dict(flags) for name, flags in self.models.items()
            },
            "failures": {
                name: list(lines) for name, lines in self.failures.items()
            },
            "t4": {bench: dict(states) for bench, states in self.t4.items()},
            "strong_share": dict(self.strong_share),
            "sign_tests": {
                key: {
                    "medians": dict(test.medians),
                    "positive": test.positive,
                    "negative": test.negative,
                    "p": test.p,
                    "alternative": test.alternative,
                }
                for key, test in self.sign_tests.items()
            },
            "settings": dict(self.settings),
        }


def preregistered_settings() -> dict[str, float]:
    """Returns the section 7 settings that the inputs must be computed with.

    Returns:
        Lower-case constant name to value, for NULL_SAMPLES, ALPHA, KSHOT,
        KSHOT_DRAWS, BOOTSTRAP, LEVEL, MIN_CATEGORY, MIN_DISTINCT,
        DET_SCORE, NMS_IOU and OBJECTNESS.
    """
    return {name.lower(): globals()[name] for name in _SETTINGS}


def _value(value: float | None) -> float | None:
    """Returns value, or None when it is undefined or not finite."""
    return value if value is not None and math.isfinite(value) else None


def _fmt(value: float | None) -> str:
    return gates._format(value)


def _instrument_cause(instrument_rho: float | None) -> str:
    return (
        f"instrument invalid, Spearman(det_count, N) = {_fmt(instrument_rho)}"
    )


def _instrument_valid(instrument_rho: float | None) -> bool:
    rho = _value(instrument_rho)
    return rho is not None and rho >= INSTRUMENT_MIN_RHO


def t4_outcome(
    partial_lower: float | None, instrument_rho: float | None
) -> tuple[str, str]:
    """Returns the T4 state and its detail.

    Args:
        partial_lower: Lower bound of the 95 percent interval of the
            within-category partial Spearman.
        instrument_rho: Spearman(det_count, N) on the benchmark.

    Returns:
        (T4_NOT_ASSESSABLE, cause) when the instrument is not valid,
        otherwise (T4_PASS or T4_FAIL, detail).
    """
    if not _instrument_valid(instrument_rho):
        return T4_NOT_ASSESSABLE, _instrument_cause(instrument_rho)
    partial_lower = _value(partial_lower)
    if partial_lower is None:
        return T4_FAIL, "partial Spearman lower bound is undefined"
    if partial_lower > 0:
        return T4_PASS, f"partial Spearman lower bound {partial_lower:.3f}"
    return (
        T4_FAIL,
        f"partial Spearman lower bound {partial_lower:.3f} is not above 0",
    )


def _band_failures(
    rho: float | None, null_q95: Mapping[str, float | None]
) -> list[str]:
    failures = []
    rho = _value(rho)
    for band in NULL_BANDS:
        q95 = _value(null_q95.get(band))
        # A pass is strictly above the band; an undefined band fails.
        if rho is None or q95 is None or abs(rho) <= q95:
            failures.append(
                f"|rho_wc| = {_fmt(None if rho is None else abs(rho))} is "
                f"not above the {band} q95 {_fmt(q95)}"
            )
    return failures


def _t1_failure(rho: float | None) -> str | None:
    rho = _value(rho)
    if rho is None:
        return "rho_wc is undefined"
    if rho < MIN_RHO:
        return f"rho_wc = {rho:.3f} is below {MIN_RHO:.2f}"
    return None


def _ranks(rho: float | None, null_q95: Mapping[str, float | None]) -> bool:
    return _t1_failure(rho) is None and not _band_failures(rho, null_q95)


def _p1_failures(
    result: P1Result, instrument_rho: float | None
) -> tuple[list[str], str]:
    failures = []
    t1 = _t1_failure(result.rho_wc)
    if t1 is not None:
        failures.append(f"T1: {t1}.")
    bands = _band_failures(result.rho_wc, result.null_q95)
    if bands:
        failures.append(f"T2: {'; '.join(bands)}.")
    many, plural = _value(result.rho_wc_many), _value(result.plural_rho_wc)
    if many is None or plural is None or many <= plural:
        failures.append(
            f"T3: rho_wc on N >= 2 ({_fmt(many)}) does not exceed the plural "
            f"direction ({_fmt(plural)})."
        )
    state, detail = t4_outcome(result.partial_lower, instrument_rho)
    if state == T4_NOT_ASSESSABLE:
        failures.append(f"T4: not assessable, {detail}.")
    elif state == T4_FAIL:
        failures.append(f"T4: {detail}.")
    return failures, state


def _p2_failures(rung: str, result: P2Result) -> list[str]:
    failures = []
    for baseline in REQUIRED_BASELINES[rung]:
        upper = _value(result.mae_diff_upper.get(baseline))
        if upper is None or upper >= 0:
            failures.append(
                f"C1: upper bound of MAE(F) - MAE({baseline}) is "
                f"{_fmt(upper)}, not below 0."
            )
    mae, perm = _value(result.mae), _value(result.perm_mae_q05)
    if mae is None or perm is None or mae >= perm:
        failures.append(
            f"C2: MAE = {_fmt(mae)} is not below perm_mae_q05 = {_fmt(perm)}."
        )
    upper = _value(result.top1_diff_upper)
    if upper is None or upper < 0:
        failures.append(
            f"C3: upper bound of top1(F) - top1(B2) is {_fmt(upper)}, below 0."
        )
    return failures


def _p3_failures(
    result: P3Result, p1: Mapping[str, P1Result | None]
) -> list[str]:
    failures = []
    for bench in DECISION_BENCHMARKS:
        base = p1.get(bench)
        rankings = [result.halves.get(half, {}).get(bench) for half in HALVES]
        if (
            base is None
            or _value(base.rho_wc) is None
            or any(
                item is None or _value(item.rho_wc) is None for item in rankings
            )
        ):
            failures.append(f"P3 (a): {bench} lacks a defined rho_wc.")
            continue
        outcomes = [
            _ranks(item.rho_wc, item.null_q95)
            for item in rankings
            if item is not None
        ]
        reference = _ranks(base.rho_wc, base.null_q95)
        if any(outcome != reference for outcome in outcomes):
            failures.append(
                f"P3 (a): T1 and T2 with w_AA, w_BB ({outcomes}) differ from "
                f"w ({reference}) on {bench}."
            )
    readings = [_value(value) for value in result.held_out_rho]
    if len(readings) != len(HALVES) or any(
        value is None or value < HELD_OUT_TEXT_RHO for value in readings
    ):
        shown = ", ".join(_fmt(value) for value in readings)
        failures.append(
            f"P3 (b): held-out text readings ({shown}) are not all at least "
            f"{HELD_OUT_TEXT_RHO:.2f}."
        )
    rhos = list(result.seed_rho_t)
    k3 = list(result.seed_k3)
    defined = [value for value in map(_value, rhos) if value is not None]
    if len(rhos) != len(SEEDS) or len(defined) != len(SEEDS):
        failures.append(
            f"P3 (c): rho_T is not defined for all of seeds {SEEDS}."
        )
    elif max(defined) - min(defined) > SEED_RANGE_MAX:
        failures.append(
            f"P3 (c): rho_T range over seeds {max(defined) - min(defined):.3f}"
            f" is above {SEED_RANGE_MAX:.2f}."
        )
    if len(k3) != len(SEEDS) or None in k3 or len(set(k3)) != 1:
        failures.append(
            f"P3 (c): the K3 comparison differs or is undefined across seeds "
            f"({k3})."
        )
    return failures


def _check_keys(kind: str, keys: Sequence[str], allowed: Sequence[str]) -> None:
    unknown = [key for key in keys if key not in allowed]
    if unknown:
        raise ValueError(f"Unknown {kind}: {unknown}")


def _validate(
    p1: Mapping[str, Mapping[str, P1Result]],
    p2: Mapping[str, Mapping[str, Mapping[str, P2Result]]],
    p3: Mapping[str, P3Result],
    instrument_rho: Mapping[str, float | None],
    settings: Mapping[str, float],
) -> None:
    names = list(phase3_registry.PHASE3_LINEAGES)
    _check_keys("benchmarks", [*p1, *instrument_rho], DECISION_BENCHMARKS)
    _check_keys("rungs", list(p2), RUNGS)
    for by_bench in p2.values():
        _check_keys("benchmarks", list(by_bench), DECISION_BENCHMARKS)
        for results in by_bench.values():
            _check_keys("checkpoints", list(results), names)
    for p1_results in p1.values():
        _check_keys("checkpoints", list(p1_results), names)
    _check_keys("checkpoints", list(p3), names)
    expected = preregistered_settings()
    if dict(settings) != expected:
        raise ValueError(
            f"Pre-registered Phase 3 rule requires settings {expected}, got "
            f"{dict(settings)}"
        )


def _test(line: str) -> str:
    """Returns the test label that starts a failure line, such as T2."""
    return line.partition(":")[0]


def _names(names: Sequence[str]) -> str:
    return f"{len(names)} ({', '.join(names)})" if names else "0"


def _count_condition(
    gate: str,
    name: str,
    passed: Mapping[str, bool],
    failing: Mapping[str, Sequence[str]],
    *,
    lineages: bool,
) -> tuple[gates.Condition, bool]:
    count = crossmodel.count_passing(passed)
    holds = len(count.passing) >= MIN_MODELS and (
        not lineages or len(count.lineages) >= MIN_LINEAGES
    )
    detail = (
        f"{len(count.passing)} of {count.total_models} checkpoints pass"
        + (
            f" across {len(count.lineages)} of {count.total_lineages} "
            f"lineages (minimum {MIN_MODELS} checkpoints, {MIN_LINEAGES} "
            "lineages)."
            if lineages
            else f" (minimum {MIN_MODELS})."
        )
    )
    parts = [
        f"{label} in {_names(items)}"
        for label, items in failing.items()
        if items
    ]
    if count.missing:
        parts.append(f"missing: {_names(count.missing)}")
    if parts:
        detail += " Failing: " + "; ".join(parts) + "."
    return gates.Condition(gate, name, holds, detail), holds


def _fit_size(result: crossmodel.RandomIntercept) -> str:
    return (
        f"{result.n_models} checkpoints, {result.n_lineages} lineages, "
        f"df {result.df}"
    )


def _reml_detail(result: crossmodel.RandomIntercept, direction: str) -> str:
    if result.p is None:
        return (
            f"random-intercept test for mu {direction} 0 is undefined "
            f"({result.message}; {_fit_size(result)})"
        )
    return (
        f"random-intercept mu = {_fmt(result.mu)} (se {_fmt(result.se)}, "
        f"{_fit_size(result)}), one-sided p for mu {direction} 0 = "
        f"{result.p:.3g}"
    )


def _difference(value: float | None, other: float | None) -> float | None:
    """Returns value - other, or None when either is undefined."""
    value, other = _value(value), _value(other)
    return None if value is None or other is None else value - other


def _benchmark_p1(
    bench: str,
    results: Mapping[str, P1Result],
    instrument_rho: float | None,
    failures: dict[str, list[str]],
    t4: dict[str, str],
) -> tuple[list[gates.Condition], dict[str, bool], bool, crossmodel.SignTest]:
    valid = _instrument_valid(instrument_rho)
    instrument = gates.Condition(
        "P1",
        f"P1_{bench}_instrument",
        valid,
        (
            f"instrument valid, Spearman(det_count, N) = "
            f"{_fmt(instrument_rho)} (minimum {INSTRUMENT_MIN_RHO:.2f})."
            if valid
            else f"{_instrument_cause(instrument_rho)} (minimum "
            f"{INSTRUMENT_MIN_RHO:.2f}); T4 is not assessable on {bench} and "
            "counts as not passed."
        ),
    )
    flags: dict[str, bool] = {}
    failing: dict[str, list[str]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    y: dict[str, float | None] = {}
    for name in phase3_registry.PHASE3_LINEAGES:
        result = results.get(name)
        if result is None:
            t4[name] = T4_MISSING
            failures[name].append(f"{bench}: no result, counts as failing.")
            continue
        lines, t4[name] = _p1_failures(result, instrument_rho)
        flags[name] = not lines
        failures[name].extend(f"{bench} {line}" for line in lines)
        for line in lines:
            failing[_test(line)].append(name)
        bands = [_value(result.null_q95.get(band)) for band in NULL_BANDS]
        defined = [band for band in bands if band is not None]
        # Any undefined band leaves the checkpoint out of the fit.
        y[name] = (
            _difference(result.rho_wc, max(defined))
            if len(defined) == len(NULL_BANDS)
            else None
        )
    # The instrument cause is named apart from axis failures (A2 item 5).
    t4_label = (
        "T4 fails on the axis"
        if valid
        else f"T4 not assessable ({_instrument_cause(instrument_rho)})"
    )
    count, count_ok = _count_condition(
        "P1",
        f"P1_{bench}_count",
        flags,
        {
            "T1 fails": failing["T1"],
            "T2 fails": failing["T2"],
            "T3 fails": failing["T3"],
            t4_label: failing["T4"],
        },
        lineages=True,
    )
    fit = crossmodel.random_intercept_test(y, alternative="greater")
    reml_ok = fit.p is not None and fit.p < P_MAX
    reml = gates.Condition(
        "P1",
        f"P1_{bench}_reml",
        reml_ok,
        f"{_reml_detail(fit, '>')}, for y = rho_wc - max null q95 (must be "
        f"below {P_MAX:.2f}).",
    )
    sign = crossmodel.lineage_sign_test(y, alternative="greater")
    return [instrument, count, reml], flags, count_ok and reml_ok, sign


def _rung(
    rung: str,
    by_bench: Mapping[str, Mapping[str, P2Result]],
    failures: dict[str, list[str]],
    models: dict[str, dict[str, bool]],
) -> tuple[
    list[gates.Condition],
    bool,
    list[crossmodel.RandomIntercept],
    list[crossmodel.SignTest],
]:
    conditions = []
    counts_ok = True
    fits: list[crossmodel.RandomIntercept] = []
    signs: list[crossmodel.SignTest] = []
    for bench in DECISION_BENCHMARKS:
        results = by_bench.get(bench, {})
        flags: dict[str, bool] = {}
        failing: dict[str, list[str]] = {"C1": [], "C2": [], "C3": []}
        y: dict[str, float | None] = {}
        for name in phase3_registry.PHASE3_LINEAGES:
            result = results.get(name)
            if result is None:
                failures[name].append(
                    f"{rung} {bench}: no result, counts as failing."
                )
                continue
            lines = _p2_failures(rung, result)
            flags[name] = not lines
            failures[name].extend(f"{rung} {bench} {line}" for line in lines)
            for test in dict.fromkeys(_test(line) for line in lines):
                failing[test].append(name)
            y[name] = _difference(result.mae, result.mae_b2)
        for name in phase3_registry.PHASE3_LINEAGES:
            models[name][f"P2_{rung}_{bench}"] = flags.get(name, False)
        condition, ok = _count_condition(
            "P2",
            f"P2_{rung}_{bench}_count",
            flags,
            {f"{label} fails": items for label, items in failing.items()},
            lineages=True,
        )
        conditions.append(condition)
        counts_ok = counts_ok and ok
        fits.append(crossmodel.random_intercept_test(y, alternative="less"))
        signs.append(crossmodel.lineage_sign_test(y, alternative="less"))
    return conditions, counts_ok, fits, signs


def _rung_p(p_values: Sequence[float | None]) -> float | None:
    return (
        None if None in p_values else max(p for p in p_values if p is not None)
    )


def decide_phase3(
    p1: Mapping[str, Mapping[str, P1Result]],
    p2: Mapping[str, Mapping[str, Mapping[str, P2Result]]],
    p3: Mapping[str, P3Result],
    instrument_rho: Mapping[str, float | None],
    *,
    settings: Mapping[str, float],
) -> Phase3Decision:
    """Applies the pre-registered Phase 3 rule of design section 7.

    The scope is the caller's: run seed 0, stimulus seed 0 unless stated,
    and the 18 decision checkpoints of PHASE3_LINEAGES. Comparisons are as
    written in section 7; an undefined value fails.

    Args:
        p1: Benchmark to checkpoint to P1 statistics.
        p2: Rung to benchmark to checkpoint to P2 statistics.
        p3: Checkpoint to P3 statistics.
        instrument_rho: Spearman(det_count, N) per decision benchmark; a
            missing benchmark counts as an invalid instrument.
        settings: The settings the inputs were computed with, which must
            equal preregistered_settings().

    Returns:
        Phase3Decision with the transfer, repair and overall verdicts.

    Raises:
        ValueError: An unknown benchmark, rung or checkpoint, or settings
            other than the pre-registered ones.
    """
    _validate(p1, p2, p3, instrument_rho, settings)
    names = tuple(phase3_registry.PHASE3_LINEAGES)
    failures: dict[str, list[str]] = {name: [] for name in names}
    models: dict[str, dict[str, bool]] = {name: {} for name in names}
    t4: dict[str, dict[str, str]] = {}
    conditions: list[gates.Condition] = []
    p1_holds: dict[str, bool] = {}
    p1_conditions: dict[str, list[gates.Condition]] = {}
    sign_tests: dict[str, crossmodel.SignTest] = {}
    for bench in DECISION_BENCHMARKS:
        t4[bench] = {}
        found, flags, p1_holds[bench], sign_tests[f"P1_{bench}"] = (
            _benchmark_p1(
                bench,
                p1.get(bench, {}),
                instrument_rho.get(bench),
                failures,
                t4[bench],
            )
        )
        p1_conditions[bench] = found
        conditions.extend(found)
        for name in names:
            models[name][f"P1_{bench}"] = flags.get(name, False)

    rung_counts: dict[str, bool] = {}
    rung_fits: dict[str, list[crossmodel.RandomIntercept]] = {}
    rung_p: dict[str, list[float | None]] = {}
    rung_conditions: dict[str, list[gates.Condition]] = {}
    for rung in RUNGS:
        rung_conditions[rung], rung_counts[rung], rung_fits[rung], signs = (
            _rung(rung, p2.get(rung, {}), failures, models)
        )
        rung_p[rung] = [fit.p for fit in rung_fits[rung]]
        for bench, sign in zip(DECISION_BENCHMARKS, signs, strict=True):
            sign_tests[f"P2_{rung}_{bench}"] = sign
    adjusted = dict(
        zip(
            RUNGS,
            crossmodel.holm([_rung_p(rung_p[rung]) for rung in RUNGS]),
            strict=True,
        )
    )
    rung_holds: dict[str, bool] = {}
    for rung in RUNGS:
        value = adjusted[rung]
        p_ok = value is not None and value < P_MAX
        rung_holds[rung] = rung_counts[rung] and p_ok
        raw = "; ".join(
            f"{bench} {_fit_size(fit)}: p = {_fmt_p(fit.p)}"
            for bench, fit in zip(
                DECISION_BENCHMARKS, rung_fits[rung], strict=True
            )
        )
        conditions.extend(rung_conditions[rung])
        conditions.append(
            gates.Condition(
                "P2",
                f"P2_{rung}_holm",
                p_ok,
                f"one-sided random-intercept p for mu < 0 on y = MAE(F) - "
                f"MAE(B2): {raw}; rung p = {_fmt_p(_rung_p(rung_p[rung]))}, "
                f"Holm-adjusted over {len(RUNGS)} rungs = {_fmt_p(value)} "
                f"(must be below {P_MAX:.2f}).",
            )
        )

    p3_flags: dict[str, bool] = {}
    p3_failing: dict[str, list[str]] = {
        "P3 (a)": [],
        "P3 (b)": [],
        "P3 (c)": [],
    }
    for name in names:
        result = p3.get(name)
        if result is None:
            failures[name].append("P3: no result, counts as failing.")
            models[name]["P3"] = False
            continue
        lines = _p3_failures(
            result,
            {
                bench: p1.get(bench, {}).get(name)
                for bench in DECISION_BENCHMARKS
            },
        )
        for test in dict.fromkeys(_test(line) for line in lines):
            p3_failing[test].append(name)
        p3_flags[name] = not lines
        models[name]["P3"] = not lines
        failures[name].extend(lines)
    p3_condition, p3_ok = _count_condition(
        "P3",
        "P3",
        p3_flags,
        {f"{label} fails": items for label, items in p3_failing.items()},
        lineages=False,
    )
    conditions.append(p3_condition)

    pixmo, tally = DECISION_BENCHMARKS
    if not p1_holds[pixmo]:
        transfer = NOT_REPLICATED
    elif p1_holds[tally]:
        transfer = GENERAL
    else:
        transfer = CURATED_ONLY
    repair = next(
        (REPAIR_VERDICTS[rung] for rung in RUNGS if rung_holds[rung]),
        NO_REPAIR,
    )
    if transfer == NOT_REPLICATED:
        decision = KILL
    elif transfer == GENERAL and p3_ok:
        decision = CONTINUE
    else:
        decision = HOLD

    # A TallyQA pass next to a PixMo fail is listed with the kill.
    extra = (
        {item.name for item in p1_conditions[tally]}
        if transfer == NOT_REPLICATED and p1_holds[tally]
        else set()
    )
    shown = [
        item
        for item in conditions
        if decision == CONTINUE or not item.passed or item.name in extra
    ]
    strong = {
        bench: sum(
            result.rho_wc is not None and result.rho_wc >= STRONG_RHO
            for result in p1.get(bench, {}).values()
        )
        / len(names)
        for bench in DECISION_BENCHMARKS
    }
    return Phase3Decision(
        decision=decision,
        transfer=transfer,
        repair=repair,
        reasons=tuple(f"{item.name}: {item.detail}" for item in shown),
        conditions=tuple(conditions),
        models=MappingProxyType(
            {name: MappingProxyType(flags) for name, flags in models.items()}
        ),
        failures=MappingProxyType(
            {name: tuple(lines) for name, lines in failures.items()}
        ),
        t4=MappingProxyType(
            {bench: MappingProxyType(states) for bench, states in t4.items()}
        ),
        strong_share=MappingProxyType(strong),
        sign_tests=MappingProxyType(sign_tests),
        settings=MappingProxyType(dict(settings)),
    )


def _fmt_p(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3g}"


def summary_text(decision: Phase3Decision) -> str:
    """Formats the verdicts and failed conditions as Markdown.

    Args:
        decision: The Phase 3 decision.

    Returns:
        The verdict header, one line per listed reason and one line per
        failed per-checkpoint test, ending with a newline.
    """
    lines = [
        f"Decision: **{decision.decision}**",
        "",
        f"Transfer: {decision.transfer}. Repair: {decision.repair}.",
        "",
    ]
    lines.extend(f"- {reason}" for reason in decision.reasons)
    lines.extend(
        ("", "Sign tests on lineage medians (reported, not decisive):", "")
    )
    for key, test in decision.sign_tests.items():
        above = test.alternative == "greater"
        side = "above" if above else "below"
        hits = test.positive if above else test.negative
        lines.append(
            f"- {key}: {hits} of {len(test.medians)} lineage medians {side} "
            f"0, one-sided p = {_fmt_p(test.p)}."
        )
    failed = [
        f"- {name}: {line}"
        for name, items in decision.failures.items()
        for line in items
    ]
    if failed:
        lines.extend(("", "Failed conditions per checkpoint:", "", *failed))
    return "\n".join(lines) + "\n"
