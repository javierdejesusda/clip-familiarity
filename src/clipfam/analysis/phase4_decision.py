"""The pre-registered Phase 4 decision rule and its decision constants.

Section 7 of the Phase 4 design, applied to per-checkpoint statistics that
other modules compute. The registry, quota, walk, fetch and prominence
constants of that section live in ``phase4_registry``; every other constant
lives here. An undefined or non-finite value fails every condition that
needs it. The random-intercept tests take the values of all 18 checkpoints
and are never fitted on a subset.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from types import MappingProxyType

from clipfam import phase3_registry
from clipfam import phase4_registry
from clipfam.analysis import crossmodel
from clipfam.analysis import gates

MIN_RHO = 0.30
STRONG_RHO = 0.50
NULL_SAMPLES = 1000
MIN_MODELS = 12
MIN_LINEAGES = 5
BOOTSTRAP = 2000
MAX_UNDEFINED_REPLICATES = 20
LEVEL = 0.95
P_MAX = 0.05
FORMAL_CLAIMS = 2
P_FORMAL = P_MAX / FORMAL_CLAIMS
MIN_CATEGORY = 20
MIN_DISTINCT = 3
CHANCE = 0.5
EQUIVALENCE_MARGIN = 0.05
PERMUTATIONS = 1000
CONSTANTS = (
    "MIN_RHO",
    "STRONG_RHO",
    "NULL_SAMPLES",
    "MIN_MODELS",
    "MIN_LINEAGES",
    "BOOTSTRAP",
    "MAX_UNDEFINED_REPLICATES",
    "LEVEL",
    "P_MAX",
    "FORMAL_CLAIMS",
    "P_FORMAL",
    "MIN_CATEGORY",
    "MIN_DISTINCT",
    "CHANCE",
    "EQUIVALENCE_MARGIN",
    "PERMUTATIONS",
)
"""The section 7 constants owned by this module, in the order of the design."""
_SETTINGS = (
    "NULL_SAMPLES",
    "BOOTSTRAP",
    "MAX_UNDEFINED_REPLICATES",
    "LEVEL",
    "MIN_CATEGORY",
    "MIN_DISTINCT",
    "PERMUTATIONS",
)
_NO_SPREAD = 1e-9
"""Spread of the 18 values, relative to their largest magnitude, at or below
which a random-intercept test is not fitted."""

DECISION_BENCHMARKS = ("coco-fresh", "pixmo-points")
DIRECTIONS = ("w", "w_AA", "w_BB")
NULL_BANDS = ("random", "permuted_text", "covariance_matched")
FORMAL = ("FC1", "FC2")

BOTH_BENCHMARKS = "both_benchmarks"
PIXMO_POINTS_ONLY = "pixmo_points_only"
COCO_FRESH_ONLY = "coco_fresh_only"
NOT_REPLICATED = "not_replicated"
CONTINUE = "continue"
HOLD = "hold"
KILL = "kill"
DISSOCIATED = "dissociated"
AXIS_ORDERS_ONE = "axis_orders_one"
INCONCLUSIVE = "inconclusive"
INVERTED = "inverted"
INVERSION_NOT_ESTABLISHED = "inversion_not_established"
CONFIRMED = "confirmed"
REFUTED = "refuted"
PARTIAL = "partial"


@dataclasses.dataclass(frozen=True)
class DirectionResult:
    """Ranking-set statistics of the projection on one direction.

    Attributes:
        rho_wc: rho_wc of the projection on the ranking set.
        null_q95: 95th percentile of the absolute statistic per null band of
            the direction's own caption set, keyed by NULL_BANDS.
    """

    rho_wc: float | None
    null_q95: Mapping[str, float | None]


@dataclasses.dataclass(frozen=True)
class BenchmarkResult:
    """Statistics of one checkpoint on one decision benchmark.

    Intervals are the 95 percent bootstrap intervals of design section 6;
    None marks an undefined value.

    Attributes:
        directions: Ranking-set statistics for w, w_AA and w_BB, keyed by
            DIRECTIONS.
        a_adj_lower: Lower bound of the interval of A_adj(p).
        partial_lower: Lower bound of the interval of partial_wc(p).
        plural_rho_wc: rho_wc(p_pl) on the ranking set.
        a12: A12(p) on the boundary set.
        a12_lower: Lower bound of the interval of A12(p).
        a12_upper: Upper bound of the interval of A12(p).
        a12_plural: A12(p_pl) on the boundary set.
        a12_plural_lower: Lower bound of the interval of A12(p_pl).
        d_lower: Lower bound of the paired interval of
            D = A12(p_pl) - A12(p).
    """

    directions: Mapping[str, DirectionResult]
    a_adj_lower: float | None
    partial_lower: float | None
    plural_rho_wc: float | None
    a12: float | None
    a12_lower: float | None
    a12_upper: float | None
    a12_plural: float | None
    a12_plural_lower: float | None
    d_lower: float | None


@dataclasses.dataclass(frozen=True)
class Phase4Decision:
    """The Phase 4 verdicts and the conditions behind them.

    Attributes:
        decision: Overall verdict: CONTINUE, HOLD or KILL.
        transfer: BOTH_BENCHMARKS, PIXMO_POINTS_ONLY, COCO_FRESH_ONLY or
            NOT_REPLICATED.
        one_vs_many: CONFIRMED, REFUTED or PARTIAL; never changes decision.
        labels: P2 label per benchmark: DISSOCIATED, AXIS_ORDERS_ONE or
            INCONCLUSIVE.
        sub_labels: INVERTED or INVERSION_NOT_ESTABLISHED per dissociated
            benchmark, None otherwise.
        formal_claims: Whether FC1 and FC2 are made.
        reasons: "name: detail" for every failed condition.
        conditions: Every aggregate condition: P1, P2, then P3.
        models: Pass flags per checkpoint: P1 and P2 (a), (b) and (c) per
            benchmark, and stable positive for P3.
        failures: Every failed per-checkpoint test with its numbers.
        above_chance: Checkpoints whose lower bound of A12(p) is above
            CHANCE, per benchmark (reported, no condition).
        orders_one: Checkpoints meeting (o) per benchmark.
        p3_same_outcome: Checkpoints whose T1-and-T2 outcome is the same for
            the three directions on each benchmark, with rho_wc defined for
            all three (context, no gate).
        strong_share: Share of the 18 checkpoints with rho_wc(p) at least
            STRONG_RHO per benchmark (secondary S5, no gate).
        random_intercepts: Every random-intercept fit by condition key, or
            None when an undefined value kept the fit from running.
        sign_tests: Lineage sign test for the same keys (reported only).
        settings: The recorded settings the inputs were computed with.
    """

    decision: str
    transfer: str
    one_vs_many: str
    labels: Mapping[str, str]
    sub_labels: Mapping[str, str | None]
    formal_claims: Mapping[str, bool]
    reasons: tuple[str, ...]
    conditions: tuple[gates.Condition, ...]
    models: Mapping[str, Mapping[str, bool]]
    failures: Mapping[str, tuple[str, ...]]
    above_chance: Mapping[str, int]
    orders_one: Mapping[str, int]
    p3_same_outcome: int
    strong_share: Mapping[str, float]
    random_intercepts: Mapping[str, crossmodel.RandomIntercept | None]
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
            "one_vs_many": self.one_vs_many,
            "labels": dict(self.labels),
            "sub_labels": dict(self.sub_labels),
            "formal_claims": dict(self.formal_claims),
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
            "above_chance": dict(self.above_chance),
            "orders_one": dict(self.orders_one),
            "p3_same_outcome": self.p3_same_outcome,
            "strong_share": dict(self.strong_share),
            "random_intercepts": {
                key: None if fit is None else dataclasses.asdict(fit)
                for key, fit in self.random_intercepts.items()
            },
            "sign_tests": {
                key: dataclasses.asdict(test)
                for key, test in self.sign_tests.items()
            },
            "settings": dict(self.settings),
        }


def preregistered_settings() -> dict[str, float]:
    """Returns the section 7 settings that the inputs must be computed with.

    Returns:
        Lower-case constant name to value, for NULL_SAMPLES, BOOTSTRAP,
        MAX_UNDEFINED_REPLICATES, LEVEL, MIN_CATEGORY, MIN_DISTINCT,
        PERMUTATIONS, and PROMINENCE_LOW of phase4_registry.
    """
    settings = {name.lower(): globals()[name] for name in _SETTINGS}
    settings["prominence_low"] = phase4_registry.PROMINENCE_LOW
    return settings


def _value(value: float | None) -> float | None:
    """Returns value, or None when it is undefined or not finite."""
    return value if value is not None and math.isfinite(value) else None


def _fmt(value: float | None) -> str:
    value = _value(value)
    return "undefined" if value is None else f"{value:.4f}"


def _fmt_p(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3g}"


def _names(names: Sequence[str]) -> str:
    return f"{len(names)} ({', '.join(names)})" if names else "0"


def _check_keys(kind: str, keys: Sequence[str], allowed: Sequence[str]) -> None:
    unknown = [key for key in keys if key not in allowed]
    if unknown:
        raise ValueError(f"Unknown {kind}: {unknown}")


def _check_exact(
    kind: str, keys: Sequence[str], expected: Sequence[str]
) -> None:
    if sorted(keys) != sorted(expected):
        raise ValueError(f"Expected {kind} {list(expected)}, got {list(keys)}")


def _validate(
    results: Mapping[str, Mapping[str, BenchmarkResult]],
    settings: Mapping[str, float],
) -> None:
    if len(FORMAL) != FORMAL_CLAIMS:
        raise ValueError(
            f"FORMAL_CLAIMS = {FORMAL_CLAIMS} does not match the formal "
            f"claims {FORMAL}."
        )
    names = tuple(phase3_registry.PHASE3_LINEAGES)
    _check_keys("benchmarks", list(results), DECISION_BENCHMARKS)
    for by_name in results.values():
        _check_keys("checkpoints", list(by_name), names)
    for bench in DECISION_BENCHMARKS:
        missing = [name for name in names if name not in results.get(bench, {})]
        if missing:
            raise ValueError(
                f"Gate G5 needs all 18 checkpoints on {bench}; missing "
                f"{_names(missing)}."
            )
        for result in results[bench].values():
            _check_exact("directions", list(result.directions), DIRECTIONS)
            for direction in result.directions.values():
                _check_exact("null bands", list(direction.null_q95), NULL_BANDS)
            lower, upper = _value(result.a12_lower), _value(result.a12_upper)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    f"A12(p) lower bound {lower} is above its upper bound "
                    f"{upper} on {bench}."
                )
    expected = preregistered_settings()
    if dict(settings) != expected:
        raise ValueError(
            f"Pre-registered Phase 4 rule requires settings {expected}, got "
            f"{dict(settings)}"
        )


def _ranking_failures(direction: DirectionResult) -> list[str]:
    """Returns the T1 and T2 failures of one direction."""
    failures = []
    rho = _value(direction.rho_wc)
    if rho is None or rho < MIN_RHO:
        failures.append(
            f"T1: rho_wc = {_fmt(rho)} (must be at least {MIN_RHO:.2f})."
        )
    bands = [
        f"{band} q95 {_fmt(direction.null_q95[band])}"
        for band in NULL_BANDS
        if rho is None or not _below(direction.null_q95[band], abs(rho))
    ]
    if bands:
        failures.append(
            f"T2: |rho_wc| = {_fmt(None if rho is None else abs(rho))} is "
            f"not above {'; '.join(bands)}."
        )
    return failures


def _above(value: float | None, bound: float) -> bool:
    value = _value(value)
    return value is not None and value > bound


def _below(value: float | None, bound: float) -> bool:
    value = _value(value)
    return value is not None and value < bound


def _p1_failures(result: BenchmarkResult) -> list[str]:
    failures = _ranking_failures(result.directions["w"])
    if not _above(result.a_adj_lower, CHANCE):
        failures.append(
            f"T3: lower bound of A_adj = {_fmt(result.a_adj_lower)} (must be "
            f"above {CHANCE})."
        )
    if not _above(result.partial_lower, 0.0):
        failures.append(
            f"T4: lower bound of partial_wc = {_fmt(result.partial_lower)} "
            "(must be above 0)."
        )
    rho = _value(result.directions["w"].rho_wc)
    plural = _value(result.plural_rho_wc)
    if rho is None or plural is None or not rho > plural:
        failures.append(
            f"T5: rho_wc = {_fmt(rho)} is not above rho_wc of the plural "
            f"direction = {_fmt(plural)}."
        )
    return failures


def _p2_failures(result: BenchmarkResult) -> list[str]:
    failures = []
    margin = CHANCE + EQUIVALENCE_MARGIN
    if not _below(result.a12_upper, margin):
        failures.append(
            f"P2 (a): upper bound of A12(p) = {_fmt(result.a12_upper)} (must "
            f"be below {margin:.2f})."
        )
    if not _above(result.a12_plural_lower, CHANCE):
        failures.append(
            f"P2 (b): lower bound of A12(p_pl) = "
            f"{_fmt(result.a12_plural_lower)} (must be above {CHANCE})."
        )
    if not _above(result.d_lower, 0.0):
        failures.append(
            f"P2 (c): lower bound of D = {_fmt(result.d_lower)} (must be "
            "above 0)."
        )
    return failures


def _count_holds(count: crossmodel.Count, *, lineages: bool) -> bool:
    """Applies the count rule: MIN_MODELS checkpoints, MIN_LINEAGES lineages."""
    return len(count.passing) >= MIN_MODELS and (
        not lineages or len(count.lineages) >= MIN_LINEAGES
    )


def _count_condition(
    gate: str,
    name: str,
    passed: Mapping[str, bool],
    *,
    lineages: bool,
) -> gates.Condition:
    count = crossmodel.count_passing(passed)
    holds = _count_holds(count, lineages=lineages)
    detail = f"{len(count.passing)} of {count.total_models} checkpoints pass"
    if lineages:
        detail += (
            f" across {len(count.lineages)} of {count.total_lineages} "
            f"lineages (minimum {MIN_MODELS} checkpoints, {MIN_LINEAGES} "
            "lineages)."
        )
    else:
        detail += f" (minimum {MIN_MODELS})."
    failing = [key for key, flag in passed.items() if not flag]
    if failing:
        detail += f" Failing: {_names(failing)}."
    return gates.Condition(gate, name, holds, detail)


def _reml_condition(
    gate: str,
    key: str,
    label: str,
    values: Mapping[str, float | None],
    *,
    alternative: crossmodel.Alternative,
    level: float,
    fits: dict[str, crossmodel.RandomIntercept | None],
    signs: dict[str, crossmodel.SignTest],
) -> gates.Condition:
    """Runs one random-intercept test over all 18 checkpoints.

    The condition fails without a fit when a value is undefined or the 18
    values have no spread, and fails when the fit raises, does not converge
    or returns a mu, se or p that is undefined or not finite.
    """
    clean = {name: _value(value) for name, value in values.items()}
    signs[key] = crossmodel.lineage_sign_test(
        clean, phase3_registry.PHASE3_LINEAGES, alternative=alternative
    )
    direction = ">" if alternative == "greater" else "<"
    undefined = [name for name, value in clean.items() if value is None]
    if undefined:
        fits[key] = None
        return gates.Condition(
            gate,
            key,
            False,
            f"random-intercept test of {label} not fitted: undefined value "
            f"for {_names(undefined)}; no subset is fitted.",
        )
    defined = [value for value in clean.values() if value is not None]
    spread = max(defined) - min(defined)
    if not spread > _NO_SPREAD * max(abs(value) for value in defined):
        fits[key] = None
        return gates.Condition(
            gate,
            key,
            False,
            f"random-intercept test of {label} not fitted: no spread in the "
            f"18 values (max minus min {spread:.3g}).",
        )
    try:
        fit = crossmodel.random_intercept_test(
            clean, phase3_registry.PHASE3_LINEAGES, alternative=alternative
        )
    except (
        ZeroDivisionError,
        OverflowError,
        ValueError,
        FloatingPointError,
    ) as error:
        fits[key] = None
        return gates.Condition(
            gate,
            key,
            False,
            f"random-intercept test of {label} failed: "
            f"{type(error).__name__}: {error}.",
        )
    fits[key] = fit
    mu, se, p = _value(fit.mu), _value(fit.se), _value(fit.p)
    usable = fit.converged and None not in (mu, se, p)
    holds = (
        usable
        and mu is not None
        and p is not None
        and (mu > 0 if alternative == "greater" else mu < 0)
        and p < level
    )
    detail = (
        f"random-intercept test of {label}: mu = {_fmt(fit.mu)} (se "
        f"{_fmt(fit.se)}, {fit.n_models} checkpoints, {fit.n_lineages} "
        f"lineages, df {fit.df}), one-sided p for mu {direction} 0 = "
        f"{_fmt_p(fit.p)} (must be below {level:.3g})"
    )
    if not usable:
        detail += f"; no usable fit: {fit.message}"
    return gates.Condition(gate, key, holds, detail + ".")


def _contrast(
    results: Mapping[str, BenchmarkResult],
    value: Callable[[BenchmarkResult], float | None],
) -> dict[str, float | None]:
    return {name: value(result) for name, result in results.items()}


def _difference(value: float | None, other: float | None) -> float | None:
    value, other = _value(value), _value(other)
    return None if value is None or other is None else value - other


def _p1_margin(result: BenchmarkResult) -> float | None:
    """Returns rho_wc(p) minus the largest null q95 of w."""
    direction = result.directions["w"]
    bands = [_value(direction.null_q95[band]) for band in NULL_BANDS]
    defined = [band for band in bands if band is not None]
    if len(defined) < len(bands):
        return None
    return _difference(direction.rho_wc, max(defined))


def decide_phase4(
    results: Mapping[str, Mapping[str, BenchmarkResult]],
    *,
    settings: Mapping[str, float],
) -> Phase4Decision:
    """Applies the pre-registered Phase 4 rule of design section 7.

    The scope is the caller's: run seed 0 and the 18 decision checkpoints
    of PHASE3_LINEAGES on the two decision benchmarks. Comparisons are as
    written in section 7; an undefined value fails.

    Args:
        results: Decision benchmark to checkpoint to statistics.
        settings: The settings the inputs were computed with, which must
            equal preregistered_settings().

    Returns:
        Phase4Decision with the transfer, one-versus-many, P3 and overall
        verdicts and every failed condition.

    Raises:
        ValueError: A benchmark or checkpoint is unknown or missing (gate
            G5), a result lacks a direction or null band, or the settings
            are not the pre-registered ones.
    """
    _validate(results, settings)
    names = tuple(phase3_registry.PHASE3_LINEAGES)
    failures: dict[str, list[str]] = {name: [] for name in names}
    models: dict[str, dict[str, bool]] = {name: {} for name in names}
    conditions: list[gates.Condition] = []
    fits: dict[str, crossmodel.RandomIntercept | None] = {}
    signs: dict[str, crossmodel.SignTest] = {}

    p1_holds: dict[str, bool] = {}
    for bench in DECISION_BENCHMARKS:
        flags = {}
        for name in names:
            lines = _p1_failures(results[bench][name])
            failures[name].extend(f"{bench} {line}" for line in lines)
            flags[name] = not lines
            models[name][f"P1_{bench}"] = not lines
        found = [
            _count_condition("P1", f"P1_{bench}_count", flags, lineages=True),
            _reml_condition(
                "P1",
                f"P1_{bench}",
                "rho_wc(p) - max(null q95)",
                _contrast(results[bench], _p1_margin),
                alternative="greater",
                level=P_FORMAL,
                fits=fits,
                signs=signs,
            ),
        ]
        conditions.extend(found)
        p1_holds[bench] = all(item.passed for item in found)

    labels: dict[str, str] = {}
    sub_labels: dict[str, str | None] = {}
    above_chance: dict[str, int] = {}
    orders_one: dict[str, int] = {}
    margin = CHANCE + EQUIVALENCE_MARGIN
    for bench in DECISION_BENCHMARKS:
        by_name = results[bench]
        flags = {}
        for name in names:
            lines = _p2_failures(by_name[name])
            failures[name].extend(f"{bench} {line}" for line in lines)
            flags[name] = not lines
            models[name][f"P2_{bench}"] = not lines
        found = [
            _count_condition("P2", f"P2_{bench}_count", flags, lineages=True),
            _reml_condition(
                "P2",
                f"P2_{bench}_margin",
                f"{margin:.2f} - A12(p)",
                _contrast(by_name, lambda r: _difference(margin, r.a12)),
                alternative="greater",
                level=P_FORMAL,
                fits=fits,
                signs=signs,
            ),
            _reml_condition(
                "P2",
                f"P2_{bench}_plural",
                f"A12(p_pl) - {CHANCE}",
                _contrast(by_name, lambda r: _difference(r.a12_plural, CHANCE)),
                alternative="greater",
                level=P_FORMAL,
                fits=fits,
                signs=signs,
            ),
            _reml_condition(
                "P2",
                f"P2_{bench}_d",
                "D = A12(p_pl) - A12(p)",
                _contrast(by_name, lambda r: _difference(r.a12_plural, r.a12)),
                alternative="greater",
                level=P_FORMAL,
                fits=fits,
                signs=signs,
            ),
        ]
        conditions.extend(found)
        orders = {
            name: _above(by_name[name].a12_lower, margin) for name in names
        }
        orders_one[bench] = sum(orders.values())
        above_chance[bench] = sum(
            _above(result.a12_lower, CHANCE) for result in by_name.values()
        )
        sub_labels[bench] = None
        if all(item.passed for item in found):
            labels[bench] = DISSOCIATED
            inverted = [
                _count_condition(
                    "P2 inverted",
                    f"P2_{bench}_inverted_count",
                    {
                        name: _below(by_name[name].a12_upper, CHANCE)
                        for name in names
                    },
                    lineages=False,
                ),
                _reml_condition(
                    "P2 inverted",
                    f"P2_{bench}_inverted",
                    f"A12(p) - {CHANCE}",
                    _contrast(by_name, lambda r: _difference(r.a12, CHANCE)),
                    alternative="less",
                    level=P_MAX,
                    fits=fits,
                    signs=signs,
                ),
            ]
            conditions.extend(inverted)
            sub_labels[bench] = (
                INVERTED
                if all(item.passed for item in inverted)
                else INVERSION_NOT_ESTABLISHED
            )
        elif _count_holds(crossmodel.count_passing(orders), lineages=True):
            labels[bench] = AXIS_ORDERS_ONE
        else:
            labels[bench] = INCONCLUSIVE

    stable: dict[str, bool] = {}
    same = 0
    for name in names:
        lines = []
        same_here = True
        for bench in DECISION_BENCHMARKS:
            outcomes = []
            defined = True
            for direction in DIRECTIONS:
                ranking = results[bench][name].directions[direction]
                found_lines = _ranking_failures(ranking)
                outcomes.append(not found_lines)
                defined = defined and _value(ranking.rho_wc) is not None
                lines.extend(
                    f"{bench} P3 {direction} {line}" for line in found_lines
                )
            same_here = same_here and defined and len(set(outcomes)) == 1
        same += same_here
        stable[name] = not lines
        models[name]["P3"] = not lines
        failures[name].extend(lines)
    p3 = _count_condition("P3", "P3", stable, lineages=False)
    conditions.append(p3)

    coco, pixmo = DECISION_BENCHMARKS
    if p1_holds[coco] and p1_holds[pixmo]:
        transfer = BOTH_BENCHMARKS
    elif p1_holds[pixmo]:
        transfer = PIXMO_POINTS_ONLY
    elif p1_holds[coco]:
        transfer = COCO_FRESH_ONLY
    else:
        transfer = NOT_REPLICATED
    if transfer == NOT_REPLICATED:
        decision = KILL
    elif transfer == BOTH_BENCHMARKS and p3.passed:
        decision = CONTINUE
    else:
        decision = HOLD
    if all(label == DISSOCIATED for label in labels.values()):
        one_vs_many = CONFIRMED
    elif AXIS_ORDERS_ONE in labels.values():
        one_vs_many = REFUTED
    else:
        one_vs_many = PARTIAL

    strong = {
        bench: sum(
            (rho := _value(result.directions["w"].rho_wc)) is not None
            and rho >= STRONG_RHO
            for result in results[bench].values()
        )
        / len(names)
        for bench in DECISION_BENCHMARKS
    }
    return Phase4Decision(
        decision=decision,
        transfer=transfer,
        one_vs_many=one_vs_many,
        labels=MappingProxyType(labels),
        sub_labels=MappingProxyType(sub_labels),
        formal_claims=MappingProxyType(
            {"FC1": decision == CONTINUE, "FC2": one_vs_many == CONFIRMED}
        ),
        reasons=tuple(
            f"{item.name}: {item.detail}"
            for item in conditions
            if not item.passed
        ),
        conditions=tuple(conditions),
        models=MappingProxyType(
            {name: MappingProxyType(flags) for name, flags in models.items()}
        ),
        failures=MappingProxyType(
            {name: tuple(lines) for name, lines in failures.items()}
        ),
        above_chance=MappingProxyType(above_chance),
        orders_one=MappingProxyType(orders_one),
        p3_same_outcome=same,
        strong_share=MappingProxyType(strong),
        random_intercepts=MappingProxyType(fits),
        sign_tests=MappingProxyType(signs),
        settings=MappingProxyType(dict(settings)),
    )
