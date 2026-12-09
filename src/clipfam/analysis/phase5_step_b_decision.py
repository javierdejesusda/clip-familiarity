"""The pre-set Phase 5 step-B endpoints, family F and claim tiers.

Pure rules of the adopted Phase 5 protocol, section 6: the bootstrap
contrasts (line 101), family F and its level alpha/m (line 103), H1 to H4
(lines 104 to 107), the secondary metrics (line 111), pass and selection
(line 113) and the claim tiers (lines 115 to 118). C*, the kill rule and the
parity-failed labels come from step A (line 60, `phase5_decision`); the
guard verdicts come from the guard module. Every result has a JSON-ready
dict form.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import math
from typing import Any

import numpy as np
from numpy import typing as npt
from scipy import stats

from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_decision as pd
from clipfam.analysis import phase5_metrics

type BoolArray = npt.NDArray[np.bool_]

ALPHA = 0.05
"""Family-wise level, split as alpha/m across the arms of F."""
SINGLE_EMBEDDING_ARMS = ("B1", "B4a", "B4b")
"""Arms that can enter family F (protocol line 103)."""
HYPOTHESES = ("H1", "H2", "H3", "H4")
"""The per-arm sequence, run in this order until its first failure."""
H2_MIN_POINT = 0.05
"""Practical margin of min(delta_s, delta_p) on T1 (protocol line 105)."""
T3_SCORED_ITEMS = 1728
"""T3 items left after the 17 pinned unavailable images."""
T3_CATEGORIES = 10
TRANSFER_CATEGORIES = ("building", "flower", "shoe", "tree", "window")
"""The T3 transfer subset, a secondary metric (protocol line 111)."""
PAISS_CORRECT = 410
PAISS_ITEMS = 540
PAISS_TEST_LEVEL = 0.05
TIER_A_MIN_T2 = 394
"""Smallest T2 out of 491 above Paiss's 410/540 by the z-test."""
DOMINANCE_T2 = 411
"""T2 above Paiss whatever the 49 missing items were (not a test)."""
_ROUNDING = 1e-9
"""Absorbs float error at the 0.05 margin (0.30 - 0.25 < 0.05)."""


def _same_level(first: float, second: float) -> bool:
    return math.isclose(first, second, rel_tol=1e-12)


@dataclasses.dataclass(frozen=True)
class Family:
    """Confirmatory family F (protocol line 103), fixed before any test.

    Attributes:
        members: Single-embedding arms that reach test evaluation, sorted.
        stopped: Single-embedding arms stopped by futility on D, sorted.
    """

    members: tuple[str, ...]
    stopped: tuple[str, ...]

    @property
    def m(self) -> int:
        """The family size |F|."""
        return len(self.members)

    @property
    def level(self) -> float | None:
        """The per-test level alpha/m, or None when m = 0."""
        return ALPHA / self.m if self.m else None

    def as_dict(self) -> dict[str, Any]:
        """Returns the family with JSON types only."""
        return {
            "members": list(self.members),
            "stopped_by_futility": list(self.stopped),
            "m": self.m,
            "alpha": ALPHA,
            "level": self.level,
        }


def confirmatory_family(reached: Mapping[str, bool]) -> Family:
    """Fixes family F from the arms' futility outcomes on D.

    Args:
        reached: For each single-embedding candidate arm, whether it
            reaches test evaluation (False when futility stopped it).

    Returns:
        Family F; record it before any test is read.

    Raises:
        ValueError: An arm is not a single-embedding arm.
    """
    unknown = sorted(set(reached) - set(SINGLE_EMBEDDING_ARMS))
    if unknown:
        raise ValueError(
            f"{unknown} are not single-embedding arms {SINGLE_EMBEDDING_ARMS}"
        )
    return Family(
        members=tuple(sorted(a for a, ok in reached.items() if ok)),
        stopped=tuple(sorted(a for a, ok in reached.items() if not ok)),
    )


@dataclasses.dataclass(frozen=True)
class McNemar:
    """An exact two-sided McNemar test of an arm against a reference on T2.

    Attributes:
        other: Name of the reference (B0, C* or a parity-failed encoder).
        arm_correct: Items the arm gets right.
        other_correct: Items the reference gets right.
        arm_only: Discordant items only the arm gets right.
        other_only: Discordant items only the reference gets right.
        p_value: Two-sided binomial p on the discordant pairs at 0.5.
        level: The test level alpha/m.
    """

    other: str
    arm_correct: int
    other_correct: int
    arm_only: int
    other_only: int
    p_value: float
    level: float

    @property
    def passed(self) -> bool:
        """Whether p is below the level and the arm gains on the reference."""
        return self.p_value < self.level and (
            self.arm_correct > self.other_correct
        )

    def as_dict(self) -> dict[str, Any]:
        """Returns the test with JSON types only."""
        return dataclasses.asdict(self) | {"passed": self.passed}


def mcnemar(
    arm_correct: npt.ArrayLike,
    other_correct: npt.ArrayLike,
    *,
    other: str,
    level: float,
) -> McNemar:
    """Runs the exact McNemar test of H1 and H4.

    Args:
        arm_correct: Whether the arm gets each T2 item right.
        other_correct: Whether the reference gets each item right.
        other: Name of the reference.
        level: The test level alpha/m.

    Returns:
        The counts, scipy.stats.binomtest(arm_only, discordant, 0.5) two-
        sided p (1.0 without a discordant pair) and the level.

    Raises:
        ValueError: The vectors do not cover the same items.
    """
    arm = np.asarray(arm_correct, dtype=np.bool_)
    ref = np.asarray(other_correct, dtype=np.bool_)
    if arm.ndim != 1 or arm.shape != ref.shape:
        raise ValueError("Both correctness vectors must cover the same items")
    arm_only = int((arm & ~ref).sum())
    other_only = int((ref & ~arm).sum())
    discordant = arm_only + other_only
    p_value = (
        float(stats.binomtest(arm_only, discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return McNemar(
        other=other,
        arm_correct=int(arm.sum()),
        other_correct=int(ref.sum()),
        arm_only=arm_only,
        other_only=other_only,
        p_value=p_value,
        level=level,
    )


@dataclasses.dataclass(frozen=True)
class Deltas:
    """The two paired `rho_wc` contrasts of H2 and H3 on one named set.

    Attributes:
        level: The test level alpha/m; the intervals have level 1 - level.
        delta_s: rho_wc(arm, s) - rho_wc(B0, s).
        delta_p: rho_wc(arm, s) - rho_wc(B0 probe).
    """

    level: float
    delta_s: phase5_metrics.Contrast
    delta_p: phase5_metrics.Contrast


def _rho_difference(
    quotas: Mapping[str, int],
) -> Callable[[ps.Items, ps.Items], float | None]:
    def difference(first: ps.Items, second: ps.Items) -> float | None:
        a = ps.rho_wc(first, quotas)
        b = ps.rho_wc(second, quotas)
        return None if a is None or b is None else a - b

    return difference


def rho_wc_deltas(
    arm: ps.Items,
    b0: ps.Items,
    b0_probe: ps.Items,
    quotas: Mapping[str, int],
    draws: ps.ImageDraws,
    *,
    level: float,
) -> Deltas:
    """Computes delta_s and delta_p with their paired bootstrap bounds.

    Args:
        arm: The arm's readout s items on the set.
        b0: B0's readout s items on the set.
        b0_probe: The B0 probe (H_lin) items on the set.
        quotas: The set's quota map.
        draws: The set's `phase5_metrics.set_draws`, shared by both deltas.
        level: The test level alpha/m.

    Returns:
        Both contrasts, each with its two-sided (1 - level) percentile
        interval, whose lower end is the 100 x level / 2 percentile.

    Raises:
        ValueError: An item image is not in the draws, or a category is not
            in `quotas`.
    """
    difference = _rho_difference(quotas)
    interval_level = 1.0 - level
    return Deltas(
        level=level,
        delta_s=phase5_metrics.paired_contrast(
            difference, draws, arm, b0, level=interval_level
        ),
        delta_p=phase5_metrics.paired_contrast(
            difference, draws, arm, b0_probe, level=interval_level
        ),
    )


@dataclasses.dataclass(frozen=True)
class Bound:
    """A contrast's point and its percentile interval.

    Attributes:
        point: The contrast on the original items, or None.
        low: Lower end of the interval, or None when undefined.
        high: Upper end of the interval, or None when undefined.
        undefined: Number of undefined replicates.
    """

    point: float | None
    low: float | None
    high: float | None
    undefined: int


def _bound(contrast: phase5_metrics.Contrast) -> Bound:
    return Bound(
        point=contrast.point,
        low=contrast.interval.low,
        high=contrast.interval.high,
        undefined=contrast.interval.undefined,
    )


@dataclasses.dataclass(frozen=True)
class IuTest:
    """An intersection-union test on delta_s and delta_p (H2 or H3).

    Attributes:
        level: The test level alpha/m.
        min_point: The margin min(delta_s, delta_p) must reach (H2), or
            None (H3).
        delta_s: rho_wc(arm, s) - rho_wc(B0, s).
        delta_p: rho_wc(arm, s) - rho_wc(B0 probe).
        reasons: Each failed condition, empty when the test passes.
    """

    level: float
    min_point: float | None
    delta_s: Bound
    delta_p: Bound
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether every condition holds."""
        return not self.reasons

    @property
    def percentile(self) -> float:
        """The percentile of the lower bound, 100 x level / 2."""
        return phase5_metrics.two_sided_percentiles(1.0 - self.level)[0]

    def as_dict(self) -> dict[str, Any]:
        """Returns the test with JSON types only."""
        return dataclasses.asdict(self) | {
            "reasons": list(self.reasons),
            "passed": self.passed,
            "percentile": self.percentile,
        }


def _iu_test(deltas: Deltas, min_point: float | None) -> IuTest:
    bounds = {
        "delta_s": _bound(deltas.delta_s),
        "delta_p": _bound(deltas.delta_p),
    }
    reasons = []
    for name, bound in bounds.items():
        if bound.point is None or not math.isfinite(bound.point):
            reasons.append(f"{name} point undefined")
        if bound.low is None:
            reasons.append(
                f"{name} interval undefined"
                f" ({bound.undefined} undefined replicates)"
            )
        elif not bound.low > 0.0:
            reasons.append(f"{name} lower bound {bound.low:g} not above 0")
    points = [b.point for b in bounds.values()]
    if min_point is not None and all(
        p is not None and math.isfinite(p) for p in points
    ):
        smallest = min(p for p in points if p is not None)
        if smallest < min_point - _ROUNDING:
            reasons.append(
                f"min(delta_s, delta_p) {smallest:g} below {min_point:g}"
            )
    return IuTest(
        level=deltas.level,
        min_point=min_point,
        delta_s=bounds["delta_s"],
        delta_p=bounds["delta_p"],
        reasons=tuple(reasons),
    )


def h2_test(deltas: Deltas) -> IuTest:
    """Applies H2 (protocol line 105) to the T1 deltas at their level.

    Passes when both lower bounds are defined and strictly above 0 and
    min(delta_s, delta_p) is at least H2_MIN_POINT (up to float rounding).

    Args:
        deltas: `rho_wc_deltas` on T1 at the test level alpha/m.

    Returns:
        The test and why it failed.
    """
    return _iu_test(deltas, H2_MIN_POINT)


def h3_test(deltas: Deltas) -> IuTest:
    """Applies H3 (protocol line 106) to the T3 deltas at their level.

    Args:
        deltas: `rho_wc_deltas` on T3 (all 10 categories) at the test
            level alpha/m.

    Returns:
        The test; both lower bounds must be above 0, with no margin.
    """
    return _iu_test(deltas, None)


@dataclasses.dataclass(frozen=True)
class H4Result:
    """H4: the arm against C* and every parity-failed encoder at or above.

    Attributes:
        tests: The McNemar tests, C* first.
    """

    tests: tuple[McNemar, ...]

    @property
    def passed(self) -> bool:
        """Whether every test passes (intersection-union)."""
        return bool(self.tests) and all(t.passed for t in self.tests)

    def as_dict(self) -> dict[str, Any]:
        """Returns the result with JSON types only."""
        return {
            "passed": self.passed,
            "tests": [t.as_dict() for t in self.tests],
        }


@dataclasses.dataclass(frozen=True)
class StepAContext:
    """The step-A results step B reads (protocol line 60).

    Attributes:
        kill_rule: The step-A kill rule.
        labels: C* and the parity-failed labels.
    """

    kill_rule: pd.KillRule
    labels: pd.ParityLabels

    @classmethod
    def from_decision(cls, record: Mapping[str, Any]) -> "StepAContext":
        """Reads the context from the step-A decision.json record.

        Args:
            record: The parsed record with `kill_rule` and `parity_labels`.

        Returns:
            The context.
        """

        def pairs(
            rows: Sequence[Mapping[str, Any]],
        ) -> tuple[tuple[str, int], ...]:
            return tuple((r["name"], int(r["t2_correct"])) for r in rows)

        labels = record["parity_labels"]
        return cls(
            kill_rule=pd.KillRule(pairs(record["kill_rule"]["firing"])),
            labels=pd.ParityLabels(
                c_star=labels["c_star"],
                c_star_t2=int(labels["c_star_t2"]),
                failed=pairs(labels["failed"]),
                at_or_above_c_star=tuple(labels["at_or_above_c_star"]),
            ),
        )


def _check_t2(name: str, correct: BoolArray) -> None:
    if correct.shape != (pd.T2_ITEMS,):
        raise ValueError(f"{name} T2 must hold {pd.T2_ITEMS} items")


def _check_t3(name: str, items: ps.Items) -> None:
    if len(items.score) != T3_SCORED_ITEMS:
        raise ValueError(f"{name} T3 must hold {T3_SCORED_ITEMS} items")


@dataclasses.dataclass(frozen=True)
class References:
    """The fixed comparators and bootstrap inputs every arm shares.

    Attributes:
        b0_t2: Whether B0 gets each T2 item right.
        b0_t1: B0's readout s items on T1.
        b0_probe_t1: The B0 probe (H_lin) items on T1.
        b0_t3: B0's readout s items on T3.
        b0_probe_t3: The B0 probe items on T3.
        c_star_t2: Whether C* gets each T2 item right.
        parity_failed_t2: T2 correctness of each parity-failed encoder at
            or above C*, keyed by name.
        t1_quotas: The T1 quota map.
        t3_quotas: The T3 quota map (10 categories).
        t1_draws: The T1 `set_draws`.
        t3_draws: The T3 `set_draws`.
        context: The step-A context.

    Raises:
        ValueError: A T2 vector does not hold 491 items, C*'s count is not
            its step-A T2, the parity-failed vectors are not the step-A ones
            at or above C*, or T3 is not the 1,728 scored items in 10
            categories.
    """

    b0_t2: BoolArray
    b0_t1: ps.Items
    b0_probe_t1: ps.Items
    b0_t3: ps.Items
    b0_probe_t3: ps.Items
    c_star_t2: BoolArray
    parity_failed_t2: Mapping[str, BoolArray]
    t1_quotas: Mapping[str, int]
    t3_quotas: Mapping[str, int]
    t1_draws: ps.ImageDraws
    t3_draws: ps.ImageDraws
    context: StepAContext

    def __post_init__(self) -> None:
        """Converts the T2 vectors to arrays and checks them."""
        for field in ("b0_t2", "c_star_t2"):
            value = np.asarray(getattr(self, field), dtype=np.bool_)
            _check_t2(field, value)
            object.__setattr__(self, field, value)
        failed = {
            name: np.asarray(v, dtype=np.bool_)
            for name, v in self.parity_failed_t2.items()
        }
        for name, value in failed.items():
            _check_t2(name, value)
        object.__setattr__(self, "parity_failed_t2", failed)
        labels = self.context.labels
        if int(self.c_star_t2.sum()) != labels.c_star_t2:
            raise ValueError(
                f"C* T2 {int(self.c_star_t2.sum())} is not the step-A"
                f" {labels.c_star_t2}"
            )
        expected = dict(labels.failed)
        if set(failed) != set(labels.at_or_above_c_star) or any(
            int(v.sum()) != expected[name] for name, v in failed.items()
        ):
            raise ValueError(
                "parity-failed T2 vectors must be the step-A encoders at or"
                f" above C*: {list(labels.at_or_above_c_star)}"
            )
        if len(self.t3_quotas) != T3_CATEGORIES:
            raise ValueError(f"T3 needs all {T3_CATEGORIES} categories")
        _check_t3("B0", self.b0_t3)
        _check_t3("B0 probe", self.b0_probe_t3)


@dataclasses.dataclass(frozen=True)
class ArmInputs:
    """One arm's scored outputs and guard verdict.

    Attributes:
        name: The arm, one of SINGLE_EMBEDDING_ARMS.
        t2_correct: Whether the arm gets each T2 item right.
        t1: The arm's readout s items on T1.
        t3: The arm's readout s items on T3.
        d_b_rho_wc: The arm's D_b `rho_wc` with readout s (selection).
        guards_passed: Whether both guards hold (the guard module).
    """

    name: str
    t2_correct: BoolArray
    t1: ps.Items
    t3: ps.Items
    d_b_rho_wc: float | None
    guards_passed: bool


@dataclasses.dataclass(frozen=True)
class ArmResult:
    """One arm's H1 to H4 sequence; None marks a hypothesis not run.

    Attributes:
        name: The arm.
        level: The test level alpha/m.
        h1: McNemar against B0 on T2.
        h2: The T1 intersection-union test.
        h3: The T3 intersection-union test.
        h4: The tests against C* and the parity-failed encoders.
        guards_passed: Whether both guards hold.
        d_b_rho_wc: The arm's D_b `rho_wc` with readout s.
        t2_correct: The arm's T2 out of 491.
        replicates: Bootstrap replicates per named set.
    """

    name: str
    level: float
    h1: McNemar | None
    h2: IuTest | None
    h3: IuTest | None
    h4: H4Result | None
    guards_passed: bool
    d_b_rho_wc: float | None
    t2_correct: int
    replicates: Mapping[str, int] = dataclasses.field(default_factory=dict)

    def _results(self) -> dict[str, McNemar | IuTest | H4Result | None]:
        return dict(
            zip(HYPOTHESES, (self.h1, self.h2, self.h3, self.h4), strict=True)
        )

    @property
    def first_failure(self) -> str | None:
        """The hypothesis the sequence stopped at, or None."""
        for name, result in self._results().items():
            if result is not None and not result.passed:
                return name
        return None

    @property
    def passes(self) -> bool:
        """An arm passes when H1 and H2 pass and both guards hold."""
        return (
            self.h1 is not None
            and self.h1.passed
            and self.h2 is not None
            and self.h2.passed
            and self.guards_passed
        )

    def as_dict(self) -> dict[str, Any]:
        """Returns the result with JSON types only."""
        results = self._results()
        return {
            "name": self.name,
            "level": self.level,
            **{
                h.lower(): None if r is None else r.as_dict()
                for h, r in results.items()
            },
            "first_failure": self.first_failure,
            "not_run": [h for h, r in results.items() if r is None],
            "guards_passed": self.guards_passed,
            "d_b_rho_wc": self.d_b_rho_wc,
            "t2_correct": self.t2_correct,
            "passes": self.passes,
            "replicates": dict(self.replicates),
        }


def evaluate_arm(arm: ArmInputs, refs: References, family: Family) -> ArmResult:
    """Runs one arm's H1, H2, H3, H4 at alpha/m until its first failure.

    A hypothesis after the first failure is never computed, so its inputs
    are never read.

    Args:
        arm: The arm's outputs.
        refs: The shared comparators.
        family: Family F, fixed before this call.

    Returns:
        The arm's sequence, guards, D_b `rho_wc` and T2.

    Raises:
        ValueError: m = 0, the arm is not in F, or an input has the wrong
            size.
    """
    level = family.level
    if level is None:
        raise ValueError("m = 0: no test is read for family F")
    if arm.name not in family.members:
        raise ValueError(f"{arm.name} is not in family F {family.members}")
    t2 = np.asarray(arm.t2_correct, dtype=np.bool_)
    _check_t2(arm.name, t2)
    _check_t3(arm.name, arm.t3)
    labels = refs.context.labels
    h2: IuTest | None = None
    h3: IuTest | None = None
    h4: H4Result | None = None
    h1 = mcnemar(t2, refs.b0_t2, other="B0", level=level)
    if h1.passed:
        h2 = h2_test(
            rho_wc_deltas(
                arm.t1,
                refs.b0_t1,
                refs.b0_probe_t1,
                refs.t1_quotas,
                refs.t1_draws,
                level=level,
            )
        )
    if h2 is not None and h2.passed:
        h3 = h3_test(
            rho_wc_deltas(
                arm.t3,
                refs.b0_t3,
                refs.b0_probe_t3,
                refs.t3_quotas,
                refs.t3_draws,
                level=level,
            )
        )
    if h3 is not None and h3.passed:
        others = [(labels.c_star, refs.c_star_t2)] + [
            (name, refs.parity_failed_t2[name])
            for name in labels.at_or_above_c_star
        ]
        h4 = H4Result(
            tuple(
                mcnemar(t2, correct, other=name, level=level)
                for name, correct in others
            )
        )
    return ArmResult(
        name=arm.name,
        level=level,
        h1=h1,
        h2=h2,
        h3=h3,
        h4=h4,
        guards_passed=arm.guards_passed,
        d_b_rho_wc=arm.d_b_rho_wc,
        t2_correct=int(t2.sum()),
        replicates={
            "T1": len(refs.t1_draws.multiplicities),
            "T3": len(refs.t3_draws.multiplicities),
        },
    )


@dataclasses.dataclass(frozen=True)
class PaissComparison:
    """T2 against Paiss's published 410/540 (protocol line 116).

    Both tests treat the samples as independent, so the p-values are
    approximate: the 491 items are a subset of Paiss's 540.

    Attributes:
        t2_correct: The arm's T2.
        items: The T2 items scored, 491.
        z: The pooled two-proportion z statistic, arm minus Paiss.
        z_p: Its one-sided p (arm above Paiss).
        fisher_p: Fisher's exact one-sided p, reported next to it.
    """

    t2_correct: int
    items: int
    z: float
    z_p: float
    fisher_p: float

    @property
    def above_paiss(self) -> bool:
        """Whether the z-test is significant at PAISS_TEST_LEVEL."""
        return self.z_p < PAISS_TEST_LEVEL

    @property
    def dominance(self) -> bool:
        """Above Paiss whatever the 49 missing items were (a bound)."""
        return self.t2_correct >= DOMINANCE_T2

    def as_dict(self) -> dict[str, Any]:
        """Returns the comparison with JSON types only."""
        return dataclasses.asdict(self) | {
            "paiss": {"correct": PAISS_CORRECT, "items": PAISS_ITEMS},
            "test_level": PAISS_TEST_LEVEL,
            "above_paiss": self.above_paiss,
            "dominance_bound": DOMINANCE_T2,
            "dominance": self.dominance,
        }


def paiss_comparison(
    t2_correct: int, items: int = pd.T2_ITEMS
) -> PaissComparison:
    """Compares a T2 count with Paiss's 410/540.

    Args:
        t2_correct: The arm's T2 correct count.
        items: The T2 items scored.

    Returns:
        The pooled one-sided z-test and Fisher's exact one-sided p.
    """
    x, n = t2_correct, items
    pooled = (x + PAISS_CORRECT) / (n + PAISS_ITEMS)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / PAISS_ITEMS))
    z = (x / n - PAISS_CORRECT / PAISS_ITEMS) / se
    table = [[x, n - x], [PAISS_CORRECT, PAISS_ITEMS - PAISS_CORRECT]]
    fisher = stats.fisher_exact(table, alternative="greater")
    return PaissComparison(
        t2_correct=x,
        items=n,
        z=float(z),
        z_p=float(stats.norm.sf(z)),
        fisher_p=float(fisher.pvalue),
    )


@dataclasses.dataclass(frozen=True)
class CdResult:
    """The CD arm against B0 on T1, run only when an arm passes.

    Attributes:
        h2: The H2 test of CD at level alpha/m.
        cd_minus_dm: CD minus DM, reported with it.
    """

    h2: IuTest
    cd_minus_dm: float | None

    def as_dict(self) -> dict[str, Any]:
        """Returns the result with JSON types only."""
        return {"h2": self.h2.as_dict(), "cd_minus_dm": self.cd_minus_dm}


def count_aware_mrr(
    similarity: npt.ArrayLike,
    count: npt.ArrayLike,
    category: npt.ArrayLike,
) -> float | None:
    """Computes the count-aware retrieval MRR on T1 (secondary).

    For each category and count N in 2..10, the category's images are
    ranked by similarity to the count caption, descending (ties keep the
    item order); the reciprocal rank of the first exact-count image is
    averaged over the (category, N) pairs that have one.

    Args:
        similarity: Similarity of each item to its category's 9 count
            captions, N = 2..10, shape (items, 9).
        count: Ground-truth count of each item.
        category: Category of each item.

    Returns:
        The mean reciprocal rank, or None when no pair has an exact-count
        image.

    Raises:
        ValueError: `similarity` is not (items, 9).
    """
    sim = np.asarray(similarity, dtype=np.float64)
    counts = np.asarray(count, dtype=np.int64)
    cats = np.asarray(category, dtype=np.str_)
    if sim.shape != (len(counts), len(ps.RANKING_COUNTS)):
        raise ValueError("similarity must have shape (items, 9)")
    ranks = []
    for name in np.unique(cats):
        rows = np.flatnonzero(cats == name)
        for column, n in enumerate(ps.RANKING_COUNTS):
            order = rows[np.argsort(-sim[rows, column], kind="stable")]
            hits = np.flatnonzero(counts[order] == n)
            if len(hits):
                ranks.append(1.0 / (hits[0] + 1))
    return float(np.mean(ranks)) if ranks else None


@dataclasses.dataclass(frozen=True)
class Secondary:
    """The secondary metrics of protocol line 111 (no decision role).

    Attributes:
        transfer_t3: `rho_wc` on the T3 transfer subset.
        count_mrr_t1: Count-aware retrieval MRR on T1.
        partial_wc_t1: `partial_wc` on T1.
        unweighted_t1: Unweighted `rho_wc` on T1.
        unweighted_t3: Unweighted `rho_wc` on T3.
    """

    transfer_t3: phase5_metrics.RhoWc
    count_mrr_t1: float | None
    partial_wc_t1: float | None
    unweighted_t1: float | None
    unweighted_t3: float | None

    def as_dict(self) -> dict[str, Any]:
        """Returns the metrics with JSON types only."""
        return dataclasses.asdict(self) | {
            "transfer_categories": list(TRANSFER_CATEGORIES)
        }


def secondary_metrics(
    t1: ps.Items,
    t3: ps.Items,
    t1_quotas: Mapping[str, int],
    t3_quotas: Mapping[str, int],
    t1_count_similarity: npt.ArrayLike,
) -> Secondary:
    """Computes one encoder's secondary metrics.

    Args:
        t1: Readout s items on T1 with their control columns.
        t3: Readout s items on T3.
        t1_quotas: The T1 quota map.
        t3_quotas: The T3 quota map.
        t1_count_similarity: See `count_aware_mrr`, one row per T1 item.

    Returns:
        The secondary metrics.

    Raises:
        ValueError: The T1 items carry no controls, or a transfer category
            is not in `t3_quotas`.
    """
    missing = set(TRANSFER_CATEGORIES) - set(t3_quotas)
    if missing:
        raise ValueError(
            f"T3 quotas lack transfer categories {sorted(missing)}"
        )
    transfer = t3.take(
        np.flatnonzero(np.isin(t3.category, TRANSFER_CATEGORIES))
    )
    return Secondary(
        transfer_t3=phase5_metrics.rho_wc_report(
            transfer, {c: t3_quotas[c] for c in TRANSFER_CATEGORIES}
        ),
        count_mrr_t1=count_aware_mrr(
            t1_count_similarity, t1.count, t1.category
        ),
        partial_wc_t1=ps.partial_wc(t1, t1_quotas),
        unweighted_t1=phase5_metrics.rho_wc_report(t1, t1_quotas).unweighted,
        unweighted_t3=phase5_metrics.rho_wc_report(t3, t3_quotas).unweighted,
    )


@dataclasses.dataclass(frozen=True)
class StepBDecision:
    """The step-B decision record.

    Attributes:
        family: Family F.
        arms: Each arm's sequence, in family order.
        context: The step-A context.
        passing: The arms that pass, in family order.
        selected: The passing arm with the highest D_b `rho_wc`, or None.
        tier: "A", "B" or "C".
        tier_reasons: Why a higher tier was not reached.
        paiss: The selected arm's comparison with Paiss, or None.
        cd: The CD result, or None when CD did not run.
        secondary: Secondary metrics by encoder name.
    """

    family: Family
    arms: tuple[ArmResult, ...]
    context: StepAContext
    passing: tuple[str, ...]
    selected: str | None
    tier: str
    tier_reasons: tuple[str, ...]
    paiss: PaissComparison | None
    cd: CdResult | None
    secondary: Mapping[str, Secondary]

    @property
    def kill_rule_sentence(self) -> str | None:
        """The shared-result sentence when the step-A kill rule fired."""
        rule = self.context.kill_rule
        if not rule.fired:
            return None
        shared = ", ".join(
            f"{name} (T2 {t2}/{pd.T2_ITEMS})" for name, t2 in rule.firing_t2
        )
        return (
            "The step-A kill rule fired: the T2 result is shared with"
            f" {shared} (no novelty); the SOTA claim rests on H4."
        )

    @property
    def parity_sentences(self) -> tuple[str, ...]:
        """Each parity-failed encoder with its T2 and label."""
        return self.context.labels.sentences()

    @property
    def cd_passes_h2(self) -> bool | None:
        """Whether CD passes H2 against B0, or None when CD did not run."""
        return None if self.cd is None else self.cd.h2.passed

    @property
    def generalization_claim(self) -> bool:
        """Tier A and CD passing H2: generalizes to unseen categories."""
        return self.tier == "A" and bool(self.cd_passes_h2)

    def as_dict(self) -> dict[str, Any]:
        """Returns the record with JSON types only."""
        return {
            "alpha": ALPHA,
            "family": self.family.as_dict(),
            "arms": [a.as_dict() for a in self.arms],
            "passing": list(self.passing),
            "selected": self.selected,
            "tier": self.tier,
            "tier_reasons": list(self.tier_reasons),
            "tier_a_min_t2": TIER_A_MIN_T2,
            "t2_items": pd.T2_ITEMS,
            "paiss": None if self.paiss is None else self.paiss.as_dict(),
            "kill_rule": self.context.kill_rule.as_dict(),
            "kill_rule_sentence": self.kill_rule_sentence,
            "parity_labels": self.context.labels.as_dict(),
            "parity_sentences": list(self.parity_sentences),
            "cd": None if self.cd is None else self.cd.as_dict(),
            "cd_passes_h2": self.cd_passes_h2,
            "generalization_claim": self.generalization_claim,
            "secondary": {
                name: s.as_dict() for name, s in self.secondary.items()
            },
        }


def _tier_a_reasons(arm: ArmResult) -> tuple[str, ...]:
    reasons = []
    if not arm.h3 or not arm.h3.passed:
        reasons.append("H3 failed or not run")
    if not arm.h4 or not arm.h4.passed:
        reasons.append("H4 failed or not run")
    if arm.t2_correct < TIER_A_MIN_T2:
        reasons.append(
            f"T2 {arm.t2_correct}/{pd.T2_ITEMS} below {TIER_A_MIN_T2}"
        )
    return tuple(reasons)


def step_b_decision(
    family: Family,
    arms: Sequence[ArmResult],
    context: StepAContext,
    *,
    cd: CdResult | None = None,
    secondary: Mapping[str, Secondary] | None = None,
) -> StepBDecision:
    """Applies pass, selection and the claim tiers.

    Tier A: the selected arm passes, H3 and H4 pass and T2 is at least
    TIER_A_MIN_T2. Tier B: an arm passes, Tier A not met. Tier C: no arm
    passes, or m = 0. Selection ties on D_b `rho_wc` go to the name.

    Args:
        family: Family F.
        arms: One `evaluate_arm` result per member of F.
        context: The step-A context.
        cd: The CD result, when an arm passed and CD ran.
        secondary: Secondary metrics by encoder name.

    Returns:
        The decision record.

    Raises:
        ValueError: The results do not cover F once each, a result or the
            CD test is not at level alpha/m, or a passing arm has no finite
            D_b `rho_wc`.
    """
    by_name = {a.name: a for a in arms}
    if len(by_name) != len(arms) or set(by_name) != set(family.members):
        raise ValueError(
            f"results must cover family F {family.members} once each"
        )
    level = family.level
    for arm in arms:
        if level is None or not _same_level(arm.level, level):
            raise ValueError(f"{arm.name} was not tested at level alpha/m")
    if cd is not None and (
        level is None or not _same_level(cd.h2.level, level)
    ):
        raise ValueError("CD H2 must be tested at level alpha/m")
    ordered = tuple(by_name[name] for name in family.members)
    passing = tuple(a for a in ordered if a.passes)
    if any(
        a.d_b_rho_wc is None or not math.isfinite(a.d_b_rho_wc) for a in passing
    ):
        raise ValueError(
            "a passing arm needs a finite D_b rho_wc for selection"
        )
    selected = (
        min(passing, key=lambda a: (-(a.d_b_rho_wc or 0.0), a.name))
        if passing
        else None
    )
    reasons: tuple[str, ...]
    if family.m == 0:
        tier, reasons = "C", ("m = 0: no test is read",)
    elif selected is None:
        tier, reasons = "C", ("no arm passes",)
    else:
        reasons = _tier_a_reasons(selected)
        tier = "B" if reasons else "A"
    return StepBDecision(
        family=family,
        arms=ordered,
        context=context,
        passing=tuple(a.name for a in passing),
        selected=None if selected is None else selected.name,
        tier=tier,
        tier_reasons=reasons,
        paiss=None
        if selected is None
        else paiss_comparison(selected.t2_correct),
        cd=cd,
        secondary=dict(secondary or {}),
    )
