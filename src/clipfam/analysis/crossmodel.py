"""Statistics across checkpoints grouped by lineage, for the Phase 3 rule.

The random-intercept model, the lineage sign test, the Holm adjustment and
the counting rule follow section 6 of the Phase 3 design. Thresholds live in
``phase3_decision``; this module returns statistics only.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Literal

import numpy as np
from scipy import optimize
from scipy import stats

from clipfam import phase3_registry

type Alternative = Literal["greater", "less"]
_ALTERNATIVES = ("greater", "less")


@dataclasses.dataclass(frozen=True)
class RandomIntercept:
    """REML fit of ``y_m = mu + u_lineage + e_m`` and its one-sided test.

    Attributes:
        mu: GLS mean, or None when the test is undefined: fewer than two
            lineages, no spread, or an optimizer that did not converge.
        se: Standard error of mu.
        t: mu divided by se.
        df: Lineages minus 1.
        p: One-sided p value under the stated alternative, or None.
        var_lineage: REML variance of the lineage intercepts.
        var_residual: REML residual variance.
        n_models: Checkpoints with a defined value.
        n_lineages: Lineages with at least one defined value.
        alternative: "greater" tests mu > 0, "less" tests mu < 0.
        converged: Whether L-BFGS-B reported success; False without a fit.
        message: The optimizer message, or why no fit was run.
    """

    mu: float | None
    se: float | None
    t: float | None
    df: int
    p: float | None
    var_lineage: float | None
    var_residual: float | None
    n_models: int
    n_lineages: int
    alternative: str
    converged: bool
    message: str


@dataclasses.dataclass(frozen=True)
class SignTest:
    """Exact one-sided sign test on lineage medians.

    Attributes:
        medians: Median of the defined values per lineage.
        positive: Lineages with a median above 0.
        negative: Lineages with a median below 0.
        p: One-sided binomial p value, or None with no nonzero median.
        alternative: "greater" or "less".
    """

    medians: Mapping[str, float]
    positive: int
    negative: int
    p: float | None
    alternative: str


@dataclasses.dataclass(frozen=True)
class Count:
    """Counting rule: passing checkpoints and the lineages they span.

    Attributes:
        passing: Passing checkpoints, in input order.
        lineages: Distinct lineages of the passing checkpoints.
        missing: Checkpoints of the lineage map without a result.
        total_models: Checkpoints in the lineage map.
        total_lineages: Lineages in the lineage map.
    """

    passing: tuple[str, ...]
    lineages: tuple[str, ...]
    missing: tuple[str, ...]
    total_models: int
    total_lineages: int


def _check_names(names: Sequence[str], lineages: Mapping[str, str]) -> None:
    unknown = [name for name in names if name not in lineages]
    if unknown:
        raise ValueError(f"Checkpoints without a lineage: {unknown}")


def _check_alternative(alternative: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}"
        )


def _grouped(
    values: Mapping[str, float | None], lineages: Mapping[str, str]
) -> dict[str, list[float]]:
    _check_names(list(values), lineages)
    groups: dict[str, list[float]] = {}
    for name, value in values.items():
        if value is not None and math.isfinite(value):
            groups.setdefault(lineages[name], []).append(float(value))
    return groups


def _reml_terms(
    groups: Sequence[np.ndarray], var_lineage: float, var_residual: float
) -> tuple[float, float, float]:
    """Returns the negative restricted log-likelihood, mu and the weight."""
    totals = [var_residual + len(y) * var_lineage for y in groups]
    weight = sum(
        len(y) / total for y, total in zip(groups, totals, strict=True)
    )
    mu = (
        sum(
            float(y.sum()) / total
            for y, total in zip(groups, totals, strict=True)
        )
        / weight
    )
    log_det = sum(
        (len(y) - 1) * math.log(var_residual) + math.log(total)
        for y, total in zip(groups, totals, strict=True)
    )
    quadratic = 0.0
    for y, total in zip(groups, totals, strict=True):
        r = y - mu
        quadratic += (
            float(r @ r) - var_lineage / total * float(r.sum()) ** 2
        ) / var_residual
    return 0.5 * (log_det + math.log(weight) + quadratic), mu, weight


def random_intercept_test(
    values: Mapping[str, float | None],
    lineages: Mapping[str, str] = phase3_registry.PHASE3_LINEAGES,
    *,
    alternative: Alternative,
) -> RandomIntercept:
    """Fits the random-intercept model by REML and tests mu one-sided.

    The two log variances are optimized with L-BFGS-B from half the sample
    variance each. mu is the GLS mean, its standard error is
    ``(sum_l n_l / (s2_e + n_l * s2_u)) ** -0.5``, and the test is a t with
    lineages minus 1 degrees of freedom. Undefined or non-finite values are
    left out of the fit.

    Args:
        values: Per-checkpoint scalar y_m; None marks an undefined value.
        lineages: Lineage of every checkpoint that may appear in values.
        alternative: "greater" for mu > 0, "less" for mu < 0.

    Returns:
        RandomIntercept; mu and p are None with fewer than two lineages, no
        spread in the defined values, or a fit that did not converge.

    Raises:
        ValueError: A checkpoint has no lineage or the alternative is not
            "greater" or "less".
    """
    _check_alternative(alternative)
    grouped = _grouped(values, lineages)
    groups = [np.asarray(items) for items in grouped.values()]
    n_models = sum(len(y) for y in groups)
    df = len(groups) - 1
    pooled = np.concatenate(groups) if groups else np.zeros(0)
    variance = float(np.var(pooled, ddof=1)) if n_models > 1 else 0.0
    undefined = functools.partial(
        RandomIntercept,
        None,
        None,
        None,
        df,
        None,
        None,
        None,
        n_models,
        len(groups),
        alternative,
    )
    if len(groups) < 2 or not variance > 0:
        return undefined(
            False, "not fitted: fewer than two lineages or no spread"
        )
    start = np.full(2, math.log(variance / 2))
    fit = optimize.minimize(
        lambda logs: _reml_terms(groups, math.exp(logs[0]), math.exp(logs[1]))[
            0
        ],
        start,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10_000},
    )
    message = str(fit.message)
    if not fit.success:
        return undefined(False, message)
    var_lineage, var_residual = (math.exp(item) for item in fit.x)
    _, mu, weight = _reml_terms(groups, var_lineage, var_residual)
    se = weight**-0.5
    t = mu / se
    p = stats.t.sf(t, df) if alternative == "greater" else stats.t.cdf(t, df)
    return RandomIntercept(
        mu=mu,
        se=se,
        t=t,
        df=df,
        p=float(p),
        var_lineage=var_lineage,
        var_residual=var_residual,
        n_models=n_models,
        n_lineages=len(groups),
        alternative=alternative,
        converged=True,
        message=message,
    )


def lineage_sign_test(
    values: Mapping[str, float | None],
    lineages: Mapping[str, str] = phase3_registry.PHASE3_LINEAGES,
    *,
    alternative: Alternative,
) -> SignTest:
    """Exact one-sided sign test on the median of each lineage.

    Lineages whose median is exactly 0 are dropped, as in the usual sign
    test. Lineages without a defined value do not enter.

    Args:
        values: Per-checkpoint scalar; None marks an undefined value.
        lineages: Lineage of every checkpoint that may appear in values.
        alternative: "greater" counts positive medians, "less" negative.

    Returns:
        SignTest with the binomial p value at probability 0.5.

    Raises:
        ValueError: A checkpoint has no lineage or the alternative is not
            "greater" or "less".
    """
    _check_alternative(alternative)
    medians = {
        lineage: float(np.median(items))
        for lineage, items in _grouped(values, lineages).items()
    }
    positive = sum(value > 0 for value in medians.values())
    negative = sum(value < 0 for value in medians.values())
    trials = positive + negative
    p = None
    if trials:
        successes = positive if alternative == "greater" else negative
        p = float(
            stats.binomtest(
                successes, trials, 0.5, alternative="greater"
            ).pvalue
        )
    return SignTest(medians, positive, negative, p, alternative)


def holm(p_values: Sequence[float | None]) -> tuple[float | None, ...]:
    """Holm step-down adjustment over all given p values.

    An undefined p value counts as 1 for the adjustment of the others, so
    the family size never shrinks, and stays undefined itself.

    Args:
        p_values: Raw p values in a fixed order; None marks undefined.

    Returns:
        Adjusted p values in the input order, capped at 1.
    """
    raw = [1.0 if p is None else p for p in p_values]
    size = len(raw)
    adjusted = [0.0] * size
    running = 0.0
    for rank, index in enumerate(sorted(range(size), key=raw.__getitem__)):
        running = max(running, min(1.0, (size - rank) * raw[index]))
        adjusted[index] = running
    return tuple(
        None if p is None else value
        for p, value in zip(p_values, adjusted, strict=True)
    )


def count_passing(
    passed: Mapping[str, bool | None],
    lineages: Mapping[str, str] = phase3_registry.PHASE3_LINEAGES,
) -> Count:
    """Counts passing checkpoints and the lineages they span.

    A checkpoint of the lineage map without a result, or with None, counts
    as failing; the totals always come from the lineage map.

    Args:
        passed: Pass flag per checkpoint.
        lineages: Lineage of every decision checkpoint.

    Returns:
        Count with the passing checkpoints and their lineages.

    Raises:
        ValueError: A checkpoint has no lineage.
    """
    _check_names(list(passed), lineages)
    passing = tuple(name for name, flag in passed.items() if flag is True)
    return Count(
        passing=passing,
        lineages=tuple(dict.fromkeys(lineages[name] for name in passing)),
        missing=tuple(name for name in lineages if name not in passed),
        total_models=len(lineages),
        total_lineages=len(set(lineages.values())),
    )
