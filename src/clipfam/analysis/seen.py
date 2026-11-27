"""Held-out text embedding analysis for exposure."""

from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses

import numpy as np
from numpy import typing as npt
from scipy import stats
from sklearn import linear_model
from sklearn import model_selection

from clipfam.analysis import _arrays

UNKNOWN_SUPERSENSE = "unknown"

_METHODS = ("ridge", "difference_of_means")
_SCHEMES = ("kfold", "logo")
_RIDGE_ALPHAS = np.logspace(-4, 4, 9)


@dataclasses.dataclass(frozen=True)
class WithinGroup:
    """Groupwise correlations or thresholds and their mean statistic."""

    per_group: dict[str, float | None]
    mean: float | None


@dataclasses.dataclass(frozen=True)
class SpearmanBand:
    """Absolute 95th percentiles and signed null samples."""

    overall: float | None
    within_group: WithinGroup
    overall_samples: tuple[float | None, ...]
    within_group_mean_samples: tuple[float | None, ...]
    per_group_samples: dict[str, tuple[float | None, ...]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass(frozen=True)
class SchemeResult:
    """Held-out metrics for one fold scheme."""

    overall: float | None
    within_group: WithinGroup
    partial_spearman: float | None
    permutation_null: SpearmanBand
    partial_spearman_n: int


@dataclasses.dataclass(frozen=True)
class MethodResult:
    """A full-data direction for transfer and metrics from held-out folds."""

    direction: _arrays.FloatArray
    schemes: dict[str, SchemeResult]


@dataclasses.dataclass(frozen=True)
class SeenResult:
    """Text exposure results for both methods and CV schemes."""

    methods: dict[str, MethodResult]
    random_band: SpearmanBand
    control_spearman: dict[str, float | None]
    control_within_group: dict[str, WithinGroup]

    def to_dict(self) -> dict[str, object]:
        """Export correlations, null samples and directions for JSON."""
        data = dataclasses.asdict(self)
        methods = data["methods"]
        for method in methods.values():
            method["direction"] = method["direction"].tolist()
        return data


def _directions(
    x: _arrays.FloatArray, y: _arrays.FloatArray, method: str
) -> _arrays.FloatArray:
    if method == "ridge":
        if len(x) < 2:
            return np.zeros((y.shape[1], x.shape[1]))
        # Inner leave-one-out CV shares a decomposition across null targets.
        model = linear_model.RidgeCV(
            alphas=_RIDGE_ALPHAS, alpha_per_target=True, gcv_mode="svd"
        ).fit(x, y)
        weights = np.asarray(model.coef_, dtype=np.float64).reshape(
            y.shape[1], x.shape[1]
        )
    elif method == "difference_of_means":
        lower, upper = np.quantile(y, [1 / 3, 2 / 3], axis=0)
        low = y <= lower
        high = y >= upper
        weights = (high.T @ x) / high.sum(axis=0)[:, None] - (
            low.T @ x
        ) / low.sum(axis=0)[:, None]
    else:
        raise ValueError(f"Unknown direction method: {method}")
    weights[np.ptp(y, axis=0) == 0] = 0
    return _arrays.unit_rows(weights)


def fit_direction(
    x: npt.ArrayLike, y: npt.ArrayLike, method: str
) -> _arrays.FloatArray:
    """Fit an exposure direction from normalized embeddings.

    Args:
        x: Matrix of normalized embedding rows.
        y: One log count per row.
        method: Either ridge with inner leave-one-out CV, or
            difference_of_means between top and bottom terciles.

    Returns:
        A unit direction, or zeros when no direction is estimable.
    """
    direction = _directions(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64)[:, None],
        method,
    )
    return np.asarray(direction[0], dtype=np.float64)


def _folds(
    labels: npt.NDArray[np.generic], scheme: str, n_splits: int, seed: int
) -> Iterator[tuple[_arrays.Indices, _arrays.Indices]]:
    if scheme == "kfold":
        yield from model_selection.KFold(
            n_splits=min(n_splits, len(labels)), shuffle=True, random_state=seed
        ).split(labels)
    elif scheme == "logo":
        yield from model_selection.LeaveOneGroupOut().split(
            labels, groups=labels
        )
    else:
        raise ValueError(f"Unknown CV scheme: {scheme}")


def _oof_matrix(
    x: _arrays.FloatArray,
    y: _arrays.FloatArray,
    labels: npt.NDArray[np.generic],
    method: str,
    scheme: str,
    n_splits: int,
    seed: int,
) -> _arrays.FloatArray:
    scores = np.empty_like(y)
    for train, test in _folds(labels, scheme, n_splits, seed):
        directions = _directions(x[train], y[train], method)
        scores[test] = x[test] @ directions.T
    return scores


def out_of_fold_scores(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    method: str = "ridge",
    scheme: str = "kfold",
    n_splits: int = 5,
    seed: int = 0,
) -> _arrays.FloatArray:
    """Project each concept onto a direction fit without its test fold.

    Args:
        x: Matrix of normalized concept embeddings.
        y: One log count per concept.
        groups: Group labels for the leave-one-group-out scheme.
        method: Direction fitter passed to fit_direction.
        scheme: Either kfold (concept splits) or logo (group splits).
        n_splits: Number of concept folds for kfold.
        seed: Random seed for concept splits.

    Returns:
        Held-out projections, in the original row order.
    """
    return _oof_matrix(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64)[:, None],
        np.asarray(groups),
        method,
        scheme,
        n_splits,
        seed,
    )[:, 0]


def _correlations(
    x: _arrays.FloatArray, y: _arrays.FloatArray
) -> _arrays.FloatArray:
    centered_x = x - x.mean(axis=0)
    centered_y = y - y.mean(axis=0)
    denom = np.linalg.norm(centered_x, axis=0) * np.linalg.norm(
        centered_y, axis=0
    )
    return np.divide(
        np.sum(centered_x * centered_y, axis=0),
        denom,
        out=np.full_like(denom, np.nan),
        where=denom != 0,
    ).clip(-1, 1)


def _spearman_columns(
    x: _arrays.FloatArray, y: _arrays.FloatArray
) -> _arrays.FloatArray:
    return _correlations(stats.rankdata(x, axis=0), stats.rankdata(y, axis=0))


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def spearman(scores: npt.ArrayLike, y: npt.ArrayLike) -> float | None:
    """Compute rank correlation on finite pairs, or None if undefined."""
    values = np.asarray(scores, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(values) & np.isfinite(target)
    if np.count_nonzero(keep) < 2:
        return None
    return _finite(_spearman_columns(values[keep, None], target[keep, None])[0])


def _group_columns(
    scores: _arrays.FloatArray,
    y: _arrays.FloatArray,
    groups: npt.NDArray[np.generic],
    min_size: int,
) -> tuple[dict[str, _arrays.FloatArray], _arrays.FloatArray]:
    per_group = {
        name: _spearman_columns(scores[rows], y[rows])
        for name, rows in _arrays.group_indices(groups).items()
        if name != UNKNOWN_SUPERSENSE and len(rows) >= max(2, min_size)
    }
    if not per_group:
        return per_group, np.full(scores.shape[1], np.nan)
    values = np.stack(list(per_group.values()))
    counts = np.isfinite(values).sum(axis=0)
    means = np.divide(
        np.nansum(values, axis=0),
        counts,
        out=np.full(scores.shape[1], np.nan),
        where=counts != 0,
    )
    return per_group, means


def within_group_spearman(
    scores: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    min_size: int = 20,
) -> WithinGroup:
    """Summarize equally weighted within-group rank correlations.

    Args:
        scores: One score per concept.
        y: One log count per concept.
        groups: Group label per concept. Unknown supersenses are excluded.
        min_size: Minimum group size for reporting.

    Returns:
        Per-group correlations and mean over nonconstant eligible groups.
    """
    values = np.asarray(scores, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    labels = np.asarray(groups)
    keep = np.isfinite(values) & np.isfinite(target)
    per_group, means = _group_columns(
        values[keep, None], target[keep, None], labels[keep], min_size
    )
    return WithinGroup(
        {name: _finite(values[0]) for name, values in per_group.items()},
        _finite(means[0]),
    )


def _band(
    scores: _arrays.FloatArray,
    y: _arrays.FloatArray,
    groups: npt.NDArray[np.generic],
    min_size: int,
) -> SpearmanBand:
    overall = _spearman_columns(scores, y)
    per_group, means = _group_columns(scores, y, groups, min_size)

    def q95(values: _arrays.FloatArray) -> float | None:
        finite = values[np.isfinite(values)]
        return float(np.quantile(np.abs(finite), 0.95)) if finite.size else None

    def samples(values: _arrays.FloatArray) -> tuple[float | None, ...]:
        return tuple(map(_finite, values))

    return SpearmanBand(
        q95(overall),
        WithinGroup(
            {name: q95(values) for name, values in per_group.items()},
            q95(means),
        ),
        samples(overall),
        samples(means),
        {name: samples(values) for name, values in per_group.items()},
    )


def random_direction_band(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    n_directions: int = 100,
    seed: int = 0,
    *,
    min_size: int = 20,
) -> SpearmanBand:
    """Compare against uniformly sampled unit directions.

    Args:
        x: Matrix of normalized concept embeddings.
        y: One log count per concept.
        groups: Group label per concept.
        n_directions: Number of random directions.
        seed: Random seed for the directions.
        min_size: Minimum group size for reporting.

    Returns:
        Signed correlation samples and absolute 95th percentiles.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    directions = _arrays.unit_rows(
        np.random.default_rng(seed).normal(
            size=(n_directions, embeddings.shape[1])
        )
    )
    return _band(
        embeddings @ directions.T,
        np.asarray(y, dtype=np.float64)[:, None],
        np.asarray(groups),
        min_size,
    )


def _permuted_targets(
    y: npt.ArrayLike,
    labels: npt.NDArray[np.generic],
    n_permutations: int,
    seed: int,
) -> _arrays.FloatArray:
    target = np.asarray(y, dtype=np.float64)
    indices = list(_arrays.group_indices(labels).values())
    rng = np.random.default_rng(seed)
    permuted = np.empty((len(target), n_permutations))
    for i in range(n_permutations):
        for rows in indices:
            permuted[rows, i] = rng.permutation(target[rows])
    return permuted


def permuted_directions(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    method: str,
    n_permutations: int,
    seed: int,
) -> _arrays.FloatArray:
    """Refit full-data directions for cross-modal cosine comparisons.

    Args:
        x: Matrix of normalized concept embeddings.
        y: One log count per concept.
        groups: Group labels defining permutation strata.
        method: Direction fitter passed to fit_direction.
        n_permutations: Number of shuffled targets to refit.
        seed: Random seed for shuffles.

    Returns:
        One unit direction per permutation.
    """
    embeddings = np.asarray(x, dtype=np.float64)
    if n_permutations == 0:
        return np.empty((0, embeddings.shape[1]))
    targets = _permuted_targets(y, np.asarray(groups), n_permutations, seed)
    return _directions(embeddings, targets, method)


def gaussian_directions(
    x: npt.ArrayLike, n_directions: int, seed: int
) -> _arrays.FloatArray:
    """Refit text ridge on independent Gaussian targets, one per concept."""
    embeddings = np.asarray(x, dtype=np.float64)
    if not n_directions:
        return np.empty((0, embeddings.shape[1]))
    rng = np.random.default_rng(seed)
    targets = rng.normal(size=(len(embeddings), n_directions))
    return _directions(embeddings, targets, "ridge")


def permutation_null(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    method: str = "ridge",
    n_permutations: int = 100,
    seed: int = 0,
    *,
    scheme: str = "kfold",
    n_splits: int = 5,
    min_size: int = 20,
) -> SpearmanBand:
    """Evaluate held-out fits against targets permuted within groups.

    Args:
        x: Matrix of normalized concept embeddings.
        y: One log count per concept.
        groups: Group labels defining permutation strata.
        method: Direction fitter passed to fit_direction.
        n_permutations: Number of shuffled targets to refit.
        seed: Random seed for shuffles and concept splits.
        scheme: Cross-validation scheme passed to out_of_fold_scores.
        n_splits: Number of concept folds for kfold.
        min_size: Minimum group size for reporting.

    Returns:
        Signed correlation samples and absolute 95th percentiles.
    """
    if n_permutations == 0:
        return SpearmanBand(None, WithinGroup({}, None), (), ())
    labels = np.asarray(groups)
    permuted = _permuted_targets(y, labels, n_permutations, seed)
    scores = _oof_matrix(
        np.asarray(x, dtype=np.float64),
        permuted,
        labels,
        method,
        scheme,
        n_splits,
        seed,
    )
    return _band(scores, permuted, labels, min_size)


def partial_spearman(
    scores: npt.ArrayLike, y: npt.ArrayLike, controls: npt.ArrayLike
) -> float | None:
    """Correlate rank residuals after controlling for ranked covariates.

    Args:
        scores: One score per concept.
        y: One log count per concept.
        controls: Matrix of covariates, one row per concept.

    Returns:
        Partial rank correlation, or None if either residual rank vector has
        no variation or fewer than two complete observations are available.
    """
    value, _ = _partial_spearman(scores, y, controls)
    return value


def _partial_spearman(
    scores: npt.ArrayLike, y: npt.ArrayLike, controls: npt.ArrayLike
) -> tuple[float | None, int]:
    design = np.asarray(controls, dtype=np.float64)
    raw = np.column_stack((scores, y))
    finite = np.isfinite(raw).all(axis=1) & np.isfinite(design).all(axis=1)
    raw, design = raw[finite], design[finite]
    n = len(raw)
    if n < 2 or np.any(np.ptp(raw, axis=0) == 0):
        return None, n
    ranks = stats.rankdata(raw, axis=0)
    regressors = np.column_stack(
        (np.ones(len(design)), stats.rankdata(design, axis=0))
    )
    residuals = (
        ranks - regressors @ np.linalg.lstsq(regressors, ranks, rcond=None)[0]
    )
    centered = ranks - ranks.mean(axis=0)
    tolerance = np.linalg.norm(centered, axis=0) * 1e-10
    if np.any(np.linalg.norm(residuals, axis=0) <= tolerance):
        return None, n
    return _finite(_correlations(residuals[:, :1], residuals[:, 1:])[0]), n


def run_seen(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    groups: npt.ArrayLike,
    controls: npt.ArrayLike,
    control_names: Sequence[str],
    *,
    n_splits: int = 5,
    n_directions: int = 100,
    n_permutations: int = 100,
    min_size: int = 20,
    seed: int = 0,
) -> SeenResult:
    """Run both exposure fits, both fold schemes and the controls.

    Args:
        x: Matrix of normalized concept embeddings.
        y: One log count per concept.
        groups: Group label per concept.
        controls: Matrix containing one column per control.
        control_names: Unique names in control-column order.
        n_splits: Number of concept folds.
        n_directions: Number of random directions.
        n_permutations: Number of permutation refits per method and scheme.
        min_size: Minimum group size for reporting.
        seed: Random seed for folds and nulls.

    Returns:
        The directions and held-out statistics in a serializable result.
    """
    covariates = np.asarray(controls, dtype=np.float64)
    if covariates.shape != (len(np.asarray(y)), len(control_names)) or (
        len(set(control_names)) != len(control_names)
    ):
        raise ValueError("Control columns must match unique control names")
    results = {}
    for method in _METHODS:
        schemes = {}
        for scheme in _SCHEMES:
            scores = out_of_fold_scores(
                x, y, groups, method, scheme, n_splits, seed
            )
            partial, partial_n = _partial_spearman(scores, y, covariates)
            schemes[scheme] = SchemeResult(
                spearman(scores, y),
                within_group_spearman(scores, y, groups, min_size),
                partial,
                permutation_null(
                    x,
                    y,
                    groups,
                    method,
                    n_permutations,
                    seed,
                    scheme=scheme,
                    n_splits=n_splits,
                    min_size=min_size,
                ),
                partial_n,
            )
        results[method] = MethodResult(fit_direction(x, y, method), schemes)
    return SeenResult(
        results,
        random_direction_band(
            x, y, groups, n_directions, seed, min_size=min_size
        ),
        {
            name: spearman(column, y)
            for name, column in zip(control_names, covariates.T, strict=True)
        },
        {
            name: within_group_spearman(column, y, groups, min_size)
            for name, column in zip(control_names, covariates.T, strict=True)
        },
    )
