"""Shared numerical helpers for CPU-only analysis."""

from collections.abc import Iterator

import numpy as np
from numpy import typing as npt
from sklearn import model_selection

type FloatArray = npt.NDArray[np.float64]
type Indices = npt.NDArray[np.intp]


def unit_rows(x: FloatArray) -> FloatArray:
    """Normalize nonzero rows, leaving zero rows unchanged."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms != 0)


def class_folds(
    groups: npt.ArrayLike, n_splits: int, seed: int
) -> Iterator[tuple[Indices, Indices]]:
    """Yield seeded group splits with every class held out exactly once."""
    labels = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(labels)))
    if n_splits < 2:
        raise ValueError("Class cross-validation requires at least two classes")
    yield from model_selection.GroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    ).split(labels, groups=labels)


def group_indices(labels: npt.NDArray[np.generic]) -> dict[str, Indices]:
    """Collect indices grouped by label, in sorted label order."""
    return {
        str(label): np.flatnonzero(labels == label)
        for label in np.unique(labels)
    }
