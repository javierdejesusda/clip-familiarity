"""Embedding-level controls for exposure and correctness analyses."""

import numpy as np
from numpy import typing as npt

from clipfam.analysis import _arrays


def embedding_norm(raw_x: npt.ArrayLike) -> _arrays.FloatArray:
    """Measure each embedding's length before normalization.

    Args:
        raw_x: Matrix of projected embeddings.

    Returns:
        One L2 norm per embedding.
    """
    return np.linalg.norm(np.asarray(raw_x, dtype=np.float64), axis=1)


def centroid_proximity(x: npt.ArrayLike) -> _arrays.FloatArray:
    """Measure cosine to the centroid in normalized embedding space.

    Args:
        x: Matrix of embeddings.

    Returns:
        One cosine per embedding, with zero for an undefined cosine.
    """
    normalized = _arrays.unit_rows(np.asarray(x, dtype=np.float64))
    centroid = _arrays.unit_rows(normalized.mean(axis=0, keepdims=True))
    return np.asarray(normalized @ centroid[0], dtype=np.float64)
