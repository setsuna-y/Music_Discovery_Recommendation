"""Deterministic score ordering and eligible-catalog normalization."""

import numpy as np


def minmax(values: np.ndarray) -> np.ndarray:
    """Scale a finite vector to [0,1]; ties in a constant vector score zero."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or values.max() == values.min():
        return np.zeros_like(values)
    return (values - values.min()) / np.ptp(values)


def ranked_indices(indices: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Return highest scores first, breaking ties with ascending track index."""
    return indices[np.lexsort((indices, -scores))[:k]]
