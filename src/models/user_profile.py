"""Regularized least-squares fold-in for a previously unseen listener."""

from collections.abc import Iterable

import numpy as np
from scipy.linalg import solve


class FoldIn:
    """Cache the background Gram matrix; binary favorites each represent one play."""

    def __init__(self, item_factors: np.ndarray, alpha: float, regularization: float):
        if alpha <= 0 or regularization <= 0:
            raise ValueError("Fold-in requires positive alpha and regularization.")
        self.items = np.asarray(item_factors, dtype=np.float64)
        self.excess = alpha * np.log(2.0)
        self.background = self.items.T @ self.items
        self.background.flat[:: len(self.background) + 1] += regularization

    def profile(self, seeds: Iterable[int]) -> np.ndarray:
        """Solve the positive-definite system for distinct favorite indices."""
        indices = np.unique(list(seeds))
        if not len(indices) or indices.min() < 0 or indices.max() >= len(self.items):
            raise ValueError("Provide favorite tracks from the trained catalog.")
        favorites = self.items[indices]
        lhs = self.background + self.excess * (favorites.T @ favorites)
        rhs = (1 + self.excess) * favorites.sum(axis=0)
        return solve(lhs, rhs, assume_a="pos")
