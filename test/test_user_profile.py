"""Fold-in agrees with a tiny independently materialized dense system."""

import numpy as np
import pytest

from src.models.user_profile import FoldIn


def test_profile_matches_normal_equations():
    y = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    p = np.array([0.0, 1.0, 1.0, 0.0])
    c = np.diag(1 + 3.0 * np.log(2) * p)
    expected = np.linalg.solve(y.T @ c @ y + 0.1 * np.eye(2), y.T @ c @ p)
    fold = FoldIn(y, 3.0, 0.1)
    np.testing.assert_allclose(fold.profile([2, 1, 1]), expected)
    with pytest.raises(ValueError):
        fold.profile([])
