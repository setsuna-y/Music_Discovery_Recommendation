"""Distinct-listener ties and common candidate exclusions."""

import numpy as np

from src.models.popularity import popular_recommendations


def test_popularity_ranking_filters_and_ties():
    indices = popular_recommendations(
        np.array([10, 9, 9, 8, 7]), np.array(list("AABBC")), seeds=[0], blocked=["C"]
    )
    assert list(indices) == [1, 2, 3]
