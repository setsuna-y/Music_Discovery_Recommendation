"""Exact greedy selection, score components and validation-only selection."""

import itertools

import numpy as np
import pandas as pd

from src.evaluation.experiments import select_reranking, weight_grid
from src.recommendation.candidate_generation import Candidates
from src.recommendation.novelty import inverse_popularity
from src.recommendation.reranking import rerank


def test_independent_discovery_diversity_and_ties():
    artist = np.array([0, 0, 1, 2])
    inverse = inverse_popularity([10, 10, 4, 1])
    np.testing.assert_allclose(inverse, [0.1, 0.1, 0.25, 1])
    pool = Candidates.prepare(np.arange(4), artist, np.array([1.0, 1.0, 0.9, 0.1]), inverse)
    base = rerank(pool, 0, 0, 4)
    assert [p.position for p in base] == [0, 1, 2, 3]
    assert [p.penalty for p in base] == [0, 1, 0, 0]
    assert [p.position for p in rerank(pool, 1, 0, 4)] == [3, 2, 0, 1]
    diverse = rerank(pool, 0, 0.75, 4)
    assert [p.position for p in diverse][:2] == [0, 2]
    for pick in diverse:
        assert np.isclose(pick.score, pool.relevance[pick.position] - 0.75 * pick.penalty)


def test_no_feasible_configuration_and_zero_base():
    weights = weight_grid(0.5)
    grid = pd.DataFrame(
        [
            {
                "discovery_weight": d,
                "diversity_weight": v,
                "ndcg": 0,
                "inverse_artist_popularity": 0.1,
                "artist_variety": 0.9,
            }
            for d, v in itertools.product(weights, repeat=2)
        ]
    )
    result, choice = select_reranking(grid, 0.9)
    assert result.retention.isna().all() and not result.feasible.any()
    assert set(choice["validation_feasible"].values()) == {False}
    assert len(choice["settings"]) == 5


def test_pareto_and_feasibility():
    grid = pd.DataFrame(
        [
            {
                "discovery_weight": d,
                "diversity_weight": v,
                "ndcg": n,
                "inverse_artist_popularity": r,
                "artist_variety": 0.8,
            }
            for d, v, n, r in [
                (0, 0, 1, 0.1),
                (0.5, 0, 0.92, 0.3),
                (0, 0.5, 0.95, 0.12),
                (0.5, 0.5, 0.96, 0.3),
                (1, 1, 0.7, 0.4),
            ]
        ]
    )
    result, choice = select_reranking(grid, 0.9)
    assert result.pareto.tolist() == [True, False, False, True, True]
    assert choice["settings"]["Combined"] == [0.5, 0.5]
