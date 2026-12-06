"""Interpretable greedy selection with hard exclusions applied upstream."""

from typing import NamedTuple

import numpy as np

from .candidate_generation import Candidates
from .diversity import artist_matches


class Pick(NamedTuple):
    """Position in eligible arrays, objective value and artist penalty at selection."""

    position: int
    score: float
    penalty: int


def rerank(candidates: Candidates, discovery: float, diversity: float, k: int) -> list[Pick]:
    """Greedily maximize the objective; candidates must be in catalog index order."""
    if not (0 <= discovery <= 1 and 0 <= diversity <= 1 and 1 <= k <= 10):
        raise ValueError("Weights must be in [0,1] and k must be in [1,10].")
    base = (1 - discovery) * candidates.relevance + discovery * candidates.novelty
    scores = base.copy()
    repeated = np.zeros(len(base), dtype=bool)
    selected = []
    for _ in range(min(k, len(scores))):
        # For a pure base ranking retain even raw-score differences lost by min-max rounding.
        if discovery == diversity == 0 and not selected:
            order = np.argsort(-candidates.scores, kind="stable")[:k]
            for pos in order:
                selected.append(Pick(int(pos), float(base[pos]), int(repeated[pos])))
                repeated |= artist_matches(candidates.artists, candidates.artists[pos])
            break
        pos = int(np.argmax(scores))
        selected.append(Pick(pos, float(scores[pos]), int(repeated[pos])))
        if not repeated[pos]:
            same = artist_matches(candidates.artists, candidates.artists[pos])
            scores[same] -= diversity
            repeated |= same
        scores[pos] = -np.inf
    return selected
