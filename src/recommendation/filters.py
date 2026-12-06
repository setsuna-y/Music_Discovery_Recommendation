"""Eligibility rules shared by serving and offline evaluation."""

from collections.abc import Collection

import numpy as np


def eligible_indices(
    artist_ids: np.ndarray, seeds: Collection[int], blocked: Collection[str] = ()
) -> np.ndarray:
    """Return eligible catalog indices in deterministic ascending order."""
    eligible = np.ones(len(artist_ids), dtype=bool)
    if len(seeds):
        eligible[np.asarray(list(seeds), dtype=int)] = False
    if len(blocked):
        eligible &= ~np.isin(artist_ids, list(blocked))
    return np.flatnonzero(eligible)
