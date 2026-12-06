"""Distinct-training-listener popularity baseline."""

import numpy as np
import pandas as pd

from src.recommendation.filters import eligible_indices
from src.recommendation.ranking import ranked_indices


def popularity_scores(catalog: pd.DataFrame) -> np.ndarray:
    """Align all track popularity scores to the deployment catalog."""
    return catalog.track_listener_count.to_numpy(dtype=np.int64, copy=True)


def popular_recommendations(
    scores: np.ndarray, artist_ids: np.ndarray, seeds=(), blocked=(), k: int = 10
) -> np.ndarray:
    """Return up to ten eligible tracks using the same exclusions as ALS."""
    if not 1 <= k <= 10:
        raise ValueError("k must be between one and ten.")
    indices = eligible_indices(artist_ids, seeds, blocked)
    return ranked_indices(indices, scores[indices], k)
