"""Training-listener based measures of artist popularity."""

import numpy as np


def inverse_popularity(listener_counts: np.ndarray) -> np.ndarray:
    """Compute the inverse distinct artist listener count per track."""
    return 1.0 / np.maximum(1, np.asarray(listener_counts))
