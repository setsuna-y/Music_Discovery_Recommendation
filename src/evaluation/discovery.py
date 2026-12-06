"""List-level discovery metric in original inverse-listener units."""

import numpy as np


def mean_inverse_popularity(inverse_counts) -> float:
    """Average inverse artist listener count per recommended track."""
    return float(np.mean(inverse_counts)) if len(inverse_counts) else 0.0
