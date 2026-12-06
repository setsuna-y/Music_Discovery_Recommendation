"""Full-catalog candidate scores, shared across reranking settings."""

from dataclasses import dataclass

import numpy as np

from .ranking import minmax


@dataclass
class Candidates:
    indices: np.ndarray
    artists: np.ndarray
    scores: np.ndarray
    relevance: np.ndarray
    novelty: np.ndarray

    @classmethod
    def prepare(
        cls, indices: np.ndarray, artist_codes: np.ndarray, scores: np.ndarray, inverse: np.ndarray
    ) -> "Candidates":
        """Slice full-catalog vectors and normalize over eligible candidates."""
        raw = scores[indices]
        return cls(indices, artist_codes[indices], raw, minmax(raw), minmax(inverse[indices]))
