"""Artist repetition penalty for greedy list construction."""

import numpy as np


def artist_matches(artist_codes: np.ndarray, selected_artist: int) -> np.ndarray:
    """Indicate candidates penalized once this artist is selected."""
    return artist_codes == selected_artist
