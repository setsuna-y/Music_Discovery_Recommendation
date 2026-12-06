"""Index every normalized artist-title pair, including ambiguous recordings."""

from collections import defaultdict

import pandas as pd

from .normalization import normalize


def build_index(catalog: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """Return deterministic recording IDs per normalized display name."""
    index: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in catalog.sort_values("track_index").itertuples():
        index[normalize(row.artist_name), normalize(row.track_title)].append(str(row.track_id))
    return dict(index)
