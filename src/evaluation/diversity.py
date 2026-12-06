"""List-level artist variety."""


def artist_variety(artist_ids) -> float:
    """Fraction of artists that are distinct when each track contributes one artist."""
    return len(set(artist_ids)) / len(artist_ids) if len(artist_ids) else 0.0
