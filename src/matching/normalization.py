"""Shared normalization for catalog search and submitted song identity."""

import unicodedata


def normalize(text: str) -> str:
    """Fold case, compatibility characters and whitespace, retaining version labels."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
