"""Binary ranking accuracy against distinct held-out tracks."""

from math import log2


def recall(recommended, relevant, k: int = 10) -> float:
    """Fraction of distinct held-out tracks recovered by rank k."""
    targets = set(relevant)
    return len(set(recommended[:k]) & targets) / len(targets) if targets else 0.0


def dcg(recommended, relevant, k: int = 10) -> float:
    """Discounted gain, counting a repeated recommendation at most once."""
    remaining = set(relevant)
    gain = 0.0
    for rank, track in enumerate(recommended[:k], 1):
        if track in remaining:
            gain += 1 / log2(rank + 1)
            remaining.remove(track)
    return gain


def ndcg(recommended, relevant, k: int = 10) -> float:
    """Normalize by ideal gain over at most k held-out tracks."""
    targets = set(relevant)
    ideal = sum(1 / log2(rank + 2) for rank in range(min(k, len(targets))))
    return dcg(recommended, targets, k) / ideal if ideal else 0.0


def retention(reranked: float, base: float) -> float | None:
    """Ratio of macro-averaged NDCG. Undefined when baseline is zero."""
    return reranked / base if base else None
