"""Aggregate eligible-user and catalog coverage."""


def catalog_coverage(tracks, catalog_size: int) -> float:
    """Proportion of the training catalog appearing in any recommendation list."""
    return len(set(tracks)) / catalog_size if catalog_size else 0.0


def eligible_user_coverage(eligible: int, total: int) -> float:
    """Proportion of source-split users represented in the evaluation cohort."""
    return eligible / total if total else 0.0
