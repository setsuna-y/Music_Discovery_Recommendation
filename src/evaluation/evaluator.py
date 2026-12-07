"""Full-catalog, macro-averaged evaluation on chronological seed profiles."""

from collections import defaultdict

import numpy as np
import pandas as pd

from src.evaluation.accuracy import ndcg, recall, retention
from src.evaluation.coverage import catalog_coverage, eligible_user_coverage
from src.evaluation.discovery import mean_inverse_popularity
from src.evaluation.diversity import artist_variety
from src.models.persistence import Bundle
from src.recommendation.ranking import ranked_indices
from src.recommendation.reranking import rerank


def summarize_sources(
    details: pd.DataFrame, profiles: pd.DataFrame, split_users: dict[str, int]
) -> list[dict]:
    """Stratify an already scored mixed cohort using its namespaced listener IDs."""
    sources = profiles.user_id.reset_index(drop=True).str.partition(":")[0]
    if not set(sources).issubset(split_users):
        raise ValueError("Profile source does not appear in the dataset manifest.")
    data = details.assign(source=details.user_number.map(sources))
    if data.source.isna().any():
        raise ValueError("A scored listener is missing from the evaluation cohort.")
    rows = []
    for source, group in data.groupby("source"):
        base_ndcg = group.loc[group.model == "ALS", "ndcg"].mean()
        for model, scores in group.groupby("model", sort=False):
            means = scores[["recall", "ndcg", "inverse_artist_popularity", "artist_variety"]].mean()
            total = split_users[source]
            rows.append(
                {
                    "source": source,
                    "model": model,
                    **means.to_dict(),
                    "eligible_users": len(scores),
                    "total_users": total,
                    "eligible_user_coverage": eligible_user_coverage(len(scores), total),
                    "retention": retention(means.ndcg, base_ndcg),
                }
            )
    return rows


def evaluate_models(
    bundle: Bundle,
    profiles: pd.DataFrame,
    total_users: int,
    settings: dict,
    seed_size: int,
    k: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate all settings on identical users, sharing candidate scores per profile.

    A None setting denotes popularity; (discovery, diversity) denotes reranked ALS.
    Each reported user is identified by evaluation row number only.
    """
    if profiles.empty:
        raise ValueError("No eligible evaluation users. Check seed size and catalog coverage.")
    if profiles.user_id.duplicated().any() or total_users < len(profiles):
        raise ValueError("Inconsistent split cohort. Regenerate processed data.")
    rows = []
    covered = defaultdict(set)
    for user, profile in enumerate(profiles.itertuples(index=False)):
        seeds = list(profile.seeds)
        targets = set(profile.targets)
        if (
            len(seeds) != seed_size
            or len(set(seeds)) != seed_size
            or not targets
            or targets.intersection(seeds)
            or min(targets | set(seeds)) < 0
            or max(targets | set(seeds)) >= len(bundle.catalog)
        ):
            raise ValueError(
                "Invalid evaluation profile. Regenerate processed data for this config."
            )
        candidates = bundle.candidates(seeds)
        for name, weights in settings.items():
            if weights is None:
                tracks = ranked_indices(
                    candidates.indices, bundle.popularity[candidates.indices], k
                )
            else:
                selected = rerank(candidates, *weights, k)
                tracks = candidates.indices[[p.position for p in selected]]
            artists = bundle.artist_codes[tracks]
            covered[name].update(tracks)
            rows.append(
                {
                    "model": name,
                    "user_number": user,
                    "ndcg": ndcg(tracks, targets, k),
                    "recall": recall(tracks, targets, k),
                    "artist_variety": artist_variety(artists),
                    "inverse_artist_popularity": mean_inverse_popularity(bundle.inverse[tracks]),
                    "unique_artists": len(set(artists)),
                    "list_length": len(tracks),
                }
            )
    details = pd.DataFrame(rows)
    summary = {}
    for name, group in details.groupby("model", sort=False):
        metrics = group.drop(columns=["model", "user_number"])
        entry = metrics.mean().to_dict()
        entry.update(
            {
                f"{metric}_sd": (float(sd) if np.isfinite(sd) else None)
                for metric, sd in metrics.std(ddof=1).items()
            }
        )
        entry.update(
            {
                "model": name,
                "eligible_users": len(group),
                "total_users": total_users,
                "eligible_user_coverage": eligible_user_coverage(len(group), total_users),
                "catalog_coverage": catalog_coverage(covered[name], len(bundle.catalog)),
                "min_list_length": int(group.list_length.min()),
                "max_list_length": int(group.list_length.max()),
            }
        )
        summary[name] = entry
    if "ALS" in summary:
        for entry in summary.values():
            entry["retention"] = retention(entry["ndcg"], summary["ALS"]["ndcg"])
    return details, summary
