"""Load trusted inference artifacts once per server process."""

from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from src.matching.fuzzy_match import CatalogMatcher
from src.models.persistence import load_bundle

from .schemas import ProfileRequest, RecommendationRequest


class Service:
    """Validate user selections before invoking the shared recommendation engine."""

    def __init__(self, root: Path, config: dict, bundle: Any = None):
        self.bundle = bundle if bundle is not None else load_bundle(root / "models")
        self.matcher = CatalogMatcher(
            self.bundle.catalog,
            config["matching"]["min_fuzzy_score"],
            config["matching"]["candidate_limit"],
        )
        self.artists = set(self.bundle.catalog.artist_id.astype(str))
        self.artist_choices = (
            self.bundle.catalog[["artist_id", "artist_name"]]
            .drop_duplicates()
            .sort_values(["artist_name", "artist_id"])
            .astype(str)
            .to_dict("records")
        )
        self.settings = config["recommendation"]

    def favorites(self, body: ProfileRequest) -> list[str]:
        favorites = list(dict.fromkeys(body.favorite_track_ids))
        if unknown := set(favorites) - self.matcher.rows.keys():
            raise HTTPException(422, f"Unknown favorite track ID: {min(unknown)}")
        minimum = self.settings["min_favorite_songs"]
        if len(favorites) < minimum:
            raise HTTPException(422, f"Select at least {minimum} different catalog songs.")
        return favorites

    def recommend(self, body: RecommendationRequest) -> list[dict]:
        favorites = self.favorites(body)
        if unknown := set(body.blocked_artist_ids) - self.artists:
            raise HTTPException(422, f"Unknown blocked artist ID: {min(unknown)}")
        return self.bundle.recommend(
            favorite_track_ids=favorites,
            blocked_artist_ids=body.blocked_artist_ids,
            discovery_weight=self.weight(body, "discovery_weight"),
            diversity_weight=self.weight(body, "diversity_weight"),
            top_k=body.top_k or self.settings["top_k"],
        )

    def weight(self, body: RecommendationRequest, field: str) -> float:
        value = getattr(body, field)
        return self.settings[field] if value is None else value


def service(request: Request) -> Service:
    """Return 503 with an actionable setup message when artifacts are unavailable."""
    result = request.app.state.service
    if result is None:
        raise HTTPException(503, request.app.state.model_error)
    return result
