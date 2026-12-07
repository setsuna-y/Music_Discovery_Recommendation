"""Load trusted inference artifacts once per server process."""

import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from src.matching.fuzzy_match import CatalogMatcher
from src.models.persistence import load_bundle
from src.utils.helpers import file_hash

from .schemas import ProfileRequest, RecommendationRequest

logger = logging.getLogger(__name__)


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


CATALOG_ID = "combined"
CATALOG_LABEL = "Last.fm 1K + ListenBrainz"


@dataclass(frozen=True)
class Catalog:
    """The deployed joint model and the workspace holding its reports and pilot."""

    root: Path
    service: Service | None
    detail: str | None
    manifest_hash: str | None = None


class Deployment:
    """Load the joint model at startup and refresh it when a new manifest is published."""

    def __init__(self, project_root: Path, config: dict, bundle: Any = None):
        self.root = project_root / "runtime/cache/combined"
        self.config = config
        self._injected = (
            Catalog(self.root, Service(self.root, config, bundle), None)
            if bundle is not None
            else None
        )
        self._lock = Lock()
        self._manifest: tuple[int, int, int] | None = None
        self._catalog: Catalog | None = None
        self.get()

    def get(self) -> Catalog:
        """Poll the atomic manifest so an initial build can finish while the API runs."""
        with self._lock:
            if self._injected is not None:
                return self._injected
            manifest = self.root / "models/model_metadata.json"
            try:
                stat = manifest.stat()
                stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            except OSError:
                stamp = None
            if self._catalog is None or self._manifest != stamp:
                try:
                    loaded = Service(self.root, self.config)
                    self._catalog = Catalog(self.root, loaded, None, file_hash(manifest))
                    logger.info("Loaded joint catalog with %d tracks", len(loaded.matcher.rows))
                except (OSError, ValueError, KeyError, EOFError, ImportError) as exc:
                    reason = str(exc).removesuffix(" Run python -m scripts.run_pipeline.")
                    detail = (
                        f"{CATALOG_LABEL} model unavailable. Run python -m scripts.build_combined. "
                        f"Detail: {reason}"
                    )
                    self._catalog = Catalog(self.root, None, detail)
                    logger.info("%s", detail)
                self._manifest = stamp
            return self._catalog


def catalog(request: Request) -> Catalog:
    """Resolve inference and research requests to the same trusted joint workspace."""
    if request.headers.get("X-Music-Catalog", CATALOG_ID) != CATALOG_ID:
        raise HTTPException(
            422, "Music Discovery now serves one combined catalog. Remove X-Music-Catalog."
        )
    return request.app.state.deployment.get()


Selected = Annotated[Catalog, Depends(catalog)]


def service(selected: Selected) -> Service:
    """Return 503 with an actionable setup message when artifacts are unavailable."""
    if selected.service is None:
        raise HTTPException(503, selected.detail)
    return selected.service
