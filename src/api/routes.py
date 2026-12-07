"""HTTP endpoints for inference, import, blinded rating and research results."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse, Response

from src.evaluation.benchmark_metadata import describe_benchmark
from src.matching.parser import parse_list
from src.study.pilot import Pilot

from .dependencies import CATALOG_ID, CATALOG_LABEL, Selected, Service, service
from .schemas import (
    Ballot,
    BlindSession,
    CatalogSources,
    MatchReport,
    ProfileRequest,
    Recommendation,
    RecommendationRequest,
    SongText,
    Track,
)

router = APIRouter()
Ready = Annotated[Service, Depends(service)]


@router.get("/", include_in_schema=False)
def open_discovery() -> RedirectResponse:
    """Send visitors opening the local API address to the Streamlit interface."""
    return RedirectResponse(os.environ.get("MUSIC_FRONTEND_URL", "http://127.0.0.1:8501/"))


@router.get("/favicon.ico", include_in_schema=False, status_code=204)
def favicon() -> Response:
    """Acknowledge the browser's optional icon request."""
    return Response(status_code=204)


@router.get("/health")
def health(request: Request, selected: Selected) -> dict:
    """Liveness and inference readiness are available independently."""
    meta = selected.service.bundle.metadata if selected.service else {}
    return {
        "status": "ok",
        "model_revision": selected.manifest_hash or meta.get("dataset_version"),
        "catalog_id": CATALOG_ID,
        "model_ready": selected.service is not None,
        "detail": selected.detail,
        "settings": request.app.state.config["recommendation"],
    }


@router.get("/catalog/sources", response_model=CatalogSources)
def catalog_sources(selected: Selected) -> dict:
    """Describe the single training catalog used by every inference endpoint."""
    return {
        "sources": [
            {
                "id": CATALOG_ID,
                "label": CATALOG_LABEL,
                "ready": selected.service is not None,
                "tracks": len(selected.service.matcher.rows) if selected.service else 0,
                "detail": selected.detail,
            }
        ]
    }


@router.get("/catalog/search", response_model=list[Track])
def search(
    ready: Ready,
    q: str = Query(min_length=1, max_length=1024),
    limit: int = Query(20, ge=1, le=100),
) -> list[dict]:
    """Search training recordings by artist or title."""
    return ready.matcher.search(q, limit)


@router.get("/catalog/artists")
def artist_search(
    ready: Ready,
    q: str = Query(min_length=1, max_length=1024),
    limit: int = Query(30, ge=1, le=100),
) -> list[dict]:
    """Search distinct artist identities directly, including ambiguous display names."""
    from src.matching.normalization import normalize

    query = normalize(q)
    return [r for r in ready.artist_choices if query and query in normalize(r["artist_name"])][
        :limit
    ]


@router.get("/catalog/statistics")
def catalog_statistics(ready: Ready) -> dict:
    """Return catalog dimensions and training listener count range."""
    catalog = ready.bundle.catalog
    return {
        "tracks": len(catalog),
        "artists": len(ready.artists),
        "minimum_listeners": int(catalog.track_listener_count.min()),
        "maximum_listeners": int(catalog.track_listener_count.max()),
    }


@router.post("/songs/import")
async def import_songs(request: Request, file: Annotated[UploadFile, File()]) -> dict:
    """Parse one size-limited UTF-8 TXT or CSV upload in memory."""
    try:
        kind = Path(file.filename or "").suffix.lower().lstrip(".")
        if kind not in ("txt", "csv"):
            raise HTTPException(415, "Upload a .txt or .csv file.")
        limit = request.app.state.config["api"]["max_upload_bytes"]
        raw = await file.read(limit + 1)
        if len(raw) > limit:
            raise HTTPException(413, f"Upload limit is {limit} bytes.")
        content = raw.decode("utf-8-sig")
        if "\0" in content:
            raise ValueError("The uploaded file contains binary data.")
        parsed = parse_list(content, kind)
        return dict(file_type=kind, content=content, **asdict(parsed))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(422, f"Could not read UTF-8 song list. {exc}") from exc
    finally:
        await file.close()


@router.post("/songs/match", response_model=MatchReport)
def match(body: SongText, ready: Ready, request: Request) -> dict:
    """Match each unique valid submission and record explicit confirmations."""
    if len(body.content.encode("utf-8")) > request.app.state.config["api"]["max_upload_bytes"]:
        raise HTTPException(413, "Song list exceeds the configured upload size limit.")
    try:
        return ready.matcher.match(parse_list(body.content, body.file_type), body.confirmations)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/profile/create")
def profile(body: ProfileRequest, ready: Ready) -> dict:
    """Fit an anonymous temporary vector from unique binary seeds."""
    favorites = ready.favorites(body)
    vector = ready.bundle.profile(favorites)
    return {"favorite_count": len(favorites), "factors": len(vector)}


@router.post("/recommendations", response_model=list[Recommendation])
def recommendations(body: RecommendationRequest, ready: Ready) -> list[dict]:
    """Rank eligible catalog items for a new listener."""
    return ready.recommend(body)


@router.get("/models/info")
def model_info(ready: Ready) -> dict:
    """Return the deployed bundle's training metadata."""
    return ready.bundle.metadata


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


@router.get("/evaluation/summary")
def evaluation(selected: Selected) -> dict:
    """Most recent completed evaluation of each split, preserving run identity."""
    latest = {}
    if selected.service is None:
        return {"runs": latest}
    paths = (selected.root / "results" / "comparisons").glob("*/summary.json")
    for path in sorted(paths, reverse=True):
        result = _read_json(path)
        if selected.manifest_hash and result.get("manifest_sha256") != selected.manifest_hash:
            continue
        split = result["split"]
        if split not in latest:
            latest[split] = describe_benchmark(
                result, path.parent, selected.service.bundle.metadata, selected.manifest_hash
            )
    return {"runs": latest}


@router.get("/dataset/summary")
def dataset(selected: Selected) -> dict:
    """Read the latest local audit and bounded display summaries of its histograms."""
    root = selected.root
    directories = sorted((root / "results/data_audit").glob("*/summary.json"), reverse=True)
    audit = {}
    distributions = {}
    if directories:
        path = directories[0]
        audit = _read_json(path)
        for name in ("user_activity", "track_popularity", "artist_popularity"):
            file = path.parent / f"{name}.csv"
            if file.is_file():
                counts = pd.read_csv(file)
                # Pool the upper tail using powers-of-two bins for legible plots.
                counts["lower_bound"] = counts.events.map(
                    lambda v: 1 << (max(1, int(v)).bit_length() - 1)
                )
                distributions[name] = (
                    counts.groupby("lower_bound").frequency.sum().reset_index().to_dict("records")
                )
    manifest_path = root / "data/raw/manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    source_counts = [
        {
            "split": split,
            "source": source,
            "events": events,
            "users": manifest.get("raw_users_by_source", {}).get(source, {}).get(split),
        }
        for split, file in manifest.get("files", {}).items()
        for source, events in file.get("source_rows", {}).items()
    ]
    metadata = root / "data/processed/metadata.json"
    processed = _read_json(metadata) if metadata.is_file() else {}
    coverage_path = metadata.with_name("source_coverage.json")
    source_coverage = _read_json(coverage_path) if coverage_path.is_file() else {}
    if source_coverage.get("dataset_version") != processed.get("dataset_version"):
        source_coverage = {}
    return {
        "audit": audit,
        "source_counts": source_counts,
        "distributions": distributions,
        "processed": processed,
        "source_coverage": source_coverage,
        "source_run": directories[0].parent.name if directories else None,
    }


@router.post("/study/start", response_model=BlindSession)
def start_study(body: RecommendationRequest, ready: Ready, selected: Selected) -> dict:
    """Create a shuffled deduplicated ballot and retain provenance locally."""
    original = ready.recommend(
        body.model_copy(update={"discovery_weight": 0, "diversity_weight": 0})
    )
    reranked = ready.recommend(body)
    design = {
        "catalog_id": CATALOG_ID,
        "dataset_version": ready.bundle.metadata.get("dataset_version"),
        "training_date": ready.bundle.metadata.get("training_date"),
        "discovery_weight": ready.weight(body, "discovery_weight"),
        "diversity_weight": ready.weight(body, "diversity_weight"),
        "top_k": body.top_k or ready.settings["top_k"],
    }
    try:
        return Pilot(selected.root / "results/user_study").start(original, reranked, design)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/study/ratings")
def submit_study(body: Ballot, selected: Selected) -> dict:
    """Save a completed anonymous ballot and permit identical retries."""
    pilot = Pilot(selected.root / "results/user_study")
    try:
        pilot.submit(body.token, [r.model_dump() for r in body.ratings])
    except KeyError as exc:
        raise HTTPException(404, "Unknown pilot session.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"saved": True, "rated": len(body.ratings)}
