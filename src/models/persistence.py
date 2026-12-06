"""Persist inference-only artifacts and validate their identity before serving."""

import json
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from src.models.als import ALS
from src.models.popularity import popularity_scores
from src.models.user_profile import FoldIn
from src.recommendation.candidate_generation import Candidates
from src.recommendation.filters import eligible_indices
from src.recommendation.novelty import inverse_popularity
from src.recommendation.reranking import rerank
from src.utils.helpers import file_hash as sha256

SCHEMA = 1
MODEL_FILES = ("als.joblib", "popularity.joblib", "catalog.parquet")


def write_json(path: Path, value: dict) -> None:
    """Publish JSON through an atomic same-directory replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def dump_state(path: Path, state: dict) -> None:
    """Serialize trusted local state atomically."""
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        joblib.dump(state, temp, compress=1)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_catalog(directory: Path) -> pd.DataFrame:
    """Check that each matrix column has exactly one catalog entry."""
    catalog = pd.read_parquet(directory / "catalog.parquet").sort_values("track_index")
    catalog = catalog.reset_index(drop=True)
    if (
        catalog.empty
        or catalog.track_id.duplicated().any()
        or not np.array_equal(catalog.track_index, np.arange(len(catalog)))
    ):
        raise ValueError("Catalog must have unique tracks and contiguous indices starting at zero.")
    return catalog


def save_popularity(directory: Path) -> None:
    """Bind the popularity model to the exact training catalog."""
    catalog = read_catalog(directory)
    dump_state(
        directory / "popularity.joblib",
        {
            "schema": SCHEMA,
            "catalog": sha256(directory / "catalog.parquet"),
            "scores": popularity_scores(catalog),
        },
    )


def save_als(
    directory: Path,
    model: ALS,
    dataset_version: str,
    validation: dict,
    matrix_shape: tuple,
    training_hash: str,
) -> dict:
    """Save trained item factors, row identities and compatibility manifest."""
    catalog = read_catalog(directory)
    catalog_hash = sha256(directory / "catalog.parquet")
    pop_path = directory / "popularity.joblib"
    if not pop_path.exists() or joblib.load(pop_path)["catalog"] != catalog_hash:
        save_popularity(directory)
    dump_state(
        directory / "als.joblib",
        {
            "schema": SCHEMA,
            "item_factors": model.item_factors,
            "track_ids": catalog.track_id.tolist(),
            "params": model.params,
        },
    )
    metadata = {
        "artifact_schema_version": SCHEMA,
        "model_type": "CPU implicit ALS",
        "training_date": datetime.now(UTC).isoformat(),
        "dataset_version": dataset_version,
        "catalog_size": len(catalog),
        "latent_factors": model.item_factors.shape[1],
        "training_matrix_shape": list(matrix_shape),
        "hyperparameters": model.params,
        "random_seed": model.seed,
        "training_seconds": model.duration,
        "training_loss": model.training_loss,
        "validation_metrics": validation,
        "training_matrix_sha256": training_hash,
        "python_version": platform.python_version(),
        "dependency_versions": {
            p: version(p)
            for p in ("implicit", "numpy", "scipy", "joblib", "pandas", "pyarrow", "threadpoolctl")
        },
        "sha256": {f: sha256(directory / f) for f in MODEL_FILES},
    }
    write_json(directory / "model_metadata.json", metadata)
    return metadata


class Bundle:
    """Aligned inference catalog, scoring arrays and fold-in estimator."""

    def __init__(
        self, catalog: pd.DataFrame, factors: np.ndarray, popularity: np.ndarray, metadata: dict
    ):
        self.catalog = catalog
        self.metadata = metadata
        self.popularity = popularity
        self.id_to_index = dict(zip(catalog.track_id, catalog.track_index))
        self.artist_ids = catalog.artist_id.to_numpy()
        self.artist_codes = pd.factorize(self.artist_ids)[0]
        self.inverse = inverse_popularity(catalog.artist_listener_count.to_numpy())
        params = metadata["hyperparameters"]
        self.fold = FoldIn(factors, params["alpha"], params["regularization"])

    def indices(self, favorite_track_ids) -> list[int]:
        """Resolve submitted IDs, raising a client-readable error on unknown tracks."""
        try:
            return sorted({self.id_to_index[i] for i in favorite_track_ids})
        except KeyError as error:
            raise ValueError(f"Unknown catalog track ID: {error.args[0]}") from error

    def profile(self, favorite_track_ids) -> np.ndarray:
        """Estimate a new latent vector using confirmed catalog IDs."""
        return self.fold.profile(self.indices(favorite_track_ids))

    def candidates(self, seeds, blocked=()) -> Candidates:
        """Score the full eligible catalog given integer seed indices."""
        indices = eligible_indices(self.artist_ids, seeds, blocked)
        vector = self.fold.profile(seeds)
        return Candidates.prepare(
            indices, self.artist_codes, self.fold.items @ vector, self.inverse
        )

    def recommend(
        self,
        favorite_track_ids,
        blocked_artist_ids=(),
        discovery_weight=0.0,
        diversity_weight=0.0,
        top_k=10,
    ) -> list[dict]:
        """Generate ranked records with the objective terms used for each decision."""
        candidates = self.candidates(self.indices(favorite_track_ids), blocked_artist_ids)
        records = []
        for rank, pick in enumerate(
            rerank(candidates, discovery_weight, diversity_weight, top_k), 1
        ):
            pos = pick.position
            row = self.catalog.iloc[candidates.indices[pos]]
            relevance = float(candidates.relevance[pos])
            novelty = float(candidates.novelty[pos])
            records.append(
                {
                    "rank": rank,
                    "track_id": str(row.track_id),
                    "track_index": int(row.track_index),
                    "track_title": str(row.track_title),
                    "artist_name": str(row.artist_name),
                    "artist_id": str(row.artist_id),
                    "artist_listener_count": int(row.artist_listener_count),
                    "relevance_score": float(candidates.scores[pos]),
                    "normalized_relevance": relevance,
                    "novelty_score": novelty,
                    "final_score": pick.score,
                    "diversity_penalty": pick.penalty,
                    "explanation": (
                        f"Relevance contributes {(1 - discovery_weight) * relevance:.3f}, "
                        f"artist rarity adds {discovery_weight * novelty:.3f}, and "
                        f"artist repetition subtracts {diversity_weight * pick.penalty:.3f}."
                    ),
                }
            )
        return records


def load_bundle(directory: Path) -> Bundle:
    """Load only from a trusted application-owned directory; verify hashes before unpickling."""
    directory = Path(directory)
    missing = [f for f in (*MODEL_FILES, "model_metadata.json") if not (directory / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)}. Run python -m scripts.run_pipeline."
        )
    meta = json.loads((directory / "model_metadata.json").read_text())
    if meta.get("artifact_schema_version") != SCHEMA:
        raise ValueError("Incompatible model schema. Regenerate the model with this version.")
    for filename in MODEL_FILES:
        if meta["sha256"].get(filename) != sha256(directory / filename):
            raise ValueError(f"{filename} changed. Rebuild the matching artifact bundle.")
    catalog = read_catalog(directory)
    als = joblib.load(directory / "als.joblib")
    pop = joblib.load(directory / "popularity.joblib")
    Y = als["item_factors"]
    if (
        als["schema"] != SCHEMA
        or pop["schema"] != SCHEMA
        or pop["catalog"] != meta["sha256"]["catalog.parquet"]
        or als["track_ids"] != catalog.track_id.tolist()
        or als["params"] != meta["hyperparameters"]
        or meta["catalog_size"] != len(catalog)
        or Y.shape != (len(catalog), meta["latent_factors"])
        or not np.isfinite(Y).all()
        or not np.array_equal(pop["scores"], popularity_scores(catalog))
    ):
        raise ValueError("Model and catalog are incompatible. Rebuild the training artifacts.")
    return Bundle(catalog, Y, pop["scores"], meta)
