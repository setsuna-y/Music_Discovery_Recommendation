"""Build train-only CSR weights and evaluate catalog membership in held-out splits."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse

from src.data.catalog import build_catalog
from src.data.cleaner import clean, connection
from src.data.combined import REPOSITORY as COMBINED_REPOSITORY
from src.data.combined import source_coverage
from src.data.loader import verified_sources, write_json
from src.data.split import make_profiles, verify_disjoint


def preprocess(root: Path, config: dict) -> dict:
    """Stage all derived files before publishing a complete preprocessing run."""
    raw, interim, proc = (root / "data" / part for part in ("raw", "interim", "processed"))
    interim.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    manifest, sources = verified_sources(raw)
    dataset = config["dataset"]
    with connection(root) as db, tempfile.TemporaryDirectory(dir=interim) as tmp:
        staging = Path(tmp)
        users, overlap = verify_disjoint(db, sources)
        cleaned = {}
        for split, path in sources.items():
            cleaned[split] = staging / f"{split}_events.parquet"
            clean(db, path, cleaned[split])
        catalog = build_catalog(
            db, cleaned["train"], dataset["min_track_listeners"], dataset["max_catalog_size"]
        )
        catalog.to_parquet(staging / "catalog.parquet", index=False)
        db.register("items", catalog[["track_id", "track_index"]])
        pairs = db.execute("""
            WITH plays AS (
              SELECT user_id, track_index, count(*) AS play_count
              FROM train_events JOIN items USING(track_id) GROUP BY ALL
            ) SELECT user_id, (dense_rank() OVER (ORDER BY user_id) - 1)::INTEGER user_index,
                     track_index, play_count FROM plays ORDER BY user_id, track_index
        """).df()
        user_map = pairs[["user_id", "user_index"]].drop_duplicates()
        user_map.to_parquet(staging / "train_users.parquet", index=False)
        pairs.drop(columns="user_id").to_parquet(staging / "train_counts.parquet", index=False)
        matrix = sparse.csr_matrix(
            (np.log1p(pairs.play_count).astype(np.float32), (pairs.user_index, pairs.track_index)),
            shape=(len(user_map), len(catalog)),
        )
        sparse.save_npz(staging / "train.npz", matrix)
        coverage = {
            split: make_profiles(
                db,
                cleaned[split],
                catalog,
                dataset["seed_profile_size"],
                users[split],
                staging / f"{split}_profiles.parquet",
            )
            for split in ("validation", "test")
        }
        if manifest.get("repository") == COMBINED_REPOSITORY:
            report = source_coverage(db, manifest, cleaned, staging / "catalog.parquet", staging)
            write_json(staging / "source_coverage.json", report)
        meta = {
            "dataset_version": manifest["dataset_version"],
            "split_users": users,
            "overlap": overlap,
            "catalog_size": len(catalog),
            "coverage": coverage,
            "dataset_config": dataset,
            "raw_checksums": {s: f["sha256"] for s, f in manifest["files"].items()},
            "matrix_shape": list(matrix.shape),
            "training_pairs": int(matrix.nnz),
        }
        for f in cleaned.values():
            f.replace(interim / f.name)
        (staging / "catalog.parquet").replace(models / "catalog.parquet")
        for f in staging.iterdir():
            f.replace(proc / f.name)
        write_json(proc / "metadata.json", meta)
    return meta
