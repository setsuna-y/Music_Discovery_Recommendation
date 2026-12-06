"""Run directories, training inputs and validation-only selection rules."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.persistence import sha256, write_json
from src.utils.helpers import run_id


def read_json(path: Path) -> dict:
    """Read experiment metadata."""
    return json.loads(path.read_text(encoding="utf8"))


def new_run(base: Path, config: dict, identifier: str | None = None) -> Path:
    """Create an immutable experiment output directory with resolved configuration."""
    path = base / (identifier or run_id())
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", config)
    return path


def cohort(root: Path, split: str) -> tuple[pd.DataFrame, int]:
    """Load only the split requested by the experiment."""
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test.")
    data = root / "data/processed"
    return (
        pd.read_parquet(data / f"{split}_profiles.parquet"),
        read_json(data / "metadata.json")["split_users"][split],
    )


def als_candidates(initial: dict, trials: int, seed: int) -> list[dict]:
    """Start at defaults, vary each axis, then sample unused candidate combinations."""
    axes = {
        "factors": [32, 64, 128, 256],
        "regularization": [0.001, 0.01, 0.1, 1.0],
        "alpha": [1, 10, 20, 40],
        "iterations": [10, 20, 30, 50],
    }
    choices = [dict(initial)]
    for key, values in axes.items():
        choices.append({**initial, key: next(value for value in values if value != initial[key])})
    combos = list(itertools.product(*axes.values()))
    for index in np.random.default_rng(seed).permutation(len(combos)):
        params = {**initial, **dict(zip(axes, combos[index]))}
        if params not in choices:
            choices.append(params)
    return choices[:trials]


def weight_grid(step: float) -> list[float]:
    """Grid containing both endpoints, including when step does not divide one."""
    if not 0 < step <= 1:
        raise ValueError("weight_step must be in (0,1].")
    return sorted({0.0, 1.0, *(round(float(v), 10) for v in np.arange(0.0, 1.0, step))})


def select_reranking(grid: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, dict]:
    """Find Pareto rows and select ablations on validation metrics only."""
    grid = grid.copy()
    base = grid.loc[(grid.discovery_weight == 0) & (grid.diversity_weight == 0)].iloc[0]
    grid["retention"] = grid.ndcg / base.ndcg if base.ndcg else np.nan
    grid["feasible"] = (grid.retention >= threshold) & (
        grid.inverse_artist_popularity > base.inverse_artist_popularity
    )
    points = grid[["ndcg", "inverse_artist_popularity"]].to_numpy()
    grid["pareto"] = [
        not np.any(np.all(points >= p, axis=1) & np.any(points > p, axis=1)) for p in points
    ]
    selected = {"Popularity": None, "ALS": [0.0, 0.0]}
    flags = {}
    axes = [
        ("Discovery", (grid.discovery_weight > 0) & (grid.diversity_weight == 0)),
        ("Diversity", (grid.discovery_weight == 0) & (grid.diversity_weight > 0)),
        ("Combined", (grid.discovery_weight > 0) & (grid.diversity_weight > 0)),
    ]
    for name, mask in axes:
        subset = grid.loc[mask]
        allowed = subset.loc[subset.feasible]
        flags[name] = bool(len(allowed))
        metrics = ["inverse_artist_popularity", "artist_variety", "ndcg"]
        if allowed.empty:
            allowed = subset
            metrics = ["ndcg", "inverse_artist_popularity", "artist_variety"]
        best = allowed.sort_values(
            metrics + ["discovery_weight", "diversity_weight"], ascending=[False] * 3 + [True, True]
        ).iloc[0]
        selected[name] = [float(best.discovery_weight), float(best.diversity_weight)]
    return grid, {"settings": selected, "validation_feasible": flags}


def selection_identity(root: Path, cfg: dict) -> dict:
    """Bind selection to the deployed model, validation cohort and evaluation protocol."""
    model = read_json(root / "models/model_metadata.json")
    metadata = read_json(root / "data/processed/metadata.json")
    if model["dataset_version"] != metadata["dataset_version"] or model[
        "training_matrix_sha256"
    ] != sha256(root / "data/processed/train.npz"):
        raise ValueError(
            "Current processed data differ from the fitted model. Refit and select on validation."
        )
    if metadata.get("dataset_config", cfg["dataset"]) != cfg["dataset"]:
        raise ValueError(
            "Dataset configuration differs from preprocessing. Regenerate processed data."
        )
    return {
        "manifest_sha256": sha256(root / "models/model_metadata.json"),
        "validation_profiles_sha256": sha256(root / "data/processed/validation_profiles.parquet"),
        "processed_metadata_sha256": sha256(root / "data/processed/metadata.json"),
        "seed_size": cfg["dataset"]["seed_profile_size"],
        "k": cfg["evaluation"]["k"],
        "minimum_ndcg_retention": cfg["evaluation"]["minimum_ndcg_retention"],
    }
