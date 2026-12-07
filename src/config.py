"""Validated experiment configuration and environment-specific paths."""

import json
import os
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MUSIC_ROOT", PROJECT)).expanduser().resolve()
COMBINED_WORKSPACE = PROJECT / "runtime/cache/combined"
EXPERIMENT_ROOT = ROOT if os.environ.get("MUSIC_ROOT") else COMBINED_WORKSPACE
Unit = Annotated[float, Field(ge=0, le=1)]


class Section(BaseModel):
    """Reject typos, non-finite values and inappropriate coercions."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Project(Section):
    name: str
    random_seed: Annotated[int, Field(ge=0, le=2**31 - 1)]


class Dataset(Section):
    repository: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    max_catalog_size: Annotated[int, Field(ge=1, le=20000)]
    min_track_listeners: Annotated[int, Field(ge=5)]
    seed_profile_size: PositiveInt


class ALS(Section):
    factors: PositiveInt
    regularization: PositiveFloat
    alpha: PositiveFloat
    iterations: PositiveInt
    num_threads: PositiveInt


class Tuning(Section):
    als_trials: PositiveInt
    weight_step: Annotated[float, Field(gt=0, le=1)]


class Recommendation(Section):
    top_k: Annotated[int, Field(ge=1, le=10)]
    min_favorite_songs: PositiveInt
    discovery_weight: Unit
    diversity_weight: Unit


class Evaluation(Section):
    k: Annotated[int, Field(ge=10, le=10)]
    minimum_ndcg_retention: Unit


class API(Section):
    host: str
    port: Annotated[int, Field(ge=1, le=65535)]
    max_upload_bytes: PositiveInt


class Matching(Section):
    min_fuzzy_score: Annotated[float, Field(ge=0, le=100)]
    candidate_limit: PositiveInt


class Configuration(Section):
    project: Project
    dataset: Dataset
    als: ALS
    tuning: Tuning
    recommendation: Recommendation
    evaluation: Evaluation
    api: API
    matching: Matching


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the active JSON config. MUSIC_CONFIG overrides both default locations."""
    default = ROOT / "config.json"
    if not default.is_file():
        default = PROJECT / "config.json"
    source = path or Path(os.environ.get("MUSIC_CONFIG", default))
    try:
        return Configuration.model_validate(json.loads(source.read_text())).model_dump()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid configuration at {source}: {exc}") from exc


def load_experiment_config(path: Path | None = None) -> dict[str, Any]:
    """Load the active research configuration, defaulting to the pooled experiment."""
    source = path or Path(os.environ.get("MUSIC_CONFIG", EXPERIMENT_ROOT / "config.json"))
    if source == COMBINED_WORKSPACE / "config.json" and not source.is_file():
        raise FileNotFoundError(
            "Prepare both listening datasets with python -m scripts.prepare_combined."
        )
    return load_config(source)
