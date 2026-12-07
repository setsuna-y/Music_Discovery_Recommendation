"""Validate a discovery/diversity grid and freeze choices for final testing."""

import itertools

import pandas as pd

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.evaluation.evaluator import evaluate_models
from src.evaluation.experiments import (
    cohort,
    new_run,
    select_reranking,
    selection_identity,
    weight_grid,
)
from src.models.persistence import load_bundle, write_json


def main() -> None:
    """Evaluate the validation grid once per user, then record a frozen manifest."""
    cfg = load_experiment_config()
    bundle = load_bundle(ROOT / "models")
    if not bundle.metadata["validation_metrics"]:
        raise ValueError("Finish validation of ALS before selecting reranking settings.")
    identity = selection_identity(ROOT, cfg)
    profiles, total = cohort(ROOT, "validation")
    weights = weight_grid(cfg["tuning"]["weight_step"])
    settings = {f"{d:g},{v:g}": (d, v) for d, v in itertools.product(weights, repeat=2)}
    _, metrics = evaluate_models(
        bundle,
        profiles,
        total,
        settings,
        cfg["dataset"]["seed_profile_size"],
        cfg["evaluation"]["k"],
    )
    grid = pd.DataFrame(
        [
            {**row, "discovery_weight": settings[name][0], "diversity_weight": settings[name][1]}
            for name, row in metrics.items()
        ]
    )
    grid, selection = select_reranking(grid, cfg["evaluation"]["minimum_ndcg_retention"])
    run = new_run(ROOT / "results/sensitivity_analysis", cfg)
    grid.to_csv(run / "grid.csv", index=False)
    selection.update(
        {
            "run_id": run.name,
            "identity": identity,
            "dataset_version": bundle.metadata["dataset_version"],
        }
    )
    write_json(run / "selection.json", selection)
    write_json(ROOT / "models/frozen_selection.json", selection)
    print(run)


if __name__ == "__main__":
    main()
