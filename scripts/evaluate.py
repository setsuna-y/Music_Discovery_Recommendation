"""Compare all five models against the same eligible catalog and user cohort."""

import argparse

from src.config import ROOT, load_config
from src.evaluation.evaluator import evaluate_models
from src.evaluation.experiments import cohort, new_run, read_json, selection_identity
from src.models.persistence import load_bundle, sha256, write_json


def evaluate(split: str) -> dict:
    """Evaluate frozen settings. Validation also supports explicitly labeled defaults."""
    cfg = load_config()
    bundle = load_bundle(ROOT / "models")
    freeze_path = ROOT / "models/frozen_selection.json"
    identity = selection_identity(ROOT, cfg)
    freeze = {}
    if freeze_path.is_file():
        freeze = read_json(freeze_path)
        archive = ROOT / "results_v2/sensitivity_analysis" / freeze["run_id"] / "selection.json"
        if (
            freeze.get("identity") != identity
            or not archive.is_file()
            or read_json(archive) != freeze
        ):
            raise ValueError("Frozen selection is stale. Run python -m scripts.tune_reranking.")
    elif split == "test":
        raise ValueError(
            "Test requires a frozen validation selection. Run python -m scripts.tune_reranking."
        )
    d = cfg["recommendation"]["discovery_weight"]
    v = cfg["recommendation"]["diversity_weight"]
    settings = freeze.get(
        "settings",
        {
            "Popularity": None,
            "ALS": [0, 0],
            "Discovery": [d, 0],
            "Diversity": [0, v],
            "Combined": [d, v],
        },
    )
    profiles, total = cohort(ROOT, split)
    details, metrics = evaluate_models(
        bundle,
        profiles,
        total,
        settings,
        cfg["dataset"]["seed_profile_size"],
        cfg["evaluation"]["k"],
    )
    run = new_run(ROOT / "results_v2/comparisons", cfg)
    summary = {
        "split": split,
        "dataset_version": bundle.metadata["dataset_version"],
        "run_id": run.name,
        "selection_run": freeze.get("run_id"),
        "evaluated_profiles_sha256": sha256(ROOT / f"data/processed/{split}_profiles.parquet"),
        "manifest_sha256": identity["manifest_sha256"],
        "settings": settings,
        "validation_feasible": freeze.get("validation_feasible"),
        "models": list(metrics.values()),
    }
    details.to_csv(run / "per_user.csv", index=False)
    write_json(run / "summary.json", summary)
    for location, names in [
        ("results/baseline", ["Popularity"]),
        ("results/als", ["ALS"]),
        ("results_v2/reranking", ["Discovery", "Diversity", "Combined"]),
    ]:
        path = new_run(ROOT / location, cfg, run.name)
        write_json(path / "summary.json", {**summary, "models": [metrics[n] for n in names]})
    print(run)
    return summary


def main() -> None:
    """Use validation unless final test evaluation is requested explicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluate(parser.parse_args().split)


if __name__ == "__main__":
    main()
