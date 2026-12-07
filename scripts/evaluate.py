"""Compare all five models against the same eligible catalog and user cohort."""

import argparse
import subprocess
import sys

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.evaluation.benchmark_metadata import experimental_configuration
from src.evaluation.evaluator import evaluate_models, summarize_sources
from src.evaluation.experiments import cohort, new_run, read_json, selection_identity
from src.models.persistence import load_bundle, sha256, write_json


def evaluate(split: str) -> dict:
    """Evaluate frozen settings. Validation also supports explicitly labeled defaults."""
    cfg = load_experiment_config()
    bundle = load_bundle(ROOT / "models")
    freeze_path = ROOT / "models/frozen_selection.json"
    identity = selection_identity(ROOT, cfg)
    freeze = {}
    if freeze_path.is_file():
        freeze = read_json(freeze_path)
        archive = ROOT / "results/sensitivity_analysis" / freeze["run_id"] / "selection.json"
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
    seed_size = cfg["dataset"]["seed_profile_size"]
    top_k = cfg["evaluation"]["k"]
    details, metrics = evaluate_models(bundle, profiles, total, settings, seed_size, top_k)
    run = new_run(ROOT / "results/comparisons", cfg)
    summary = {
        "split": split,
        "dataset_version": bundle.metadata["dataset_version"],
        "run_id": run.name,
        "selection_run": freeze.get("run_id"),
        "minimum_ndcg_retention": cfg["evaluation"]["minimum_ndcg_retention"],
        "evaluated_profiles_sha256": sha256(ROOT / f"data/processed/{split}_profiles.parquet"),
        "manifest_sha256": identity["manifest_sha256"],
        "settings": settings,
        "ranking_protocol": {
            "seed_profile_size": seed_size,
            "top_k": top_k,
            "candidate_scope": "full_training_catalog_excluding_seeds",
            "blocked_artists": False,
            "negative_sampling": False,
            # evaluate_models checks the exact distinct in-catalog seed count for every account.
            "candidate_pool_size": len(bundle.catalog) - seed_size,
            "score_normalization": "per_listener_eligible_minmax",
            "reranking_policy": "greedy_artist_repeat_v1",
        },
        "validation_feasible": freeze.get("validation_feasible"),
        "models": list(metrics.values()),
    }
    details.to_csv(run / "per_user.csv", index=False)
    summary["experimental_configuration"] = experimental_configuration(
        summary, cfg, bundle.metadata, identity["manifest_sha256"]
    )
    raw_manifest = ROOT / "data/raw/manifest.json"
    if raw_manifest.is_file():
        sources = read_json(raw_manifest).get("raw_users_by_source", {})
        if sources:
            summary["by_source"] = summarize_sources(
                details, profiles, {name: counts[split] for name, counts in sources.items()}
            )
    write_json(run / "summary.json", summary)
    for location, names in [
        ("results/baseline", ["Popularity"]),
        ("results/als", ["ALS"]),
        ("results/reranking", ["Discovery", "Diversity", "Combined"]),
    ]:
        path = new_run(ROOT / location, cfg, run.name)
        subset = {**summary, "models": [metrics[n] for n in names]}
        if "by_source" in summary:
            subset["by_source"] = [row for row in summary["by_source"] if row["model"] in names]
        write_json(path / "summary.json", subset)
    print(run)
    return summary


def main() -> None:
    """Use validation unless final test evaluation is requested explicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument(
        "--figures", action="store_true", help="Render figures for this exact evaluation run."
    )
    args = parser.parse_args()
    summary = evaluate(args.split)
    if args.figures:
        path = ROOT / "results/comparisons" / summary["run_id"] / "summary.json"
        subprocess.run(
            [sys.executable, "-m", "scripts.generate_figures", "--summary", str(path)],
            check=True,
        )


if __name__ == "__main__":
    main()
