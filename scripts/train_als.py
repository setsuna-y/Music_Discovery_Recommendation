"""Fit configured CPU implicit ALS and evaluate it on validation users."""

from scipy.sparse import load_npz

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.evaluation.evaluator import evaluate_models
from src.evaluation.experiments import cohort, new_run, read_json
from src.models.als import fit_als
from src.models.persistence import Bundle, read_catalog, save_als, sha256, write_json
from src.models.popularity import popularity_scores


def train(tune: bool = False) -> None:
    """Fit and evaluate candidates, deploying the best validation NDCG model."""
    import pandas as pd

    from src.evaluation.experiments import als_candidates

    config = load_experiment_config()
    data = ROOT / "data/processed"
    directory = ROOT / "models"
    matrix_path = data / "train.npz"
    matrix = load_npz(matrix_path)
    catalog = read_catalog(directory)
    if matrix.shape[1] != len(catalog):
        raise ValueError("Training matrix columns must match the training catalog.")
    dataset = read_json(data / "metadata.json")["dataset_version"]
    profiles, total = cohort(ROOT, "validation")
    seed = config["project"]["random_seed"]
    candidates = (
        als_candidates(config["als"], config["tuning"]["als_trials"], seed)
        if tune
        else [config["als"]]
    )
    run = new_run(ROOT / "results" / ("tuning" if tune else "als"), config)
    rows = []
    best = None
    best_metrics = {}
    for number, params in enumerate(candidates, 1):
        print(f"Fitting ALS trial {number}/{len(candidates)}: {params}", flush=True)
        model = fit_als(matrix, params, seed)
        bundle = Bundle(
            catalog, model.item_factors, popularity_scores(catalog), {"hyperparameters": params}
        )
        _, metrics = evaluate_models(
            bundle,
            profiles,
            total,
            {"ALS": (0.0, 0.0)},
            config["dataset"]["seed_profile_size"],
            config["evaluation"]["k"],
        )
        result = metrics["ALS"]
        rows.append(
            {
                **params,
                **result,
                "trial": number,
                "training_seconds": model.duration,
                "training_loss": model.training_loss,
                "random_seed": seed,
            }
        )
        pd.DataFrame(rows).to_csv(run / "trials.csv", index=False)
        if best is None or result["ndcg"] > best_metrics["ndcg"]:
            best, best_metrics = model, result
    metadata = save_als(directory, best, dataset, best_metrics, matrix.shape, sha256(matrix_path))
    write_json(run / "model_metadata.json", metadata)
    print(run, flush=True)


def main() -> None:
    """Train with the specified initial parameters."""
    train()


if __name__ == "__main__":
    main()
