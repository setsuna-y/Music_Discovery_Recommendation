"""Check validation-only selection and frozen test provenance without downloading data."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from scripts import evaluate, train_als, tune_reranking
from src.config import PROJECT
from src.models.persistence import sha256
from test.test_als import mini_catalog


def test_test_split_is_unused_until_after_freeze(tmp_path, monkeypatch):
    data = tmp_path / "data/processed"
    directory = tmp_path / "models"
    data.mkdir(parents=True)
    directory.mkdir()
    cfg = json.loads((PROJECT / "config.json").read_text())
    cfg["als"].update(factors=4, iterations=2)
    cfg["dataset"]["seed_profile_size"] = 2
    cfg["tuning"].update(als_trials=1, weight_step=0.5)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("MUSIC_CONFIG", str(path))
    for module in (evaluate, train_als, tune_reranking):
        monkeypatch.setattr(module, "ROOT", tmp_path)

    mini_catalog().to_parquet(directory / "catalog.parquet", index=False)
    rng = np.random.default_rng(73)
    matrix = csr_matrix(np.log1p(rng.integers(0, 4, size=(6, 20))))
    save_npz(data / "train.npz", matrix)
    metadata = {"dataset_version": "synthetic", "split_users": {"validation": 3, "test": 2}}
    (data / "metadata.json").write_text(json.dumps(metadata))
    val = pd.DataFrame(
        {"user_id": ["va", "vb"], "seeds": [[0, 1], [1, 2]], "targets": [[2, 3, 4], [0, 7, 8]]}
    )
    val.to_parquet(data / "validation_profiles.parquet", index=False)

    # No test histories are present during fitting or validation selection.
    train_als.train(tune=True)
    with pytest.raises(ValueError, match="frozen"):
        evaluate.evaluate("test")
    tune_reranking.main()
    archived = next((tmp_path / "results/tuning").glob("*/model_metadata.json"))
    assert sha256(archived) == sha256(directory / "model_metadata.json")

    val.assign(user_id=["ta", "tb"]).to_parquet(data / "test_profiles.parquet", index=False)
    summary = evaluate.evaluate("test")
    assert summary["selection_run"] and len(summary["models"]) == 5
    assert summary["evaluated_profiles_sha256"] == sha256(data / "test_profiles.parquet")
    assert all(row["eligible_users"] == 2 and row["list_length"] == 10 for row in summary["models"])
    on_disk = tmp_path / "results/comparisons" / summary["run_id"] / "summary.json"
    saved = json.loads(on_disk.read_text())
    assert saved["ranking_protocol"] == {
        "seed_profile_size": 2,
        "top_k": 10,
        "candidate_scope": "full_training_catalog_excluding_seeds",
        "blocked_artists": False,
        "negative_sampling": False,
        "candidate_pool_size": 18,
        "score_normalization": "per_listener_eligible_minmax",
        "reranking_policy": "greedy_artist_repeat_v1",
    }
    model = json.loads((directory / "model_metadata.json").read_text())
    configuration = saved["experimental_configuration"]
    for key in ("factors", "regularization", "iterations", "alpha"):
        assert configuration[key] == model["hyperparameters"][key]
    assert configuration["random_seed"] == model["random_seed"]
    assert configuration["evaluated_listeners"] == 2 and configuration["split"] == "test"
    assert configuration["minimum_ndcg_retention"] == cfg["evaluation"]["minimum_ndcg_retention"]
    for key in ("candidate_pool_size", "seed_profile_size", "top_k", "score_normalization", "reranking_policy"):
        assert configuration[key] == saved["ranking_protocol"][key]

    saved_model_hash = sha256(directory / "als.joblib")
    metadata["dataset_version"] = "different"
    (data / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="processed data differ"):
        evaluate.evaluate("test")
    assert sha256(directory / "als.joblib") == saved_model_hash
