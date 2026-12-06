"""CPU training, confidence conventions and deployment integrity."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.models.als import confidence_matrix, fit_als
from src.models.persistence import Bundle, load_bundle, save_als, save_popularity
from src.models.popularity import popularity_scores


def mini_catalog() -> pd.DataFrame:
    """Construct twenty synthetic items across four artists."""
    indices = np.arange(20)
    return pd.DataFrame(
        {
            "track_id": [f"t{i}" for i in indices],
            "track_index": indices,
            "track_title": [f"Title {i}" for i in indices],
            "artist_id": [f"a{i % 4}" for i in indices],
            "artist_name": [f"Artist {i % 4}" for i in indices],
            "track_listener_count": 1 + indices % 2,
            "artist_listener_count": 1 + indices % 4,
        }
    )


def synthetic_model(directory: Path) -> Bundle:
    """Train actual implicit factors from small log-weighted fixture counts."""
    catalog = mini_catalog()
    raw = np.random.default_rng(137).integers(0, 4, size=(12, len(catalog)))
    model = fit_als(
        csr_matrix(np.log1p(raw)),
        {"factors": 4, "alpha": 10, "regularization": 0.1, "iterations": 3, "num_threads": 1},
        seed=19,
    )
    catalog.to_parquet(directory / "catalog.parquet", index=False)
    save_popularity(directory)
    metadata = save_als(directory, model, "unit-fixture", {}, raw.shape, "fixture")
    assert model.training_loss is not None and np.isfinite(model.training_loss)
    return Bundle(catalog, model.item_factors, popularity_scores(catalog), metadata)


def test_confidences_scale_once():
    raw = np.array([[0, 3], [1, 2]])
    logweights = csr_matrix(np.log1p(raw))
    matrix = confidence_matrix(logweights, 10)
    assert matrix.nnz == 3
    np.testing.assert_allclose(matrix.data, 1 + 10 * np.log1p([3, 1, 2]))
    np.testing.assert_allclose(logweights.data, np.log1p([3, 1, 2]))


def test_als_rank_and_reload(tmp_path):
    model = synthetic_model(tmp_path)
    favorite = ["t0", "t1"]
    indices = model.indices(favorite)
    scores = model.fold.items @ model.profile(favorite)
    eligible = [i for i in range(len(scores)) if i not in indices]
    expected = sorted(eligible, key=lambda i: (-scores[i], i))[:10]
    assert [r["track_index"] for r in model.recommend(favorite)] == expected
    reloaded = load_bundle(tmp_path)
    np.testing.assert_allclose(reloaded.fold.items @ reloaded.profile(favorite), scores)
    assert reloaded.recommend(favorite) == model.recommend(favorite)
    with (tmp_path / "catalog.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_bundle(tmp_path)


def test_missing_model_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts.run_pipeline"):
        load_bundle(tmp_path)
