"""Cleaning, schema discovery, aggregation, chronological order and integration tests."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data.cleaner import clean, connection
from src.data.loader import digest, write_json
from src.data.preprocessor import preprocess


def raw_rows(user: str, tracks: list[str]) -> pd.DataFrame:
    """Return ordered, fully synthetic listening events with intentional repetition."""
    return pd.DataFrame(
        {
            "user_id": [user] * len(tracks),
            "musicbrainz_track_id": tracks,
            "artist_name": ["Example Artist"] * len(tracks),
            "track_name": tracks,
            "timestamp": pd.date_range("2001-01-01", periods=len(tracks), freq="min"),
        }
    )


def test_cleaning_order_and_duplicate_removal(tmp_path):
    rows = raw_rows("u", ["v2", "v1", "live", ""])
    broken = rows.iloc[[0]].assign(timestamp=pd.NaT)
    mixed = pd.concat([rows.iloc[::-1], rows.iloc[[0]], broken], ignore_index=True)
    mixed.to_parquet(tmp_path / "raw.parquet")
    with connection(tmp_path) as db:
        clean(db, tmp_path / "raw.parquet", tmp_path / "clean.parquet")
    result = pd.read_parquet(tmp_path / "clean.parquet")
    assert result.track_id.tolist() == ["v2", "v1", "live"]
    assert result.timestamp.is_monotonic_increasing
    assert set(result.artist_id) == {"name:example artist"}


def populate(root: Path) -> None:
    """Write three tiny synthetic source files and their own manifest."""
    raw = root / "data/raw"
    raw.mkdir(parents=True)
    splits = {
        "train": pd.concat(
            [raw_rows("a", ["1", "2", "2", "3", "rare"]), raw_rows("b", ["3", "2", "1"])]
        ),
        "validation": raw_rows("v", ["1", "2", "3", "rare", "val-only"]),
        "test": raw_rows("t", ["held-out", "2", "3", "1", "3"]),
    }
    files = {}
    for split, df in splits.items():
        path = raw / f"{split}.parquet"
        df.to_parquet(path, index=False)
        files[split] = {"path": path.name, "sha256": digest(path), "size": path.stat().st_size}
    write_json(raw / "manifest.json", {"dataset_version": "synthetic", "files": files})


def test_processed_matrix_and_no_holdout_leakage(tmp_path):
    populate(tmp_path)
    cfg = {"dataset": {"min_track_listeners": 2, "max_catalog_size": 3, "seed_profile_size": 2}}
    meta = preprocess(tmp_path, cfg)
    assert meta["split_users"] == {"train": 2, "validation": 1, "test": 1}
    assert meta["coverage"]["validation"]["distinct_song_coverage"] == 3 / 5
    assert meta["coverage"]["test"]["event_coverage"] == 4 / 5
    cat = pd.read_parquet(tmp_path / "models/catalog.parquet")
    assert cat.track_id.tolist() == ["1", "2", "3"]
    assert cat.track_listener_count.tolist() == [2, 2, 2]
    matrix = sparse.load_npz(tmp_path / "data/processed/train.npz")
    np.testing.assert_allclose(matrix.toarray(), np.log1p([[1, 2, 1], [1, 1, 1]]))
    user = pd.read_parquet(tmp_path / "data/processed/test_profiles.parquet").iloc[0]
    assert user.seeds.tolist() == [1, 2] and user.targets.tolist() == [0]


def test_acquisition_integrity(tmp_path):
    import pytest

    from src.data.loader import _fetch

    path = tmp_path / "raw.parquet"
    path.write_bytes(b"existing")
    with pytest.raises(ValueError, match="fails verification"):
        _fetch("unused", path, 2, "bad")
    assert path.read_bytes() == b"existing"
