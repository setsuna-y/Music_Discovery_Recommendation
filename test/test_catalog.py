"""Catalog ranking, metadata normalization, listener thresholds and full-train artist counts."""

import pandas as pd

from src.data.catalog import build_catalog
from src.data.cleaner import connection


def test_deterministic_training_catalog(tmp_path):
    rows = pd.DataFrame(
        {
            "user_id": ["a", "b", "a", "b", "c", "d"],
            "track_id": ["y", "y", "x", "x", "z", "z2"],
            "track_title": ["First", "First", "Ｓong   live", "Ｓong   live", "Extra", "Other"],
            "artist_id": ["A"] * 6,
            "artist_name": ["Ａrtist"] * 6,
        }
    )
    source = tmp_path / "train.parquet"
    rows.sample(frac=1, random_state=42).to_parquet(source)
    with connection(tmp_path) as db:
        cat = build_catalog(db, source, min_listeners=2, max_tracks=1)
    assert cat.track_id.tolist() == ["x"]
    assert cat.track_index.tolist() == [0]
    assert cat.normalized_track_title.tolist() == ["song live"]
    assert cat.normalized_artist_name.tolist() == ["artist"]
    assert cat.artist_listener_count.tolist() == [4]
    assert cat.artist_play_count.tolist() == [6]


def test_historical_exact_name_audit_checks_recording_identity(tmp_path):
    from scripts.audit_matching import exact_coverage

    cat = pd.DataFrame(
        {
            "track_index": range(3),
            "track_id": ["a", "b", "c"],
            "artist_name": ["Band"] * 3,
            "track_title": ["Live", "Live", "Version"],
        }
    )
    events = pd.DataFrame(
        {
            "track_id": ["a", "b", "c", "c", "c", "outside", "absent"],
            "artist_name": ["Band"] * 7,
            "track_title": ["Live", "Live", "Alternate", "Version", "Version", "Version", "Other"],
        }
    )
    path = tmp_path / "history.parquet"
    events.to_parquet(path)
    with connection(tmp_path) as db:
        metrics = exact_coverage(db, path, cat)
    assert metrics["all"]["tracks"] == 5
    assert metrics["all"]["ambiguous"] == 2
    assert metrics["all"]["no_exact_candidate"] == 1
    assert metrics["all"]["correct_exact_rate"] == 0.2
    assert metrics["all"]["precision_of_unique_hits"] == 0.5
    assert metrics["outside_catalog"]["wrong_id"] == 1
