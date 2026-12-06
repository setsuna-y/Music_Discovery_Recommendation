"""Split-overlap detection and deterministic seed boundaries."""

import pandas as pd
import pytest

from src.data.cleaner import connection
from src.data.split import make_profiles, verify_disjoint
from test.test_preprocessing import raw_rows


def test_overlap_rejected_even_for_invalid_event(tmp_path):
    a = raw_rows("same", ["a"])
    b = raw_rows("same", ["b"]).assign(timestamp=pd.NaT)
    a.to_parquet(tmp_path / "a.parquet")
    b.to_parquet(tmp_path / "b.parquet")
    with connection(tmp_path) as db, pytest.raises(ValueError, match="share users"):
        verify_disjoint(db, {"train": tmp_path / "a.parquet", "test": tmp_path / "b.parquet"})


def test_chronological_ties_and_ineligible_users(tmp_path):
    rows = pd.concat(
        [raw_rows("ok", ["z", "c", "a", "z", "b"]), raw_rows("short", ["b", "c"])]
    ).rename(columns={"musicbrainz_track_id": "track_id"})
    rows["timestamp"] = pd.Timestamp("2000-01-01")
    path = tmp_path / "events.parquet"
    rows.to_parquet(path)
    catalog = pd.DataFrame({"track_id": ["z", "c", "b", "a"], "track_index": [0, 1, 2, 3]})
    dest = tmp_path / "cohort.parquet"
    with connection(tmp_path) as db:
        info = make_profiles(db, path, catalog, 2, 2, dest)
    assert info["eligible_user_coverage"] == 0.5
    row = pd.read_parquet(dest).iloc[0]
    assert row.user_id == "ok"
    assert row.seeds.tolist() == [3, 2]
    assert row.targets.tolist() == [1, 0]
