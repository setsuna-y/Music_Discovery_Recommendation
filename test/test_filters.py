"""Exclusion invariants on both base and controlled rankings."""

import pytest

from test.test_als import synthetic_model


@pytest.mark.parametrize("discovery,diversity", [(0, 0), (0.4, 0.8), (1, 1)])
def test_only_eligible_tracks_and_correct_length(tmp_path, discovery, diversity):
    bundle = synthetic_model(tmp_path)
    out = bundle.recommend(["t0", "t1"], ["a3"], discovery, diversity, 10)
    ids = [row["track_id"] for row in out]
    assert len(ids) == len(set(ids)) == 10
    assert set(ids) <= set(bundle.catalog.track_id) - {"t0", "t1"}
    assert all(row["artist_id"] != "a3" for row in out)
    assert len(bundle.recommend(["t0"], ["a0", "a1", "a2"])) == 5
