"""Exercise the actual fold-in, ranking and matching paths through the ASGI app."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import load_config
from src.models.persistence import Bundle
from src.study.pilot import Pilot


@pytest.fixture
def client(tmp_path):
    n = 25
    catalog = pd.DataFrame(
        [
            {
                "track_id": f"t{i}",
                "track_index": i,
                "track_title": f"Song {i}",
                "artist_id": f"a{i // 3}",
                "artist_name": f"Artist {i // 3}",
                "artist_listener_count": i // 3 + 5,
                "track_listener_count": 5,
            }
            for i in range(n)
        ]
    )
    cfg = load_config()
    cfg["recommendation"]["min_favorite_songs"] = 2
    cfg["api"]["max_upload_bytes"] = 128
    meta = {
        "dataset_version": "test-fixture",
        "hyperparameters": {"alpha": 1, "regularization": 0.1},
    }
    bundle = Bundle(catalog, np.random.default_rng(5).normal(size=(n, 4)), np.ones(n), meta)
    with TestClient(create_app(tmp_path, cfg, bundle)) as c:
        yield c


def test_browser_entry_point(client, monkeypatch):
    monkeypatch.delenv("MUSIC_FRONTEND_URL", raising=False)
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "http://127.0.0.1:8501/"
    monkeypatch.setenv("MUSIC_FRONTEND_URL", "http://localhost:8502/")
    assert client.get("/", follow_redirects=False).headers["location"] == "http://localhost:8502/"
    assert client.get("/favicon.ico").status_code == 204


def test_recommendations_and_constraints(client):
    body = {"favorite_track_ids": ["t0", "t2", "t0"], "blocked_artist_ids": ["a2"]}
    assert client.get("/health").json()["model_ready"]
    assert client.get("/models/info").json()["dataset_version"] == "test-fixture"
    assert client.get("/catalog/statistics").json()["tracks"] == 25
    assert client.post(
        "/profile/create", json={"favorite_track_ids": body["favorite_track_ids"]}
    ).json() == {"favorite_count": 2, "factors": 4}
    rows = client.post("/recommendations", json=body).json()
    ids = {r["track_id"] for r in rows}
    assert len(ids) == len(rows) == 10
    assert ids <= {f"t{i}" for i in range(25)} - {"t0", "t2"}
    assert "a2" not in {r["artist_id"] for r in rows}
    for changes in [
        {"discovery_weight": -0.1},
        {"top_k": 11},
        {"blocked_artist_ids": ["unknown"]},
        {"favorite_track_ids": ["t0"]},
        {"favorite_track_ids": ["unknown", "t2"]},
    ]:
        assert client.post("/recommendations", json=dict(body, **changes)).status_code == 422


def test_import_search_and_match(client):
    assert client.get("/catalog/search", params={"q": "Song 0"}).json()[0]["track_id"] == "t0"
    assert client.get("/catalog/artists", params={"q": "Artist 1"}).json()[0]["artist_id"] == "a1"
    response = client.post(
        "/songs/import", files={"file": ("songs.csv", b"artist,title\nArtist 0,Song 0")}
    )
    assert response.json()["songs"][0]["artist"] == "Artist 0"
    report = client.post(
        "/songs/match", json={"content": response.json()["content"], "file_type": "csv"}
    )
    assert report.json()["summary"]["match_rate"] == 1
    for filename, data, status in [
        ("x.csv", b"x" * 130, 413),
        ("x.joblib", b"xx", 415),
        ("x.txt", b"a" * 70000, 413),
        ("x.txt", b"\xff", 422),
        ("x.csv", b"bad", 422),
    ]:
        assert client.post("/songs/import", files={"file": (filename, data)}).status_code == status


def test_missing_model_and_empty_results(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert not client.get("/health").json()["model_ready"]
        r = client.get("/catalog/statistics")
        assert r.status_code == 503 and "scripts.build_combined" in r.json()["detail"]
        assert client.get("/evaluation/summary").json() == {"runs": {}}
        assert client.get("/dataset/summary").json()["audit"] == {}


def test_blinded_pilot_shared_items_count_once(client, tmp_path):
    body = {"favorite_track_ids": ["t0", "t2"], "discovery_weight": 0, "diversity_weight": 0}
    ballot = client.post("/study/start", json=body).json()
    assert len(ballot["items"]) == 10
    assert all(set(r) == {"item_id", "track_title", "artist_name"} for r in ballot["items"])
    ratings = [
        {"item_id": r["item_id"], "liking": 5, "heard": False, "save": True}
        for r in ballot["items"]
    ]
    token = ballot["token"]
    assert (
        client.post("/study/ratings", json={"token": token, "ratings": ratings[:-1]}).status_code
        == 422
    )
    for _ in range(2):
        assert (
            client.post("/study/ratings", json={"token": token, "ratings": ratings}).status_code
            == 200
        )
    ratings[0]["liking"] = 1
    assert (
        client.post("/study/ratings", json={"token": token, "ratings": ratings}).status_code == 422
    )
    report = Pilot(tmp_path / "runtime/cache/combined/results/user_study").summarize()
    assert len(report["participants"]) == 3
    for method in ("als", "reranked", "pooled"):
        assert report["summary"][method]["discovery_success"] == 1
        assert report["summary"][method]["evaluated"] == 10


def test_streamlit_interactive_flow(client, monkeypatch):
    """Drive actual UI widgets through the local ASGI client without a network listener."""
    from pathlib import Path

    import requests
    from streamlit.testing.v1 import AppTest

    def local_request(method, url, **kwargs):
        from urllib.parse import urlsplit

        kwargs.pop("timeout")
        return client.request(method, urlsplit(url).path, **kwargs)

    monkeypatch.setattr(requests, "request", local_request)
    # The transport adapter returns httpx.Response; requests.Response exposes .ok.
    import httpx

    monkeypatch.setattr(httpx.Response, "ok", property(lambda r: r.is_success), raising=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/frontend/app.py"))
    app.run()
    assert not app.exception
    app.text_area[0].input("Artist 0 - Song 0\nArtist 0 - Song 2").run()
    next(b for b in app.button if b.label == "Match list").click().run()
    assert len(app.session_state["favorites"]) == 2
    next(b for b in app.button if b.label == "Generate recommendations").click().run()
    assert len(app.session_state["ranking"][1]) == 10
    app.sidebar.radio[0].set_value("Model comparison").run()
    assert any("No evaluation" in i.value for i in app.info)
    assert "Volunteer pilot" not in app.sidebar.radio[0].options
    app.sidebar.radio[0].set_value("Research methodology").run()
    next(b for b in app.button if b.label == "Open volunteer study").click().run()
    assert any("already displayed" in i.value for i in app.info)
    assert not app.checkbox
    next(b for b in app.button if b.label == "Back to music discovery").click().run()
    assert app.sidebar.radio[0].value == "Music discovery"
    assert len(app.session_state["favorites"]) == 2
    assert not app.exception
