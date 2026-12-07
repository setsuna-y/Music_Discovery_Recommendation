"""Verify configuration errors at the command-line boundary."""

import json

import pytest

from src.config import load_config


@pytest.mark.parametrize(
    ("section", "key", "invalid"),
    [
        ("dataset", "max_catalog_size", 20001),
        ("dataset", "min_track_listeners", 0),
        ("recommendation", "discovery_weight", 1.1),
        ("recommendation", "top_k", 11),
        ("als", "regularization", 0),
        ("tuning", "weight_step", 0),
        ("dataset", "misspelled", True),
    ],
)
def test_reject_invalid_config(tmp_path, section, key, invalid):
    cfg = load_config()
    cfg[section][key] = invalid
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_research_config_uses_combined_workspace_and_respects_override(tmp_path, monkeypatch):
    from src import config

    monkeypatch.delenv("MUSIC_CONFIG", raising=False)
    monkeypatch.setattr(config, "EXPERIMENT_ROOT", tmp_path)
    pooled = load_config(config.PROJECT / "config.json")
    pooled["dataset"]["repository"] = "Last.fm 1K + ListenBrainz"
    (tmp_path / "config.json").write_text(json.dumps(pooled))
    assert config.load_experiment_config()["dataset"] == pooled["dataset"]

    custom = tmp_path / "custom.json"
    pooled["als"]["factors"] = 32
    custom.write_text(json.dumps(pooled))
    monkeypatch.setenv("MUSIC_CONFIG", str(custom))
    assert config.load_experiment_config()["als"]["factors"] == 32
