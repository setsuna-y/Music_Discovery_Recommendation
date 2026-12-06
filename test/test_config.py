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
