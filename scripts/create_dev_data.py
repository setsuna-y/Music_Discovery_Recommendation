"""Create a small synthetic listening dataset in an empty, isolated experiment root."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT, load_config
from src.data.loader import FILENAMES, digest, write_json


def create_dev_data(output: Path) -> Path:
    """Generate independent synthetic cohorts with repeat plays and shared taste groups."""
    output = output.resolve()
    if output == PROJECT or (output.exists() and any(output.iterdir())):
        raise ValueError("Select a new or empty directory for this synthetic experiment.")
    raw = output / "data/raw"
    raw.mkdir(parents=True)
    cfg = load_config(PROJECT / "config.json")
    cfg["dataset"].update(
        repository="local/synthetic-development", revision="development-fixture-v1"
    )
    cfg["als"].update(factors=32, iterations=10, num_threads=1)
    cfg["tuning"].update(als_trials=2, weight_step=0.5)
    rng = np.random.default_rng(cfg["project"]["random_seed"])
    write_json(output / "config.json", cfg)
    manifest = {
        "repository": cfg["dataset"]["repository"],
        "dataset_version": cfg["dataset"]["revision"],
        "files": {},
    }
    for split, users in [("train", 24), ("validation", 6), ("test", 6)]:
        records = []
        for user in range(users):
            group_start = 16 + user % 3 * 32
            personal = rng.choice(np.arange(group_start, group_start + 32), 28, replace=False)
            sequence = rng.permutation(np.r_[personal, rng.choice(16, size=14, replace=False)])
            for event, track in enumerate(np.r_[sequence, sequence[:10]]):
                artist = int(track) // 3
                records.append(
                    {
                        "user_id": f"dev-{split}-{user}",
                        "track_id": f"dev-track-{track:03d}",
                        "artist_id": f"dev-artist-{artist:03d}",
                        "artist": f"Example Artist {artist}",
                        "title": f"Synthetic Track {track}",
                        "timestamp": pd.Timestamp("2001-01-01") + pd.Timedelta(minutes=event),
                    }
                )
        frame = pd.DataFrame.from_records(records)
        file = raw / FILENAMES[split]
        frame.to_parquet(file, index=False)
        manifest["files"][split] = {
            "path": file.name,
            "size": file.stat().st_size,
            "sha256": digest(file),
        }
    write_json(raw / "manifest.json", manifest)
    return output


def main() -> None:
    """Create source files without disturbing a real study or installing dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New or empty experiment directory"
    )
    args = parser.parse_args()
    print(create_dev_data(args.output))


if __name__ == "__main__":
    main()
