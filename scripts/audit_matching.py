"""Measure recording-ID correctness of exact artist–title matching on held-out tracks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.data.cleaner import connection, sql_path
from src.data.loader import write_json
from src.evaluation.experiments import new_run, read_json
from src.matching.exact_match import build_index
from src.matching.normalization import normalize
from src.utils.helpers import file_hash


def exact_coverage(db: duckdb.DuckDBPyConnection, events: Path, catalog: pd.DataFrame) -> dict:
    """Probe each distinct held-out ID once, then score unique hits against its known ID."""
    names = build_index(catalog)
    catalog_ids = set(catalog.track_id)
    counts = {group: Counter() for group in ["all", "in_catalog", "outside_catalog"]}
    labels = db.execute(f"""
        WITH variants AS (
          SELECT track_id, artist_name, track_title, count(*) frequency
          FROM read_parquet({sql_path(events)}) GROUP BY ALL
        ) SELECT track_id, artist_name, track_title FROM variants
          QUALIFY row_number() OVER (
            PARTITION BY track_id ORDER BY frequency DESC, artist_name, track_title
          ) = 1
    """).to_arrow_reader(32768)
    for batch in labels:
        for track, artist, title in zip(*(column.to_pylist() for column in batch.columns)):
            hits = names.get((normalize(artist), normalize(title)), ())
            if not hits:
                status = "no_exact_candidate"
            elif len(hits) > 1:
                status = "ambiguous"
            else:
                status = "correct" if track == hits[0] else "wrong_id"
            for group in ("all", "in_catalog" if track in catalog_ids else "outside_catalog"):
                counts[group][status] += 1
                counts[group]["tracks"] += 1
    result = {}
    for group, c in counts.items():
        total = c["tracks"]
        assigned = c["correct"] + c["wrong_id"]
        row = {
            "tracks": total,
            **{key: c[key] for key in ["correct", "wrong_id", "ambiguous", "no_exact_candidate"]},
        }
        row.update(
            unique_hit_rate=assigned / total if total else None,
            correct_exact_rate=c["correct"] / total if total else None,
            precision_of_unique_hits=c["correct"] / assigned if assigned else None,
        )
        result[group] = row
    return result


def main() -> None:
    """Write aggregate validation and test counts using the frozen research catalog."""
    config = load_experiment_config()
    models = ROOT / "models"
    selection = read_json(models / "frozen_selection.json")
    metadata_file = models / "model_metadata.json"
    metadata = read_json(metadata_file)
    cat_path = models / "catalog.parquet"
    catalog_hash = file_hash(cat_path)
    if (
        file_hash(metadata_file) != selection["identity"]["manifest_sha256"]
        or metadata["sha256"]["catalog.parquet"] != catalog_hash
    ):
        raise ValueError("Catalog or model metadata differs from the frozen selection.")
    catalog = pd.read_parquet(cat_path)
    report = {
        "dataset_version": selection["dataset_version"],
        "frozen_selection_run": selection["run_id"],
        "catalog_sha256": catalog_hash,
        "unit": "distinct cleaned held-out track ID",
        "ranking_signal": "unique exact normalized artist-title pair",
    }
    with connection(ROOT) as db:
        report["splits"] = {
            split: exact_coverage(db, ROOT / f"data/interim/{split}_events.parquet", catalog)
            for split in ("validation", "test")
        }
    folder = new_run(ROOT / "results/metrics", config)
    write_json(folder / "historical_matching.json", report)
    print(folder)


if __name__ == "__main__":
    main()
