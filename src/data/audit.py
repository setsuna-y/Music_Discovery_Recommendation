"""Exact source-level statistics and aggregate-only research figures."""

from __future__ import annotations

import tempfile
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from src.data.cleaner import connection, project, sql_path
from src.data.loader import verified_sources, write_json
from src.data.split import verify_disjoint
from src.utils.helpers import run_id


def _missing(db: duckdb.DuckDBPyConnection, path: Path) -> dict:
    names = pq.ParquetFile(path).schema_arrow.names
    # Source-level missingness includes demographic columns only as aggregate counts.
    query = ", ".join('count(*) - count("' + name.replace('"', '""') + '")' for name in names)
    row = db.execute(f"SELECT {query} FROM read_parquet({sql_path(path)})").fetchone()
    return dict(zip(names, row))


def _split_stats(db: duckdb.DuckDBPyConnection, path: Path, staging: Path) -> dict:
    project(db, path)
    db.execute(f"""
        COPY (SELECT user_id, track_id, coalesce(artist_id, 'name:' || norm_text(artist_name)) artist_id,
                     timestamp, hash(user_id) % 24 bucket FROM projected)
        TO {sql_path(staging)} (FORMAT PARQUET, PARTITION_BY (bucket))
    """)
    pairs, duplicates = 0, 0
    for bucket in sorted(staging.glob("bucket=*")):
        pair_count, excess = db.execute(f"""
            SELECT count(DISTINCT (user_id,track_id)) FILTER (
                    WHERE user_id IS NOT NULL AND track_id IS NOT NULL),
                   count(*) FILTER (WHERE user_id IS NOT NULL AND track_id IS NOT NULL AND timestamp IS NOT NULL)
                   - count(DISTINCT (user_id,track_id,timestamp)) FILTER (
                    WHERE user_id IS NOT NULL AND track_id IS NOT NULL AND timestamp IS NOT NULL)
            FROM read_parquet({sql_path(bucket / "*.parquet")})
        """).fetchone()
        pairs += pair_count
        duplicates += excess
    row = db.execute(f"""
        SELECT count(*), count(DISTINCT user_id), count(DISTINCT track_id), count(DISTINCT artist_id),
               count(*) - count(timestamp) FROM read_parquet({sql_path(staging / "*/*.parquet")})
    """).fetchone()
    result = dict(zip(["events", "users", "tracks", "artists", "invalid_timestamps"], row))
    result.update(
        user_track_pairs=pairs, duplicate_events=duplicates, missing_by_column=_missing(db, path)
    )
    result["sparsity"] = _sparsity(result)
    return result


def _sparsity(stats: dict) -> float | None:
    space = stats["users"] * stats["tracks"]
    return 1 - stats["user_track_pairs"] / space if space else None


def _figures(folder: Path, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, label in [
        ("user_activity", "users"),
        ("track_popularity", "tracks"),
        ("artist_popularity", "artists"),
    ]:
        data = pd.read_csv(folder / f"{name}.csv")
        fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
        ax.loglog(data.events, data.frequency, ".", color="#295977", markersize=3)
        ax.set(
            xlabel=f"Listening events per {label[:-1]} (log scale)",
            ylabel=f"Number of {label} (log scale)",
            title=f"Listening activity across {label}",
        )
        for ext in ["png", "svg"]:
            fig.savefig(folder / f"{name}.{ext}", dpi=170)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    table = summary["splits"]
    bars = ax.bar(list(table), [100 * (table[s]["sparsity"] or 0) for s in table], color="#295977")
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set(
        ylim=(0, 110),
        ylabel="Unobserved user–track pairs (%)",
        title="Interaction sparsity by split",
    )
    for ext in ["png", "svg"]:
        fig.savefig(folder / f"sparsity.{ext}", dpi=170)
    plt.close(fig)


def audit(root: Path, config: dict) -> Path:
    """Compute exact split and union statistics, retain only aggregate public results."""
    manifest, sources = verified_sources(root / "data/raw")
    directory = root / "results/data_audit"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / run_id()
    with connection(root) as db, tempfile.TemporaryDirectory(dir=root / "runtime/temp") as tmp:
        workspace = Path(tmp)
        stage = workspace / "report"
        stage.mkdir()
        _, overlap = verify_disjoint(db, sources)
        stats = {
            split: _split_stats(db, path, workspace / split) for split, path in sources.items()
        }
        db.execute(
            f"CREATE TEMP VIEW events AS FROM read_parquet({sql_path(workspace / '*/bucket=*/*.parquet')})"
        )
        totals = {
            field: sum(s[field] for s in stats.values())
            for field in [
                "events",
                "users",
                "invalid_timestamps",
                "duplicate_events",
                "user_track_pairs",
            ]
        }
        for key, population, name in [
            ("user_id", "users", "user_activity"),
            ("artist_id", "artists", "artist_popularity"),
            ("track_id", "tracks", "track_popularity"),
        ]:
            dist = db.execute(f"""
              WITH counts AS (SELECT {key}, count(*) AS events FROM events
                              WHERE {key} IS NOT NULL GROUP BY {key})
              SELECT events, count(*) frequency FROM counts GROUP BY events ORDER BY events
            """).df()
            dist.to_csv(stage / f"{name}.csv", index=False)
            totals[population] = int(dist.frequency.sum())
        db.execute(
            "SELECT cast(timestamp AS DATE) AS date, count(*) events FROM events "
            "WHERE timestamp IS NOT NULL GROUP BY 1 ORDER BY 1"
        ).df().to_csv(stage / "events_by_day.csv", index=False)
        totals["sparsity"] = _sparsity(totals)
        totals["missing_by_column"] = {
            k: sum(s["missing_by_column"].get(k, 0) for s in stats.values())
            for k in sorted(set().union(*(s["missing_by_column"] for s in stats.values())))
        }
        summary = {
            "totals": totals,
            "splits": stats,
            "overlap": overlap,
            "dataset_version": manifest["dataset_version"],
            "config": config,
        }
        _figures(stage, summary)
        write_json(stage / "summary.json", summary)
        stage.replace(output)
    return output
