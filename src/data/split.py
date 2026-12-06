"""Validate original split assignments and construct chronological cold-start cohorts."""

from itertools import combinations
from pathlib import Path

import duckdb
import pandas as pd

from src.data.cleaner import project, sql_path


def verify_disjoint(db: duckdb.DuckDBPyConnection, sources: dict[str, Path]) -> tuple[dict, dict]:
    """Check all raw nonblank user IDs, including users whose events fail cleaning."""
    users = {}
    for split, path in sources.items():
        project(db, path)
        users[split] = {
            row[0]
            for row in db.execute(
                "SELECT DISTINCT user_id FROM projected WHERE user_id IS NOT NULL"
            ).fetchall()
        }
    overlap = {f"{a}_{b}": len(users[a] & users[b]) for a, b in combinations(users, 2)}
    if any(overlap.values()):
        raise ValueError(f"Supplied splits share users: {overlap}. Training aborted.")
    return {split: len(ids) for split, ids in users.items()}, overlap


def make_profiles(
    db: duckdb.DuckDBPyConnection,
    events: Path,
    catalog: pd.DataFrame,
    size: int,
    total_users: int,
    output: Path,
) -> dict:
    """Use earliest distinct songs as seeds. Exclude repeats from subsequent targets."""
    db.register("eligible_catalog", catalog[["track_index", "track_id"]])
    db.execute(f"CREATE OR REPLACE TEMP VIEW histories AS FROM read_parquet({sql_path(events)})")
    counts = db.execute("""
        SELECT count(DISTINCT h.track_id), count(DISTINCT c.track_id),
               count(*), count(c.track_index) FROM histories h LEFT JOIN eligible_catalog c USING(track_id)
    """).fetchone()
    db.execute(f"""
        COPY (
          WITH first_plays AS (
            SELECT user_id, track_id, track_index, min(timestamp) first_ts
            FROM histories JOIN eligible_catalog USING(track_id) GROUP BY ALL
          ), ordered AS (
            SELECT *, row_number() OVER (PARTITION BY user_id ORDER BY first_ts, track_id) ordinal_rank
            FROM first_plays
          )
          SELECT user_id, list(track_index ORDER BY ordinal_rank) FILTER (WHERE ordinal_rank <= {int(size)}) seeds,
                 list(track_index ORDER BY ordinal_rank) FILTER (WHERE ordinal_rank > {int(size)}) targets
          FROM ordered GROUP BY user_id HAVING count(*) > {int(size)} ORDER BY user_id
        ) TO {sql_path(output)} (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    eligible = db.execute(f"SELECT count(*) FROM read_parquet({sql_path(output)})").fetchone()[0]
    return {
        "distinct_songs": counts[0],
        "catalog_songs": counts[1],
        "valid_events": counts[2],
        "catalog_events": counts[3],
        "distinct_song_coverage": counts[1] / counts[0] if counts[0] else None,
        "event_coverage": counts[3] / counts[2] if counts[2] else None,
        "eligible_users": eligible,
        "total_users": total_users,
        "eligible_user_coverage": eligible / total_users if total_users else None,
    }
