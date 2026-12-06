"""Train-only track eligibility, popularity and canonical display metadata."""

from pathlib import Path

import duckdb
import pandas as pd

from src.data.cleaner import normalize, sql_path


def build_catalog(
    db: duckdb.DuckDBPyConnection, training: Path, min_listeners: int, max_tracks: int
) -> pd.DataFrame:
    """Rank listener-qualified tracks and choose their most observed metadata tuple."""
    db.execute(
        f"CREATE OR REPLACE TEMP VIEW train_events AS FROM read_parquet({sql_path(training)})"
    )
    catalog = db.execute(
        """
        WITH ranked AS (
          SELECT track_id, count(*) track_play_count, count(DISTINCT user_id) track_listener_count
          FROM train_events GROUP BY track_id HAVING count(DISTINCT user_id) >= ?
          ORDER BY track_listener_count DESC, track_id LIMIT ?
        ), labels AS (
          SELECT track_id, artist_id, artist_name, track_title, count(*) occurrences
          FROM train_events SEMI JOIN ranked USING(track_id) GROUP BY track_id, artist_id, artist_name, track_title
          QUALIFY row_number() OVER (
            PARTITION BY track_id ORDER BY occurrences DESC, artist_id, artist_name, track_title
          ) = 1
        ), artists AS (
          SELECT artist_id, count(*) artist_play_count, count(DISTINCT user_id) artist_listener_count
          FROM train_events GROUP BY artist_id
        )
        SELECT ranked.*, labels.artist_name, labels.track_title, labels.artist_id,
               artists.artist_play_count, artists.artist_listener_count
        FROM ranked JOIN labels USING(track_id) JOIN artists USING(artist_id)
        ORDER BY track_listener_count DESC, track_id
    """,
        [min_listeners, max_tracks],
    ).df()
    if catalog.empty:
        raise ValueError(
            "No training tracks meet the configured minimum distinct listener threshold."
        )
    catalog.insert(1, "track_index", range(len(catalog)))
    catalog["normalized_track_title"] = catalog.track_title.map(normalize)
    catalog["normalized_artist_name"] = catalog.artist_name.map(normalize)
    return catalog
