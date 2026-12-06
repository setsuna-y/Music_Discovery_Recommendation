"""Column projection, event validation and deterministic duplicate resolution."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from src.data.loader import columns
from src.matching.normalization import normalize


def sql_path(path: Path) -> str:
    """Quote a local path as a SQL string literal."""
    return "'" + str(path).replace("'", "''") + "'"


@contextmanager
def connection(root: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Create an isolated, spillable analytical session for large Parquet aggregates."""
    spill = root / "runtime/temp"
    spill.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=spill) as work,
        duckdb.connect(
            config={
                "memory_limit": "3GB",
                "threads": 2,
                "preserve_insertion_order": False,
                "temp_directory": work,
            }
        ) as db,
    ):
        db.create_function("norm_text", normalize, [str], str)
        yield db


def project(db: duckdb.DuckDBPyConnection, path: Path, view: str = "projected") -> None:
    """Expose only required fields. Treat blank IDs and display metadata as missing."""
    fields = columns(path)
    selected = []
    for name, source in fields.items():
        col = f'"{source}"' if source else "NULL"
        if name == "timestamp":
            expr = f"try_cast({col} AS TIMESTAMP_NS)"
        else:
            expr = f"nullif(trim(cast({col} AS VARCHAR)), '')"
        selected.append(f'{expr} AS "{name}"')
    db.execute(
        f"CREATE OR REPLACE TEMP VIEW {view} AS SELECT {', '.join(selected)} "
        f"FROM read_parquet({sql_path(path)})"
    )


def clean(db: duckdb.DuckDBPyConnection, path: Path, dest: Path) -> None:
    """Select one valid row per user, track and timestamp and order it chronologically."""
    project(db, path)
    # Hash-partition by user before sorting. All copies of an event enter one shard.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        shards = Path(tmp) / "shards"
        db.execute(f"""
            COPY (SELECT *, hash(user_id) % 24 AS bucket FROM projected
                  WHERE user_id IS NOT NULL AND track_id IS NOT NULL AND timestamp IS NOT NULL
                    AND track_title IS NOT NULL AND artist_name IS NOT NULL)
            TO {sql_path(shards)} (FORMAT PARQUET, PARTITION_BY (bucket))
        """)
        parts = sorted(shards.glob("*/*.parquet"))
        query = """
            SELECT user_id, track_id, timestamp, coalesce(artist_id, 'name:' || norm_text(artist_name)) artist_id,
                   artist_name, track_title FROM (
              SELECT DISTINCT ON (user_id, track_id, timestamp) * FROM {source}
              ORDER BY user_id, track_id, timestamp, artist_id NULLS LAST, artist_name, track_title
            ) ORDER BY user_id, timestamp, track_id
        """
        schema = db.execute(query.format(source="projected") + " LIMIT 0").arrow().schema
        with pq.ParquetWriter(dest, schema, compression="zstd") as out:
            for directory in sorted({part.parent for part in parts}):
                source = (
                    f"read_parquet({sql_path(directory / '*.parquet')}, hive_partitioning=false)"
                )
                for batch in db.execute(query.format(source=source)).to_arrow_reader(65536):
                    out.write_batch(batch)
