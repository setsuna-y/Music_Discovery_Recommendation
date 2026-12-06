"""Structured stage events for a pipeline run."""

import json
from datetime import UTC, datetime
from pathlib import Path


def record(path: Path, stage: str, status: str, **fields: object) -> None:
    """Append one machine-readable event and echo it to the terminal."""
    event = dict(time=datetime.now(UTC).isoformat(), stage=stage, status=status, **fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)
