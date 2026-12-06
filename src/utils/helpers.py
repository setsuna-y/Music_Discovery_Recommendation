"""File and run identifiers used by the command-line workflows."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def run_id() -> str:
    """Return a chronological identifier with a suffix for concurrent starts."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:6]


def file_hash(path: Path) -> str:
    """Compute SHA-256 without loading a dataset into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
