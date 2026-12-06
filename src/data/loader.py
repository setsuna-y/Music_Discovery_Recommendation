"""Revision-pinned, checksum-verified acquisition and schema discovery."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

from src.utils.helpers import file_hash as digest

SPLITS = ("train", "validation", "test")
FILENAMES = {
    "train": "train.gz.parquet",
    "validation": "valid.gz.parquet",
    "test": "test.gz.parquet",
}
LOG = logging.getLogger(__name__)


def write_json(path: Path, data: dict) -> None:
    """Publish JSON atomically after serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    os.replace(out.name, path)


def _fetch(url: str, dest: Path, size: int, checksum: str) -> None:
    if dest.exists():
        if dest.stat().st_size != size or digest(dest) != checksum:
            raise ValueError(
                f"Existing file fails verification: {dest}. Inspect or move it before retrying."
            )
        LOG.info("Verified existing %s", dest.name)
        return
    partial = dest.with_suffix(dest.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset < size:
        request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(request, timeout=90) as response:
            append = offset > 0 and response.status == 206
            if append and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise OSError("Server returned an unexpected byte range")
            with partial.open("ab" if append else "wb") as out:
                while chunk := response.read(8 * 1024**2):
                    out.write(chunk)
                    LOG.info("%s %.0f%%", dest.name, 100 * out.tell() / size)
    if partial.stat().st_size != size or digest(partial) != checksum:
        raise ValueError(
            f"Incomplete or corrupt download in {partial}. Inspect the partial file before retrying."
        )
    partial.replace(dest)


def download(raw: Path, repository: str, revision: str) -> dict:
    """Download all three immutable files and publish a reproducibility manifest."""
    raw.mkdir(parents=True, exist_ok=True)
    repo = quote(repository, safe="/")
    api = f"https://huggingface.co/api/datasets/{repo}"
    with urlopen(f"{api}/revision/{quote(revision, safe='')}", timeout=30) as response:
        sha = json.load(response)["sha"]
    with urlopen(f"{api}/tree/{sha}?expand=true", timeout=30) as response:
        tree = {entry["path"]: entry for entry in json.load(response)}
    manifest = {"repository": repository, "dataset_version": sha, "files": {}}
    for split, name in FILENAMES.items():
        entry = tree[name]
        checksum = entry["lfs"]["oid"]
        _fetch(
            f"https://huggingface.co/datasets/{repo}/resolve/{sha}/{name}",
            raw / name,
            entry["size"],
            checksum,
        )
        manifest["files"][split] = {
            "path": name,
            "size": entry["size"],
            "sha256": checksum,
            "schema": str(pq.ParquetFile(raw / name).schema_arrow),
        }
    write_json(raw / "manifest.json", manifest)
    return manifest


def verified_sources(raw: Path) -> tuple[dict, dict[str, Path]]:
    """Reject missing, substituted or damaged raw files before analysis."""
    path = raw / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Raw manifest missing. Run python -m scripts.download_data first.")
    manifest = json.loads(path.read_text())
    sources = {}
    for split in SPLITS:
        item = manifest["files"][split]
        file = raw / item["path"]
        if file.stat().st_size != item["size"] or digest(file) != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {file}")
        sources[split] = file
    return manifest, sources


def columns(path: Path) -> dict[str, str | None]:
    """Resolve semantic fields from the actual Arrow schema."""
    names = set(pq.ParquetFile(path).schema_arrow.names)
    aliases = {
        "user_id": ("user_id", "user"),
        "track_id": ("musicbrainz_track_id", "track_id"),
        "artist_id": ("musicbrainz_artist_id", "artist_id"),
        "track_title": ("track_name", "track_title", "title"),
        "artist_name": ("artist_name", "artist"),
        "timestamp": ("timestamp", "listened_at"),
    }
    resolved = {k: next((n for n in opts if n in names), None) for k, opts in aliases.items()}
    missing = [k for k, v in resolved.items() if v is None and k != "artist_id"]
    if missing:
        raise ValueError(
            f"{path.name}: missing fields {missing}. Observed columns: {sorted(names)}"
        )
    return resolved
