"""Local blinded pilot. The random token grants access to one anonymous ballot."""

import json
import secrets
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class Pilot:
    """Keep model provenance and anonymous ratings on the local research server."""

    def __init__(self, directory: Path):
        self.db = directory / "private" / "pilot.sqlite3"

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open a short local transaction and close it on every path."""
        self.db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db)
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS ballot (
                token TEXT PRIMARY KEY, participant TEXT UNIQUE, items TEXT, ratings TEXT, design TEXT
            )""")
            with conn:
                yield conn
        finally:
            conn.close()

    def start(self, original: list[dict], reranked: list[dict], design: dict) -> dict:
        """Shuffle the union of two lists, saving both origins for shared tracks."""
        items = {}
        for method, rows in (("als", original), ("reranked", reranked)):
            for row in rows:
                track = str(row["track_id"])
                if track not in items:
                    items[track] = {
                        "item_id": secrets.token_hex(8),
                        "track_id": track,
                        "track_title": row["track_title"],
                        "artist_name": row["artist_name"],
                        "origins": [],
                    }
                items[track]["origins"].append(method)
        if not items:
            raise ValueError("The catalog contains no eligible study tracks.")
        order = list(items.values())
        secrets.SystemRandom().shuffle(order)
        token = secrets.token_urlsafe(32)
        with self.connection() as db:
            db.execute(
                "INSERT INTO ballot VALUES (?, ?, ?, NULL, ?)",
                (token, secrets.token_hex(8), json.dumps(order), json.dumps(design)),
            )
        return {
            "token": token,
            "items": [{k: r[k] for k in ("item_id", "track_title", "artist_name")} for r in order],
        }

    def submit(self, token: str, ratings: list[dict]) -> None:
        """Commit one complete ballot. Identical retries return successfully."""
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT items, ratings FROM ballot WHERE token=?", (token,)).fetchone()
            if row is None:
                raise KeyError("Unknown pilot session.")
            ids = {item["item_id"] for item in json.loads(row[0])}
            answers = {r["item_id"]: r for r in ratings}
            if set(answers) != ids or len(answers) != len(ratings):
                raise ValueError("Submit one rating for each displayed song.")
            blob = json.dumps(answers, sort_keys=True)
            if row[1] is not None and row[1] != blob:
                raise ValueError("This pilot session already has a completed ballot.")
            db.execute("UPDATE ballot SET ratings=? WHERE token=?", (blob, token))

    def summarize(self) -> dict:
        """Compute per-participant and pooled metrics from completed ballots only."""
        groups = defaultdict(list)
        participants = []
        with self.connection() as db:
            query = "SELECT participant, items, ratings, design FROM ballot WHERE ratings IS NOT NULL ORDER BY participant"
            for participant, items, ratings, design in db.execute(query):
                by_model = defaultdict(list)
                answers = json.loads(ratings)
                for item in json.loads(items):
                    for group in ["pooled"] + item["origins"]:
                        by_model[group].append(answers[item["item_id"]])
                for group, rows in by_model.items():
                    groups[group].extend(rows)
                    participants.append(
                        dict(
                            participant=participant,
                            model=group,
                            design=json.loads(design),
                            **_metrics(rows),
                        )
                    )
        return {
            "participants": participants,
            "summary": {g: _metrics(r) for g, r in groups.items()},
        }


def _metrics(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "evaluated": n,
        "discovery_success": sum(not r["heard"] and r["liking"] >= 4 for r in rows) / n,
        "familiarity_rate": sum(r["heard"] for r in rows) / n,
        "average_liking": sum(r["liking"] for r in rows) / n,
        "save_rate": sum(r["save"] for r in rows) / n,
    }
