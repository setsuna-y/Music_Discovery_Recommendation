"""Catalog-only lookup with explicit confirmation of ambiguous and fuzzy matches."""

from collections import Counter

import pandas as pd
from rapidfuzz import fuzz, process

from .exact_match import build_index
from .normalization import normalize
from .parser import ParsedList

DISPLAY = ["track_id", "track_title", "artist_id", "artist_name"]


class CatalogMatcher:
    """Serve stable catalog search and song matching from precomputed indexes."""

    def __init__(self, catalog: pd.DataFrame, min_score: float = 65, limit: int = 5):
        self.index = build_index(catalog)
        self.rows = {
            str(r["track_id"]): {k: str(v) for k, v in r.items()}
            for r in catalog.sort_values("track_index")[DISPLAY].to_dict("records")
        }
        self.keys = list(self.index)
        self.labels = ["\n".join(key) for key in self.keys]
        self.min_score = min_score
        self.limit = limit

    def search(self, query: str, limit: int) -> list[dict]:
        """Find a substring of artist or title, prioritizing exact field matches."""
        text = normalize(query)
        if not text:
            return []
        keys = (key for key in self.keys if text in key[0] or text in key[1])
        ordered = sorted(keys, key=lambda k: (text not in k, k))
        result = []
        for key in ordered:
            for track in self.index[key]:
                result.append(self.rows[track])
                if len(result) == limit:
                    return result
        return result

    def match(self, parsed: ParsedList, confirmations: dict[int, str]) -> dict:
        """Exact matches require unique IDs. All other acceptances require user input."""
        if set(confirmations) - {s.line for s in parsed.songs}:
            raise ValueError("Confirmation refers to an invalid or duplicate line.")
        if set(confirmations.values()) - self.rows.keys():
            raise ValueError("Confirmed recording is outside this training catalog.")
        matches = []
        counts: Counter = Counter()
        for song in parsed.songs:
            key = normalize(song.artist), normalize(song.title)
            exact = self.index.get(key, [])
            if exact:
                candidates = [(track, 100.0) for track in exact[: self.limit]]
            else:
                ranked = process.extract(
                    "\n".join(key),
                    self.labels,
                    scorer=fuzz.ratio,
                    score_cutoff=self.min_score,
                    limit=self.limit,
                )
                candidates = [
                    (track, round(score, 2))
                    for _, score, i in ranked
                    for track in self.index[self.keys[i]]
                ][: self.limit]
            selected = confirmations.get(song.line)
            if len(exact) == 1 and (not selected or selected == exact[0]):
                status, selected = "exact", exact[0]
            elif selected in exact:
                status = "confirmed_exact"
            elif selected:
                status = "confirmed_fuzzy" if selected in dict(candidates) else "manual"
            else:
                status = "uncertain" if candidates else "unmatched"
            counts[status] += 1
            matches.append(
                {
                    "line": song.line,
                    "artist": song.artist,
                    "title": song.title,
                    "status": status,
                    "selected": self.rows[selected] if selected else None,
                    "candidates": [dict(**self.rows[t], score=s) for t, s in candidates],
                }
            )
        valid = len(parsed.songs)
        counts["exact"] += counts["confirmed_exact"]
        confirmed = counts["exact"] + counts["confirmed_fuzzy"] + counts["manual"]
        summary = {
            s: counts[s]
            for s in (
                "exact",
                "confirmed_exact",
                "confirmed_fuzzy",
                "manual",
                "uncertain",
                "unmatched",
            )
        }
        for s in ("exact", "confirmed_fuzzy", "unmatched"):
            summary[f"{s}_rate"] = counts[s] / valid if valid else None
        summary.update(
            total=parsed.total,
            valid_unique=valid,
            invalid=len(parsed.invalid_lines),
            duplicates=len(parsed.duplicate_lines),
            confirmed=confirmed,
            match_rate=confirmed / valid if valid else None,
        )
        return {
            "summary": summary,
            "matches": matches,
            "invalid_lines": parsed.invalid_lines,
            "duplicate_lines": parsed.duplicate_lines,
        }
