"""Parse UTF-8 lists and retain diagnostics for malformed or duplicate submissions."""

import csv
import io
from dataclasses import dataclass

from .normalization import normalize


@dataclass(frozen=True)
class Song:
    """Display values and original source line for one valid song."""

    artist: str
    title: str
    line: int


@dataclass
class ParsedList:
    """Source-level accounting before catalog matching."""

    songs: list[Song]
    total: int
    invalid_lines: list[int]
    duplicate_lines: list[int]


def parse_list(content: str, file_type: str, max_songs: int = 500) -> ParsedList:
    """Read CSV with artist/title headers or TXT with one artist - title per line."""
    content = content.removeprefix("\ufeff")
    rows: list[tuple[int, str, str]] = []
    if file_type == "txt":
        for line, text in enumerate(content.splitlines(), 1):
            if text.strip():
                artist, separator, title = text.partition(" - ")
                rows.append((line, artist, title if separator else ""))
    elif file_type == "csv":
        reader = csv.reader(io.StringIO(content, newline=""), strict=True)
        try:
            headers = [normalize(value) for value in next(reader, [])]
            if headers.count("artist") != 1 or headers.count("title") != 1:
                raise ValueError("CSV needs one artist column and one title column.")
            a, t = headers.index("artist"), headers.index("title")
            for row in reader:
                if row:
                    valid_width = len(row) == len(headers)
                    rows.append(
                        (
                            reader.line_num,
                            row[a] if valid_width else "",
                            row[t] if valid_width else "",
                        )
                    )
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV near line {reader.line_num}: {exc}") from exc
    else:
        raise ValueError("Choose a CSV or TXT file.")
    if len(rows) > max_songs:
        raise ValueError(f"Submit up to {max_songs} songs per import.")
    parsed = ParsedList([], len(rows), [], [])
    seen: set[tuple[str, str]] = set()
    for line, artist, title in rows:
        key = normalize(artist), normalize(title)
        if not all(key) or max(len(artist), len(title)) > 1024:
            parsed.invalid_lines.append(line)
        elif key in seen:
            parsed.duplicate_lines.append(line)
        else:
            seen.add(key)
            parsed.songs.append(Song(artist.strip(), title.strip(), line))
    return parsed
