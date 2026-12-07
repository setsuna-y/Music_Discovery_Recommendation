"""Import accounting and explicit recording confirmation."""

import pandas as pd
import pytest

from src.matching.fuzzy_match import CatalogMatcher
from src.matching.parser import parse_list


@pytest.fixture
def matcher():
    rows = [
        (0, "t0", "a", "Café", "First Light"),
        (1, "t1", "a", "Café", "First Light (Live)"),
        (2, "t2", "b", "Duo", "Shared"),
        (3, "t3", "b", "Duo", "Shared"),
    ]
    return CatalogMatcher(
        pd.DataFrame(
            rows, columns=["track_index", "track_id", "artist_id", "artist_name", "track_title"]
        )
    )


def test_confirmation_accounting(matcher):
    text = "Cafe\u0301 - first light\nCAFÉ - First   Light\nbad line\nCafé - First Liht\nDuo - Shared\nX - Zzz"
    parsed = parse_list(text, "txt")
    report = matcher.match(parsed, {})
    counts = report["summary"]
    assert counts["total"] == 6 and counts["valid_unique"] == 4
    assert report["invalid_lines"] == [3] and report["duplicate_lines"] == [2]
    assert counts["exact"] == counts["unmatched"] == 1 and counts["uncertain"] == 2
    assert report["matches"][0]["selected"]["track_id"] == "t0"
    assert all(m["selected"] is None for m in report["matches"][1:])
    confirmed = matcher.match(parsed, {4: "t0", 5: "t3", 6: "t1"})
    assert confirmed["summary"]["match_rate"] == 1
    assert confirmed["summary"]["confirmed_fuzzy"] == 1
    assert confirmed["summary"]["exact"] == 2
    assert confirmed["summary"]["confirmed_exact"] == 1
    assert confirmed["summary"]["manual"] == 1
    with pytest.raises(ValueError):
        matcher.match(parsed, {3: "t0"})
    with pytest.raises(ValueError):
        matcher.match(parsed, {4: "unknown"})


def test_csv_unicode_versions_and_quoting(matcher):
    parsed = parse_list('\ufeffTitle,ARTIST\n"First Light (Live)",Café\n"A, B",Duo\nshort\n', "csv")
    assert parsed.total == 3 and parsed.invalid_lines == [4]
    assert parsed.songs[1].title == "A, B"
    assert matcher.match(parsed, {})["matches"][0]["selected"]["track_id"] == "t1"
    assert len(matcher.search("fÉ", 10)) == 2
    assert matcher.match(parse_list("", "txt"), {})["summary"]["match_rate"] is None
    with pytest.raises(ValueError):
        parse_list("title,title", "csv")


def test_different_artist_script_offers_full_title_for_confirmation():
    rows = [
        (0, "similar-1", "a", "Long Artist Name", "Nightfall II"),
        (1, "similar-2", "a", "Long Artist Name", "Nightfalls"),
        (2, "alias", "b", "夕顔", "Nightfall"),
        (3, "live", "b", "夕顔", "Nightfall (Live)"),
    ]
    catalog = pd.DataFrame(
        rows, columns=["track_index", "track_id", "artist_id", "artist_name", "track_title"]
    )
    matcher = CatalogMatcher(catalog, limit=2)
    song = parse_list("Long Artist Name - Nightfall", "txt")
    report = matcher.match(song, {})
    row = report["matches"][0]
    assert report["summary"]["match_rate"] == 0
    assert row["selected"] is None and row["status"] == "uncertain"
    assert [r["track_id"] for r in row["candidates"]] == ["similar-2", "alias"]
    assert matcher.match(song, {1: "alias"})["summary"]["confirmed_fuzzy"] == 1

    # Even when the title alone is unique, keep the complete recording version and ask.
    matcher = CatalogMatcher(catalog, min_score=100)
    live = matcher.match(parse_list("Long Artist Name - Nightfall (Live)", "txt"), {})
    assert [r["track_id"] for r in live["matches"][0]["candidates"]] == ["live"]
    assert live["matches"][0]["selected"] is None
