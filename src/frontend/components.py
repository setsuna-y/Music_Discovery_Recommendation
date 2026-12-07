"""Small Streamlit controls backed by the local FastAPI service."""

import os

import pandas as pd
import requests
import streamlit as st

from src.config import load_config


def api(
    path: str, *, payload: dict | None = None, files: dict | None = None, **params
) -> dict | list:
    """Send an API request and display an actionable error in the current page."""
    settings = load_config()["api"]
    base = os.environ.get("MUSIC_API_URL", f"http://{settings['host']}:{settings['port']}").rstrip(
        "/"
    )
    try:
        response = requests.request(
            "POST" if payload is not None or files else "GET",
            base + path,
            params=params,
            json=payload,
            files=files,
            timeout=(4, 120),
        )
        if not response.ok:
            st.error(f"{response.status_code} · {response.json().get('detail', response.reason)}")
            st.stop()
        return response.json()
    except requests.RequestException as exc:
        st.error(f"Could not reach Music Discovery at {base}. Start the FastAPI server. {exc}")
        st.stop()


def song_label(row: dict) -> str:
    """Disambiguate identical artist/title pairs with recording identity."""
    return f"{row['artist_name']} — {row['track_title']} · {row['track_id']}"


def sync_catalog(health: dict) -> None:
    """Rematch selections when a session first changes to a different trained model."""
    previous_catalog = st.session_state.pop("catalog_id", None)
    legacy_session = previous_catalog in ("lastfm", "listenbrainz")
    revision = health.get("model_revision")
    previous_revision = st.session_state.get("model_revision")
    changed = revision and previous_revision and revision != previous_revision
    if legacy_session or changed:
        for key in ("favorites", "blocked", "import_review", "dismissed_import_ids", "ranking"):
            st.session_state.pop(key, None)
        if legacy_session:
            # Old ballots belong to their original study database.
            st.session_state.pop("ballot", None)
            st.session_state.pop("study_finished", None)
        st.info(
            "The trained catalog has changed. Match your playlist again to update your favorites."
        )
    if revision:
        st.session_state.model_revision = revision


def manage_selections() -> None:
    """Build an editable seed profile by searching and selecting the trained catalog."""
    query = st.text_input("Find a favorite by artist or title")
    if query.strip():
        rows = api("/catalog/search", q=query)
        if rows:
            chosen = st.multiselect("Search results", rows, format_func=song_label)
            if st.button("Add selected songs", disabled=not chosen):
                selected = {r["track_id"]: r for r in chosen}
                st.session_state.favorites.update(selected)
                st.session_state.setdefault("dismissed_import_ids", set()).difference_update(
                    selected
                )
                if review := st.session_state.get("import_review"):
                    review["reviewed_ids"].difference_update(selected)
        else:
            st.info("No matching recording in this catalog.")
    if st.session_state.favorites:
        tracks = st.session_state.favorites
        keep = st.multiselect(
            f"Selected favorites ({len(tracks)})",
            list(tracks),
            default=list(tracks),
            format_func=lambda i: song_label(tracks[i]),
        )
        if len(keep) != len(tracks):
            st.session_state.setdefault("dismissed_import_ids", set()).update(tracks.keys() - keep)
            st.session_state.favorites = {i: tracks[i] for i in keep}
            st.rerun()


def import_panel() -> None:
    """Review exact matches, resolve ambiguities and add confirmed songs."""
    with st.expander("Import a song list"):
        source = st.radio("Input", ["Paste text", "Upload a file"], horizontal=True)
        content, kind = "", "txt"
        file = None
        if source == "Upload a file":
            file = st.file_uploader("UTF-8 CSV or TXT", type=["csv", "txt"])
            current_input = (source, file.name, file.getvalue()) if file else (source, None)
        else:
            content = st.text_area("One artist - title per line")
            current_input = (source, content)
        review = st.session_state.get("import_review")
        if review is not None and (
            review["input"] != current_input or "reviewed_ids" not in review
        ):
            del st.session_state.import_review
            review = None
        dismissed = st.session_state.setdefault("dismissed_import_ids", set())
        if st.button(
            "Match list",
            disabled=review is not None or not (file or content.strip()),
            help="Adds unique exact matches to your favorites. You can review the other songs individually.",
        ):
            if file:
                parsed = api("/songs/import", files={"file": (file.name, file.getvalue())})
                kind, content = parsed["file_type"], parsed["content"]
            body = {"content": content, "file_type": kind, "confirmations": {}}
            matched = api("/songs/match", payload=body)
            for row in matched["matches"]:
                if row["status"] == "exact":
                    song = row["selected"]
                    if song["track_id"] not in dismissed:
                        st.session_state.favorites[song["track_id"]] = song
            review = {
                "input": current_input,
                "body": body,
                "report": matched,
                "reviewed_ids": set(),
            }
            st.session_state.import_review = review
            st.session_state.import_number = st.session_state.get("import_number", 0) + 1
            st.rerun()
        if review is None:
            return
        report = review["report"]
        summary = report["summary"]
        rate = summary["match_rate"]
        st.metric(
            "Confirmed match rate",
            "No valid songs" if rate is None else f"{rate:.1%}",
            help="Confirmed submissions divided by valid unique submissions.",
        )
        labels = {
            "total": "Submitted",
            "valid_unique": "Valid unique",
            "exact": "Exact",
            "confirmed_fuzzy": "Confirmed fuzzy",
            "manual": "Corrected",
            "uncertain": "Uncertain",
            "unmatched": "Unmatched",
            "duplicates": "Duplicates",
            "invalid": "Invalid",
        }
        st.dataframe([{label: summary[k] for k, label in labels.items()}], hide_index=True)
        if summary["valid_unique"] and rate == 0:
            st.info(
                "No songs have been confirmed. Review suggested recordings or search by artist and title. "
                "The joint training catalog covers a limited set of recordings from each source."
            )
        for key in ("invalid_lines", "duplicate_lines"):
            if report[key]:
                st.caption(
                    f"{key.replace('_', ' ').capitalize()} · {', '.join(map(str, report[key]))}"
                )
        confirmations = {}
        review_rows = [row for row in report["matches"] if row["status"] != "exact"]
        if not review_rows:
            return
        actions = st.container()
        corrections = st.expander(f"Review {len(review_rows)} songs without an exact match")
        for row in review_rows:
            key = f"m-{st.session_state.import_number}-{row['line']}"
            corrections.write(f"{row['artist']} — {row['title']}")
            choices = {r["track_id"]: r for r in row["candidates"]}
            selected = row["selected"]
            if selected:
                choices[selected["track_id"]] = selected
            q = corrections.text_input("Search for a correction", key=key + "-query")
            if q.strip():
                choices.update({r["track_id"]: r for r in api("/catalog/search", q=q)})
            options = ["", *choices]
            pick = corrections.selectbox(
                "Confirm recording",
                options,
                key=key,
                index=options.index(selected["track_id"]) if selected else 0,
                format_func=lambda i, choices=choices: (
                    "Leave unresolved" if not i else song_label(choices[i])
                ),
            )
            if pick:
                confirmations[row["line"]] = pick
        applied = {
            row["line"]: row["selected"]["track_id"] for row in review_rows if row["selected"]
        }
        if actions.button("Apply reviewed choices", disabled=confirmations == applied):
            body = dict(review["body"], confirmations=confirmations)
            updated = api("/songs/match", payload=body)
            favorites = st.session_state.favorites
            owned = review["reviewed_ids"]
            chosen = set(confirmations.values())
            for track in owned - chosen:
                favorites.pop(track, None)
            owned.intersection_update(chosen)
            for row in updated["matches"]:
                song = row["selected"]
                if row["line"] in confirmations and confirmations[row["line"]] != applied.get(
                    row["line"]
                ):
                    track = song["track_id"]
                    if track not in favorites:
                        owned.add(track)
                    favorites[track] = song
                    dismissed.discard(track)
            review["report"] = updated
            st.rerun()


def block_panel() -> None:
    """Search and edit hard artist exclusions by stable identity."""
    with st.expander("Blocked artists"):
        query = st.text_input("Find an artist to block")
        if query.strip():
            choices = api("/catalog/artists", q=query)
            selected = st.multiselect(
                "Artists", choices, format_func=lambda r: f"{r['artist_name']} · {r['artist_id']}"
            )
            if st.button("Block selected artists", disabled=not selected):
                st.session_state.blocked.update(
                    {r["artist_id"]: r["artist_name"] for r in selected}
                )
        blocked = st.session_state.blocked
        if blocked:
            keep = st.multiselect(
                "Current exclusions",
                list(blocked),
                default=list(blocked),
                format_func=lambda i: f"{blocked[i]} · {i}",
            )
            if len(keep) != len(blocked):
                st.session_state.blocked = {i: blocked[i] for i in keep}
                st.rerun()


def unresolved_candidate_ids() -> set[str]:
    """Return suggestions still awaiting confirmation in the current import."""
    review = st.session_state.get("import_review")
    if not review:
        return set()
    return {
        candidate["track_id"]
        for match in review["report"]["matches"]
        if match["status"] == "uncertain"
        for candidate in match["candidates"]
    }


def recommendation_table(rows: list[dict], unresolved_ids: set[str]) -> None:
    """Render a ranking and flag possible overlaps with the current playlist."""
    if not rows:
        st.info("All catalog tracks were excluded by your selections.")
        return
    positions = [str(row["rank"]) for row in rows if row["track_id"] in unresolved_ids]
    if positions:
        label = "match at rank" if len(positions) == 1 else "matches at ranks"
        st.info(
            f"Possible playlist {label} **{', '.join(positions)}**. "
            "Open **Import a song list** to review the suggested recordings. "
            "If you recognize one, confirm it, apply your choices, and generate again."
        )
    fields = {
        "rank": "Rank",
        "track_title": "Song",
        "artist_name": "Artist",
        "relevance_score": "Relevance",
        "novelty_score": "Discovery score",
        "final_score": "Final score",
        "artist_listener_count": "Artist listeners",
        "explanation": "Explanation",
    }
    st.dataframe(
        pd.DataFrame(rows)[list(fields)].rename(columns=fields), hide_index=True, width="stretch"
    )
