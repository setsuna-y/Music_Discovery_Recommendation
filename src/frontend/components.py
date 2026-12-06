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


def manage_selections() -> None:
    """Build an editable seed profile by searching and selecting the trained catalog."""
    query = st.text_input("Find a favorite by artist or title")
    if query.strip():
        rows = api("/catalog/search", q=query)
        if rows:
            chosen = st.multiselect("Search results", rows, format_func=song_label)
            if st.button("Add selected songs", disabled=not chosen):
                st.session_state.favorites.update({r["track_id"]: r for r in chosen})
        else:
            st.info("No matching recording in this historical catalog.")
    if st.session_state.favorites:
        tracks = st.session_state.favorites
        keep = st.multiselect(
            "Selected favorites",
            list(tracks),
            default=list(tracks),
            format_func=lambda i: song_label(tracks[i]),
        )
        if len(keep) != len(tracks):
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
        else:
            content = st.text_area("One artist - title per line")
        if st.button("Match list", disabled=not (file or content.strip())):
            if file:
                parsed = api("/songs/import", files={"file": (file.name, file.getvalue())})
                kind, content = parsed["file_type"], parsed["content"]
            body = {"content": content, "file_type": kind, "confirmations": {}}
            st.session_state.report = api("/songs/match", payload=body)
            st.session_state.last_import_added = []
            st.session_state.source_list = body
            st.session_state.import_number = st.session_state.get("import_number", 0) + 1
        report = st.session_state.get("report")
        if report is None:
            return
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
        for key in ("invalid_lines", "duplicate_lines"):
            if report[key]:
                st.caption(
                    f"{key.replace('_', ' ').capitalize()} · {', '.join(map(str, report[key]))}"
                )
        confirmations = {}
        for row in report["matches"]:
            if row["status"] == "exact":
                continue
            key = f"m-{st.session_state.import_number}-{row['line']}"
            st.write(f"{row['artist']} — {row['title']}")
            choices = {r["track_id"]: r for r in row["candidates"]}
            selected = row["selected"]
            if selected:
                choices[selected["track_id"]] = selected
            q = st.text_input("Search for a correction", key=key + "-query")
            if q.strip():
                choices.update({r["track_id"]: r for r in api("/catalog/search", q=q)})
            options = [None, *choices]
            pick = st.selectbox(
                "Confirm recording",
                options,
                key=key,
                index=options.index(selected["track_id"]) if selected else 0,
                format_func=lambda i, choices=choices: (
                    "Leave unresolved" if i is None else song_label(choices[i])
                ),
            )
            if pick:
                confirmations[row["line"]] = pick
        if st.button("Apply confirmations and add matched favorites"):
            body = dict(st.session_state.source_list, confirmations=confirmations)
            updated = api("/songs/match", payload=body)
            songs = [m["selected"] for m in updated["matches"] if m["selected"]]
            # Refresh this import's contribution so a corrected recording replaces its old choice.
            for track in st.session_state.get("last_import_added", []):
                st.session_state.favorites.pop(track, None)
            existing = set(st.session_state.favorites)
            st.session_state.favorites.update({r["track_id"]: r for r in songs})
            st.session_state.last_import_added = list(set(st.session_state.favorites) - existing)
            st.session_state.report = updated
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


def recommendation_table(rows: list[dict]) -> None:
    """Render a labeled ranking with raw ALS relevance and greedy selection scores."""
    if not rows:
        st.info("All catalog tracks were excluded by your selections.")
        return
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
