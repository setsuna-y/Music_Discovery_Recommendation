"""Launch with python -m streamlit run src/frontend/app.py from the project root."""

import streamlit as st

from src.frontend.components import (
    api,
    block_panel,
    import_panel,
    manage_selections,
    recommendation_table,
    sync_catalog,
    unresolved_candidate_ids,
)
from src.frontend.study import study_page
from src.frontend.visualizations import comparison_page, dataset_page


def weight_slider(label: str, setting: str, default: float) -> None:
    """Keep the chosen weight when navigating away removes its widget state."""
    widget_key = f"{setting}_slider"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = float(st.session_state.get(setting, default))
    st.session_state[setting] = st.slider(label, 0.0, 1.0, step=0.05, key=widget_key)


st.set_page_config(page_title="Music Discovery", page_icon="♫", layout="wide")
st.sidebar.header("Music Discovery")
health = api("/health")
if health.get("catalog_id") != "combined":
    st.error(
        "The API is serving an older catalog. Restart the Music Discovery backend to load the combined model."
    )
    st.stop()
sync_catalog(health)
pages = [
    "Music discovery",
    "Model comparison",
    "Dataset explorer",
    "Research methodology",
]
if st.session_state.get("study_open") or st.session_state.get("ballot"):
    page = "Volunteer pilot"
    if not st.session_state.get("ballot") and st.sidebar.button("Back to music discovery"):
        st.session_state.pop("study_open", None)
        st.session_state.workspace = "Music discovery"
        st.rerun()
else:
    page = st.sidebar.radio("Workspace", pages, key="workspace")
st.session_state.setdefault("favorites", {})
st.session_state.setdefault("blocked", {})

if page == "Model comparison":
    comparison_page()
elif page == "Dataset explorer":
    dataset_page()
elif page == "Research methodology":
    st.title("Research methodology")
    st.write(
        "Can a listener discover less widely heard artists while keeping at least 90% of "
        "the original model’s NDCG@10, a measure of how high relevant songs rank in the top ten?"
    )
    st.subheader("What the model learns")
    st.write(
        "Each play is a signal of interest. Repeat plays increase our confidence, with each "
        "additional play carrying a little less weight. Unplayed songs have unknown appeal. "
        "Collaborative filtering learns from listening patterns shared across people. "
        "Alternating least squares (ALS) represents each listener and recording with a vector "
        "of numbers. It repeatedly updates the listener vectors, then the recording vectors. "
        "Regularization limits how large those numbers can grow."
    )
    st.subheader("How your playlist becomes ten recommendations")
    st.write(
        "Each distinct confirmed favorite counts once. The app uses the trained recording "
        "vectors to estimate a new listener vector for you. A recording scores higher for "
        "relevance when its vector has a larger dot product with yours. Your favorites and "
        "blocked artists are excluded from the results."
    )
    st.write(
        "The app fills the list one song at a time. Discovery gives more weight to artists with "
        "fewer distinct training listeners. Artist diversity lowers the score of a song when "
        "its artist already has a place on your list. Set both sliders to zero to see the "
        "original ALS order."
    )
    with st.expander("How the ranking score is calculated"):
        st.latex(r"(1-d)\,r + d\,n - v\,a")
        st.write(
            "Here d is the Discovery slider, v is Artist diversity, r is the ALS relevance, "
            "and n is the inverse of the artist’s listener count. The model scales r and n "
            "to the range from 0 to 1 across eligible songs. The repeat indicator a is 1 if "
            "the artist is already on the list, and 0 otherwise."
        )
    st.subheader("How we test the ranking")
    st.write(
        "One ALS model learns from Last.fm 1K and a ListenBrainz sample. We preserve Last.fm’s "
        "supplied splits and assign ListenBrainz listeners to splits by a stable hash. "
        "Listener IDs are scoped to each source. Matching MusicBrainz recording IDs connect "
        "plays of the same recording across sources. The pooled training users determine "
        "catalog membership, popularity and item factors."
    )
    st.write(
        "For each held-out listener, the first 20 distinct in-catalog songs form a profile. "
        "The later songs they play for the first time are the targets. Every model ranks the "
        "same eligible songs. Recall@10 measures the fraction of targets retrieved. NDCG@10 "
        "gives more credit for a target near the top. Validation guides model and slider choices. "
        "A final test uses choices fixed in advance."
    )
    st.write(
        "In Model comparison, divide reranked NDCG@10 by original ALS NDCG@10 to get retention. "
        "The research criterion asks for both retention of at least 90% and an increase in "
        "mean inverse artist popularity. An artist with fewer training listeners can still be "
        "familiar to you."
    )
    with st.expander("Optional volunteer study"):
        st.write(
            "The study asks whether people enjoy unfamiliar recommendations. "
            "Volunteers rate songs in a shuffled, blinded list. A discovery counts when "
            "a volunteer marks a song unfamiliar and rates it 4 or 5 out of 5."
        )
        if st.button("Open volunteer study"):
            st.session_state.study_open = True
            st.rerun()
else:
    settings = health["settings"]
    reviewing_ballot = page == "Volunteer pilot" and (
        st.session_state.get("ballot") or st.session_state.get("study_finished")
    )
    if not health["model_ready"] and not reviewing_ballot:
        st.title(page)
        st.warning(health["detail"])
        st.stop()
    if page == "Music discovery":
        st.title("Music discovery")
        st.write(
            "Start with songs you know. Adjust how often the list introduces less-heard artists and how much it varies the artists you see."
        )
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("Your favorites")
            st.caption(
                "Search or upload songs from the shared Last.fm 1K and ListenBrainz training catalog."
            )
            import_panel()
            manage_selections()
        with right:
            st.subheader("Recommendation controls")
            weight_slider("Discovery", "discovery_weight", settings["discovery_weight"])
            weight_slider("Artist diversity", "diversity_weight", settings["diversity_weight"])
            block_panel()
    payload = {
        "favorite_track_ids": list(st.session_state.favorites),
        "blocked_artist_ids": list(st.session_state.blocked),
        "top_k": settings["top_k"],
        "discovery_weight": st.session_state.get("discovery_weight", settings["discovery_weight"]),
        "diversity_weight": st.session_state.get("diversity_weight", settings["diversity_weight"]),
    }
    if page == "Volunteer pilot":
        study_page(payload, settings["min_favorite_songs"])
    else:
        count = len(payload["favorite_track_ids"])
        remaining = settings["min_favorite_songs"] - count
        insufficient = remaining > 0
        if insufficient:
            st.info(
                f"Add {remaining} more confirmed favorite{'s' if remaining != 1 else ''} to generate "
                "recommendations. Match a playlist or search for a song you know."
            )
        elif count == 1:
            st.caption(
                "Your list will be based on one favorite. Add more songs to reflect more of your taste."
            )
        if st.button("Generate recommendations", type="primary", disabled=insufficient):
            st.session_state.ranking = (
                payload,
                api("/recommendations", payload=payload),
                api(
                    "/recommendations",
                    payload=dict(payload, discovery_weight=0, diversity_weight=0),
                ),
            )
            st.session_state.viewed_rankings = True
        result = st.session_state.get("ranking")
        if result and result[0] == payload:
            artists = len({row["artist_id"] for row in result[1]})
            base_artists = len({row["artist_id"] for row in result[2]})
            st.write(
                f"Your ranking includes **{artists} distinct artists** across {len(result[1])} songs. "
                f"Original ALS includes **{base_artists}** for the same favorites."
            )
            st.caption(
                "Relevance measures fit to your favorites. Discovery score increases for artists "
                "with fewer listeners in the training data. Final score combines normalized "
                "relevance and discovery, then applies the repeat-artist penalty at each rank."
            )
            customized, original = st.tabs(["Your ranking", "Original ALS"])
            unresolved_ids = unresolved_candidate_ids()
            with customized:
                recommendation_table(result[1], unresolved_ids)
            with original:
                recommendation_table(result[2], unresolved_ids)
