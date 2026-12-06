"""Launch with python -m streamlit run src/frontend/app.py from the project root."""

import streamlit as st

from src.frontend.components import (
    api,
    block_panel,
    import_panel,
    manage_selections,
    recommendation_table,
)
from src.frontend.study import study_page
from src.frontend.visualizations import comparison_page, dataset_page

st.set_page_config(page_title="Music Discovery", page_icon="♫", layout="wide")
st.sidebar.header("Music Discovery")
pages = [
    "Music discovery",
    "Model comparison",
    "Dataset explorer",
    "Research methodology",
    "Volunteer pilot",
]
page = "Volunteer pilot" if st.session_state.get("ballot") else st.sidebar.radio("Workspace", pages)
st.session_state.setdefault("favorites", {})
st.session_state.setdefault("blocked", {})

if page == "Model comparison":
    comparison_page()
elif page == "Dataset explorer":
    dataset_page()
elif page == "Research methodology":
    st.title("Research methodology")
    st.write(
        "Can user-controlled reranking increase discovery while retaining at least 90% of the original ALS model’s NDCG@10?"
    )
    st.subheader("Learning from repeat listening")
    st.markdown(
        "Repeated plays provide implicit positive feedback. Collaborative filtering learns latent listener and recording factors from shared listening patterns. Alternating least squares updates one factor matrix while holding the other fixed. Logarithmic counts limit the influence of repeated plays, and regularization limits the magnitude of fitted factors."
    )
    st.latex(r"c_{ui} = 1 + \alpha\log(1+n_{ui}),\qquad \hat p_{ui}=x_u^\top y_i")
    st.subheader("A profile from favorites")
    st.write(
        "Binary favorites determine a new listener vector by regularized weighted least squares with fixed item factors. Each eligible song receives a relevance score from its dot product with that vector."
    )
    st.subheader("Discovery and variety")
    st.write(
        "Discovery blends normalized relevance with inverse artist listener count. Diversity subtracts a penalty when an artist has already appeared in the list. Favorite recordings and blocked artists are excluded before ranking."
    )
    st.subheader("Evaluation and limitations")
    st.write(
        "The training users determine the catalog and model. For each eligible validation or test user, the earliest 20 distinct catalog tracks form the profile. Later, newly encountered tracks form the relevance targets. All models rank the entire eligible catalog. Validation selects the configuration, then the frozen model is measured on test users."
    )
    st.write(
        "Recall measures target retrieval. NDCG rewards placing targets near the top. The 90% retention threshold is an experimental criterion. Historical scrobbles omit much of today’s catalog. Training listener counts approximate novelty, and unheard songs have uncertain relevance. The volunteer pilot measures unfamiliar recommendations volunteers actually liked."
    )
else:
    health = api("/health")
    settings = health["settings"]
    if not health["model_ready"]:
        st.title("Music discovery")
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
                "This catalog comes from historical Last.fm listening records. Recent releases may be unavailable."
            )
            import_panel()
            manage_selections()
        with right:
            st.subheader("Recommendation controls")
            st.session_state.d = st.slider(
                "Discovery",
                0.0,
                1.0,
                float(st.session_state.get("d", settings["discovery_weight"])),
                0.05,
            )
            st.session_state.v = st.slider(
                "Artist diversity",
                0.0,
                1.0,
                float(st.session_state.get("v", settings["diversity_weight"])),
                0.05,
            )
            block_panel()
    payload = {
        "favorite_track_ids": list(st.session_state.favorites),
        "blocked_artist_ids": list(st.session_state.blocked),
        "top_k": settings["top_k"],
        "discovery_weight": st.session_state.get("d", settings["discovery_weight"]),
        "diversity_weight": st.session_state.get("v", settings["diversity_weight"]),
    }
    if page == "Volunteer pilot":
        study_page(payload, settings["min_favorite_songs"])
    else:
        insufficient = len(payload["favorite_track_ids"]) < settings["min_favorite_songs"]
        if insufficient:
            st.info(
                f"Select at least {settings['min_favorite_songs']} different favorites to generate a list."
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
        result = st.session_state.get("ranking")
        if result and result[0] == payload:
            customized, original = st.tabs(["Your ranking", "Original ALS"])
            with customized:
                recommendation_table(result[1])
            with original:
                recommendation_table(result[2])
