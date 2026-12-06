"""Participant-facing blinded listening survey."""

import streamlit as st

from .components import api


def study_page(payload: dict, minimum: int) -> None:
    """Collect all three explicit answers for every randomly ordered item."""
    st.title("Volunteer pilot")
    ballot = st.session_state.get("ballot")
    if st.session_state.get("study_finished"):
        st.success("Your ratings have been saved.")
        return
    if not ballot and st.session_state.get("ranking"):
        st.info(
            "This session has already displayed model rankings. Use a fresh participant browser session before beginning the blinded pilot."
        )
        return
    if not ballot:
        st.write(
            "Use one session per participant. Choose your favorite songs on Music discovery before viewing any recommendations. Your ratings are recorded under an anonymous identifier."
        )
        agree = st.checkbox("I have reviewed the study instructions and choose to participate.")
        if len(payload["favorite_track_ids"]) < minimum:
            st.info(f"Select at least {minimum} catalog favorites on Music discovery.")
        elif agree and st.button("Start blinded ballot"):
            st.session_state.ballot = api("/study/start", payload=payload)
            st.rerun()
        return
    st.caption(
        "Answer once for each recording. If you cannot judge it, ask the facilitator for the listening procedure."
    )
    with st.form("pilot"):
        answers = []
        for i, item in enumerate(ballot["items"], 1):
            st.subheader(f"{i}. {item['track_title']}")
            st.write(item["artist_name"])
            key = item["item_id"]
            heard = st.radio(
                "Have you heard this song before?",
                ["Yes", "No"],
                horizontal=True,
                index=None,
                key=key + "h",
            )
            liking = st.radio(
                "How much do you like this song?",
                range(1, 6),
                horizontal=True,
                index=None,
                key=key + "l",
            )
            save = st.radio(
                "Would you save this song?",
                ["Yes", "No"],
                horizontal=True,
                index=None,
                key=key + "s",
            )
            answers.append({"item_id": key, "heard": heard, "liking": liking, "save": save})
        if st.form_submit_button("Submit anonymous ratings"):
            if any(None in a.values() for a in answers):
                st.error("Complete all three questions for each recording before submitting.")
            else:
                ratings = [
                    dict(a, heard=a["heard"] == "Yes", save=a["save"] == "Yes") for a in answers
                ]
                api("/study/ratings", payload={"token": ballot["token"], "ratings": ratings})
                st.session_state.study_finished = True
                st.session_state.pop("ballot")
                st.rerun()
