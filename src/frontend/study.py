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
    if not ballot and (st.session_state.get("viewed_rankings") or st.session_state.get("ranking")):
        st.info(
            "This session has already displayed recommendations. A new volunteer can open the "
            "app in a fresh tab, add favorites, and enter the study before generating a list."
        )
        return
    if not ballot:
        st.write(
            "Help us learn which unfamiliar songs you enjoy. You’ll rate a shuffled selection "
            "from two recommendation lists. Each recording appears once. You’ll see the title "
            "and artist while its source stays hidden."
        )
        st.write(
            f"On Music discovery, add at least {minimum} familiar song{'s' if minimum != 1 else ''}. "
            "Return through Research methodology → Optional volunteer study before generating "
            "recommendations. Your answers are saved locally under a random participant ID."
        )
        agree = st.checkbox("I have reviewed the study instructions and choose to participate.")
        if len(payload["favorite_track_ids"]) < minimum:
            st.info(
                f"Selected favorites: {len(payload['favorite_track_ids'])} of {minimum} required."
            )
        elif agree and st.button("Start blinded ballot"):
            st.session_state.ballot = api("/study/start", payload=payload)
            st.rerun()
        return
    st.caption(
        "Answer the familiarity question before listening. Use the listening excerpt provided by "
        "the facilitator, then rate how much you liked the song and whether you would save it. "
        "If you cannot assess a recording, ask the facilitator for help."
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
