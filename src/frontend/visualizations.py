"""Display measured aggregate outputs from the backend."""

import pandas as pd
import plotly.express as px
import streamlit as st

from .components import api


def comparison_page() -> None:
    """Plot offline metrics, separated by dataset split and experiment run."""
    st.title("Model comparison")
    runs = api("/evaluation/summary")["runs"]
    if not runs:
        st.info(
            "No evaluation run is available. Run the validation pipeline to generate measurements."
        )
        return
    split = st.radio("Evaluation split", list(runs), horizontal=True)
    run = runs[split]
    st.caption(f"Dataset {run['dataset_version']} · {split} · run {run['source_run']}")
    frame = pd.DataFrame(run["models"])
    labels = {
        "recall": "Recall@10",
        "ndcg": "NDCG@10",
        "retention": "NDCG retention",
        "inverse_artist_popularity": "Mean inverse artist popularity",
        "artist_variety": "Artist variety",
        "catalog_coverage": "Catalog coverage",
    }
    cols = st.columns(2)
    for i, (field, label) in enumerate(labels.items()):
        with cols[i % 2]:
            chart = px.bar(
                frame,
                x="model",
                y=field,
                labels={"model": "Model", field: label},
                title=label,
                template="plotly_white",
                color_discrete_sequence=["#497b81"],
            )
            chart.update_layout(showlegend=False, xaxis_title=None, margin={"t": 52, "b": 10})
            st.plotly_chart(chart, width="stretch")
    st.dataframe(frame, hide_index=True)


def dataset_page() -> None:
    """Show actual split counts, catalog coverage, sparsity and activity histograms."""
    st.title("Dataset explorer")
    result = api("/dataset/summary")
    audit, processed = result["audit"], result["processed"]
    if not audit:
        st.info("An audit is pending. Run python -m scripts.audit_data to populate this view.")
    else:
        st.caption(f"Audit run {result['source_run']}")
        totals = audit["totals"]
        for col, key in zip(st.columns(4), ["events", "users", "tracks", "artists"]):
            col.metric(key.capitalize(), f"{totals[key]:,}")
        st.write(f"User-item interaction sparsity · {totals['sparsity']:.4%}")
        st.dataframe(pd.DataFrame(audit["splits"]).T)
        for name, rows in result["distributions"].items():
            if rows:
                frame = pd.DataFrame(rows)
                st.plotly_chart(
                    px.bar(
                        frame,
                        x="lower_bound",
                        y="frequency",
                        log_x=True,
                        labels={
                            "lower_bound": "Listening events (bin lower bound)",
                            "frequency": "Number of " + name.split("_")[0] + "s",
                        },
                        title=name.replace("_", " ").capitalize(),
                        template="plotly_white",
                    ),
                    width="stretch",
                )
    if processed:
        st.subheader("Training catalog")
        st.metric("Eligible tracks", f"{processed['catalog_size']:,}")
        st.caption(f"Dataset revision · {processed['dataset_version']}")
        st.dataframe(pd.DataFrame(processed["coverage"]).T)
