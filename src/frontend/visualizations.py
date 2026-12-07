"""Display measured aggregate outputs from the backend."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.utils.constants import METRIC_LABELS

from .components import api

SOURCE_NAMES = {"lastfm": "Last.fm 1K", "listenbrainz": "ListenBrainz"}


RANKING_NAMES = {
    "Popularity": "Popularity",
    "ALS": "Original ALS",
    "Discovery": "Discovery only",
    "Diversity": "Diversity only",
    "Combined": "Discovery + diversity",
}

COEFFICIENT_COLUMNS = ("Discovery Coefficient", "Artist Diversity Coefficient")


def _recorded_weights(settings: dict | None, models: pd.Index) -> pd.DataFrame:
    """Retain each valid coefficient independently, including an explicit zero."""
    weights = pd.DataFrame(index=models, columns=COEFFICIENT_COLUMNS, dtype=float)
    for name in models:
        pair = settings.get(name) if isinstance(settings, dict) else None
        if name == "Popularity" or not isinstance(pair, (list, tuple)) or len(pair) > 2:
            continue
        for column, value in zip(COEFFICIENT_COLUMNS, pair):
            if type(value) in (int, float) and 0 <= value <= 1:
                weights.at[name, column] = value
    return weights


def _experimental_configuration(config: dict, protocol: dict) -> None:
    """Describe the shared fit and evaluation protocol recorded for one split."""
    normalization = config.get("score_normalization")
    if normalization == "per_listener_eligible_minmax":
        normalization = "Min–max per listener over eligible tracks"
    parameters = {
        "ALS latent factors": config.get("factors"),
        "Regularization coefficient (λ)": config.get("regularization"),
        "Training iterations": config.get("iterations"),
        "Implicit-feedback confidence scaling (α)": config.get("alpha"),
        "Random seed": config.get("random_seed"),
        "Candidate pool size per listener": config.get("candidate_pool_size"),
        "Score normalization method": normalization,
        "Evaluation dataset split": config.get("split"),
        "Evaluated listeners": config.get("evaluated_listeners"),
        "Seed profile size": config.get("seed_profile_size"),
        "Top-K": config.get("top_k"),
        "NDCG retention threshold": config.get("minimum_ndcg_retention"),
    }
    with st.expander("Experimental Configuration"):
        st.caption("The four ALS rankings share the fitted factors and the evaluation cohort.")
        st.dataframe(
            [
                {"Parameter": key, "Recorded value": "Unavailable" if val is None else str(val)}
                for key, val in parameters.items()
            ],
            hide_index=True,
            width="stretch",
        )
        if missing := [label for label, value in parameters.items() if value is None]:
            st.caption("Experiment metadata unavailable for " + ", ".join(missing) + ".")
        if (
            protocol.get("candidate_scope") == "full_training_catalog_excluding_seeds"
            and protocol.get("blocked_artists") is False
            and protocol.get("negative_sampling") is False
        ):
            st.caption(
                "The evaluator scores the full training catalog after removing each listener’s "
                "seed tracks. Artist blocking and negative sampling are disabled."
            )
        if config.get("dataset_version"):
            st.caption(f"Dataset revision · {config['dataset_version']}")
        if config.get("protocol_source"):
            st.caption(f"Protocol source · {config['protocol_source']}")


def _reranking_equation(config: dict) -> None:
    """Show the scoring rule only when the experiment identifies the policy."""
    st.subheader("Reranking equation")
    if config.get("reranking_policy") != "greedy_artist_repeat_v1":
        st.info(
            "Equation unavailable. The saved experiment does not identify a supported "
            "reranking policy."
        )
        return
    st.latex(r"F(i,S)=(1-d)\,R_i+d\,N_i-v\,\mathbf{1}\{a_i\in A(S)\}")
    st.write(
        "At each rank, the algorithm selects the remaining song with the highest score. "
        "The **discovery coefficient** $d$ shifts weight from relevance $R_i$ to rarity $N_i$. "
        "Relevance starts with the dot product of the listener’s estimated preference vector "
        "and the song’s ALS factor vector. Rarity starts with the reciprocal of the artist’s "
        "distinct training listener count, using one as the minimum count. The **artist diversity "
        "coefficient** $v$ is subtracted once when the candidate’s artist $a_i$ already appears "
        "among the artists $A(S)$ of the selected songs."
    )
    if config.get("score_normalization") == "per_listener_eligible_minmax":
        st.caption(
            "R and N each use min–max scaling over the eligible songs for that listener. "
            "A constant component receives zero. "
            "When both coefficients are zero, the implementation sorts the raw ALS scores "
            "to preserve their original order."
        )


def comparison_page() -> None:
    """Compare measured discovery and relevance on the selected held-out split."""
    st.title("Model comparison")
    st.write(
        "**Precomputed offline evaluation results.** The Discovery and Artist Diversity sliders "
        "on Music discovery change your personal recommendations. These benchmark values stay fixed."
    )
    runs = api("/evaluation/summary").get("runs", {})
    splits = [split for split in ("test", "validation") if runs.get(split, {}).get("models")]
    if not splits:
        st.info("No evaluation of the current combined model is available. Run validation with")
        st.code("python -m scripts.build_combined", language="bash")
        return

    split = st.radio("Evaluation split", splits, horizontal=True)
    run = runs[split]
    frame = pd.DataFrame(run["models"]).set_index("model")
    if "ALS" not in frame.index:
        st.warning("This evaluation is missing the original ALS baseline needed for comparison.")
        return
    base = frame.loc["ALS"]
    saved_config = run.get("experimental_configuration")
    config = dict(saved_config) if isinstance(saved_config, dict) else {}
    config.setdefault("split", run.get("split", split))
    config.setdefault("dataset_version", run.get("dataset_version"))
    config.setdefault("evaluated_listeners", base.get("eligible_users"))
    config.setdefault("minimum_ndcg_retention", run.get("minimum_ndcg_retention"))
    target = config["minimum_ndcg_retention"]
    weights = _recorded_weights(run.get("settings"), frame.index)
    weight_labels = weights.map(lambda x: str(x) if pd.notna(x) else "Unavailable")
    if "Popularity" in weight_labels.index:
        weight_labels.loc["Popularity"] = "N/A"
    listener_count = config["evaluated_listeners"]
    cohort = (
        f"{int(listener_count):,} eligible {split} listeners"
        if pd.notna(listener_count) else f"{split.capitalize()} listener count unavailable"
    )
    st.caption(f"{cohort} · Same seed songs and candidate catalog for all rankings.")
    st.subheader("How much ranking quality did discovery retain?")
    threshold = f" The retention target is {target:.0%}." if pd.notna(target) else ""
    st.write(
        "NDCG@10 rewards putting songs a listener later played near the top. Retention measures "
        "how much of original ALS’s score each ranking kept." + threshold
    )
    st.caption("Artist rarity rises when a ranking favors artists with fewer training listeners.")

    for column, name in zip(st.columns(2), ("Discovery", "Combined")):
        with column:
            if name not in frame.index:
                st.info(f"{RANKING_NAMES[name]} was not evaluated in this run.")
                continue
            row = frame.loc[name]
            retained = row.get("retention")
            st.metric(RANKING_NAMES[name], f"{retained:.2%}" if pd.notna(retained) else "—")
            discovery, diversity = weight_labels.loc[name]
            st.caption(f"Discovery {discovery} · artist diversity {diversity}")
            if pd.notna(retained) and pd.notna(target):
                outcome = "Meets" if retained >= target else "Below"
                st.write(f"**{outcome} the {target:.0%} retention target.**")
            elif pd.isna(retained):
                st.caption("Retention is unavailable for this run.")
            rarity = row.get("inverse_artist_popularity")
            base_rarity = base.get("inverse_artist_popularity")
            if pd.notna(rarity) and pd.notna(base_rarity) and base_rarity > 0:
                change = rarity / base_rarity - 1
                st.caption(f"Artist rarity {change:+.1%} relative to original ALS.")
            if pd.notna(row.get("unique_artists")) and pd.notna(base.get("unique_artists")):
                st.caption(
                    f"{row.unique_artists:.2f} artists per list · original ALS "
                    f"{base.unique_artists:.2f}."
                )

    # Retention is defined here for the original and reranked ALS lists only.
    if "Popularity" in frame.index:
        frame.loc["Popularity", "retention"] = None
    labels = {**METRIC_LABELS, "inverse_artist_popularity": "Artist rarity"}
    st.subheader("Compare rankings")
    st.caption(
        "Popularity ranks by listener count, so both coefficients are N/A. The four ALS rankings "
        "share one model trained on Last.fm and ListenBrainz."
    )
    table = frame.reindex(columns=labels).rename(index=RANKING_NAMES, columns=labels)
    comparison = weight_labels.rename(index=RANKING_NAMES).join(table)
    st.dataframe(
        comparison.rename_axis("Ranking").reset_index().style.format(
            {
                labels["recall"]: "{:.2%}",
                labels["ndcg"]: "{:.5f}",
                labels["retention"]: "{:.2%}",
                labels["inverse_artist_popularity"]: "{:.6f}",
                labels["artist_variety"]: "{:.2%}",
                labels["catalog_coverage"]: "{:.3%}",
            },
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )
    missing_weights = weight_labels.eq("Unavailable")
    if missing_weights.any().any():
        missing = [
            f"`settings.{name}[{pos}]` ({label})"
            for name in missing_weights.index
            for pos, label in enumerate(COEFFICIENT_COLUMNS)
            if missing_weights.at[name, label]
        ]
        st.caption(
            "Coefficient metadata is missing, invalid, or inconsistent for "
            + ", ".join(missing) + "."
        )
    _reranking_equation(config)
    protocol = run.get("ranking_protocol")
    _experimental_configuration(config, protocol if isinstance(protocol, dict) else {})
    explanations = {
        "recall": "Share of a listener’s later distinct songs recovered in the top ten.",
        "ndcg": "Later plays earn more credit near the top. An ideal ranking scores 1.",
        "retention": "Mean NDCG@10 divided by the original ALS mean for these listeners.",
        "inverse_artist_popularity": "Mean inverse artist listener count in the training data.",
        "artist_variety": "Distinct artists divided by list length, averaged across listeners.",
        "catalog_coverage": "Share of catalog tracks recommended at least once across listeners.",
    }
    metric = st.selectbox(
        "Chart metric", list(labels), index=list(labels).index("retention"), format_func=labels.get
    )
    plotted = table[[labels[metric]]].dropna().reset_index()
    if not plotted.empty:
        chart = px.bar(
            plotted, x=labels[metric], y="model", orientation="h", labels={"model": "Ranking"},
            template="plotly_white", color_discrete_sequence=["#497b81"],
        )
        chart.update_yaxes(autorange="reversed", title=None)
        if metric in {"recall", "retention", "artist_variety", "catalog_coverage"}:
            chart.update_xaxes(tickformat=".0%")
        if metric == "retention" and pd.notna(target):
            chart.add_vline(x=target, line_dash="dot", annotation_text=f"{target:.0%} target")
        chart.update_layout(showlegend=False, height=265, margin={"t": 22, "b": 10})
        st.plotly_chart(chart, width="stretch")
    else:
        st.info(f"No {labels[metric]} values are available for this split.")
    st.caption(explanations[metric])

    if run.get("by_source"):
        with st.expander("Results by listener source"):
            breakdown = pd.DataFrame(run["by_source"])
            breakdown["source"] = breakdown["source"].replace(SOURCE_NAMES)
            breakdown.loc[breakdown["model"] == "Popularity", "retention"] = None
            breakdown["model"] = breakdown["model"].replace(RANKING_NAMES)
            columns = {
                "source": "Listener source",
                "model": "Ranking",
                "eligible_users": "Eligible listeners",
                "total_users": "All listeners",
                "ndcg": "NDCG@10",
                "retention": "NDCG retention",
                "recall": "Recall@10",
                "inverse_artist_popularity": "Artist rarity",
                "artist_variety": "Artist variety",
            }
            st.caption("Retention uses the original ALS score for listeners from the same source.")
            by_source = breakdown.reindex(columns=columns).rename(columns=columns)
            st.dataframe(by_source, hide_index=True)
    with st.expander("Experiment settings and full numerical results"):
        origin = "Validation-selected weights" if run.get("selection_run") else "Saved run settings"
        run_id = run.get("source_run", run.get("run_id", "unavailable"))
        st.caption(f"{origin} · Dataset {run.get('dataset_version', 'unavailable')} · Run {run_id}")
        raw_weights = weights.rename(columns={
            "Discovery Coefficient": "discovery_weight",
            "Artist Diversity Coefficient": "diversity_weight",
        })
        details = frame.join(raw_weights).rename(index=RANKING_NAMES).rename_axis("Ranking")
        st.dataframe(details.reset_index(), hide_index=True)


def dataset_page() -> None:
    """Explain which recordings can be recommended and show the audit behind the catalog."""
    st.title("Dataset explorer")
    st.write(
        "Last.fm 1K and ListenBrainz supply listening histories for one model. "
        "Only recordings selected from training listeners can appear in a recommendation."
    )
    result = api("/dataset/summary")
    processed = result.get("processed") or {}
    audit = result.get("audit") or {}
    by_source = result.get("source_coverage") or {}

    def display(value: int | float | None, fmt: str = ",") -> str:
        """Preserve true zeros and mark unavailable measurements with a dash."""
        return format(value, fmt) if pd.notna(value) else "—"

    if processed.get("catalog_size") is not None:
        coverage = processed.get("coverage") or {}
        test = coverage.get("test") or {}
        catalog, songs, plays = st.columns(3)
        catalog.metric("Recommendable recordings", display(processed["catalog_size"]))
        minimum = (processed.get("dataset_config") or {}).get("min_track_listeners")
        if minimum is not None:
            catalog.caption(f"At least {minimum:,} distinct training listeners per recording.")
        for col, label, field, numerator, denominator, unit in (
            (songs, "Distinct test songs in catalog", "distinct_song_coverage",
             "catalog_songs", "distinct_songs", "distinct recordings"),
            (plays, "Test plays in catalog", "event_coverage",
             "catalog_events", "valid_events", "valid listening events"),
        ):
            col.metric(label, display(test.get(field), ".2%"))
            if test.get(numerator) is not None and test.get(denominator) is not None:
                col.caption(f"{test[numerator]:,} of {test[denominator]:,} {unit}.")
        if not test:
            st.caption("Test coverage is pending.")
        st.subheader("Why a playlist may have few matches")
        st.write(
            "The test percentages use recording IDs. A song counts once in distinct-song coverage "
            "and once for each listen in play coverage. Your CSV match rate measures the share of "
            "valid, unique artist–title entries that match exactly or that you confirm. An absent "
            "recording, a version label or a different artist credit can leave an entry unresolved."
        )
        members = by_source.get("catalog_training_source_membership") or {}
        if all(members.get(key) is not None for key in ("lastfm_only", "both", "listenbrainz_only")):
            st.caption(
                f"Training catalog by source · {members['lastfm_only']:,} Last.fm only · "
                f"{members['both']:,} in both · {members['listenbrainz_only']:,} ListenBrainz only"
            )
        source_rows = by_source.get("coverage") or {}
        if coverage or source_rows:
            with st.expander("Catalog coverage by split and source"):
                entries = []
                for split in ("train", "validation", "test"):
                    groups = source_rows.get(split, {})
                    if split in coverage:
                        groups = {"All sources": coverage[split], **groups}
                    for source, entry in groups.items():
                        entries.append(
                            {
                                "Split": split.capitalize(),
                                "Source": SOURCE_NAMES.get(source, source),
                                "Songs in catalog": display(entry.get("distinct_song_coverage"), ".2%"),
                                "Plays in catalog": display(entry.get("event_coverage"), ".2%"),
                                "All accounts": entry.get("total_users"),
                                "Modeled training accounts": entry.get("modeled_users"),
                                "Eligible evaluation accounts": entry.get("eligible_users"),
                                "Eligible share": display(entry.get("eligible_user_coverage"), ".2%"),
                            }
                        )
                st.dataframe(pd.DataFrame(entries).convert_dtypes(), hide_index=True)
                st.caption(
                    "Training counts accounts with a catalog play. Evaluation requires a full "
                    "seed profile and at least one later in-catalog target. Each pooled song "
                    "count includes a shared recording once."
                )
    else:
        st.info("Processed catalog statistics are pending. Build the joint dataset and model with")
        st.code("python -m scripts.build_combined", language="bash")

    totals = audit.get("totals") or {}
    if totals:
        st.subheader("Source listening histories")
        audit_metrics = (
            ("events", "Raw plays"),
            ("users", "Source accounts"),
            ("tracks", "Raw recordings"),
            ("artists", "Artist IDs"),
        )
        for col, (key, label) in zip(st.columns(len(audit_metrics)), audit_metrics):
            col.metric(label, display(totals.get(key)))
        if totals.get("sparsity") is not None:
            st.caption(
                f"{totals['sparsity']:.4%} of possible account–recording pairs in the "
                "source histories had no recorded play."
            )
    elif processed:
        st.info("The source listening audit is pending.")

    distributions = result.get("distributions") or {}
    charts = {
        "Plays per listener": ("user_activity", "Listeners"),
        "Plays per recording": ("track_popularity", "Recordings"),
        "Plays per artist": ("artist_popularity", "Artists"),
    }
    available = [label for label, (key, _) in charts.items() if distributions.get(key)]
    if available:
        choice = st.selectbox("Listening distribution", available)
        key, population = charts[choice]
        frame = pd.DataFrame(distributions[key]).sort_values("lower_bound")
        frame["Play range"] = [
            str(n) if n == 1 else f"{n:,}–{2 * n - 1:,}" for n in frame["lower_bound"]
        ]
        chart = px.bar(
            frame, x="Play range", y="frequency", template="plotly_white",
            labels={
                "Play range": choice,
                "frequency": f"Number of {population.lower()}",
            },
            color_discrete_sequence=["#497b81"],
        )
        chart.update_xaxes(type="category", nticks=8)
        st.plotly_chart(chart, width="stretch")
    counts = result.get("source_counts") or []
    if audit or counts or processed.get("dataset_version"):
        with st.expander("Source counts and data quality"):
            if counts:
                source_counts = pd.DataFrame(counts).rename(columns={
                    "source": "Source", "split": "Split", "events": "Raw plays", "users": "Accounts",
                })
                source_counts["Source"] = source_counts["Source"].replace(SOURCE_NAMES)
                source_counts["Split"] = pd.Categorical(
                    source_counts["Split"], ["train", "validation", "test"], ordered=True
                )
                st.dataframe(source_counts.sort_values(["Split", "Source"]), hide_index=True)
            if audit.get("splits"):
                st.dataframe(pd.DataFrame.from_dict(audit["splits"], orient="index"))
            if audit.get("overlap"):
                st.write("Accounts shared between splits", audit["overlap"])
            if result.get("source_run"):
                st.caption(f"Audit run · {result['source_run']}")
            if processed.get("dataset_version"):
                st.caption(f"Dataset revision · {processed['dataset_version']}")
