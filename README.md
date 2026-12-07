# Music Discovery with User-Controlled Recommendations

**Changji Yang**

Give the application one or more favorite recordings and it returns up to ten songs. Discovery controls how much relevance to trade for artists with fewer training listeners. Diversity controls the penalty for repeating an artist within the list. A blocked artist is excluded at every setting.

**Research question.** Can user-controlled reranking increase discovery while retaining at least 90% of base ALS NDCG@10? The offline experiment measures discovery through inverse artist listener count. The volunteer pilot measures whether a listener likes an unfamiliar recommendation.

## One model trained on two listening datasets

The app uses a single catalog and a single set of ALS song factors learned jointly from Last.fm 1K and five days of ListenBrainz listening histories. The two sources contribute 16,936,134 and 7,588,182 events respectively. The combined training split contains 19,446,172 events before cleaning. A recording with the same verified MusicBrainz recording identifier across the two sources gets one matrix column. Listeners keep source-specific IDs. The training catalog takes up to 20,000 recordings with at least five distinct training listeners, ordered by listener count with a deterministic tie-break. A playlist is an input for a new listener's profile. Its contents do not determine catalog membership.

## Pooled experimental results

We selected the ALS fit and slider settings on 1,087 validation listeners, then evaluated once on the 1,106 eligible test listeners (95 Last.fm and 1,011 ListenBrainz). Each ranking used the same 20 favorite seeds per listener and the same full eligible catalog. The combined discovery/diversity setting retained 90.37% of base NDCG@10 on validation and **87.60% on test**, below the prespecified 90% target. The independently selected discovery-only setting retained **99.34% on test** while increasing inverse artist popularity. The table gives the held-out results.

| Ranking | Discovery / diversity | Recall@10 | NDCG@10 | Mean inverse artist popularity | Artists per 10 songs |
|---|---|---:|---:|---:|---:|
| Popularity | — | 0.00675 | 0.04088 | 0.000709 | 4.97 |
| ALS | 0 / 0 | 0.06762 | 0.21726 | 0.001517 | 5.15 |
| Discovery only | 0.3 / 0 | 0.06752 | 0.21583 | 0.002573 | 5.31 |
| Diversity only | 0 / 0.1 | 0.06233 | 0.20183 | 0.001841 | 7.24 |
| Discovery and diversity | 0.3 / 0.1 | 0.06000 | 0.19032 | 0.004650 | 8.11 |

These results measure later listening and training artist popularity. Whether volunteers enjoy unfamiliar songs remains an open question. [Held-out metrics and source breakdown](results/combined/20261207T042247882330Z-8119c4/test.json) · [Validation comparison](results/combined/20261207T042247882330Z-8119c4/validation.json)

## Run the application

On a fresh checkout, follow [Installation and inputs](#installation-and-inputs), then run `python -m scripts.build_combined` to prepare the catalog and model. From the project root, start the backend and frontend in separate terminals with the project environment activated. On Windows the activation script is `.venv\Scripts\activate`.

```bash
source .venv/bin/activate
python main.py
```

```bash
source .venv/bin/activate
python -m streamlit run src/frontend/app.py
```

Open the [discovery app](http://localhost:8501) or [interactive API documentation](http://127.0.0.1:8000/docs). In **Music discovery → Import a song list → Upload a file**, upload a UTF-8 CSV with artist and song-title columns. You can also paste one `artist - title` pair per line or search for a catalog recording. Click **Match list** to add unambiguous exact recordings to your favorites. One confirmed favorite enables **Generate recommendations**. To include an uncertain match, select the recording you recognize and click **Apply reviewed choices**. Additional favorites give the model more examples of your taste. Each request returns up to ten recommendations and lets you compare the original ranking with your chosen discovery and diversity weights. The sliders initially open at 0.3 each. The interactive minimum is configurable through `recommendation.min_favorite_songs` in the project’s `config.json` and takes effect on API restart. Offline evaluation uses the first 20 distinct in-catalog recordings.

**Dataset explorer** shows how the training catalog covers recordings and plays in the held-out data. **Model comparison** shows how discovery and diversity change relevance on validation and test listeners. To run the optional blinded study, add favorites in a fresh session and go to **Research methodology → Optional volunteer study → Open volunteer study** before generating recommendations. Volunteers choose whether to start a ballot. Their anonymous ratings are stored locally. [Pilot questionnaire fields](results/user_study/rating_template.csv)

### Try the app with one favorite

1. In a new **Music discovery** session, open **Import a song list → Paste text**. Enter `YOASOBI - UNDEAD` and click **Match list**. The pooled catalog recognizes this as one exact match.
2. Set **Discovery** to **0.30** and **Artist diversity** to **0.10**. Leave the blocked-artist list empty and click **Generate recommendations**.
3. Compare **Your ranking** with **Original ALS**. For this favorite and the pooled model used in the results table, both tabs return ten songs. The chosen settings yield ten distinct artists, compared with seven under original ALS. This example illustrates a change in one listener’s list. The accuracy estimates above use held-out profiles of twenty favorites each.

To try recording review, paste the same favorite and add `Creepy Nuts - Bling-Bang-Bang-Born` on a second line. With the saved pooled model, the second line has a possible punctuation match. Leave it unresolved and generate at the settings above. Both tabs flag rank 2. In **Import a song list**, confirm the suggested Creepy Nuts recording, apply your choices and generate again. Both recordings are now favorites and are excluded from both lists.

## Installation and inputs

Use Python 3.12 on a CPU with a compatible `implicit` wheel. The verified environment is CPython 3.12 on Apple silicon. On a fresh checkout, create a virtual environment with `python3.12 -m venv .venv`. Run the installation from that environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The direct requirements include NumPy, SciPy, Pandas, PyArrow, DuckDB, implicit, Joblib, RapidFuzz, FastAPI, Uvicorn, Streamlit, Matplotlib, Plotly and Pytest. DuckDB processes partitioned events locally and spills larger operations to disk. The pipeline needs writable local storage for raw, intermediate and processed files, model factors, audit spill files and results. Initial acquisition needs about 469 MB for the Last.fm Parquets and another 2.69 GB for the five ListenBrainz archives, plus working space for the merged Parquets and model outputs. Exact versions used in this workspace are available for reproduction. [Dependency lock](requirements-lock.txt)

Last.fm 1K comes from Òscar Celma’s historical listening collection, distributed as three user-disjoint Parquet splits. The mirror retains scrobbles with MusicBrainz identifiers and carries a noncommercial use restriction. The ListenBrainz source comprises five pinned public CC0 listening archives, filtered by actual play time from November 25–29, 2026 UTC. The Last.fm restriction still applies to the contribution from that source. [Last.fm dataset card and terms](https://huggingface.co/datasets/matthewfranglen/lastfm-1k) · [ListenBrainz downloads](https://listenbrainz.org/download/) · [Data preparation](data/README.md)

## Reproduce the experiments

```bash
python -m scripts.build_combined
```

This command verifies both pinned inputs, combines corresponding train/validation/test splits, audits and preprocesses events, fits the popularity baseline and ALS candidates, selects ALS on validation NDCG@10, searches discovery and diversity weights, freezes the selected settings and exports validation comparisons and figures. All active data, models and reports live in `runtime/cache/combined/`. A model is loaded once for inference. A new playlist only requires solving for a new listener vector.

For stage selection or configuration overrides, use the pipeline runner. With default settings it builds the same pooled experiment. Logs and resolved configurations live under the active workspace’s `runtime/logs/<run>/`. The runner can reuse outputs whose input, code, configuration and file hashes verify. `--force` reruns the selected stages. `MUSIC_ROOT` explicitly selects an alternative prepared workspace for the research commands. The official split identities in the pooled experiment come from the source manifests.

```bash
python -m scripts.run_pipeline --stages download_data audit_data
python -m scripts.run_pipeline --config config.json --set tuning.als_trials=8
```

Each stage also has a standalone module. The initial-parameter ALS fit is useful for inspecting one model. The tuning stage selects the deployment fit by validation NDCG@10.

```bash
python -m scripts.download_data
python -m scripts.audit_data
python -m scripts.preprocess_data
python -m scripts.train_baseline
python -m scripts.train_als
python -m scripts.tune_als
python -m scripts.tune_reranking
python -m scripts.evaluate --split validation
python -m scripts.generate_figures
```

When the validation choices are final, run the frozen experiment explicitly. The evaluator checks that the selection belongs to the deployed model and validation protocol. Running the figure command after this step renders the test comparison together with the associated validation search.

```bash
python -m scripts.build_combined --final-test
```

The app and notebooks read the pooled run from `runtime/cache/combined/results/`. Model comparisons live in `comparisons/<run-id>/`. Each figure run keeps its ALS and reranking charts together in `figures/<run-id>/`. After the frozen test, run `python -m scripts.export_combined` to copy the shareable reports and figures to the repository’s `results/combined/<test-run-id>/`. The other dated directories under the repository’s `results/` preserve the original Last.fm benchmark.

**Model comparison** shows precomputed results. Choose the evaluation split to see its recorded discovery and artist diversity coefficients, then open **Experimental Configuration** for the fitted ALS parameters and evaluation protocol. The sliders on **Music discovery** control personal recommendations. To reproduce a benchmark from a prepared workspace, run `python -m scripts.evaluate --split validation` or `python -m scripts.evaluate --split test` with the same frozen selection, fitted artifacts and listener profiles. Compare `models` and `by_source` in the new `summary.json` and the rows in `per_user.csv` against the earlier run. Each evaluation gets its own run ID.

For an existing checkout with the previous two-folder layout, run `python -m scripts.migrate_results` to consolidate the repository and prepared workspaces under `runtime/cache/`. Use `--workspace PATH` to migrate a separate experiment.

Run `python -m scripts.audit_matching` after the experiment to measure historical exact recording-name recovery against known IDs. For a small offline development run, follow the [isolated fixture instructions](data/README.md).

The seven notebooks under `experiments/` explore the measured data, popularity, fixed-factor inference, ALS trials, reranking grid, song matching and final test report. Open them with a Python kernel using the project environment after building their input artifacts. To use a local Jupyter server, install the optional notebook tools with `python -m pip install jupyterlab ipykernel` and launch `python -m jupyterlab experiments`.

## Architecture

The processing stage projects timestamped source records onto user, recording and artist identities, builds a training-only catalog, and produces sparse log-weighted counts. The modeling stage fits implicit ALS factors, solves a new listener vector from binary favorites and scores every eligible recording. Greedy reranking blends normalized relevance and inverse artist popularity while penalizing repeated artists. Both offline evaluation and the API call this code. The Streamlit client sends HTTP requests to FastAPI. [Recommendation code](src/recommendation) · [Evaluation code](src/evaluation)

Two implementation details affect what listeners see. When an imported title matches a catalog title but the artist credit uses a different writing system, the matcher can surface that recording for explicit review. On the **Model comparison** page, the backend checks each saved evaluation against the deployed model’s manifest fingerprint. After a model change, an older fit’s accuracy figures cannot appear as results for the new fit. [Recording review](src/matching/fuzzy_match.py) · [Evaluation lookup](src/api/routes.py)

```text
data/                   original Last.fm inputs and data documentation
runtime/cache/listenbrainz/   pinned ListenBrainz source data and earlier experiment
runtime/cache/combined/       active workspace, with data/, models/ and results/
experiments/             seven notebook analyses that open the active workspace
models/                  archived local Last.fm artifact directory
results/                 historical Last.fm reports and pooled exports in combined/
runtime/                 local cache, logs, uploads and temporary working storage
scripts/       standalone research workflows and pipeline runner
src/           config, data, models, matching, recommendation, evaluation,
               API, frontend, study and utilities
test/          synthetic-data unit and integration tests
```

## API example

This executable example uses catalog search to obtain five valid IDs and compare two control settings. For personal recommendations, supply the IDs of recordings the listener actually selected.

```python
import requests

base = "http://127.0.0.1:8000"
lookup = requests.get(f"{base}/catalog/search", params={"q": "Radiohead", "limit": 5})
lookup.raise_for_status()
favorites = [song["track_id"] for song in lookup.json()]
for discovery, diversity in [(0.0, 0.0), (0.3, 0.3)]:
    reply = requests.post(f"{base}/recommendations", json={
        "favorite_track_ids": favorites, "blocked_artist_ids": [],
        "discovery_weight": discovery, "diversity_weight": diversity, "top_k": 10,
    })
    reply.raise_for_status()
    print([song["track_title"] for song in reply.json()])
```

The local service exposes catalog search and statistics, file parsing, match confirmation, profile creation, recommendations, deployment metadata, research summaries and blinded ballots. `GET /catalog/sources` reports the single joint catalog and its readiness. All endpoints use it by default. [API request and response schemas](src/api/schemas.py)

## Verification

```bash
python -m pytest test/ -v
```

The tests fit small CPU models and use temporary directories. They check split isolation, chronological seeds, training-only catalog counts, confidence scaling, persistence, hard exclusions, metrics, confirmation, API behavior and the blinded pilot workflow. The suite runs without network access to Last.fm.

## Troubleshooting

| Symptom | What to do |
|---|---|
| PyCharm reports that port 8000 is already in use. | Open [the health endpoint](http://127.0.0.1:8000/health). If the existing instance is the Music Discovery API, leave it running and start Streamlit in a second terminal. To replace an instance you started, stop it in its original terminal first. |
| The API logs a 307 redirect when you open its home page. | Start the Streamlit process and open [the discovery app](http://127.0.0.1:8501/). The API redirects its home page there. |
| The catalog is unavailable on a fresh checkout. | Activate the environment, run `python -m scripts.build_combined` from the project root, and check [catalog readiness](http://127.0.0.1:8000/catalog/sources) while the API is running. |
| A playlist matches zero recordings. | Check the parsed artist and song-title columns, then review possible recordings. Search the catalog manually if a favorite is missing. One confirmed favorite enables generation with the default settings. |

## Interpretation and limitations

A recommendation counts as relevant offline when the listener subsequently played it. Exposure, the observation window and the number of distinct later tracks all affect these measurements. Inverse listener count is a population statistic. Personal unfamiliarity and liking require participant responses. The global listener-count cap favors recordings with broad exposure. Combining two datasets changes which recordings pass the cap, so a track present in one older catalog can drop out. Artist credits, aliases and recording versions can also affect import coverage. The five-day ListenBrainz window and historical Last.fm collection represent different populations and time horizons. Results are conditional on users having 20 in-catalog seeds and subsequent targets. Input match rates depend on each listener’s playlist.

## Historical benchmark

The original Last.fm-only test used 95 eligible listeners. Its combined discovery/diversity ranking retained **97.39%** of base ALS NDCG@10. This figure belongs to the original single-source benchmark. The pooled model has its own fitted factors, validation selection and held-out results. [Archived Last.fm comparison](results/comparisons/20261206T203503608336Z-8fa8a7/summary.json) · [Historical validation grid](results/sensitivity_analysis/20261206T203425384868Z-77202e/grid.csv)

## References

- Ò. Celma, *Music Recommendation and Discovery in the Long Tail*, Springer, 2010. Historical listening data collected from [Last.fm](https://www.last.fm/). [Hugging Face mirror](https://huggingface.co/datasets/matthewfranglen/lastfm-1k)
- Y. Hu, Y. Koren and C. Volinsky, “Collaborative Filtering for Implicit Feedback Datasets,” IEEE ICDM, 2008, pp. 263–272. [DOI](https://doi.org/10.1109/ICDM.2008.22) · [Author-hosted paper](https://yifanhu.net/PUB/cf.pdf)
