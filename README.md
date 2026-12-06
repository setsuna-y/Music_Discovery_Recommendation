# Music Discovery with User-Controlled Recommendations

**Changji Yang**

Give the application a few favorite recordings and it returns up to ten songs. Discovery controls how much relevance to trade for artists with fewer training listeners. Diversity controls the penalty for repeating an artist within the list. A blocked artist is excluded at every setting.

**Research question.** Can user-controlled reranking increase discovery while retaining at least 90% of base ALS NDCG@10? The offline experiment measures discovery through inverse artist listener count. The volunteer pilot measures whether a listener likes an unfamiliar recommendation.

## Experimental results

On 95 eligible test users, combined reranking retained **97.39% of base ALS NDCG@10** (0.56725 versus 0.58245), raised inverse artist popularity from 0.003528 to 0.005662 and raised artist variety from 0.266 to 0.622. The weights came from a validation-only search. The offline criterion was met. The volunteer pilot has yet to measure unfamiliar songs that listeners actually like. [Held-out comparison](results_v2/comparisons/20261206T203503608336Z-8fa8a7/summary.json) · [Validation grid](results_v2/sensitivity_analysis/20261206T203425384868Z-77202e/grid.csv)

## Run the application

From the project root, activate the existing PyCharm environment, then start each service in its own terminal. On Windows the activation script is `.venv\Scripts\activate`. The current workspace already has the local training artifacts. A fresh clone requires the data and training workflow below.

```bash
source .venv/bin/activate
python -m uvicorn src.api.app:app --reload
```

```bash
source .venv/bin/activate
python -m streamlit run src/frontend/app.py
```

Open the [discovery application](http://localhost:8501) or [interactive API documentation](http://127.0.0.1:8000/docs). Search the historical catalog, select at least five different favorites, and generate a list. Alternatively paste one `artist - title` pair per line or upload UTF-8 CSV/TXT. Review uncertain recordings before adding them. Search for artist names to block, then compare the two ranked lists. Each explanation reports the contributions to its score.

To reproduce the combined research configuration in the interface, set discovery to **0.2** and diversity to **0.1**. The interactive sliders initially open at 0.3 each. The model comparison and dataset explorer read measured local results. The methodology page explains the experiment. The volunteer pilot presents shuffled songs and stores anonymous ratings locally. [Pilot questionnaire fields](results_v2/user_study/rating_template.csv)

## Installation and inputs

Use Python 3.12 on a CPU with a compatible `implicit` wheel. The verified environment is CPython 3.12 on Apple silicon. On a fresh checkout, create a virtual environment with `python3.12 -m venv .venv`. Run the installation from that environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The direct requirements include NumPy, SciPy, Pandas, PyArrow, DuckDB, implicit, Joblib, RapidFuzz, FastAPI, Uvicorn, Streamlit, Matplotlib, Plotly and Pytest. DuckDB processes partitioned events locally and spills larger operations to disk. The pipeline needs writable local storage for raw, intermediate and processed files, model factors, audit spill files and results. The source files together occupy 469 MB. Exact versions used in this workspace are available for reproduction. [Dependency lock](requirements-lock.txt)

The data comes from Òscar Celma’s Last.fm 1K dataset, processed by Matthew Franglen into user-disjoint Parquet splits. The mirror retains scrobbles with MusicBrainz identifiers. Use is restricted to noncommercial purposes. Download the data locally and cite the dataset and Last.fm. [Dataset card and license](https://huggingface.co/datasets/matthewfranglen/lastfm-1k) · [Last.fm](https://www.last.fm/) · [Local data preparation](data/README.md)

## Reproduce the experiments

```bash
python -m scripts.run_pipeline
```

This command downloads and verifies the pinned data, audits it, preprocesses it, fits popularity and ALS models, searches the validation reranking grid, freezes selections, evaluates validation users and exports figures. Its default five ALS trials include the initial configuration. Logs and resolved configuration go to `runtime/logs/<run>/`. A successful stage gets a local receipt with content hashes. A subsequent invocation skips stages whose configuration, code, inputs and outputs verify. `--force` runs selected stages again. Changing hyperparameters in the active workspace can replace the deployed model. Point `MUSIC_ROOT` at a separate experiment directory to keep an independent deployment.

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
python -m scripts.evaluate --split test
python -m scripts.generate_figures
```

Run `python -m scripts.audit_matching` after the experiment to measure historical exact recording-name recovery against known IDs. For a small offline development run, follow the [isolated fixture instructions](data/README.md).

The seven notebooks under `experiments/` explore the measured data, popularity, fixed-factor inference, ALS trials, reranking grid, song matching and final test report. Open them with a Python kernel using the project environment after building their input artifacts. To use a local Jupyter server, install the optional notebook tools with `python -m pip install jupyterlab ipykernel` and launch `python -m jupyterlab experiments`.

## Architecture

The processing stage projects timestamped source records onto user, recording and artist identities, builds a training-only catalog, and produces sparse log-weighted counts. The modeling stage fits implicit ALS factors, solves a new listener vector from binary favorites and scores every eligible recording. Greedy reranking blends normalized relevance and inverse artist popularity while penalizing repeated artists. Both offline evaluation and the API call this code. The Streamlit client sends HTTP requests to FastAPI. [Recommendation code](src/recommendation) · [Evaluation code](src/evaluation)

```text
data/          raw, interim, processed and sample inputs
experiments/   seven runnable notebook analyses
models/        local catalog, popularity scores, ALS factors and frozen selection
results/       source audit, original ALS, popularity, tuning and figures
results_v2/    ablations, comparisons, sensitivity analysis, figures and pilot
runtime/       local cache, logs, uploads and temporary working storage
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

The local service exposes catalog search and statistics, file parsing, match confirmation, profile creation, recommendations, deployment metadata, research summaries and blinded ballots. [API request and response schemas](src/api/schemas.py)

## Verification

```bash
python -m pytest test/ -v
```

The verified run passed 35 tests. The environment reported one upstream Starlette deprecation warning about its HTTP test client adapter. All seven notebook analyses executed against the measured artifacts. A full-data pipeline replay in a separate workspace reproduced the training catalog, item factors, validation metrics and frozen control settings.

The tests fit small CPU models and use temporary directories. They check split isolation, chronological seeds, training-only catalog counts, confidence scaling, persistence, hard exclusions, metrics, confirmation, API behavior and the blinded pilot workflow. The suite runs without network access to Last.fm.

## Interpretation and limitations

A recommendation counts as relevant offline when the listener subsequently played it. Exposure, the observation window and the number of distinct later tracks all affect these measurements. Inverse listener count is a population statistic. Personal unfamiliarity and liking require participant responses. Catalog membership covers only 7.15% of distinct test recordings and 36.22% of test plays. This limits interpretation to historical, in-catalog discovery for users with enough matched songs. Input match rates depend on what listeners submit. The example CSV illustrates the format and modern-catalog limitation.

## References

- Ò. Celma, *Music Recommendation and Discovery in the Long Tail*, Springer, 2010. Historical listening data collected from [Last.fm](https://www.last.fm/). [Hugging Face mirror](https://huggingface.co/datasets/matthewfranglen/lastfm-1k)
- Y. Hu, Y. Koren and C. Volinsky, “Collaborative Filtering for Implicit Feedback Datasets,” IEEE ICDM, 2008, pp. 263–272. [DOI](https://doi.org/10.1109/ICDM.2008.22) · [Author-hosted paper](https://yifanhu.net/PUB/cf.pdf)
