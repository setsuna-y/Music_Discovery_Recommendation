# The joint listening dataset

The application learns a single set of song factors from the union of two independently partitioned listening datasets. Prepare the combined inputs with `python -m scripts.prepare_combined`. Run `python -m scripts.build_combined` for acquisition through validation. Both commands reuse verified local inputs.

| Input | Snapshot | Local location |
|---|---|---|
| Last.fm 1K | Hugging Face revision `8613d9f34c914629843ad4ac9fa02bee93815b1a`, supplied train/valid/test splits | `data/raw/` |
| ListenBrainz | Five checksum-pinned incremental archives, actual plays November 25–29, 2026 UTC | `runtime/cache/listenbrainz/data/raw/` |
| Combined | Matching source splits pooled, with input and output SHA-256 digests recorded | `runtime/cache/combined/data/raw/` |

The Last.fm mirror limits use to noncommercial purposes and requests attribution. ListenBrainz releases its public listens under CC0. Raw source files and processed listening histories stay local. [Last.fm source and license](https://huggingface.co/datasets/matthewfranglen/lastfm-1k/blob/8613d9f34c914629843ad4ac9fa02bee93815b1a/README.md) · [ListenBrainz downloads](https://listenbrainz.org/download/) · [ListenBrainz archive format](https://listenbrainz.readthedocs.io/en/latest/users/listenbrainz-dumps.html)

## Identities, splits and catalog selection

Last.fm keeps its supplied user partitions. ListenBrainz assigns listeners to train, validation or test using a stable hash of the listener identifier and 80/10/10 buckets. Preparation checks source-split disjointness. It prefixes each listener ID with the service name. The same person could have accounts on both platforms, and their real-world identity cannot be verified here.

Identical non-nil MusicBrainz recording UUIDs share one song column across services. Distinct recording IDs retain separate columns even when the song titles match. Source-local IDs, including MessyBrainz recording IDs, keep their source namespace. Artist identity follows the same MusicBrainz convention, with source-local credits or normalized names as fallbacks. Listening timestamps and display text are retained. A later import uses training catalog labels and asks for confirmation of uncertain matches.

The pooled preprocessing step deduplicates events by listener, recording and timestamp, computes artist and track listener counts across the **training** users of both sources, and selects at most 20,000 tracks with five or more training listeners. The working directory contains `data/interim/` for cleaned events and `data/processed/` for repeated-play counts, the log-weighted CSR matrix, coverage reports and chronological held-out profiles. Validation and test users supply no fitted item factors or catalog popularity.

## Offline pipeline check

Use an empty directory outside the project for the optional synthetic fixture. It keeps the 20-song seed rule and the five-listener catalog minimum.

```bash
dev_root="$(mktemp -d)"
python -m scripts.create_dev_data --output "$dev_root"
MUSIC_ROOT="$dev_root" python -m scripts.run_pipeline --stages \
  audit_data preprocess_data train_baseline tune_als tune_reranking evaluate generate_figures
```

Repeat the pipeline command to verify cache reuse. In PowerShell, assign `$env:MUSIC_ROOT` to the experiment directory before invoking Python. The original single-source Last.fm workspace is available to research commands by explicitly setting `MUSIC_ROOT` to the repository root.
