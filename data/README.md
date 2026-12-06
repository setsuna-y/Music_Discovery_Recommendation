# Local data

The download command writes three original Parquet files and a SHA-256 manifest under `raw/`. It verifies byte lengths and Hugging Face LFS digests before promoting a partially downloaded file. The cleaning and training stages only read the raw files. A bad existing checksum raises an error so a researcher can inspect the file.

`interim/` contains six projected columns of cleaned events for each supplied split. `processed/` contains the training user-index map, aggregated counts, log-scaled sparse training matrix, held-out seed and target lists, and a run metadata record. These files stay on the researcher's machine. The serving catalog in `models/` uses track IDs and a separate training-only index space.

Small fully synthetic Pytest fixtures live under `test/`. The reported model comparisons use the pinned Last.fm data. [Dataset revision](../config.json) · [Source audit](../results/data_audit)

## Offline pipeline check

Use an empty directory outside the project for the optional development fixture. The generator writes synthetic tracks, separate users, a labeled manifest and a smaller experiment budget. It preserves the 20-song seed rule, ten-item ranking and minimum listener threshold.

```bash
dev_root="$(mktemp -d)"
python -m scripts.create_dev_data --output "$dev_root"
MUSIC_ROOT="$dev_root" python -m scripts.run_pipeline --stages \
  audit_data preprocess_data train_baseline tune_als tune_reranking evaluate generate_figures
```

Repeat the pipeline command to verify cache reuse. In PowerShell, assign `$env:MUSIC_ROOT` to the new directory before invoking Python. The full Last.fm pipeline uses the repository root by default.
