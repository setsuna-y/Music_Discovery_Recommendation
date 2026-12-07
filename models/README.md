# Deployment artifacts

The preprocessing stage writes a Parquet catalog indexed by deterministic track index. Training writes the distinct-listener popularity order and the selected CPU ALS item factors as Joblib files. The model metadata records the training revision and configuration. Rebuild from the pinned dataset and configuration before starting the service on another computer. Only load artifacts from this local, trusted workflow. Joblib deserialization can execute Python code.

The validation search freezes the selected rankings for final testing. Preserve the entire models directory, the corresponding processed metadata and the validation run records together when archiving a research run. Artifact binaries are excluded from Git.

The active app loads the joint Last.fm and ListenBrainz model from `runtime/cache/combined/models/`. Build its complete bundle with `python -m scripts.build_combined`. The repository-level `models/` directory preserves the earlier Last.fm experiment.
