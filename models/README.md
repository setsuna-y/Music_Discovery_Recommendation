# Deployment artifacts

The preprocessing stage writes a Parquet catalog indexed by deterministic track index. Training writes the distinct-listener popularity order and the selected CPU ALS item factors as Joblib files. The model metadata records the training revision and configuration. Rebuild from the pinned dataset and configuration before starting the service on another computer. Only load artifacts from this local, trusted workflow. Joblib deserialization can execute Python code.

The validation search freezes the selected rankings for final testing. Preserve the entire models directory, the corresponding processed metadata and the validation run records together when archiving a research run. Artifact binaries are excluded from Git.
