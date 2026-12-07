"""Prepare the sparse training matrix, catalog and chronological evaluation cohorts."""

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.data.preprocessor import preprocess


def main() -> None:
    """Build all processed files from the verified raw source splits."""
    result = preprocess(ROOT, load_experiment_config())
    print(
        f"Prepared {result['catalog_size']:,} tracks and {result['training_pairs']:,} user-track pairs"
    )


if __name__ == "__main__":
    main()
