"""Prepare both pinned listening datasets or download Last.fm into an explicit source workspace."""

import logging

from src.config import COMBINED_WORKSPACE, EXPERIMENT_ROOT, PROJECT, load_config
from src.data.combined import REPOSITORY, prepare
from src.data.loader import download


def main() -> None:
    """Resolve the configured revision and verify content before publishing files."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = load_config()["dataset"]
    if EXPERIMENT_ROOT == COMBINED_WORKSPACE or dataset["repository"] == REPOSITORY:
        prepare(PROJECT, EXPERIMENT_ROOT)
        return
    download(EXPERIMENT_ROOT / "data/raw", dataset["repository"], dataset["revision"])


if __name__ == "__main__":
    main()
