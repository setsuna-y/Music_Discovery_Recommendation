"""Download the three supplied Last.fm splits into the configured workspace."""

import logging

from src.config import ROOT, load_config
from src.data.loader import download


def main() -> None:
    """Resolve the configured revision and verify content before publishing files."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = load_config()["dataset"]
    download(ROOT / "data/raw", dataset["repository"], dataset["revision"])


if __name__ == "__main__":
    main()
