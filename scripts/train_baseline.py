"""Train and persist the training-listener popularity baseline."""

from src.config import ROOT
from src.models.persistence import save_popularity


def main() -> None:
    """Materialize scores aligned to the current training catalog."""
    save_popularity(ROOT / "models")


if __name__ == "__main__":
    main()
