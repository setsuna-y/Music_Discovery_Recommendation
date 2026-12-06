"""Compute exact source statistics and write versioned tables and figures."""

from src.config import ROOT, load_config
from src.data.audit import audit


def main() -> None:
    """Audit the three verified local source files."""
    print(audit(ROOT, load_config()))


if __name__ == "__main__":
    main()
