"""Compute exact source statistics and write versioned tables and figures."""

from src.config import EXPERIMENT_ROOT as ROOT
from src.config import load_experiment_config
from src.data.audit import audit


def main() -> None:
    """Audit the three verified local source files."""
    print(audit(ROOT, load_experiment_config()))


if __name__ == "__main__":
    main()
