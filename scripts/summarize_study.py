"""Write anonymous participant and pooled pilot metrics for completed ballots."""

import json
from datetime import UTC, datetime

from src.config import EXPERIMENT_ROOT as ROOT
from src.study.pilot import Pilot


def main() -> None:
    """Export a fresh summary without participant session tokens."""
    directory = ROOT / "results" / "user_study"
    report = Pilot(directory).summarize()
    if not report["participants"]:
        print("No completed pilot ballots.")
        return
    destination = directory / "private" / f"summary-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(destination)


if __name__ == "__main__":
    main()
