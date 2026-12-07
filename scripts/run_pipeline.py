"""Run selected stages in dependency order and preserve a log and config per invocation."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from src.config import COMBINED_WORKSPACE, PROJECT, Configuration, load_experiment_config
from src.config import EXPERIMENT_ROOT as ROOT
from src.utils.helpers import file_hash, run_id
from src.utils.logger import record

RAW = ("data/raw/*.parquet", "data/raw/manifest.json")
CATALOG = ("models/catalog.parquet",)
TRAIN = ("data/processed/train.npz", "data/processed/metadata.json") + CATALOG
VAL = ("data/processed/validation_profiles.parquet",)
ARTIFACTS = ("models/*.joblib", "models/model_metadata.json") + CATALOG
GRID = ("results/sensitivity_analysis/*/grid.csv",)
TRIALS = ("results/tuning/*/trials.csv", "results/tuning/*/model_metadata.json")
SUMMARIES = ("results/comparisons/*/summary.json",)

# Include exact mutable deployment files and new run directories produced by each stage.
STAGES = {
    "download_data": ((), RAW),
    "audit_data": (RAW, ("results/data_audit/*/*",)),
    "preprocess_data": (RAW, ("data/interim/*_events.parquet", "data/processed/*") + CATALOG),
    "train_baseline": (TRAIN, ("models/popularity.joblib",)),
    "train_als": (
        TRAIN + VAL,
        (
            "models/als.joblib",
            "models/model_metadata.json",
            "results/als/*/trials.csv",
            "results/als/*/model_metadata.json",
        ),
    ),
    "tune_als": (TRAIN + VAL, ("models/als.joblib", "models/model_metadata.json") + TRIALS),
    "tune_reranking": (
        ARTIFACTS + VAL + TRIALS + TRAIN,
        GRID + ("models/frozen_selection.json", "results/sensitivity_analysis/*/selection.json"),
    ),
    "evaluate": (
        ARTIFACTS + VAL + GRID + TRAIN + ("models/*froz*.json",),
        SUMMARIES
        + (
            "results/comparisons/*/per_user.csv",
            "results/baseline/*/summary.json",
            "results/als/*/summary.json",
            "results/reranking/*/summary.json",
        ),
    ),
    "generate_figures": (
        SUMMARIES + GRID + TRIALS,
        ("results/figures/*/*",),
    ),
}
DEFAULT = [stage for stage in STAGES if stage != "train_als"]


def paths(patterns: tuple[str, ...]) -> list[Path]:
    """Resolve file dependencies within the active experiment."""
    return sorted(
        {
            p
            for pat in patterns
            for p in ROOT.glob(pat)
            if p.is_file() and not p.name.startswith(".")
        }
    )


def hashes(files: list[Path]) -> dict[str, str]:
    """Content hashes allow safely skipping artifacts produced by earlier invocations."""
    return {str(p.relative_to(ROOT)): file_hash(p) for p in files}


def valid_outputs(saved: dict[str, str]) -> bool:
    return bool(saved) and all(
        (ROOT / p).is_file() and file_hash(ROOT / p) == h for p, h in saved.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=DEFAULT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", metavar="SECTION.KEY=JSON", action="append", default=[])
    parser.add_argument(
        "--force", action="store_true", help="Re-run even when cached outputs verify"
    )
    args = parser.parse_args()
    if (
        ROOT == COMBINED_WORKSPACE
        and "download_data" in args.stages
        and not (ROOT / "config.json").is_file()
    ):
        from src.data.combined import prepare

        prepare(PROJECT)
    config = load_experiment_config(args.config)
    if ROOT == COMBINED_WORKSPACE:
        # Input identity comes from the verified pooled snapshot, even with a tuning override.
        dataset = json.loads((ROOT / "config.json").read_text())["dataset"]
        config["dataset"].update({key: dataset[key] for key in ("repository", "revision")})
    for item in args.set:
        try:
            field, value = item.split("=", 1)
            section, key = field.split(".", 1)
            if (
                ROOT == COMBINED_WORKSPACE
                and section == "dataset"
                and key in ("repository", "revision")
            ):
                parser.error(
                    "The combined dataset identity is determined by its two pinned sources."
                )
            config[section][key] = json.loads(value)
        except (ValueError, KeyError) as exc:
            parser.error(f"Invalid override {item}: {exc}")
    config = Configuration.model_validate(config).model_dump()
    stamp = run_id()
    log_dir = ROOT / "runtime/logs" / stamp
    cache = ROOT / "runtime/cache/stages"
    log_dir.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    config_path = log_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    env = dict(os.environ, MUSIC_CONFIG=str(config_path), MUSIC_ROOT=str(ROOT))
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    log = log_dir / "events.jsonl"
    packages = {
        line.split(">")[0].split("=")[0]: None
        for line in (PROJECT / "requirements.txt").read_text().splitlines()
        if line and not line.startswith("#")
    }
    versions = {p: version(p) for p in packages}
    source = {
        str(path.relative_to(PROJECT)): file_hash(path)
        for folder in ["src", "scripts"]
        for path in (PROJECT / folder).rglob("*.py")
    }
    for stage, (required, products) in STAGES.items():
        if stage not in args.stages:
            continue
        fingerprint = {
            "config": config,
            "inputs": hashes(paths(required)),
            "source": source,
            "versions": versions,
        }
        receipt = cache / f"{stage}.json"
        prior = json.loads(receipt.read_text()) if receipt.exists() else {}
        if (
            not args.force
            and prior.get("fingerprint") == fingerprint
            and valid_outputs(prior["outputs"])
        ):
            record(log, stage, "skipped", reason="verified inputs and outputs")
            continue
        record(log, stage, "started")
        before = {p: p.stat().st_mtime_ns for p in paths(products)}
        command = [sys.executable, "-m", f"scripts.{stage}"]
        if stage == "evaluate":
            command.extend(["--split", "validation"])
        if stage == "generate_figures":
            summaries = paths(SUMMARIES)
            validation = [
                p for p in summaries if json.loads(p.read_text())["split"] == "validation"
            ]
            if not validation:
                raise ValueError(
                    "Run the validation evaluation before generating pipeline figures."
                )
            command.extend(["--summary", str(validation[-1])])
        with (log_dir / f"{stage}.log").open("w") as output:
            process = subprocess.run(
                command, cwd=PROJECT, env=env, stdout=output, stderr=subprocess.STDOUT, check=False
            )
        if process.returncode:
            record(log, stage, "failed", log=str(output.name))
            raise SystemExit(process.returncode)
        outputs = [
            p
            for p in paths(products)
            if p not in before
            or p.stat().st_mtime_ns != before[p]
            or p.parent in {ROOT / "models", ROOT / "data/raw", ROOT / "data/processed"}
        ]
        state = {"fingerprint": fingerprint, "outputs": hashes(outputs), "run": stamp}
        temp = receipt.with_suffix(f".{stamp}.tmp")
        temp.write_text(json.dumps(state))
        temp.replace(receipt)
        record(log, stage, "completed", output_count=len(outputs))


if __name__ == "__main__":
    main()
