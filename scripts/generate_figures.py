"""Render publication figures from measured model comparisons and validation trials."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT
from src.utils.constants import METRIC_LABELS
from src.utils.helpers import file_hash, run_id


def export(fig, folder: Path, name: str) -> None:
    """Write a scalable vector and a high-resolution raster from the same figure."""
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ["svg", "png"]:
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight", dpi=190)
    plt.close(fig)


def model_figures(table: pd.DataFrame, folder: Path, split: str) -> None:
    """Compare all five methods on identical users and candidates."""
    names = table["model"].str.replace("_", " ").tolist()
    colors = ["#9bacc1", "#294c72", "#3a8290", "#9070a0", "#c26736"]
    for metric, label in METRIC_LABELS.items():
        fig, ax = plt.subplots(figsize=(7.4, 3.0), layout="constrained")
        values = pd.to_numeric(table[metric], errors="raise")
        bars = ax.barh(names, values, color=colors)
        ax.invert_yaxis()
        if values.notna().any():
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
        else:
            ax.text(
                0.5,
                0.5,
                "Undefined because base ALS NDCG@10 is zero.",
                transform=ax.transAxes,
                ha="center",
            )
        ax.margins(x=0.18)
        ax.set(xlabel=label, title=f"{label} on {split} users")
        export(fig, folder, metric)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, metric in zip(axes, ["ndcg", "inverse_artist_popularity"]):
        ax.barh(names[1:], table[metric].iloc[1:], color=colors[1:])
        ax.set_xlabel(METRIC_LABELS[metric])
        ax.invert_yaxis()
    fig.suptitle(f"ALS and user-controlled rankings · {split}")
    export(fig, folder, "original_vs_reranked")


def sensitivity_figures(grid: pd.DataFrame, folder: Path, threshold: float) -> None:
    """Plot single-control slices, the joint response surface and the Pareto frontier."""
    for weight, other in [
        ("discovery_weight", "diversity_weight"),
        ("diversity_weight", "discovery_weight"),
    ]:
        line = grid.loc[grid[other].eq(0)].sort_values(weight)
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        ax.plot(line[weight], line.retention, marker="o", color="#295977")
        ax.axhline(threshold, color="#b26030", ls="--", label="Retention criterion")
        ax.set(
            xlabel=weight.replace("_", " ").capitalize(),
            ylabel="Validation NDCG@10 retention",
            title=f"{other.replace('_', ' ').capitalize()} fixed at zero",
        )
        ax.legend()
        export(fig, folder, weight)
    pivot = grid.pivot(index="diversity_weight", columns="discovery_weight", values="retention")
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    # pcolormesh respects nonuniform spacing on a configurable search grid.
    mesh = ax.pcolormesh(
        pivot.columns.astype(float),
        pivot.index.astype(float),
        pivot,
        shading="nearest",
        cmap="viridis",
    )
    ax.set(xlabel="Discovery weight", ylabel="Diversity weight", title="Validation sensitivity")
    if grid.retention.notna().any():
        fig.colorbar(mesh, ax=ax, label="NDCG@10 retention")
    else:
        ax.text(
            0.5,
            0.5,
            "Undefined because base ALS NDCG@10 is zero.",
            transform=ax.transAxes,
            ha="center",
        )
    export(fig, folder, "sensitivity_heatmap")
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    frontier = grid.loc[grid.pareto.eq(True)].sort_values("ndcg")
    ax.scatter(
        grid.ndcg, grid.inverse_artist_popularity, s=20, alpha=0.55, label="Grid configurations"
    )
    ax.plot(
        frontier.ndcg,
        frontier.inverse_artist_popularity,
        "o-",
        color="#b26030",
        ms=4,
        label="Pareto frontier",
    )
    ax.set(
        xlabel="Validation NDCG@10",
        ylabel=METRIC_LABELS["inverse_artist_popularity"],
        title="Relevance and artist discovery",
    )
    ax.legend()
    export(fig, folder, "pareto_frontier")


def training_figure(trials: pd.DataFrame, folder: Path) -> None:
    """Display measured accuracy and parameter choices for each fitted model."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    labels = [
        f"{r.factors} factors, λ={r.regularization:g}, α={r.alpha:g}, {r.iterations} iter."
        for r in trials.itertuples()
    ]
    ax.barh(np.arange(len(trials)), trials.ndcg, color="#346c86")
    ax.set_yticks(np.arange(len(trials)), labels)
    ax.set(xlabel="Validation NDCG@10", title="ALS hyperparameter search")
    export(fig, folder, "als_hyperparameters")


def latest(pattern: str) -> Path:
    """Find the most recent completed artifact or fail with an actionable message."""
    matches = sorted(ROOT.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No measured input matching {pattern}. Run the tuning and evaluation stages first."
        )
    return matches[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Comparison summary.json (default: latest)")
    parser.add_argument("--grid", type=Path, help="Matching validation grid.csv")
    parser.add_argument("--trials", type=Path, help="Matching ALS trials.csv")
    args = parser.parse_args()
    summary = args.summary or latest("results_v2/comparisons/*/summary.json")
    data = json.loads(summary.read_text())
    if not data.get("selection_run"):
        parser.error(
            "This comparison used defaults. Tune reranking and evaluate the frozen selection first."
        )
    directory = ROOT / "results_v2/sensitivity_analysis" / data["selection_run"]
    grid = args.grid or directory / "grid.csv"
    selection = json.loads((directory / "selection.json").read_text())
    identity = selection["identity"]["manifest_sha256"]
    if args.trials:
        trials = args.trials
    else:
        models = sorted(
            path
            for folder in ("results/tuning", "results/als")
            for path in (ROOT / folder).glob("*/model_metadata.json")
            if file_hash(path) == identity
        )
        if not models:
            parser.error("No archived ALS trials match the model used by this evaluation.")
        trials = models[-1].parent / "trials.csv"
    stamp = run_id()
    base = ROOT / "results/figures" / stamp
    rerank = ROOT / "results_v2/figures" / stamp
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlelocation": "left",
            "svg.fonttype": "none",
        }
    )
    model_figures(pd.DataFrame(data["models"]), rerank, data["split"])
    sensitivity_figures(pd.read_csv(grid), rerank, selection["identity"]["minimum_ndcg_retention"])
    training_figure(pd.read_csv(trials), base)
    sources = {
        key: str(path.resolve().relative_to(ROOT))
        if path.resolve().is_relative_to(ROOT)
        else str(path)
        for key, path in {"summary": summary, "grid": grid, "trials": trials}.items()
    }
    for directory in (base, rerank):
        (directory / "sources.json").write_text(json.dumps(sources, indent=2))
    print(f"Figures: {base} and {rerank}")


if __name__ == "__main__":
    main()
