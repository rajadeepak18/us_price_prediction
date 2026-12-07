"""Create EDA figures and aggregate reports for the cleaned sold-only dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.kaggle_data import DEFAULT_PROCESSED, PROJECT_ROOT, TARGET

DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
DEFAULT_TABLES = PROJECT_ROOT / "reports" / "kaggle_eda"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "kaggle_eda_summary.json"
RANDOM_SEED = 42
LOGGER = logging.getLogger(__name__)


def _save(fig: plt.Figure, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _read_eda_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={"state": "string", "city": "string", "zip_code": "string"},
    )
    required = {
        "state", "city", "zip_code", "bedrooms", "bathrooms",
        "living_area_sqft", "lot_area_acres", TARGET,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cleaned dataset is missing columns: {', '.join(missing)}")
    return frame


def run_kaggle_eda(
    input_path: Path = DEFAULT_PROCESSED,
    figures_dir: Path = DEFAULT_FIGURES,
    tables_dir: Path = DEFAULT_TABLES,
    report_path: Path = DEFAULT_REPORT,
) -> dict:
    """Generate reproducible figures and city/state aggregates from processed rows."""
    frame = _read_eda_frame(Path(input_path))
    figures_dir = Path(figures_dir)
    tables_dir = Path(tables_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(frame[TARGET], bins=np.logspace(3, 9.5, 60), ax=ax, color="#16877e")
    ax.set_xscale("log")
    ax.set(title="Price distribution for records labeled sold", xlabel="Source price (USD; log scale)", ylabel="Records")
    destination = figures_dir / "kaggle_price_distribution.png"
    _save(fig, destination)
    generated.append(destination.name)

    state_summary = (
        frame.groupby("state", observed=True)[TARGET]
        .agg(record_count="size", mean_price_usd="mean", median_price_usd="median")
        .reset_index()
        .sort_values("median_price_usd", ascending=False)
    )
    state_summary.to_csv(tables_dir / "kaggle_price_by_state.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, max(7, len(state_summary) * 0.23)))
    sns.barplot(
        data=state_summary.sort_values("median_price_usd"),
        x="median_price_usd",
        y="state",
        color="#16877e",
        ax=ax,
    )
    ax.set(title="Median price by represented jurisdiction", xlabel="Median source price (USD)", ylabel="")
    ax.xaxis.set_major_formatter(lambda value, _: f"${value:,.0f}")
    destination = figures_dir / "kaggle_price_by_state.png"
    _save(fig, destination)
    generated.append(destination.name)

    state_counts = (
        frame["state"].value_counts().rename_axis("state").reset_index(name="record_count")
    )
    fig, ax = plt.subplots(figsize=(12, max(7, len(state_counts) * 0.23)))
    sns.barplot(
        data=state_counts.sort_values("record_count"),
        x="record_count",
        y="state",
        color="#5b8def",
        ax=ax,
    )
    ax.set(title="Sold-labeled record coverage by jurisdiction", xlabel="Records", ylabel="")
    destination = figures_dir / "kaggle_records_by_state.png"
    _save(fig, destination)
    generated.append(destination.name)

    scatter = frame.dropna(subset=["living_area_sqft", TARGET]).copy()
    if len(scatter) > 12_000:
        scatter = scatter.sample(12_000, random_state=RANDOM_SEED)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=scatter,
        x="living_area_sqft",
        y=TARGET,
        alpha=0.28,
        s=14,
        linewidth=0,
        ax=ax,
        color="#16877e",
    )
    ax.set_yscale("log")
    ax.set(title="Price versus living area (sampled for display)", xlabel="Living area (sq ft)", ylabel="Source price (USD; log scale)")
    destination = figures_dir / "kaggle_price_vs_living_area.png"
    _save(fig, destination)
    generated.append(destination.name)

    for feature, filename, title in (
        ("bedrooms", "kaggle_price_vs_bedrooms.png", "Price versus bedrooms"),
        ("bathrooms", "kaggle_price_vs_bathrooms.png", "Price versus bathrooms"),
        ("lot_area_acres", "kaggle_price_vs_lot_area.png", "Price versus lot area"),
    ):
        plot_data = frame.dropna(subset=[feature, TARGET]).copy()
        if len(plot_data) > 12_000:
            plot_data = plot_data.sample(12_000, random_state=RANDOM_SEED)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=plot_data,
            x=feature,
            y=TARGET,
            alpha=0.25,
            s=14,
            linewidth=0,
            ax=ax,
            color="#d98163",
        )
        ax.set_yscale("log")
        x_label = (
            "Lot area (acres)"
            if feature == "lot_area_acres"
            else feature.title()
        )
        ax.set(title=f"{title} (sampled for display)", xlabel=x_label, ylabel="Source price (USD; log scale)")
        destination = figures_dir / filename
        _save(fig, destination)
        generated.append(destination.name)

    numeric = frame[
        [TARGET, "bedrooms", "bathrooms", "living_area_sqft", "lot_area_acres"]
    ].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman correlations (numeric observed features)")
    destination = figures_dir / "kaggle_correlation.png"
    _save(fig, destination)
    generated.append(destination.name)
    numeric.to_csv(tables_dir / "kaggle_spearman_correlations.csv")

    locations = (
        frame.dropna(subset=["city"])
        .groupby(["state", "city"], observed=True)[TARGET]
        .agg(record_count="size", median_price_usd="median")
        .reset_index()
        .query("record_count >= 25")
        .nlargest(10, "median_price_usd")
        .sort_values("median_price_usd", ascending=False)
    )
    locations.to_csv(tables_dir / "kaggle_top_expensive_locations.csv", index=False)

    report = {
        "records_analyzed": int(len(frame)),
        "jurisdictions": int(frame["state"].nunique()),
        "cities": int(frame["city"].nunique(dropna=True)),
        "valid_zip_codes": int(frame["zip_code"].nunique(dropna=True)),
        "mean_source_price_usd": float(frame[TARGET].mean()),
        "median_source_price_usd": float(frame[TARGET].median()),
        "figures": generated,
        "tables": [
            "kaggle_price_by_state.csv",
            "kaggle_spearman_correlations.csv",
            "kaggle_top_expensive_locations.csv",
        ],
        "interpretation_note": (
            "Prices describe source records labeled sold and are not independently "
            "verified deed/closing prices. Graphs show association, not causation."
        ),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Created %s EDA figures for %s rows", len(generated), len(frame))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    report = run_kaggle_eda(args.input, args.figures_dir, args.tables_dir, args.report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
