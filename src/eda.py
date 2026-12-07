"""Generate exploratory charts and summary tables from the cleaned sale dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from src.preprocess import (
    TARGET_COLUMN,
    filter_temporally_eligible_sales,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "processed" / "florida_miami_dade_sales_2026.csv"
)
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_TABLES_DIR = PROJECT_ROOT / "reports" / "eda_tables"
DEFAULT_SUMMARY = PROJECT_ROOT / "reports" / "eda_summary.json"
MAX_SCATTER_POINTS = 10_000
PROPERTY_USE_LABELS = {
    "001": "Single family",
    "002": "Mobile homes",
    "004": "Condominiums",
    "005": "Cooperatives",
    "006": "Retirement homes",
    "007": "Misc. residential",
    "008": "Multifamily (<10 units)",
}
NUMERIC_PLOT_COLUMNS = (
    TARGET_COLUMN,
    "living_area_sqft",
    "lot_area_sqft",
    "year_built",
    "effective_year_built",
)

LOGGER = logging.getLogger(__name__)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Processed dataset is missing columns: {', '.join(missing)}")


def prepare_eda_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate processed rows and retain only temporally eligible records."""
    required = (
        TARGET_COLUMN,
        "sale_year",
        "sale_month",
        "feature_assessment_year",
        "temporal_model_eligible",
        "price_outlier_flag",
        "property_use_code",
        "city",
        "zip_code",
        *NUMERIC_PLOT_COLUMNS[1:],
    )
    _require_columns(frame, required)
    eligible = filter_temporally_eligible_sales(frame).copy()
    if eligible.empty:
        raise ValueError("No temporally eligible rows are available for EDA")

    for column in NUMERIC_PLOT_COLUMNS:
        eligible[column] = pd.to_numeric(eligible[column], errors="coerce")
    invalid_price = (
        eligible[TARGET_COLUMN].isna()
        | ~np.isfinite(eligible[TARGET_COLUMN])
        | eligible[TARGET_COLUMN].le(0)
    )
    if invalid_price.any():
        raise ValueError(
            f"Found {int(invalid_price.sum())} invalid prices in processed EDA input"
        )

    eligible["property_use_code"] = eligible["property_use_code"].astype("string")
    eligible["city"] = eligible["city"].astype("string").str.strip()
    eligible["zip_code"] = eligible["zip_code"].astype("string").str.strip()
    return eligible


def aggregate_group_medians(
    frame: pd.DataFrame,
    group_column: str,
    minimum_count: int,
    top_n: int,
) -> pd.DataFrame:
    """Summarize sale counts and median prices for the most represented groups."""
    grouped = (
        frame.dropna(subset=[group_column, TARGET_COLUMN])
        .groupby(group_column, observed=True)[TARGET_COLUMN]
        .agg(sale_count="size", median_price_usd="median")
        .reset_index()
    )
    grouped = grouped.loc[grouped["sale_count"].ge(minimum_count)]
    return (
        grouped.nlargest(top_n, "sale_count")
        .sort_values("median_price_usd")
        .reset_index(drop=True)
    )


def _currency(value: float, _position: int) -> str:
    return f"${value:,.0f}"


def _save_figure(fig: plt.Figure, figures_dir: Path, filename: str) -> str:
    fig.tight_layout()
    destination = figures_dir / filename
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return filename


def _plot_price_distribution(frame: pd.DataFrame, figures_dir: Path) -> str:
    prices = frame[TARGET_COLUMN].astype(float)
    bins = np.logspace(np.log10(prices.min()), np.log10(prices.max()), 45)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(prices, bins=bins, ax=ax, color="#2878B5")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set(title="Sale price distribution (temporally eligible sample)", xlabel="Sale price (USD; log scale)", ylabel="Sale count")
    return _save_figure(fig, figures_dir, "price_distribution.png")


def _plot_group_medians(
    summary: pd.DataFrame,
    group_column: str,
    figures_dir: Path,
    filename: str,
    title: str,
    label_column: str | None = None,
) -> str | None:
    if summary.empty:
        LOGGER.warning("Skipping %s: no groups meet the minimum count", title)
        return None

    fig, ax = plt.subplots(figsize=(11, max(5, 0.38 * len(summary))))
    labels = label_column or group_column
    sns.barplot(
        data=summary,
        x="median_price_usd",
        y=labels,
        color="#2878B5",
        ax=ax,
    )
    ax.xaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set(title=title, xlabel="Median sale price (USD)", ylabel="")
    return _save_figure(fig, figures_dir, filename)


def _plot_scatter(
    frame: pd.DataFrame,
    feature: str,
    figures_dir: Path,
    filename: str,
    title: str,
) -> str | None:
    data = frame.dropna(subset=[feature, TARGET_COLUMN]).copy()
    if data.empty:
        LOGGER.warning("Skipping %s: no rows have both fields", title)
        return None
    if len(data) > MAX_SCATTER_POINTS:
        data = data.sample(MAX_SCATTER_POINTS, random_state=42)
    data[feature] = data[feature].astype(float)
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(float)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=data,
        x=feature,
        y=TARGET_COLUMN,
        alpha=0.3,
        s=18,
        linewidth=0,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set(title=f"{title} (log sale-price axis)", xlabel=feature.replace("_", " ").title(), ylabel="Sale price (USD)")
    return _save_figure(fig, figures_dir, filename)


def _plot_property_type(
    frame: pd.DataFrame, figures_dir: Path
) -> tuple[str | None, pd.DataFrame]:
    counts = frame["property_use_code"].value_counts()
    common_codes = counts.loc[counts.ge(30)].index
    data = frame.loc[frame["property_use_code"].isin(common_codes)].copy()
    if data.empty:
        LOGGER.warning("Skipping property-type plot: no code has 30 or more sales")
        return None, pd.DataFrame()

    data["property_type"] = data["property_use_code"].map(PROPERTY_USE_LABELS)
    order = (
        data.groupby("property_type", observed=True)[TARGET_COLUMN]
        .median()
        .sort_values()
        .index
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.boxplot(
        data=data,
        x="property_type",
        y=TARGET_COLUMN,
        order=order,
        showfliers=False,
        color="#75B7B2",
        ax=ax,
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_currency))
    ax.tick_params(axis="x", rotation=25)
    ax.set(
        title="Sale prices by property type (boxplot fliers hidden for readability)",
        xlabel="Florida DOR land-use classification",
        ylabel="Sale price (USD; log scale)",
    )
    figure = _save_figure(fig, figures_dir, "price_by_property_type.png")

    type_summary = (
        data.groupby(["property_use_code", "property_type"], observed=True)[
            TARGET_COLUMN
        ]
        .agg(sale_count="size", median_price_usd="median")
        .reset_index()
    )
    return figure, type_summary


def _plot_price_per_sqft(
    frame: pd.DataFrame, figures_dir: Path
) -> tuple[str | None, pd.DataFrame]:
    data = frame.dropna(subset=["living_area_sqft"]).copy()
    data = data.loc[data["living_area_sqft"].gt(0)]
    if data.empty:
        LOGGER.warning("Skipping price-per-square-foot plot: no valid living area")
        return None, pd.DataFrame()

    data["analysis_price_per_sqft"] = (
        data[TARGET_COLUMN] / data["living_area_sqft"]
    )
    summary = (
        data.groupby("property_use_code", observed=True)[
            "analysis_price_per_sqft"
        ]
        .agg(sale_count="size", median_price_per_sqft_usd="median")
        .reset_index()
    )
    summary = summary.loc[summary["sale_count"].ge(30)].sort_values(
        "median_price_per_sqft_usd"
    )
    summary["property_type"] = summary["property_use_code"].map(
        PROPERTY_USE_LABELS
    )
    if summary.empty:
        LOGGER.warning("Skipping price-per-square-foot plot: no common property types")
        return None, summary

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=summary,
        x="median_price_per_sqft_usd",
        y="property_type",
        color="#E07A5F",
        ax=ax,
    )
    ax.xaxis.set_major_formatter(FuncFormatter(_currency))
    ax.set(
        title="Median price per square foot by property type",
        xlabel="Median sale price per living square foot (USD)",
        ylabel="",
    )
    filename = _save_figure(
        fig, figures_dir, "price_per_sqft_by_property_type.png"
    )
    return filename, summary


def _plot_correlations(frame: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    columns = [
        TARGET_COLUMN,
        "living_area_sqft",
        "lot_area_sqft",
        "year_built",
        "effective_year_built",
    ]
    correlations = frame[columns].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Spearman correlations (numeric property features)")
    _save_figure(fig, figures_dir, "spearman_correlation.png")
    return correlations


def run_eda(
    input_path: Path,
    figures_dir: Path,
    tables_dir: Path,
    summary_path: Path,
) -> dict[str, Any]:
    """Create figures and summaries from the temporally eligible sample only."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Processed input not found: {input_path}")
    raw = pd.read_csv(
        input_path,
        dtype={
            "county_code": "string",
            "property_use_code": "string",
            "city": "string",
            "zip_code": "string",
        },
    )
    frame = prepare_eda_data(raw)
    figures_dir = Path(figures_dir)
    tables_dir = Path(tables_dir)
    summary_path = Path(summary_path)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    generated_figures = [_plot_price_distribution(frame, figures_dir)]

    city_summary = aggregate_group_medians(
        frame, "city", minimum_count=50, top_n=12
    )
    zip_summary = aggregate_group_medians(
        frame, "zip_code", minimum_count=50, top_n=15
    )
    city_summary.to_csv(tables_dir / "median_price_by_city.csv", index=False)
    zip_summary.to_csv(tables_dir / "median_price_by_zip.csv", index=False)
    for result in (
        _plot_group_medians(
            city_summary,
            "city",
            figures_dir,
            "price_by_city.png",
            "Median sale price by city (top cities by sale count)",
        ),
        _plot_group_medians(
            zip_summary,
            "zip_code",
            figures_dir,
            "price_by_zip.png",
            "Median sale price by ZIP code (top ZIPs by sale count)",
        ),
    ):
        if result:
            generated_figures.append(result)

    property_figure, property_summary = _plot_property_type(frame, figures_dir)
    if property_figure:
        generated_figures.append(property_figure)
    property_summary.to_csv(
        tables_dir / "median_price_by_property_type.csv", index=False
    )

    sqft_figure, price_per_sqft_summary = _plot_price_per_sqft(
        frame, figures_dir
    )
    if sqft_figure:
        generated_figures.append(sqft_figure)
    price_per_sqft_summary.to_csv(
        tables_dir / "median_price_per_sqft_by_property_type.csv", index=False
    )

    for feature, filename, title in (
        (
            "living_area_sqft",
            "price_vs_living_area.png",
            "Sale price versus living area",
        ),
        ("lot_area_sqft", "price_vs_lot_area.png", "Sale price versus lot area"),
        ("year_built", "price_vs_year_built.png", "Sale price versus year built"),
    ):
        result = _plot_scatter(frame, feature, figures_dir, filename, title)
        if result:
            generated_figures.append(result)

    correlations = _plot_correlations(frame, figures_dir)
    generated_figures.append("spearman_correlation.png")
    correlations.to_csv(tables_dir / "spearman_correlations.csv")

    living_area = frame["living_area_sqft"].dropna()
    lot_area = frame["lot_area_sqft"].dropna()
    price_per_sqft = price_per_sqft_summary.get(
        "median_price_per_sqft_usd", pd.Series(dtype=float)
    )
    year_values = frame["sale_year"].dropna()
    summary: dict[str, Any] = {
        "processed_input_rows": int(len(raw)),
        "temporally_eligible_rows_analyzed": int(len(frame)),
        "sale_year_range": [
            int(year_values.min()),
            int(year_values.max()),
        ],
        "median_sale_price_usd": float(frame[TARGET_COLUMN].median()),
        "sale_price_percentiles_usd": {
            str(percentile): float(frame[TARGET_COLUMN].quantile(percentile))
            for percentile in (0.25, 0.5, 0.75, 0.95)
        },
        "median_living_area_sqft": (
            float(living_area.median()) if not living_area.empty else None
        ),
        "median_lot_area_sqft": (
            float(lot_area.median()) if not lot_area.empty else None
        ),
        "median_price_per_sqft_usd_by_property_type": {
            str(code): float(value)
            for code, value in zip(
                price_per_sqft_summary.get(
                    "property_use_code", pd.Series(dtype="string")
                ),
                price_per_sqft,
            )
        },
        "preprocessing_flagged_price_outliers_in_analyzed_rows": int(
            frame["price_outlier_flag"].sum()
        ),
        "city_count": int(frame["city"].nunique(dropna=True)),
        "zip_code_count": int(frame["zip_code"].nunique(dropna=True)),
        "state_comparison": "Not available: this sample contains Florida only.",
        "geographic_map": "Not available: the source has no latitude/longitude.",
        "unsupported_features": [
            "bedrooms",
            "bathrooms",
            "individual bedroom area",
            "garage availability",
            "number of floors",
            "property dimensions",
            "latitude/longitude",
            "property condition (only an improvement-quality code is present)",
        ],
        "figures": generated_figures,
        "tables": [
            "median_price_by_city.csv",
            "median_price_by_zip.csv",
            "median_price_by_property_type.csv",
            "median_price_per_sqft_by_property_type.csv",
            "spearman_correlations.csv",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "EDA completed for %s temporally eligible rows; saved %s figures",
        len(frame),
        len(generated_figures),
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = run_eda(
        args.input,
        args.figures_dir,
        args.tables_dir,
        args.summary,
    )
    LOGGER.info(
        "Price median: $%s; sale years: %s-%s",
        f"{summary['median_sale_price_usd']:,.0f}",
        *summary["sale_year_range"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
