"""Create model-safe engineered features from cleaned Florida DOR sale records."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.preprocess import (
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    build_feature_preprocessor,
    filter_temporally_eligible_sales,
    make_model_inputs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "processed" / "florida_miami_dade_sales_2026.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "florida_miami_dade_feature_engineered_2026.csv"
)
DEFAULT_SUMMARY = (
    PROJECT_ROOT / "reports" / "data_quality" / "feature_engineering_summary.json"
)

ENGINEERED_NUMERIC_FEATURES = (
    "living_area_sqft",
    "lot_area_sqft",
    "house_age_at_sale",
    "lot_to_living_area_ratio",
)
ENGINEERED_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
ENGINEERED_MODEL_FEATURES = (
    ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
)
REQUIRED_COLUMNS = (
    TARGET_COLUMN,
    "sale_year",
    "sale_month",
    "feature_assessment_year",
    "year_built",
    "living_area_sqft",
    "lot_area_sqft",
)

LOGGER = logging.getLogger(__name__)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(
            f"Processed sales frame is missing columns: {', '.join(missing)}"
        )


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add sale-time house age and land-to-living-area ratio to eligible records."""
    _require_columns(frame, REQUIRED_COLUMNS)
    eligible = filter_temporally_eligible_sales(frame).copy()
    if eligible.empty:
        raise ValueError("No temporally eligible rows are available for feature engineering")

    sale_year = pd.to_numeric(eligible["sale_year"], errors="coerce")
    year_built = pd.to_numeric(eligible["year_built"], errors="coerce")
    age = sale_year - year_built
    eligible["house_age_at_sale"] = age.where(age.ge(0)).astype("Int64")

    living_area = pd.to_numeric(eligible["living_area_sqft"], errors="coerce")
    lot_area = pd.to_numeric(eligible["lot_area_sqft"], errors="coerce")
    valid_areas = living_area.gt(0) & lot_area.gt(0)
    ratio = lot_area.div(living_area).where(valid_areas)
    eligible["lot_to_living_area_ratio"] = ratio.astype("Float64")

    return eligible.reset_index(drop=True)


def build_engineered_preprocessor(dense_output: bool = False):
    """Create train-only imputing, scaling, and encoding for engineered features."""
    return build_feature_preprocessor(
        numeric_features=ENGINEERED_NUMERIC_FEATURES,
        categorical_features=ENGINEERED_CATEGORICAL_FEATURES,
        dense_output=dense_output,
    )


def feature_engineering_summary(
    source_rows: int, engineered: pd.DataFrame
) -> dict[str, Any]:
    """Summarize derived feature coverage without including record-level values."""
    model_features, model_target = make_model_inputs(
        engineered, feature_columns=ENGINEERED_MODEL_FEATURES
    )
    ages = engineered["house_age_at_sale"].dropna()
    ratios = engineered["lot_to_living_area_ratio"].dropna()
    return {
        "input_rows": int(source_rows),
        "temporally_eligible_rows": int(len(engineered)),
        "model_input_rows": int(len(model_features)),
        "model_target_rows": int(len(model_target)),
        "house_age_missing_count": int(
            engineered["house_age_at_sale"].isna().sum()
        ),
        "lot_to_living_area_ratio_missing_count": int(
            engineered["lot_to_living_area_ratio"].isna().sum()
        ),
        "median_house_age_at_sale_years": (
            float(ages.median()) if not ages.empty else None
        ),
        "median_lot_to_living_area_ratio": (
            float(ratios.median()) if not ratios.empty else None
        ),
        "model_features": list(ENGINEERED_MODEL_FEATURES),
        "excluded_target_or_post_sale_columns": [
            TARGET_COLUMN,
            "sale_year",
            "sale_month",
            "sale_qualification_code",
            "price_outlier_flag",
            "price_per_sqft",
        ],
        "notes": [
            "House age is measured in whole years at the recorded sale year.",
            "Lot-to-living-area ratio is missing when either area is absent or non-positive.",
            "Price per square foot is target-derived and is not included as a model feature.",
            "Bedrooms, bathrooms, and per-bedroom ratios are unavailable in this source.",
            "City and ZIP remain categorical for encoding inside the training pipeline.",
        ],
    }


def run_feature_engineering(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Engineer model-ready columns and save a separate processed dataset."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Processed input not found: {input_path}")
    frame = pd.read_csv(
        input_path,
        dtype={
            "county_code": "string",
            "property_use_code": "string",
            "city": "string",
            "zip_code": "string",
            "improvement_quality_code": "string",
            "sale_qualification_code": "string",
        },
    )
    engineered = engineer_features(frame)
    summary = feature_engineering_summary(len(frame), engineered)

    output_path = Path(output_path)
    summary_path = Path(summary_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    engineered.to_csv(output_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Wrote %s feature-engineered rows to %s",
        len(engineered),
        output_path,
    )
    return engineered, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, summary = run_feature_engineering(
        args.input,
        args.output,
        args.summary,
    )
    LOGGER.info(
        "Model rows: %s; median house age: %s years",
        summary["model_input_rows"],
        summary["median_house_age_at_sale_years"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
