"""Validate supported property inputs and call the saved price pipeline."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import ENGINEERED_MODEL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phase6_best_model.joblib"
DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "florida_miami_dade_feature_engineered_2026.csv"
)
MODEL_SALE_YEAR = 2026
SUPPORTED_STATE = "FL"
SUPPORTED_COUNTY_CODE = "23"
SUPPORTED_COUNTY_NAME = "Miami-Dade"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the persisted sklearn preprocessing-and-XGBoost pipeline."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved prediction model not found: {model_path}")
    return joblib.load(model_path)


def load_reference_data(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the eligible source records used for supported locations and charts."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Feature-engineered data not found: {data_path}")
    frame = pd.read_csv(
        data_path,
        dtype={
            "state": "string",
            "county_code": "string",
            "city": "string",
            "zip_code": "string",
            "property_use_code": "string",
            "improvement_quality_code": "string",
        },
    )
    required = {
        "state",
        "county_code",
        "city",
        "zip_code",
        "property_use_code",
        "improvement_quality_code",
        "living_area_sqft",
        "lot_area_sqft",
        "year_built",
        "sale_year",
        "price_usd",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dashboard dataset is missing columns: {', '.join(missing)}")
    frame = frame.loc[frame["state"].eq(SUPPORTED_STATE)].copy()
    frame = frame.loc[frame["county_code"].eq(SUPPORTED_COUNTY_CODE)].copy()
    if frame.empty:
        raise ValueError("No supported Miami-Dade records are present in the dataset")
    return frame.reset_index(drop=True)


def available_cities(reference_data: pd.DataFrame) -> list[str]:
    """List cities present in the verified Miami-Dade reference sample."""
    return sorted(
        reference_data["city"].dropna().astype(str).str.strip().unique().tolist()
    )


def available_zip_codes(reference_data: pd.DataFrame, city: str) -> list[str]:
    """Return observed ZIP codes for one observed city."""
    city_rows = reference_data.loc[
        reference_data["city"].astype("string").str.strip().eq(city)
    ]
    return sorted(
        city_rows["zip_code"]
        .dropna()
        .astype(str)
        .loc[lambda values: values.str.fullmatch(r"\d{5}")]
        .unique()
        .tolist()
    )


def available_property_codes(reference_data: pd.DataFrame) -> list[str]:
    """List observed Florida DOR property-use codes without relabeling them."""
    return sorted(
        reference_data["property_use_code"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def available_improvement_quality_codes(reference_data: pd.DataFrame) -> list[str]:
    """List observed improvement-quality codes, not physical-condition labels."""
    return sorted(
        reference_data["improvement_quality_code"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def _positive_number(value: Any, label: str, allow_missing: bool = False) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_missing:
            return float("nan")
        raise ValueError(f"{label} is required")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return number


def build_prediction_features(
    reference_data: pd.DataFrame,
    *,
    state: str,
    county: str,
    city: str,
    zip_code: str | None,
    living_area_sqft: Any,
    lot_area_sqft: Any,
    year_built: Any,
    property_use_code: str,
    improvement_quality_code: str,
) -> pd.DataFrame:
    """Validate an input against observed coverage and build exact model features."""
    if state != SUPPORTED_STATE:
        raise ValueError("Predictions are currently supported only in Florida (FL)")
    if county.strip().casefold() not in {
        SUPPORTED_COUNTY_NAME.casefold(),
        "miami-dade county",
        SUPPORTED_COUNTY_CODE,
    }:
        raise ValueError("Predictions are currently supported only in Miami-Dade County")
    if city not in available_cities(reference_data):
        raise ValueError(f"City is outside the supported sample: {city}")

    normalized_zip: str | float
    if zip_code is None or not str(zip_code).strip():
        normalized_zip = float("nan")
    else:
        normalized_zip = str(zip_code).strip()
        if not re.fullmatch(r"\d{5}", normalized_zip):
            raise ValueError("ZIP code must contain exactly five digits")
        observed_pair = reference_data.loc[
            reference_data["city"].astype("string").str.strip().eq(city)
            & reference_data["zip_code"].astype("string").eq(normalized_zip)
        ]
        if observed_pair.empty:
            raise ValueError(
                f"ZIP code {normalized_zip} is not recorded for {city} in this sample"
            )

    living_area = _positive_number(living_area_sqft, "Living area")
    lot_area = _positive_number(
        lot_area_sqft,
        "Lot area",
        allow_missing=True,
    )
    try:
        built_year_value = float(year_built)
    except (TypeError, ValueError) as error:
        raise ValueError("Year built must be a whole number") from error
    if not math.isfinite(built_year_value) or not built_year_value.is_integer():
        raise ValueError("Year built must be a whole number")
    built_year = int(built_year_value)
    if built_year < 1600 or built_year > MODEL_SALE_YEAR:
        raise ValueError(
            f"Year built must be between 1600 and {MODEL_SALE_YEAR} for this dataset"
        )

    if property_use_code not in available_property_codes(reference_data):
        raise ValueError("Property-use code is not supported by the trained model")
    if improvement_quality_code not in available_improvement_quality_codes(
        reference_data
    ):
        raise ValueError(
            "Improvement-quality code is not supported by the trained model"
        )

    ratio = lot_area / living_area if math.isfinite(lot_area) else float("nan")
    values: Mapping[str, Any] = {
        "living_area_sqft": living_area,
        "lot_area_sqft": lot_area,
        "house_age_at_sale": MODEL_SALE_YEAR - built_year,
        "lot_to_living_area_ratio": ratio,
        "state": SUPPORTED_STATE,
        "city": city,
        "zip_code": normalized_zip,
        "property_use_code": property_use_code,
        "improvement_quality_code": improvement_quality_code,
    }
    features = pd.DataFrame(
        [{column: values[column] for column in ENGINEERED_MODEL_FEATURES}],
        columns=ENGINEERED_MODEL_FEATURES,
    )
    for column in (
        "state",
        "city",
        "zip_code",
        "property_use_code",
        "improvement_quality_code",
    ):
        features[column] = features[column].astype(object)
    return features


def predict_price(model: Any, features: pd.DataFrame) -> float:
    """Return a finite positive USD prediction from the saved model pipeline."""
    if tuple(features.columns) != ENGINEERED_MODEL_FEATURES:
        raise ValueError("Prediction input columns do not match the trained feature schema")
    predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if len(predictions) != 1 or not np.isfinite(predictions[0]):
        raise ValueError("The trained model did not return a finite price estimate")
    if predictions[0] <= 0:
        raise ValueError(
            "The trained model returned a non-positive estimate for these inputs"
        )
    return float(predictions[0])

