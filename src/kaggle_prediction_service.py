"""Validated prediction interface for the saved Kaggle sold-record pipeline."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.kaggle_data import PROJECT_ROOT

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "kaggle_best_model.joblib"
DEFAULT_LOCATIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "kaggle_model_locations_v25.csv"
)
MODEL_FEATURES = (
    "bedrooms",
    "bathrooms",
    "living_area_sqft",
    "lot_area_acres",
    "state",
    "city",
    "zip_code",
)


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the persisted preprocessing-and-regression pipeline."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved Kaggle model not found: {model_path}")
    return joblib.load(model_path)


def load_location_inventory(
    locations_path: Path = DEFAULT_LOCATIONS_PATH,
) -> pd.DataFrame:
    """Load only locations represented in model training rows."""
    locations_path = Path(locations_path)
    if not locations_path.is_file():
        raise FileNotFoundError(
            f"Model location inventory not found: {locations_path}"
        )
    frame = pd.read_csv(
        locations_path,
        dtype={"state": "string", "city": "string", "zip_code": "string"},
    )
    required = {"state", "city", "zip_code", "training_records"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"Model location inventory is missing columns: {', '.join(missing)}"
        )
    if frame.empty:
        raise ValueError("Model location inventory contains no training locations")
    return frame


def available_states(locations: pd.DataFrame) -> list[str]:
    return sorted(locations["state"].dropna().astype(str).unique().tolist())


def available_cities(locations: pd.DataFrame, state: str) -> list[str]:
    rows = locations.loc[locations["state"].astype("string").eq(state)]
    return sorted(rows["city"].dropna().astype(str).unique().tolist())


def available_zip_codes(
    locations: pd.DataFrame, state: str, city: str | None = None
) -> list[str]:
    rows = locations.loc[locations["state"].astype("string").eq(state)]
    if city:
        rows = rows.loc[rows["city"].astype("string").eq(city)]
    return sorted(
        rows["zip_code"]
        .dropna()
        .astype(str)
        .loc[lambda values: values.str.fullmatch(r"\d{5}")]
        .unique()
        .tolist()
    )


def state_training_count(locations: pd.DataFrame, state: str) -> int:
    return int(
        pd.to_numeric(
            locations.loc[
                locations["state"].astype("string").eq(state), "training_records"
            ],
            errors="coerce",
        )
        .fillna(0)
        .sum()
    )


def _number(
    value: Any,
    label: str,
    *,
    required: bool,
    allow_zero: bool = False,
) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ValueError(f"{label} is required")
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if number < 0 or (required and number == 0 and not allow_zero):
        condition = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be {condition}")
    if number > 1_000_000:
        raise ValueError(f"{label} is outside the supported numeric range")
    return number


def build_prediction_features(
    locations: pd.DataFrame,
    *,
    state: str,
    city: str | None,
    zip_code: str | None,
    bedrooms: Any,
    bathrooms: Any,
    living_area_sqft: Any,
    lot_area_acres: Any = None,
) -> pd.DataFrame:
    """Validate training coverage and construct exactly the fitted model schema."""
    normalized_state = str(state).strip().upper()
    supported_states = set(available_states(locations))
    if normalized_state not in supported_states:
        raise ValueError(
            f"State or jurisdiction is outside model training coverage: {state}"
        )

    normalized_city: str | float
    if city is None or not str(city).strip():
        normalized_city = float("nan")
    else:
        city_matches = locations.loc[
            locations["state"].astype("string").eq(normalized_state)
            & locations["city"].astype("string").str.casefold().eq(
                str(city).strip().casefold()
            )
        ]
        if city_matches.empty:
            raise ValueError(
                f"City is outside model training coverage for {normalized_state}: {city}"
            )
        normalized_city = str(city_matches.iloc[0]["city"])

    normalized_zip: str | float
    if zip_code is None or not str(zip_code).strip():
        normalized_zip = float("nan")
    else:
        candidate = str(zip_code).strip()
        if not re.fullmatch(r"\d{5}", candidate):
            raise ValueError("ZIP code must contain exactly five digits")
        zip_matches = locations.loc[
            locations["state"].astype("string").eq(normalized_state)
            & locations["zip_code"].astype("string").eq(candidate)
        ]
        if city and not zip_matches["city"].astype("string").str.casefold().eq(
            str(city).strip().casefold()
        ).any():
            zip_matches = zip_matches.iloc[0:0]
        if zip_matches.empty:
            raise ValueError(
                f"ZIP code {candidate} is outside model training coverage for "
                f"{normalized_state}"
            )
        normalized_zip = candidate

    values = {
        "bedrooms": _number(bedrooms, "Bedrooms", required=False, allow_zero=True),
        "bathrooms": _number(bathrooms, "Bathrooms", required=False, allow_zero=True),
        "living_area_sqft": _number(
            living_area_sqft, "Living area", required=True
        ),
        "lot_area_acres": _number(
            lot_area_acres, "Lot area in acres", required=False, allow_zero=True
        ),
        "state": normalized_state,
        "city": normalized_city,
        "zip_code": normalized_zip,
    }
    features = pd.DataFrame(
        [{column: values[column] for column in MODEL_FEATURES}],
        columns=MODEL_FEATURES,
    )
    for column in ("state", "city", "zip_code"):
        features[column] = features[column].astype(object)
    return features


def predict_price(model: Any, features: pd.DataFrame) -> float:
    """Return one finite positive estimate from the saved model."""
    if tuple(features.columns) != MODEL_FEATURES:
        raise ValueError("Prediction input columns do not match the saved model schema")
    predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if len(predictions) != 1 or not np.isfinite(predictions[0]):
        raise ValueError("The saved model did not return one finite estimate")
    if predictions[0] <= 0:
        raise ValueError("The saved model returned a non-positive estimate")
    return float(predictions[0])
