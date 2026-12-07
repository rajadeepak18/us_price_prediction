"""Prepare Florida DOR sale records for analysis and model development."""

from __future__ import annotations

import argparse
import json
import logging
import re
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "florida_2026F_sample"
DEFAULT_PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "florida_miami_dade_sales_2026.csv"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "data_quality"

NAL_FEATURE_COLUMNS = (
    "CO_NO",
    "PARCEL_ID",
    "ASMNT_YR",
    "TOT_LVG_AREA",
    "LND_SQFOOT",
    "ACT_YR_BLT",
    "EFF_YR_BLT",
    "IMP_QUAL",
    "PHY_CITY",
    "PHY_ZIPCD",
)
SDF_REQUIRED_COLUMNS = (
    "CO_NO",
    "PARCEL_ID",
    "DOR_UC",
    "SALE_PRC",
    "SALE_YR",
    "SALE_MO",
    "QUAL_CD",
    "VI_CD",
)
QUALIFIED_SALE_CODES = frozenset({"01", "02"})
RESIDENTIAL_USE_CODES = frozenset({"001", "002", "004", "005", "006", "007", "008"})

NUMERIC_FEATURES = (
    "living_area_sqft",
    "lot_area_sqft",
    "year_built",
    "effective_year_built",
)
CATEGORICAL_FEATURES = (
    "state",
    "city",
    "zip_code",
    "property_use_code",
    "improvement_quality_code",
)
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "price_usd"

LOGGER = logging.getLogger(__name__)


def _replace_nullable_missing_values(values: Any) -> np.ndarray:
    """Convert pandas nullable missing markers to NumPy NaN for sklearn imputers."""
    normalized = np.asarray(values, dtype=object)
    normalized[pd.isna(normalized)] = np.nan
    return normalized


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def read_zipped_csv(path: Path, usecols: Sequence[str] | None = None) -> pd.DataFrame:
    """Read the single CSV member of a DOR ZIP without extracting the raw archive."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input archive not found: {path}")

    with zipfile.ZipFile(path) as archive:
        csv_members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".csv")
        ]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {path.name}; found {len(csv_members)}"
            )
        with archive.open(csv_members[0]) as stream:
            return pd.read_csv(
                stream,
                dtype="string",
                keep_default_na=False,
                usecols=list(usecols) if usecols is not None else None,
                encoding="utf-8-sig",
                encoding_errors="replace",
            )


def _clean_text(values: pd.Series) -> pd.Series:
    result = values.astype("string").str.strip()
    return result.mask(result.eq(""))


def _normalise_code(values: pd.Series, width: int) -> pd.Series:
    codes = _clean_text(values)
    return codes.str.replace(r"\.0$", "", regex=True).str.zfill(width)


def _to_numeric(values: pd.Series) -> pd.Series:
    cleaned = (
        values.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
    )
    cleaned = cleaned.mask(cleaned.eq(""))
    return pd.to_numeric(cleaned, errors="coerce")


def validate_florida_geography(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize physical city and ZIP; ZIP validation checks five-digit format only."""
    result = frame.copy()
    result["city"] = _clean_text(result["city"])
    zip_codes = _clean_text(result["zip_code"])
    valid_zip = zip_codes.str.fullmatch(r"\d{5}", na=False)
    result["zip_code"] = zip_codes.where(valid_zip)
    result["state"] = "FL"
    return result


def missing_value_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and proportions without exposing record contents."""
    missing = frame.isna().sum()
    return pd.DataFrame(
        {
            "column": frame.columns,
            "missing_count": missing.to_numpy(),
            "missing_fraction": (missing / max(len(frame), 1)).to_numpy(),
            "dtype": [str(dtype) for dtype in frame.dtypes],
        }
    )


def flag_iqr_outliers(
    values: pd.Series, multiplier: float = 1.5
) -> tuple[pd.Series, float | None, float | None]:
    """Flag IQR outliers for review; do not remove legitimate high-value homes."""
    numeric = pd.to_numeric(values, errors="coerce")
    available = numeric.dropna()
    if available.empty:
        return pd.Series(False, index=values.index, dtype=bool), None, None

    lower_quartile = float(available.quantile(0.25))
    upper_quartile = float(available.quantile(0.75))
    spread = upper_quartile - lower_quartile
    lower_bound = lower_quartile - multiplier * spread
    upper_bound = upper_quartile + multiplier * spread
    flags = numeric.lt(lower_bound) | numeric.gt(upper_bound)
    return flags.fillna(False), lower_bound, upper_bound


def temporal_model_eligibility(frame: pd.DataFrame) -> pd.Series:
    """Identify sales occurring after the NAL's January 1 assessment snapshot."""
    required = ("sale_year", "sale_month", "feature_assessment_year")
    _require_columns(frame, required, "sales frame")
    sale_year = _to_numeric(frame["sale_year"])
    sale_month = _to_numeric(frame["sale_month"])
    assessment_year = _to_numeric(frame["feature_assessment_year"])
    # Sale dates are only month-resolution, so January cannot be ordered against Jan 1.
    eligible = sale_year.gt(assessment_year) | (
        sale_year.eq(assessment_year) & sale_month.gt(1)
    )
    return eligible.fillna(False)


def filter_temporally_eligible_sales(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only rows whose property snapshot predates the recorded sale month."""
    return frame.loc[temporal_model_eligibility(frame)].copy()


def make_model_inputs(
    frame: pd.DataFrame,
    feature_columns: Sequence[str] = MODEL_FEATURES,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select eligible rows and exclude targets, identifiers, and post-sale metadata."""
    required = (*feature_columns, TARGET_COLUMN)
    _require_columns(frame, required, "processed sales frame")
    eligible = filter_temporally_eligible_sales(frame)
    if eligible.empty:
        raise ValueError("No temporally eligible sale rows are available for modeling")
    return eligible.loc[:, list(feature_columns)].copy(), eligible[TARGET_COLUMN].copy()


def clean_sales_frames(
    nal_frame: pd.DataFrame,
    sdf_frame: pd.DataFrame,
    current_year: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, join, and clean sale/property rows while retaining an audit summary."""
    _require_columns(nal_frame, NAL_FEATURE_COLUMNS, "NAL frame")
    _require_columns(sdf_frame, SDF_REQUIRED_COLUMNS, "SDF frame")
    current_year = current_year or date.today().year
    audit: dict[str, Any] = {"sdf_input_rows": int(len(sdf_frame))}

    sales = sdf_frame.drop_duplicates().copy()
    audit["exact_duplicate_sdf_rows_removed"] = int(len(sdf_frame) - len(sales))

    sales["sale_price"] = _to_numeric(sales["SALE_PRC"])
    price_valid = sales["sale_price"].notna() & np.isfinite(sales["sale_price"])
    price_valid &= sales["sale_price"].gt(0)
    audit["invalid_or_nonpositive_price_rows_removed"] = int((~price_valid).sum())
    sales = sales.loc[price_valid].copy()

    sales["property_use_code"] = _normalise_code(sales["DOR_UC"], 3)
    residential = sales["property_use_code"].isin(RESIDENTIAL_USE_CODES)
    audit["rows_outside_supported_residential_codes_removed"] = int(
        (~residential).sum()
    )
    sales = sales.loc[residential].copy()

    sales["sale_qualification_code"] = _normalise_code(sales["QUAL_CD"], 2)
    qualified = sales["sale_qualification_code"].isin(QUALIFIED_SALE_CODES)
    audit["sales_outside_included_qualification_codes_removed"] = int(
        (~qualified).sum()
    )
    sales = sales.loc[qualified].copy()

    sales["vacant_improved_code"] = _clean_text(sales["VI_CD"]).str.upper()
    improved = sales["vacant_improved_code"].eq("I")
    audit["nonimproved_or_unknown_rows_removed"] = int((~improved).sum())
    sales = sales.loc[improved].copy()

    sale_year = _to_numeric(sales["SALE_YR"])
    sale_month = _to_numeric(sales["SALE_MO"])
    valid_date = sale_year.between(1900, current_year) & sale_month.between(1, 12)
    audit["invalid_sale_year_or_month_rows_removed"] = int((~valid_date).sum())
    sales = sales.loc[valid_date].copy()
    sales["sale_year"] = sale_year.loc[valid_date].astype("Int64")
    sales["sale_month"] = sale_month.loc[valid_date].astype("Int64")
    if sales.empty:
        raise ValueError("No sale rows remain after price, property, qualification, and date filters")

    nal = nal_frame.loc[:, NAL_FEATURE_COLUMNS].copy()
    nal["PARCEL_ID"] = _clean_text(nal["PARCEL_ID"])
    nal["county_code"] = _normalise_code(nal["CO_NO"], 2)
    nal = nal.drop(columns=["CO_NO"])
    missing_join_key = nal["PARCEL_ID"].isna() | nal["county_code"].isna()
    audit["nal_rows_missing_join_key_removed"] = int(missing_join_key.sum())
    nal = nal.loc[~missing_join_key].copy()
    nal_rows_before_deduplication = len(nal)
    nal = nal.drop_duplicates()
    audit["exact_duplicate_nal_feature_rows_removed"] = int(
        nal_rows_before_deduplication - len(nal)
    )
    conflicting_parcels = nal.duplicated(
        subset=["county_code", "PARCEL_ID"], keep=False
    )
    if conflicting_parcels.any():
        count = int(
            nal.loc[conflicting_parcels, ["county_code", "PARCEL_ID"]]
            .drop_duplicates()
            .shape[0]
        )
        raise ValueError(
            f"NAL contains conflicting feature rows for {count} county/parcel keys"
        )

    sales["PARCEL_ID"] = _clean_text(sales["PARCEL_ID"])
    sales["county_code"] = _normalise_code(sales["CO_NO"], 2)
    sales = sales.loc[
        :,
        [
            "PARCEL_ID",
            "county_code",
            "property_use_code",
            "sale_qualification_code",
            "vacant_improved_code",
            "sale_price",
            "sale_year",
            "sale_month",
        ],
    ]

    merged = sales.merge(
        nal,
        how="left",
        on=["county_code", "PARCEL_ID"],
        validate="many_to_one",
        indicator=True,
    )
    audit["sales_without_matching_nal_features"] = int(
        merged["_merge"].eq("left_only").sum()
    )
    merged = merged.drop(columns=["_merge", "PARCEL_ID"])

    merged = merged.rename(
        columns={
            "sale_price": TARGET_COLUMN,
            "ASMNT_YR": "feature_assessment_year",
            "TOT_LVG_AREA": "living_area_sqft",
            "LND_SQFOOT": "lot_area_sqft",
            "ACT_YR_BLT": "year_built",
            "EFF_YR_BLT": "effective_year_built",
            "IMP_QUAL": "improvement_quality_code",
            "PHY_CITY": "city",
            "PHY_ZIPCD": "zip_code",
        }
    )
    for column in NUMERIC_FEATURES:
        merged[column] = _to_numeric(merged[column])
        merged.loc[merged[column].le(0), column] = np.nan

    for column in ("year_built", "effective_year_built"):
        invalid_year = ~merged[column].between(1600, current_year)
        merged.loc[invalid_year, column] = np.nan

    merged["feature_assessment_year"] = _to_numeric(
        merged["feature_assessment_year"]
    ).astype("Int64")
    merged["improvement_quality_code"] = _clean_text(
        merged["improvement_quality_code"]
    )
    merged = validate_florida_geography(merged)

    merged["temporal_model_eligible"] = temporal_model_eligibility(merged)
    outliers, lower_bound, upper_bound = flag_iqr_outliers(merged[TARGET_COLUMN])
    merged["price_outlier_flag"] = outliers
    audit["price_iqr_outlier_count"] = int(outliers.sum())
    audit["price_iqr_lower_bound"] = lower_bound
    audit["price_iqr_upper_bound"] = upper_bound
    audit["output_rows"] = int(len(merged))
    audit["temporally_eligible_model_rows"] = int(
        merged["temporal_model_eligible"].sum()
    )
    audit["temporally_ineligible_rows"] = int(
        (~merged["temporal_model_eligible"]).sum()
    )

    output_columns = [
        "state",
        "county_code",
        "feature_assessment_year",
        "city",
        "zip_code",
        "property_use_code",
        "vacant_improved_code",
        "improvement_quality_code",
        "living_area_sqft",
        "lot_area_sqft",
        "year_built",
        "effective_year_built",
        "sale_year",
        "sale_month",
        "sale_qualification_code",
        TARGET_COLUMN,
        "price_outlier_flag",
        "temporal_model_eligible",
    ]
    return merged.loc[:, output_columns].reset_index(drop=True), audit


def build_feature_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    dense_output: bool = False,
) -> ColumnTransformer:
    """Build transforms to fit after splitting and temporally filtering training data."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "normalize_missing",
                FunctionTransformer(
                    _replace_nullable_missing_values,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense_output,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
    )


def preprocess_archives(
    nal_archive: Path,
    sdf_archive: Path,
    output_path: Path,
    missingness_path: Path,
    summary_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run preprocessing and write a PII-minimized dataset and quality reports."""
    nal_frame = read_zipped_csv(nal_archive, usecols=NAL_FEATURE_COLUMNS)
    sdf_frame = read_zipped_csv(sdf_archive)
    cleaned, audit = clean_sales_frames(nal_frame, sdf_frame)

    output_path = Path(output_path)
    missingness_path = Path(missingness_path)
    summary_path = Path(summary_path)
    for destination in (output_path, missingness_path, summary_path):
        destination.parent.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(output_path, index=False)
    missing_value_report(cleaned).to_csv(missingness_path, index=False)
    summary_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s cleaned sale rows to %s", len(cleaned), output_path)
    return cleaned, audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nal-zip",
        type=Path,
        default=DEFAULT_RAW_DIR / "Dade_23_Final_NAL_2026.zip",
    )
    parser.add_argument(
        "--sdf-zip",
        type=Path,
        default=DEFAULT_RAW_DIR / "Dade_23_Final_SDF_2026.zip",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument(
        "--missingness-report",
        type=Path,
        default=DEFAULT_REPORT_DIR / "florida_miami_dade_missingness.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_REPORT_DIR / "florida_miami_dade_preprocessing.json",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, audit = preprocess_archives(
        args.nal_zip,
        args.sdf_zip,
        args.output,
        args.missingness_report,
        args.summary,
    )
    LOGGER.info("Preprocessing audit: %s", json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
