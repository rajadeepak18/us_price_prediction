"""Download-independent cleaning and auditing for the Kaggle Realtor dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "kaggle_usa_real_estate_dataset_v25.zip"
DEFAULT_PROCESSED = PROJECT_ROOT / "data" / "processed" / "kaggle_usa_real_estate_sold_v25.csv"
DEFAULT_INVENTORY = PROJECT_ROOT / "data" / "processed" / "kaggle_usa_real_estate_locations_v25.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "kaggle_data_summary.json"
DEFAULT_MISSINGNESS = PROJECT_ROOT / "reports" / "kaggle_missingness.csv"
DATASET_URL = "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset"
DATASET_NAME = "USA Real Estate Dataset"
DATASET_VERSION = 25
CHUNK_SIZE = 100_000
TARGET = "price_usd"
NUMERIC_FEATURES = ("bedrooms", "bathrooms", "living_area_sqft", "lot_area_acres")
LOCATION_FEATURES = ("state", "city", "zip_code")
OUTPUT_COLUMNS = (*LOCATION_FEATURES, *NUMERIC_FEATURES, TARGET)
SOURCE_SCHEMA = (
    "brokered_by",
    "status",
    "price",
    "bed",
    "bath",
    "acre_lot",
    "street",
    "city",
    "state",
    "zip_code",
    "house_size",
    "prev_sold_date",
)
US_JURISDICTIONS = frozenset(
    {
        "ALABAMA", "ALASKA", "ARIZONA", "ARKANSAS", "CALIFORNIA", "COLORADO",
        "CONNECTICUT", "DELAWARE", "DISTRICT OF COLUMBIA", "FLORIDA", "GEORGIA",
        "HAWAII", "IDAHO", "ILLINOIS", "INDIANA", "IOWA", "KANSAS", "KENTUCKY",
        "LOUISIANA", "MAINE", "MARYLAND", "MASSACHUSETTS", "MICHIGAN",
        "MINNESOTA", "MISSISSIPPI", "MISSOURI", "MONTANA", "NEBRASKA", "NEVADA",
        "NEW HAMPSHIRE", "NEW JERSEY", "NEW MEXICO", "NEW YORK",
        "NORTH CAROLINA", "NORTH DAKOTA", "OHIO", "OKLAHOMA", "OREGON",
        "PENNSYLVANIA", "RHODE ISLAND", "SOUTH CAROLINA", "SOUTH DAKOTA",
        "TENNESSEE", "TEXAS", "UTAH", "VERMONT", "VIRGINIA", "WASHINGTON",
        "WEST VIRGINIA", "WISCONSIN", "WYOMING", "PUERTO RICO", "GUAM",
        "VIRGIN ISLANDS",
    }
)
LOGGER = logging.getLogger(__name__)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _normalize_zip(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    values = values.mask(values.eq(""))
    five_digits = values.str.fullmatch(r"\d{1,5}", na=False)
    normalized = values.where(~five_digits, values.str.zfill(5))
    return normalized.where(normalized.str.fullmatch(r"\d{5}", na=False))


def clean_kaggle_chunk(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep positive-price sold records and normalize only observed source fields."""
    required = {
        "status", "price", "bed", "bath", "acre_lot", "city", "state",
        "zip_code", "house_size",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Kaggle source data is missing columns: {', '.join(missing)}")

    status = frame["status"].astype("string").str.strip().str.lower()
    sold = status.eq("sold").fillna(False)
    price = _numeric(frame["price"])
    valid_price = price.notna() & np.isfinite(price) & price.gt(0)
    state = frame["state"].astype("string").str.strip().str.upper()
    valid_state = state.isin(US_JURISDICTIONS)
    keep = sold & valid_price & valid_state

    cleaned = pd.DataFrame(index=frame.index[keep])
    cleaned["state"] = state.loc[keep]
    cleaned["city"] = (
        frame.loc[keep, "city"].astype("string").str.strip().replace("", pd.NA)
    )
    cleaned["zip_code"] = _normalize_zip(frame.loc[keep, "zip_code"])
    invalid_property_values: dict[str, int] = {}
    for source, destination in (
        ("bed", "bedrooms"),
        ("bath", "bathrooms"),
        ("house_size", "living_area_sqft"),
        ("acre_lot", "lot_area_acres"),
    ):
        raw_values = frame.loc[keep, source]
        values = _numeric(raw_values)
        invalid_values = raw_values.notna() & values.isna()
        invalid_values |= values.lt(0)
        if destination in {"bedrooms", "bathrooms"}:
            invalid_values |= values.gt(100)
            values = values.mask(values.gt(100))
        invalid_property_values[destination] = int(invalid_values.sum())
        values = values.mask(values.lt(0))
        if destination in {"living_area_sqft", "lot_area_acres"}:
            values = values.mask(values.le(0))
        cleaned[destination] = values
    cleaned[TARGET] = price.loc[keep].astype("float64")
    cleaned = cleaned.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)

    audit = {
        "input_rows": int(len(frame)),
        "sold_rows": int(sold.sum()),
        "invalid_or_nonpositive_price_rows": int((sold & ~valid_price).sum()),
        "non_us_or_missing_state_sold_rows": int((sold & ~valid_state).sum()),
        "invalid_property_values": invalid_property_values,
        "output_rows": int(len(cleaned)),
    }
    return cleaned, audit


def _source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_source_summary(
    archive_path: Path,
    member_name: str,
    member_size: int,
    row_count: int,
    duplicate_count: int,
    clean_audit: dict[str, int],
    processed_path: Path,
    inventory_path: Path,
    report_path: Path,
    missingness_path: Path,
) -> dict[str, Any]:
    prices = pd.read_csv(processed_path, usecols=[TARGET])[TARGET]
    quantiles = prices.quantile([0.25, 0.5, 0.75, 0.9, 0.95])
    model_data = pd.read_csv(processed_path, usecols=list(OUTPUT_COLUMNS))
    inventory = pd.read_csv(
        inventory_path,
        dtype={"state": "string", "city": "string", "zip_code": "string"},
    )
    state_counts = (
        inventory.groupby("state", dropna=False)["record_count"]
        .sum()
        .sort_values(ascending=False)
    )
    outlier_spread = float(quantiles.loc[0.75] - quantiles.loc[0.25])
    outlier_upper = float(quantiles.loc[0.75] + 1.5 * outlier_spread)
    summary: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "kaggle_url": DATASET_URL,
        "owner": "ahmedshahriarsakib",
        "version": DATASET_VERSION,
        "upstream_source": "Realtor.com",
        "license": (
            "Kaggle lists 'Other (specified in description)'; the dataset description "
            "permits educational use and states rights remain with their respective "
            "owners. Do not redistribute the source data without permission."
        ),
        "archive": {
            "filename": archive_path.name,
            "compressed_bytes": archive_path.stat().st_size,
            "csv_member": member_name,
            "uncompressed_csv_bytes": member_size,
            "sha256": _source_hash(archive_path),
            "last_modified_local": datetime.fromtimestamp(
                archive_path.stat().st_mtime
            ).astimezone().isoformat(),
        },
        "source_column_count": len(SOURCE_SCHEMA),
        "source_schema": list(SOURCE_SCHEMA),
        "source_rows": row_count,
        "source_duplicate_rows_removed_by_hash": duplicate_count,
        "duplicate_detection_method": (
            "64-bit pandas row hashes across all source columns; theoretical hash "
            "collision risk is negligible but nonzero."
        ),
        "cleaning": {
            **clean_audit,
            "cleaned_rows": int(len(prices)),
            "mean_source_price_usd": float(prices.mean()),
            "target_definition": (
                "The source price field for rows labeled status='sold'; not independently "
                "verified against deed or closing records."
            ),
            "positive_price_quantiles_usd": {
                str(index): float(value) for index, value in quantiles.items()
            },
            "upper_1_5_iqr_price_flag_threshold_usd": outlier_upper,
            "price_outliers_above_threshold_retained": int(prices.gt(outlier_upper).sum()),
            "price_outlier_policy": (
                "High prices are flagged for analysis but retained; no upper price cap "
                "is used to discard potentially genuine expensive homes."
            ),
            "invalid_property_value_counts": clean_audit.get(
                "invalid_property_values", {}
            ),
            "room_count_policy": (
                "Unparseable or negative bedroom/bathroom values and counts above 100 "
                "are set to missing; property prices are retained."
            ),
        },
        "geographic_coverage": {
            "observed_jurisdictions_in_sold_training_data": int(len(state_counts)),
            "jurisdictions": [
                {"state": str(state), "records": int(count)}
                for state, count in state_counts.items()
            ],
            "unique_cities": int(inventory["city"].nunique(dropna=True)),
            "unique_valid_state_city_zip_combinations": int(len(inventory)),
            "county_available": False,
            "latitude_longitude_available": False,
            "year_built_available": False,
            "property_type_available": False,
        },
        "features": {
            "price_usd": "Source price for rows marked sold; target.",
            "bedrooms": "bed; optional source bedroom count, missing values retained for imputation.",
            "bathrooms": "bath; optional source bathroom count, missing values retained for imputation.",
            "living_area_sqft": "house_size; source living area in square feet.",
            "lot_area_acres": "acre_lot; source lot area in acres.",
            "state": "Normalized source state/jurisdiction label.",
            "city": "Source city name after trimming whitespace.",
            "zip_code": "Source ZIP normalized to five digits where possible.",
        },
        "excluded_source_fields": {
            "brokered_by": "Broker identifier; not a property attribute and not a model input.",
            "street": "Street-level address; excluded to reduce privacy risk and leakage.",
            "prev_sold_date": "Previous sale date; not the current listing/sold event and excluded.",
            "status": "Used to select sold rows; constant in the trained target scope.",
        },
        "limitations": [
            "The source mixes listing and sold statuses; this project uses sold-labeled rows only.",
            "The source price is not independently verified as a completed transaction price.",
            "No county, coordinates, year built, or property type columns are present.",
            "Sold-row coverage is smaller than the full archive and is absent for some states.",
            "The source may have sparse observations in some locations.",
        ],
        "processed_file": str(processed_path.relative_to(PROJECT_ROOT)),
        "location_inventory_file": str(inventory_path.relative_to(PROJECT_ROOT)),
        "missingness_report": str(missingness_path.relative_to(PROJECT_ROOT)),
    }

    missingness = pd.DataFrame(
        {
            "column": OUTPUT_COLUMNS,
            "missing_count": [int(model_data[column].isna().sum()) for column in OUTPUT_COLUMNS],
        }
    )
    missingness["missing_fraction"] = (
        missingness["missing_count"] / max(len(prices), 1)
    )
    missingness_path.parent.mkdir(parents=True, exist_ok=True)
    missingness.to_csv(missingness_path, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def prepare_kaggle_dataset(
    archive_path: Path = DEFAULT_ARCHIVE,
    processed_path: Path = DEFAULT_PROCESSED,
    inventory_path: Path = DEFAULT_INVENTORY,
    report_path: Path = DEFAULT_REPORT,
    missingness_path: Path = DEFAULT_MISSINGNESS,
    chunksize: int = CHUNK_SIZE,
) -> dict[str, Any]:
    """Stream, clean, de-duplicate, and summarize the original Kaggle ZIP."""
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Kaggle archive not found: {archive_path}")
    for path in (processed_path, inventory_path, report_path, missingness_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    totals = {
        "input_rows": 0,
        "sold_rows": 0,
        "invalid_or_nonpositive_price_rows": 0,
        "non_us_or_missing_state_sold_rows": 0,
        "output_rows": 0,
    }
    seen_hashes: set[int] = set()
    duplicate_count = 0
    raw_row_count = 0
    invalid_property_values: dict[str, int] = {}
    first_write = True
    with zipfile.ZipFile(archive_path) as archive:
        csv_members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".csv")
        ]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV member; found {len(csv_members)}"
            )
        member = csv_members[0]
        with archive.open(member) as stream:
            reader = pd.read_csv(
                stream,
                dtype="string",
                chunksize=chunksize,
                low_memory=False,
            )
            for chunk in reader:
                raw_row_count += len(chunk)
                hashes = pd.util.hash_pandas_object(
                    chunk, index=False, categorize=True
                ).to_numpy(dtype=np.uint64, copy=False)
                duplicate_mask = np.fromiter(
                    (int(value) in seen_hashes for value in hashes),
                    dtype=bool,
                    count=len(hashes),
                )
                duplicate_count += int(duplicate_mask.sum())
                unique_chunk = chunk.loc[~duplicate_mask]
                seen_hashes.update(
                    int(value) for value in hashes[~duplicate_mask]
                )
                cleaned, chunk_audit = clean_kaggle_chunk(unique_chunk)
                for key in totals:
                    totals[key] += chunk_audit[key]
                for feature, count in chunk_audit["invalid_property_values"].items():
                    invalid_property_values[feature] = (
                        invalid_property_values.get(feature, 0) + count
                    )
                cleaned.to_csv(
                    processed_path,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False,
                )
                first_write = False

    if first_write:
        pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(processed_path, index=False)
    processed = pd.read_csv(
        processed_path,
        dtype={"state": "string", "city": "string", "zip_code": "string"},
    )
    inventory = (
        processed.groupby(
            ["state", "city", "zip_code"],
            dropna=False,
            observed=True,
        )
        .size()
        .rename("record_count")
        .reset_index()
    )
    inventory.to_csv(inventory_path, index=False)
    totals["duplicate_rows_removed_by_hash"] = duplicate_count
    totals["invalid_property_values"] = invalid_property_values
    summary = _write_source_summary(
        archive_path,
        member.filename,
        member.file_size,
        raw_row_count,
        duplicate_count,
        totals,
        Path(processed_path),
        Path(inventory_path),
        Path(report_path),
        Path(missingness_path),
    )
    LOGGER.info(
        "Cleaned %s sold rows from %s source rows across %s jurisdictions",
        summary["cleaning"]["cleaned_rows"],
        summary["source_rows"],
        summary["geographic_coverage"]["observed_jurisdictions_in_sold_training_data"],
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--missingness", type=Path, default=DEFAULT_MISSINGNESS)
    parser.add_argument("--chunksize", type=int, default=CHUNK_SIZE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = prepare_kaggle_dataset(
        args.archive,
        args.processed,
        args.inventory,
        args.report,
        args.missingness,
        args.chunksize,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
