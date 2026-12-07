"""Compare engineered models on the existing geographic holdout split."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, TargetEncoder
from xgboost import XGBRegressor

from src.kaggle_data import (
    DEFAULT_PROCESSED,
    LOCATION_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET,
)
from src.kaggle_train import (
    DEFAULT_MODEL as DEFAULT_BASELINE_MODEL,
    FEATURES,
    RANDOM_SEED,
    _feature_importance_rows as baseline_feature_importance_rows,
    geographic_group_labels,
    geographic_train_validation_test_indices,
    load_training_frame,
    regression_metrics,
    sample_by_state,
)

DEFAULT_RAW_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "kaggle_usa_real_estate_dataset_v25.zip"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "kaggle_improved_model.joblib"
DEFAULT_COMPARISON = PROJECT_ROOT / "reports" / "improved_model_comparison.csv"
DEFAULT_EVALUATION = PROJECT_ROOT / "reports" / "improved_evaluation_report.json"
DEFAULT_STATE_PERFORMANCE = PROJECT_ROOT / "reports" / "state_performance.csv"
DEFAULT_PRICE_RANGE_PERFORMANCE = PROJECT_ROOT / "reports" / "price_range_performance.csv"
DEFAULT_IMPORTANCE = PROJECT_ROOT / "reports" / "feature_importance.csv"
DEFAULT_AUDIT = PROJECT_ROOT / "reports" / "improved_data_quality_audit.json"
DEFAULT_PREDICTIONS = PROJECT_ROOT / "reports" / "improved_test_predictions.csv"
LOGGER = logging.getLogger(__name__)

DERIVED_NUMERIC_FEATURES = (
    "living_area_per_bedroom_sqft",
    "living_area_per_bathroom_sqft",
    "lot_to_living_area_ratio",
    "bathrooms_per_bedroom",
)
ENGINEERED_NUMERIC_FEATURES = (*NUMERIC_FEATURES, *DERIVED_NUMERIC_FEATURES)
MAX_RESIDENTIAL_LIVING_AREA_SQFT = 50_000
MIN_SUBGROUP_ROWS = 25
MAX_CPU_WORKERS = 8


class ResidentialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive stable property ratios while treating extreme living areas as missing."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> ResidentialFeatureEngineer:
        del y
        missing = sorted(set(FEATURES) - set(X.columns))
        if missing:
            raise ValueError(f"Model inputs are missing columns: {', '.join(missing)}")
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = sorted(set(FEATURES) - set(X.columns))
        if missing:
            raise ValueError(f"Model inputs are missing columns: {', '.join(missing)}")
        frame = X.loc[:, FEATURES].copy()
        for column in NUMERIC_FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[
            frame["living_area_sqft"] > MAX_RESIDENTIAL_LIVING_AREA_SQFT,
            "living_area_sqft",
        ] = np.nan
        bedrooms = frame["bedrooms"].where(frame["bedrooms"].gt(0))
        bathrooms = frame["bathrooms"].where(frame["bathrooms"].gt(0))
        living_area = frame["living_area_sqft"].where(frame["living_area_sqft"].gt(0))
        lot_area_sqft = frame["lot_area_acres"] * 43_560
        frame["living_area_per_bedroom_sqft"] = living_area / bedrooms
        frame["living_area_per_bathroom_sqft"] = living_area / bathrooms
        frame["lot_to_living_area_ratio"] = lot_area_sqft / living_area
        frame["bathrooms_per_bedroom"] = frame["bathrooms"] / bedrooms
        return frame.loc[:, [*ENGINEERED_NUMERIC_FEATURES, *LOCATION_FEATURES]]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        return np.asarray(
            [*ENGINEERED_NUMERIC_FEATURES, *LOCATION_FEATURES],
            dtype=object,
        )


def build_improved_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    np.log1p,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "target_encoder",
                TargetEncoder(
                    target_type="continuous",
                    cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(ENGINEERED_NUMERIC_FEATURES)),
            ("categorical", categorical, list(LOCATION_FEATURES)),
        ],
        remainder="drop",
    )


def build_pipeline(estimator: Any, *, log_target: bool) -> Any:
    pipeline = Pipeline(
        steps=[
            ("engineer", ResidentialFeatureEngineer()),
            ("preprocessor", build_improved_preprocessor()),
            ("regressor", estimator),
        ]
    )
    if not log_target:
        return pipeline
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def build_candidate_pipelines(random_state: int = RANDOM_SEED) -> dict[str, Any]:
    cpu_count = os.cpu_count() or 2
    workers = max(1, min(MAX_CPU_WORKERS, cpu_count - 1))
    candidates: dict[str, tuple[Any, bool]] = {}
    for log_target in (True, False):
        target_suffix = "log_target" if log_target else "original_target"
        candidates[f"ridge_{target_suffix}"] = (Ridge(alpha=10.0), log_target)
        candidates[f"random_forest_{target_suffix}"] = (
            RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=random_state,
                n_jobs=workers,
            ),
            log_target,
        )
        candidates[f"extra_trees_{target_suffix}"] = (
            ExtraTreesRegressor(
                n_estimators=100,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=random_state,
                n_jobs=workers,
            ),
            log_target,
        )
        candidates[f"hist_gradient_boosting_{target_suffix}"] = (
            HistGradientBoostingRegressor(
                loss="squared_error" if log_target else "absolute_error",
                learning_rate=0.08,
                max_iter=160,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=random_state,
                early_stopping=True,
            ),
            log_target,
        )
        candidates[f"xgboost_{target_suffix}"] = (
            XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=workers,
                tree_method="hist",
                reg_lambda=1.0,
            ),
            log_target,
        )
        candidates[f"catboost_{target_suffix}"] = (
            CatBoostRegressor(
                iterations=200,
                learning_rate=0.05,
                depth=6,
                loss_function="RMSE",
                random_seed=random_state,
                thread_count=workers,
                verbose=False,
                allow_writing_files=False,
            ),
            log_target,
        )
    candidates["xgboost_log_target_regularized"] = (
        XGBRegressor(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=workers,
            tree_method="hist",
            reg_alpha=0.1,
            reg_lambda=10.0,
        ),
        True,
    )
    return {
        name: build_pipeline(estimator, log_target=log_target)
        for name, (estimator, log_target) in candidates.items()
    }


def _feature_importance_rows(model_name: str, model: Any) -> list[dict[str, Any]]:
    if isinstance(model, TransformedTargetRegressor):
        pipeline = model.regressor_
        if "engineer" not in pipeline.named_steps:
            return baseline_feature_importance_rows(model_name, model)
    else:
        pipeline = model
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    if hasattr(regressor, "feature_importances_"):
        values = np.asarray(regressor.feature_importances_, dtype=float)
        importance_type = "model_feature_importance"
    elif hasattr(regressor, "coef_"):
        values = np.abs(np.asarray(regressor.coef_, dtype=float).reshape(-1))
        importance_type = "absolute_linear_coefficient"
    else:
        return []
    if len(names) != len(values):
        raise ValueError("Feature importance does not match the transformed feature schema")
    return [
        {
            "model": model_name,
            "feature": str(name),
            "importance": float(value),
            "importance_type": importance_type,
        }
        for name, value in zip(names, values)
    ]


def _source_quality_audit(
    raw_archive: Path,
    cleaned: pd.DataFrame,
) -> dict[str, Any]:
    numeric_columns = ("price", "bed", "bath", "house_size", "acre_lot")
    numeric_values: dict[str, list[np.ndarray]] = {column: [] for column in numeric_columns}
    missing: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    source_rows = 0
    if not raw_archive.is_file():
        return {
            "raw_source_audit_available": False,
            "raw_archive": str(raw_archive),
            "reason": "The original archive is not present locally.",
        }

    with zipfile.ZipFile(raw_archive) as archive:
        csv_member = next(
            (name for name in archive.namelist() if name.lower().endswith(".csv")),
            None,
        )
        if csv_member is None:
            raise ValueError(f"No CSV file found inside {raw_archive}")
        with archive.open(csv_member) as source:
            for chunk in pd.read_csv(
                source,
                chunksize=100_000,
                low_memory=False,
                dtype={
                    "status": "string",
                    "city": "string",
                    "state": "string",
                    "zip_code": "string",
                    "street": "string",
                    "brokered_by": "string",
                    "prev_sold_date": "string",
                },
            ):
                source_rows += len(chunk)
                missing.update(chunk.isna().sum().to_dict())
                status_counts.update(
                    chunk["status"].fillna("<MISSING>").str.lower().str.strip().tolist()
                )
                for column in numeric_columns:
                    numeric_values[column].append(
                        pd.to_numeric(chunk[column], errors="coerce").to_numpy(
                            dtype=float,
                            na_value=np.nan,
                        )
                    )

    raw_numeric_summary: dict[str, Any] = {}
    for column, parts in numeric_values.items():
        values = np.concatenate(parts)
        values = values[np.isfinite(values)]
        raw_numeric_summary[column] = {
            "nonmissing_values": int(len(values)),
            "minimum": float(values.min()) if len(values) else None,
            "p99": float(np.quantile(values, 0.99)) if len(values) else None,
            "p999": float(np.quantile(values, 0.999)) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None,
        }
    raw_numeric_summary["bed"]["values_above_100"] = int(
        (np.concatenate(numeric_values["bed"]) > 100).sum()
    )
    raw_numeric_summary["bath"]["values_above_100"] = int(
        (np.concatenate(numeric_values["bath"]) > 100).sum()
    )
    raw_numeric_summary["house_size"]["values_above_50000_sqft"] = int(
        (np.concatenate(numeric_values["house_size"]) > 50_000).sum()
    )
    raw_numeric_summary["house_size"]["values_above_100000_sqft"] = int(
        (np.concatenate(numeric_values["house_size"]) > 100_000).sum()
    )
    raw_numeric_summary["acre_lot"]["values_above_1000_acres"] = int(
        (np.concatenate(numeric_values["acre_lot"]) > 1_000).sum()
    )
    raw_numeric_summary["acre_lot"]["values_above_10000_acres"] = int(
        (np.concatenate(numeric_values["acre_lot"]) > 10_000).sum()
    )
    raw_numeric_summary["price"]["values_above_10m_usd"] = int(
        (np.concatenate(numeric_values["price"]) > 10_000_000).sum()
    )
    state_counts = (
        cleaned.groupby("state", observed=True)
        .size()
        .sort_values(ascending=False)
        .rename("records")
        .reset_index()
        .to_dict(orient="records")
    )
    duplicate_count = 0
    data_summary_path = PROJECT_ROOT / "reports" / "kaggle_data_summary.json"
    if data_summary_path.is_file():
        data_summary = json.loads(data_summary_path.read_text(encoding="utf-8"))
        duplicate_count = int(data_summary.get("source_duplicate_rows_removed_by_hash", 0))
    return {
        "raw_source_audit_available": True,
        "raw_archive": str(raw_archive),
        "source_rows": int(source_rows),
        "status_counts": dict(status_counts),
        "missing_values_by_source_column": dict(missing),
        "numeric_extremes": raw_numeric_summary,
        "exact_duplicate_source_rows": duplicate_count,
        "duplicate_detection_method": (
            "64-bit row hashes across source columns as recorded in the existing data audit."
        ),
        "property_duplicate_assessment": (
            "No documented unique parcel/listing identifier is available. The numeric "
            "street field is not treated as a reliable property key; exact duplicate "
            "source rows are the only defensible duplicate count."
        ),
        "state_sample_sizes_in_cleaned_data": state_counts,
        "geographic_fields_absent": ["county", "latitude", "longitude"],
        "property_fields_absent": ["property_type", "year_built"],
        "cleaned_feature_missing_counts": {
            column: int(cleaned[column].isna().sum())
            for column in [*FEATURES, TARGET]
        },
        "price_outliers": {
            "threshold_usd": 1_072_000,
            "rows_above_threshold_retained": int(cleaned[TARGET].gt(1_072_000).sum()),
            "upper_extreme_policy": (
                "No positive price rows are excluded solely because their price is high."
            ),
        },
        "model_measurement_policy": {
            "bedrooms_and_bathrooms": (
                "Existing cleaning converts negative/unparseable values and counts above "
                "100 to missing without dropping the price record."
            ),
            "living_area_sqft": (
                f"Values above {MAX_RESIDENTIAL_LIVING_AREA_SQFT:,} sq ft are treated as "
                "missing by the new candidate pipeline; the source row and price remain."
            ),
            "lot_area_acres": (
                "Large lot values are retained and log-transformed; very large lots may "
                "be legitimate rural properties."
            ),
        },
    }


def _subgroup_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups: pd.Series,
    *,
    group_name: str,
    minimum_rows: int = MIN_SUBGROUP_ROWS,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    frame = pd.DataFrame(
        {
            group_name: groups.astype("string").fillna("Unknown").to_numpy(),
            "actual": y_true.to_numpy(dtype=float),
            "predicted": np.asarray(y_pred, dtype=float),
        }
    )
    for label, group in frame.groupby(group_name, observed=True, sort=True):
        if len(group) < minimum_rows:
            continue
        metrics = regression_metrics(group["actual"], group["predicted"])
        rows.append({group_name: str(label), "test_records": int(len(group)), **metrics})
    return pd.DataFrame(rows)


def run_improved_training(
    input_path: Path = DEFAULT_PROCESSED,
    raw_archive: Path = DEFAULT_RAW_ARCHIVE,
    model_path: Path = DEFAULT_MODEL,
    comparison_path: Path = DEFAULT_COMPARISON,
    evaluation_path: Path = DEFAULT_EVALUATION,
    state_performance_path: Path = DEFAULT_STATE_PERFORMANCE,
    price_range_path: Path = DEFAULT_PRICE_RANGE_PERFORMANCE,
    importance_path: Path = DEFAULT_IMPORTANCE,
    audit_path: Path = DEFAULT_AUDIT,
    predictions_path: Path = DEFAULT_PREDICTIONS,
    max_sample_rows: int = 100_000,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cleaned = load_training_frame(input_path)
    sample = sample_by_state(cleaned, max_rows=max_sample_rows, random_state=random_state)
    features = sample.loc[:, FEATURES].copy()
    target = sample[TARGET].astype(float)
    train_idx, validation_idx, test_idx = geographic_train_validation_test_indices(
        features,
        target,
        random_state=random_state,
    )
    X_train, y_train = features.iloc[train_idx], target.iloc[train_idx]
    X_validation, y_validation = features.iloc[validation_idx], target.iloc[validation_idx]
    X_test, y_test = features.iloc[test_idx], target.iloc[test_idx]

    if not DEFAULT_BASELINE_MODEL.is_file():
        raise FileNotFoundError(f"Existing baseline model not found: {DEFAULT_BASELINE_MODEL}")
    baseline_model = joblib.load(DEFAULT_BASELINE_MODEL)
    baseline_validation_pred = np.asarray(
        baseline_model.predict(X_validation),
        dtype=float,
    ).reshape(-1)
    baseline_test_pred = np.asarray(
        baseline_model.predict(X_test),
        dtype=float,
    ).reshape(-1)
    baseline_validation_metrics = regression_metrics(y_validation, baseline_validation_pred)
    baseline_test_metrics = regression_metrics(y_test, baseline_test_pred)
    baseline_row = {
        "model": "baseline_xgboost_log_target",
        "target_transform": "log1p",
        "feature_set": "existing_features",
        **{f"validation_{key}": value for key, value in baseline_validation_metrics.items()},
        **{f"test_{key}": value for key, value in baseline_test_metrics.items()},
    }
    comparison_rows = [baseline_row]
    fitted_models: dict[str, Any] = {"baseline_xgboost_log_target": baseline_model}
    validation_predictions: dict[str, np.ndarray] = {
        "baseline_xgboost_log_target": baseline_validation_pred
    }
    test_predictions: dict[str, np.ndarray] = {
        "baseline_xgboost_log_target": baseline_test_pred
    }

    for model_name, model in build_candidate_pipelines(random_state).items():
        LOGGER.info("Fitting %s on %s rows", model_name, len(X_train))
        model.fit(X_train, y_train)
        validation_pred = np.asarray(model.predict(X_validation), dtype=float).reshape(-1)
        test_pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        validation_metrics = regression_metrics(y_validation, validation_pred)
        test_metrics = regression_metrics(y_test, test_pred)
        comparison_rows.append(
            {
                "model": model_name,
                "target_transform": "log1p" if "log_target" in model_name else "original",
                "feature_set": "engineered",
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        fitted_models[model_name] = model
        validation_predictions[model_name] = validation_pred
        test_predictions[model_name] = test_pred
        LOGGER.info(
            "%s validation RMSE $%.0f; test RMSE $%.0f; test R2 %.3f",
            model_name,
            validation_metrics["rmse_usd"],
            test_metrics["rmse_usd"],
            test_metrics["r2"],
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "validation_rmse_usd",
        ascending=True,
        ignore_index=True,
    )
    best_candidate_row = comparison.loc[
        comparison["model"].ne("baseline_xgboost_log_target")
    ].sort_values("validation_rmse_usd", ascending=True).iloc[0]
    baseline_validation_rmse = baseline_validation_metrics["rmse_usd"]
    improvement_accepted = float(best_candidate_row["validation_rmse_usd"]) < baseline_validation_rmse
    production_model_name = (
        str(best_candidate_row["model"])
        if improvement_accepted
        else "baseline_xgboost_log_target"
    )
    production_model = fitted_models[production_model_name]
    production_validation_pred = validation_predictions[production_model_name]
    production_test_pred = test_predictions[production_model_name]
    production_test_metrics = regression_metrics(y_test, production_test_pred)
    production_validation_metrics = regression_metrics(y_validation, production_validation_pred)

    model_path = Path(model_path)
    if improvement_accepted:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(production_model, model_path)
        production_artifact = model_path
    else:
        production_artifact = DEFAULT_BASELINE_MODEL
    selected_importance = pd.DataFrame(
        _feature_importance_rows(production_model_name, production_model)
    )
    if not selected_importance.empty:
        selected_importance = selected_importance.sort_values(
            "importance",
            ascending=False,
            ignore_index=True,
        )

    state_performance = _subgroup_metrics(
        y_test,
        production_test_pred,
        X_test["state"],
        group_name="state",
    )
    price_bins = [0, 100_000, 250_000, 500_000, 1_000_000, float("inf")]
    price_labels = ["<$100k", "$100k-$250k", "$250k-$500k", "$500k-$1m", ">$1m"]
    price_groups = pd.cut(
        y_test,
        bins=price_bins,
        labels=price_labels,
        include_lowest=True,
        right=True,
    )
    price_range_performance = _subgroup_metrics(
        y_test,
        production_test_pred,
        pd.Series(price_groups, index=y_test.index),
        group_name="actual_price_range",
    )
    prediction_frame = pd.DataFrame(
        {
            "actual_price_usd": y_test.to_numpy(),
            "predicted_price_usd": production_test_pred,
            "residual_usd": y_test.to_numpy() - production_test_pred,
            "state": X_test["state"].astype(str).to_numpy(),
        }
    )
    audit = _source_quality_audit(Path(raw_archive), cleaned)

    for path in (
        comparison_path,
        evaluation_path,
        state_performance_path,
        price_range_path,
        importance_path,
        audit_path,
        predictions_path,
    ):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(comparison_path, index=False)
    state_performance.to_csv(state_performance_path, index=False)
    price_range_performance.to_csv(price_range_path, index=False)
    selected_importance.to_csv(importance_path, index=False)
    prediction_frame.to_csv(predictions_path, index=False)
    Path(audit_path).write_text(json.dumps(audit, indent=2), encoding="utf-8")

    baseline_improvement_pct = (
        100
        * (baseline_validation_rmse - production_validation_metrics["rmse_usd"])
        / baseline_validation_rmse
    )
    summary: dict[str, Any] = {
        "dataset": "Kaggle USA Real Estate Dataset, version 25",
        "source_url": "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset",
        "selection_rule": (
            "A new candidate is selected only when its grouped validation RMSE is lower "
            "than the existing saved baseline XGBoost on the same geographic split."
        ),
        "improvement_accepted": bool(improvement_accepted),
        "best_candidate_model": str(best_candidate_row["model"]),
        "production_model": production_model_name,
        "production_model_path": str(production_artifact.relative_to(PROJECT_ROOT)),
        "baseline_validation_metrics": baseline_validation_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "production_validation_metrics": production_validation_metrics,
        "production_test_metrics": production_test_metrics,
        "validation_rmse_improvement_percent": float(baseline_improvement_pct),
        "sample_rows": int(len(sample)),
        "training_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
        "test_rows": int(len(test_idx)),
        "train_group_count": int(geographic_group_labels(X_train).nunique()),
        "validation_group_count": int(geographic_group_labels(X_validation).nunique()),
        "test_group_count": int(geographic_group_labels(X_test).nunique()),
        "all_sampled_states_in_training": bool(
            set(X_train["state"].dropna()) == set(features["state"].dropna())
        ),
        "selection_uses_test_metrics": False,
        "minimum_subgroup_records": MIN_SUBGROUP_ROWS,
        "state_performance_groups_reported": int(len(state_performance)),
        "property_type_performance": {
            "available": False,
            "reason": "The observed dataset schema has no property_type field.",
        },
        "feature_engineering": {
            "derived_features": list(DERIVED_NUMERIC_FEATURES),
            "living_area_extreme_policy": (
                f"Values above {MAX_RESIDENTIAL_LIVING_AREA_SQFT:,} sq ft are imputed as "
                "missing in new candidates; records and target prices are retained."
            ),
            "categorical_encoding": (
                "Cross-fitted TargetEncoder; all preprocessing fits on each training fold."
            ),
            "target_variants": ["original", "log1p"],
        },
        "grouped_validation": (
            "Train, validation, and test are disjoint state+ZIP groups; state+city is used "
            "when ZIP is missing. All sampled states remain represented in training."
        ),
        "metrics": {
            "primary_selection_metric": "validation RMSE (USD)",
            "secondary_metrics": ["MAE (USD)", "R2", "RMSLE"],
            "test_metrics_are_independent": True,
        },
        "reports": {
            "model_comparison": str(Path(comparison_path).relative_to(PROJECT_ROOT)),
            "state_performance": str(Path(state_performance_path).relative_to(PROJECT_ROOT)),
            "price_range_performance": str(Path(price_range_path).relative_to(PROJECT_ROOT)),
            "feature_importance": str(Path(importance_path).relative_to(PROJECT_ROOT)),
            "data_quality_audit": str(Path(audit_path).relative_to(PROJECT_ROOT)),
            "test_predictions": str(Path(predictions_path).relative_to(PROJECT_ROOT)),
        },
        "limitations": [
            "Source prices labeled sold are not independently verified against closing or deed records.",
            "Geographic holdout measures generalization to unseen ZIP groups in represented jurisdictions.",
            "The schema lacks county, coordinates, year built, and property type.",
            "Extreme positive target prices are retained and can dominate USD RMSE and R2.",
            "No statistically calibrated prediction interval is provided.",
        ],
    }
    Path(evaluation_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Selected %s (new-model improvement accepted: %s); validation RMSE $%.0f, "
        "test RMSE $%.0f, test R2 %.3f",
        production_model_name,
        improvement_accepted,
        production_validation_metrics["rmse_usd"],
        production_test_metrics["rmse_usd"],
        production_test_metrics["r2"],
    )
    return comparison, selected_importance, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--raw-archive", type=Path, default=DEFAULT_RAW_ARCHIVE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--state-performance", type=Path, default=DEFAULT_STATE_PERFORMANCE)
    parser.add_argument("--price-range-performance", type=Path, default=DEFAULT_PRICE_RANGE_PERFORMANCE)
    parser.add_argument("--importance", type=Path, default=DEFAULT_IMPORTANCE)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--max-sample-rows", type=int, default=100_000)
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    comparison, _, summary = run_improved_training(
        input_path=args.input,
        raw_archive=args.raw_archive,
        model_path=args.model,
        comparison_path=args.comparison,
        evaluation_path=args.evaluation,
        state_performance_path=args.state_performance,
        price_range_path=args.price_range_performance,
        importance_path=args.importance,
        audit_path=args.audit,
        predictions_path=args.predictions,
        max_sample_rows=args.max_sample_rows,
        random_state=args.random_state,
    )
    print(comparison.to_string(index=False))
    print(
        f"\nSelected: {summary['production_model']} | "
        f"Validation RMSE ${summary['production_validation_metrics']['rmse_usd']:,.0f} | "
        f"Test MAE ${summary['production_test_metrics']['mae_usd']:,.0f} | "
        f"Test RMSE ${summary['production_test_metrics']['rmse_usd']:,.0f} | "
        f"Test R2 {summary['production_test_metrics']['r2']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.modules["src.kaggle_improve"] = sys.modules[__name__]
    ResidentialFeatureEngineer.__module__ = "src.kaggle_improve"
    raise SystemExit(main())
