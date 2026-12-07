"""Compare baseline house-price regressors using ZIP-grouped validation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.feature_engineering import (
    ENGINEERED_MODEL_FEATURES,
    build_engineered_preprocessor,
)
from src.preprocess import TARGET_COLUMN, make_model_inputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "florida_miami_dade_feature_engineered_2026.csv"
)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "phase6_best_model.joblib"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "model_comparison"
DEFAULT_COMPARISON = DEFAULT_REPORT_DIR / "phase6_model_comparison.csv"
DEFAULT_IMPORTANCE = DEFAULT_REPORT_DIR / "phase6_feature_importance.csv"
DEFAULT_SUMMARY = DEFAULT_REPORT_DIR / "phase6_training_summary.json"

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MISSING_ZIP_GROUP = "__MISSING_ZIP__"

LOGGER = logging.getLogger(__name__)


def zip_group_labels(features: pd.DataFrame) -> pd.Series:
    """Return stable ZIP groups for leakage-resistant geographic splitting."""
    if "zip_code" not in features.columns:
        raise ValueError("ZIP-grouped validation requires a zip_code feature")
    return (
        features["zip_code"]
        .astype("string")
        .fillna(MISSING_ZIP_GROUP)
        .astype(str)
    )


def zip_group_holdout_indices(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows while keeping each ZIP code entirely in train or test."""
    if len(features) != len(target):
        raise ValueError("Features and target must contain the same number of rows")
    groups = zip_group_labels(features)
    if groups.nunique() < 2:
        raise ValueError("At least two ZIP groups are required for a holdout split")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_indices, test_indices = next(splitter.split(features, target, groups))
    return train_indices, test_indices


def regression_metrics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> dict[str, float]:
    """Calculate price-error metrics; clip negative predictions only for RMSLE."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must be aligned one-dimensional arrays")
    if len(actual) == 0:
        raise ValueError("Metrics cannot be calculated for an empty evaluation set")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must all be finite")
    if np.any(actual < 0):
        raise ValueError("RMSLE requires non-negative actual prices")

    rmsle_predictions = np.maximum(predicted, 0)
    rmsle = np.sqrt(
        np.mean(
            np.square(
                np.log1p(rmsle_predictions) - np.log1p(actual)
            )
        )
    )
    return {
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "rmse_usd": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "rmsle": float(rmsle),
    }


def build_model_pipelines(random_state: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Create comparable baseline estimators with identical train-only preprocessing."""
    estimators = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        ),
        "catboost": CatBoostRegressor(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=random_state,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_engineered_preprocessor(dense_output=True)),
                ("regressor", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def _feature_importance_rows(
    model_name: str,
    fitted_pipeline: Pipeline,
) -> list[dict[str, Any]]:
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    regressor = fitted_pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(regressor, "feature_importances_"):
        values = np.asarray(regressor.feature_importances_, dtype=float)
        importance_type = "model_feature_importance"
        directional_values: np.ndarray | None = None
    elif hasattr(regressor, "coef_"):
        directional_values = np.asarray(regressor.coef_, dtype=float).reshape(-1)
        values = np.abs(directional_values)
        importance_type = "absolute_linear_coefficient"
    else:
        raise TypeError(f"Model {model_name} does not expose feature importance")

    if len(values) != len(feature_names):
        raise ValueError(
            f"Feature importance count for {model_name} does not match transformed features"
        )
    return [
        {
            "model": model_name,
            "feature": str(feature_name),
            "importance": float(value),
            "importance_type": importance_type,
            "directional_coefficient": (
                float(directional_values[index])
                if directional_values is not None
                else None
            ),
        }
        for index, (feature_name, value) in enumerate(zip(feature_names, values))
    ]


def run_model_comparison(
    input_path: Path = DEFAULT_INPUT,
    model_path: Path = DEFAULT_MODEL,
    comparison_path: Path = DEFAULT_COMPARISON,
    importance_path: Path = DEFAULT_IMPORTANCE,
    summary_path: Path = DEFAULT_SUMMARY,
    random_state: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    cv_folds: int = CV_FOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train and evaluate baseline regressors, then persist reports and best pipeline."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature-engineered input not found: {input_path}")
    frame = pd.read_csv(
        input_path,
        dtype={
            "county_code": "string",
            "state": "string",
            "city": "string",
            "zip_code": "string",
            "property_use_code": "string",
            "improvement_quality_code": "string",
        },
    )
    features, target = make_model_inputs(
        frame,
        feature_columns=ENGINEERED_MODEL_FEATURES,
    )
    target = pd.to_numeric(target, errors="coerce")
    if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("Model target contains missing or non-finite prices")
    if target.le(0).any():
        raise ValueError("Model target must contain positive sale prices")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")

    groups = zip_group_labels(features)
    train_indices, test_indices = zip_group_holdout_indices(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
    X_train = features.iloc[train_indices]
    X_test = features.iloc[test_indices]
    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]
    groups_train = groups.iloc[train_indices]
    if groups_train.nunique() < cv_folds:
        raise ValueError(
            f"{cv_folds}-fold grouped CV requires at least {cv_folds} training ZIP groups"
        )

    cv = GroupKFold(n_splits=cv_folds)
    results: list[dict[str, Any]] = []
    importance_records: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name, pipeline in build_model_pipelines(random_state).items():
        fold_metrics: list[dict[str, float]] = []
        for fold_train, fold_validation in cv.split(
            X_train,
            y_train,
            groups_train,
        ):
            fold_model = clone(pipeline)
            fold_model.fit(X_train.iloc[fold_train], y_train.iloc[fold_train])
            predictions = fold_model.predict(X_train.iloc[fold_validation])
            fold_metrics.append(
                regression_metrics(
                    y_train.iloc[fold_validation],
                    predictions,
                )
            )

        pipeline.fit(X_train, y_train)
        test_metrics = regression_metrics(y_test, pipeline.predict(X_test))
        result: dict[str, Any] = {
            "model": model_name,
            "cv_folds": cv_folds,
            "cv_mae_mean_usd": float(
                np.mean([metrics["mae_usd"] for metrics in fold_metrics])
            ),
            "cv_mae_std_usd": float(
                np.std([metrics["mae_usd"] for metrics in fold_metrics], ddof=1)
            ),
            "cv_rmse_mean_usd": float(
                np.mean([metrics["rmse_usd"] for metrics in fold_metrics])
            ),
            "cv_rmse_std_usd": float(
                np.std([metrics["rmse_usd"] for metrics in fold_metrics], ddof=1)
            ),
            "cv_r2_mean": float(
                np.mean([metrics["r2"] for metrics in fold_metrics])
            ),
            "cv_rmsle_mean": float(
                np.mean([metrics["rmsle"] for metrics in fold_metrics])
            ),
            "test_rows": int(len(test_indices)),
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
        results.append(result)
        importance_records.extend(_feature_importance_rows(model_name, pipeline))
        fitted_models[model_name] = pipeline
        LOGGER.info(
            "%s: grouped CV RMSE $%.0f; held-out ZIP RMSE $%.0f; test R2 %.3f",
            model_name,
            result["cv_rmse_mean_usd"],
            result["test_rmse_usd"],
            result["test_r2"],
        )

    comparison = pd.DataFrame(results).sort_values(
        "cv_rmse_mean_usd",
        ascending=True,
        ignore_index=True,
    )
    best_model_name = str(comparison.loc[0, "model"])
    best_model = fitted_models[best_model_name]
    importance = pd.DataFrame(importance_records).sort_values(
        ["model", "importance"],
        ascending=[True, False],
        ignore_index=True,
    )

    model_path = Path(model_path)
    comparison_path = Path(comparison_path)
    importance_path = Path(importance_path)
    summary_path = Path(summary_path)
    for destination in (
        model_path,
        comparison_path,
        importance_path,
        summary_path,
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    comparison.to_csv(comparison_path, index=False)
    importance.to_csv(importance_path, index=False)

    summary: dict[str, Any] = {
        "input_file": input_path.name,
        "rows_used": int(len(features)),
        "model_features": list(ENGINEERED_MODEL_FEATURES),
        "target": TARGET_COLUMN,
        "random_seed": random_state,
        "validation": {
            "holdout": "GroupShuffleSplit by ZIP code",
            "holdout_fraction": test_size,
            "training_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "training_zip_groups": int(groups_train.nunique()),
            "test_zip_groups": int(groups.iloc[test_indices].nunique()),
            "cross_validation": f"{cv_folds}-fold GroupKFold by ZIP code on training rows",
        },
        "selection_metric": "lowest mean grouped cross-validation RMSE",
        "best_model": best_model_name,
        "saved_model": str(model_path),
        "comparison_report": str(comparison_path),
        "feature_importance_report": str(importance_path),
        "limitations": [
            "Exploratory results from Miami-Dade County, Florida, only.",
            "All eligible records are from 2026; no historical or time-based validation is possible.",
            "ZIP grouping tests transfer to held-out ZIP codes but does not establish statewide or national generalization.",
            "No hyperparameter tuning was performed; this is a baseline comparison.",
            "Valid high-price sales and flagged price outliers were retained.",
            "RMSLE clips negative predictions to zero only for that metric; other metrics use raw predictions.",
            "ZIP-level feature importance is associative, not causal.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Saved best baseline (%s) and reports under %s",
        best_model_name,
        comparison_path.parent,
    )
    return comparison, importance, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--importance", type=Path, default=DEFAULT_IMPORTANCE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    comparison, _, summary = run_model_comparison(
        input_path=args.input,
        model_path=args.model,
        comparison_path=args.comparison,
        importance_path=args.importance,
        summary_path=args.summary,
        random_state=args.random_state,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
    )
    best = comparison.iloc[0]
    LOGGER.info(
        "Best baseline: %s (grouped CV RMSE $%.0f; held-out ZIP RMSE $%.0f)",
        summary["best_model"],
        best["cv_rmse_mean_usd"],
        best["test_rmse_usd"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
