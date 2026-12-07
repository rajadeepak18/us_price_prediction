"""Train comparable price models with ZIP-grouped validation on Kaggle records."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.kaggle_data import (
    DEFAULT_PROCESSED,
    LOCATION_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET,
)

DEFAULT_MODEL = PROJECT_ROOT / "models" / "kaggle_best_model.joblib"
DEFAULT_COMPARISON = PROJECT_ROOT / "reports" / "model_comparison" / "kaggle_model_comparison.csv"
DEFAULT_IMPORTANCE = PROJECT_ROOT / "reports" / "model_comparison" / "kaggle_feature_importance.csv"
DEFAULT_SUMMARY = PROJECT_ROOT / "reports" / "kaggle_evaluation_report.json"
DEFAULT_LOCATIONS = PROJECT_ROOT / "data" / "processed" / "kaggle_model_locations_v25.csv"
DEFAULT_PREDICTIONS = PROJECT_ROOT / "reports" / "kaggle_test_predictions.csv"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
FEATURES = (*NUMERIC_FEATURES, *LOCATION_FEATURES)
CATEGORICAL_FEATURES = LOCATION_FEATURES
RANDOM_SEED = 42
MAX_SAMPLE_ROWS = 100_000
LOGGER = logging.getLogger(__name__)


def load_training_frame(input_path: Path = DEFAULT_PROCESSED) -> pd.DataFrame:
    """Load cleaned model fields and reject invalid target or state rows."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned Kaggle data not found: {input_path}")
    frame = pd.read_csv(
        input_path,
        dtype={"state": "string", "city": "string", "zip_code": "string"},
    )
    required = {*FEATURES, TARGET}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cleaned data is missing columns: {', '.join(missing)}")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    valid_target = frame[TARGET].notna() & np.isfinite(frame[TARGET]) & frame[TARGET].gt(0)
    frame = frame.loc[valid_target & frame["state"].notna()].copy()
    if frame.empty:
        raise ValueError("No positive-price rows with a supported state are available")
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[~np.isfinite(frame[column]) | frame[column].lt(0), column] = np.nan
    for column in CATEGORICAL_FEATURES:
        normalized = frame[column].astype("string").str.strip()
        normalized = normalized.mask(normalized.eq(""))
        frame[column] = normalized.astype(object)
        frame.loc[normalized.isna(), column] = np.nan
    return frame.reset_index(drop=True)


def sample_by_state(
    frame: pd.DataFrame,
    max_rows: int = MAX_SAMPLE_ROWS,
    minimum_per_state: int = 100,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Take a deterministic approximately proportional sample while retaining sparse states."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if len(frame) <= max_rows:
        return frame.sample(frac=1, random_state=random_state).reset_index(drop=True)

    fraction = max_rows / len(frame)
    pieces: list[pd.DataFrame] = []
    for _, group in frame.groupby("state", observed=True, sort=True):
        desired = max(minimum_per_state, int(round(len(group) * fraction)))
        desired = min(len(group), desired)
        if desired < len(group):
            group = group.sample(n=desired, random_state=random_state)
        pieces.append(group)
    sampled = pd.concat(pieces, ignore_index=True)
    return sampled.sample(frac=1, random_state=random_state).reset_index(drop=True)


def geographic_group_labels(features: pd.DataFrame) -> pd.Series:
    """Group rows by state+ZIP; fall back to state+city where ZIP is unavailable."""
    if not {"state", "city", "zip_code"}.issubset(features.columns):
        raise ValueError("Geographic splitting requires state, city, and zip_code")
    state = features["state"].astype("string").fillna("__MISSING_STATE__")
    zip_code = features["zip_code"].astype("string").str.strip()
    city = features["city"].astype("string").str.strip()
    location = zip_code.where(zip_code.str.fullmatch(r"\d{5}", na=False), city)
    location = location.fillna("__MISSING_LOCATION__")
    return state.astype(str) + "::" + location.astype(str)


def geographic_train_validation_test_indices(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create disjoint ZIP-grouped splits while retaining all sampled states in train."""
    if len(features) != len(target):
        raise ValueError("Features and target must have the same number of rows")
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between zero and one")
    groups = geographic_group_labels(features)
    if groups.nunique() < 3:
        raise ValueError("At least three geographic groups are required")
    all_states = set(features["state"].dropna().astype(str))

    for attempt in range(500):
        seed = random_state + attempt
        outer = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed,
        )
        train_validation, test = next(outer.split(features, target, groups))
        relative_validation_size = validation_size / (1.0 - test_size)
        inner = GroupShuffleSplit(
            n_splits=1,
            test_size=relative_validation_size,
            random_state=seed + 10_000,
        )
        relative_train, relative_validation = next(
            inner.split(
                features.iloc[train_validation],
                target.iloc[train_validation],
                groups.iloc[train_validation],
            )
        )
        train = train_validation[relative_train]
        validation = train_validation[relative_validation]
        if set(features.iloc[train]["state"].dropna().astype(str)) == all_states:
            train_groups = set(groups.iloc[train])
            validation_groups = set(groups.iloc[validation])
            test_groups = set(groups.iloc[test])
            if train_groups.isdisjoint(validation_groups | test_groups) and validation_groups.isdisjoint(test_groups):
                return train, validation, test
    raise ValueError(
        "Could not create ZIP-disjoint splits retaining every sampled state in training"
    )


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Calculate regression metrics in USD; clip only the RMSLE prediction input."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must be aligned one-dimensional arrays")
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be nonempty and finite")
    if np.any(actual < 0):
        raise ValueError("RMSLE requires nonnegative target values")
    rmsle = np.sqrt(
        np.mean(
            np.square(
                np.log1p(np.maximum(predicted, 0)) - np.log1p(actual)
            )
        )
    )
    return {
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "rmse_usd": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "rmsle": float(rmsle),
    }


def build_preprocessor() -> ColumnTransformer:
    """Build train-fold-only, cross-fitted target encoding and numeric imputation."""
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
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_model_pipelines(random_state: int = RANDOM_SEED) -> dict[str, TransformedTargetRegressor]:
    """Create candidate regressors sharing the same leakage-safe input pipeline."""
    cpu_count = os.cpu_count() or 2
    estimators = {
        "linear_regression_ridge": Ridge(alpha=10.0),
        "decision_tree": DecisionTreeRegressor(
            min_samples_leaf=15,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=random_state,
            n_jobs=max(1, cpu_count - 1),
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=2,
            loss="huber",
            random_state=random_state,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=max(1, cpu_count - 1),
            tree_method="hist",
        ),
        "catboost": CatBoostRegressor(
            iterations=200,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=random_state,
            thread_count=max(1, cpu_count - 1),
            verbose=False,
            allow_writing_files=False,
        ),
    }
    return {
        name: TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("regressor", estimator),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
        for name, estimator in estimators.items()
    }


def _feature_importance_rows(
    model_name: str,
    fitted_model: TransformedTargetRegressor,
) -> list[dict[str, Any]]:
    pipeline = fitted_model.regressor_
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    if hasattr(regressor, "feature_importances_"):
        values = np.asarray(regressor.feature_importances_, dtype=float)
        kind = "model_feature_importance"
    elif hasattr(regressor, "coef_"):
        values = np.abs(np.asarray(regressor.coef_, dtype=float).reshape(-1))
        kind = "absolute_linear_coefficient"
    else:
        return []
    if len(names) != len(values):
        raise ValueError("Feature importance does not match the transformed feature schema")
    return [
        {
            "model": model_name,
            "feature": str(name),
            "importance": float(value),
            "importance_type": kind,
        }
        for name, value in zip(names, values)
    ]


def _save_evaluation_plots(predictions: pd.DataFrame, figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plotted = predictions
    if len(plotted) > 10_000:
        plotted = plotted.sample(10_000, random_state=RANDOM_SEED)
    names = []

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(plotted["actual_price_usd"], plotted["predicted_price_usd"], alpha=0.35, s=12)
    max_price = float(max(plotted["actual_price_usd"].max(), plotted["predicted_price_usd"].max()))
    ax.plot([0, max_price], [0, max_price], color="#d1495b", linestyle="--")
    ax.set(xscale="log", yscale="log", title="Actual versus predicted source price (test ZIPs)", xlabel="Actual price (USD)", ylabel="Predicted price (USD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "kaggle_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    names.append("kaggle_actual_vs_predicted.png")

    residuals = plotted["actual_price_usd"] - plotted["predicted_price_usd"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(plotted["predicted_price_usd"], residuals, alpha=0.35, s=12)
    ax.axhline(0, color="#d1495b", linestyle="--")
    ax.set(xscale="log", title="Residuals on unseen ZIP groups", xlabel="Predicted price (USD)", ylabel="Actual minus predicted (USD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "kaggle_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    names.append("kaggle_residuals.png")
    return names


def run_kaggle_training(
    input_path: Path = DEFAULT_PROCESSED,
    model_path: Path = DEFAULT_MODEL,
    comparison_path: Path = DEFAULT_COMPARISON,
    importance_path: Path = DEFAULT_IMPORTANCE,
    summary_path: Path = DEFAULT_SUMMARY,
    locations_path: Path = DEFAULT_LOCATIONS,
    predictions_path: Path = DEFAULT_PREDICTIONS,
    figures_dir: Path = DEFAULT_FIGURES,
    max_sample_rows: int = MAX_SAMPLE_ROWS,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare six regressors on a state-preserving sample and ZIP-disjoint splits."""
    frame = load_training_frame(input_path)
    sample = sample_by_state(frame, max_rows=max_sample_rows, random_state=random_state)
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

    result_rows: list[dict[str, Any]] = []
    fitted: dict[str, TransformedTargetRegressor] = {}
    validation_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    for model_name, model in build_model_pipelines(random_state).items():
        LOGGER.info("Fitting %s on %s rows", model_name, len(X_train))
        model.fit(X_train, y_train)
        validation_pred = np.asarray(model.predict(X_validation), dtype=float).reshape(-1)
        test_pred = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        validation_metrics = regression_metrics(y_validation, validation_pred)
        test_metrics = regression_metrics(y_test, test_pred)
        result_rows.append(
            {
                "model": model_name,
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
        fitted[model_name] = model
        validation_predictions[model_name] = validation_pred
        test_predictions[model_name] = test_pred
        LOGGER.info(
            "%s validation RMSE $%.0f; test ZIP RMSE $%.0f; test R2 %.3f",
            model_name,
            validation_metrics["rmse_usd"],
            test_metrics["rmse_usd"],
            test_metrics["r2"],
        )

    comparison = pd.DataFrame(result_rows).sort_values(
        "validation_rmse_usd", ascending=True, ignore_index=True
    )
    best_name = str(comparison.loc[0, "model"])
    best_model = fitted[best_name]
    importance = pd.DataFrame(_feature_importance_rows(best_name, best_model))
    if not importance.empty:
        importance = importance.sort_values("importance", ascending=False, ignore_index=True)

    best_test_predictions = test_predictions[best_name]
    prediction_frame = pd.DataFrame(
        {
            "actual_price_usd": y_test.to_numpy(),
            "predicted_price_usd": best_test_predictions,
            "residual_usd": y_test.to_numpy() - best_test_predictions,
            "state": X_test["state"].astype(str).to_numpy(),
            "zip_code": X_test["zip_code"].astype("string").fillna("").to_numpy(),
        }
    )
    model_path = Path(model_path)
    comparison_path = Path(comparison_path)
    importance_path = Path(importance_path)
    summary_path = Path(summary_path)
    locations_path = Path(locations_path)
    predictions_path = Path(predictions_path)
    for path in (
        model_path, comparison_path, importance_path, summary_path,
        locations_path, predictions_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    comparison.to_csv(comparison_path, index=False)
    importance.to_csv(importance_path, index=False)
    prediction_frame.to_csv(predictions_path, index=False)
    _save_evaluation_plots(prediction_frame, Path(figures_dir))

    train_reference = sample.iloc[train_idx]
    location_counts = (
        train_reference.groupby(
            ["state", "city", "zip_code"], dropna=False, observed=True
        )
        .size()
        .rename("training_records")
        .reset_index()
    )
    location_counts.to_csv(locations_path, index=False)
    test_metrics = regression_metrics(y_test, best_test_predictions)
    summary: dict[str, Any] = {
        "dataset": "Kaggle USA Real Estate Dataset, version 25",
        "source_url": "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset",
        "target": "price_usd for source rows with status='sold'; not deed-verified",
        "rows_available_for_training": int(len(frame)),
        "sample_rows": int(len(sample)),
        "sample_policy": (
            f"Deterministic proportional state-stratified sample targeting "
            f"{max_sample_rows:,} rows, with at least 100 records per represented "
            "jurisdiction when available; the minimum may cause a small overshoot."
        ),
        "states_in_source_sample": sorted(sample["state"].dropna().astype(str).unique().tolist()),
        "features": list(FEATURES),
        "excluded_features": [
            "brokered_by", "street", "prev_sold_date", "county", "year_built",
            "property_type", "latitude", "longitude",
        ],
        "validation": {
            "split": "Disjoint state+ZIP groups; missing ZIPs grouped by state+city",
            "training_rows": int(len(train_idx)),
            "validation_rows": int(len(validation_idx)),
            "test_rows": int(len(test_idx)),
            "training_zip_groups": int(geographic_group_labels(features.iloc[train_idx]).nunique()),
            "validation_zip_groups": int(geographic_group_labels(features.iloc[validation_idx]).nunique()),
            "test_zip_groups": int(geographic_group_labels(features.iloc[test_idx]).nunique()),
            "all_sampled_states_retained_in_training": True,
            "model_selection": "Lowest validation RMSE in USD; test metrics were not used for selection.",
            "categorical_encoding": (
                "Cross-fitted TargetEncoder inside each training pipeline; all imputers, "
                "encoders, and scalers fit only on training rows."
            ),
            "target_transform": "log1p during fitting, inverse-transformed for predictions and USD metrics.",
        },
        "model_comparison": comparison.to_dict(orient="records"),
        "best_model": best_name,
        "best_model_validation_metrics": {
            key.removeprefix("validation_"): float(comparison.loc[0, key])
            for key in comparison.columns
            if key.startswith("validation_")
        },
        "best_model_test_metrics": test_metrics,
        "saved_model": str(model_path),
        "comparison_report": str(comparison_path),
        "feature_importance_report": str(importance_path),
        "training_location_inventory": str(locations_path),
        "test_predictions": str(predictions_path),
        "evaluation_figures": [
            "kaggle_actual_vs_predicted.png",
            "kaggle_residuals.png",
        ],
        "limitations": [
            "Metrics are from a state-stratified sample of sold-labeled records, not all source rows.",
            "The source price is not independently verified as a completed sale amount.",
            "Geographic holdout tests unseen ZIP groups in represented jurisdictions only.",
            "State and ZIP support is sparse in some jurisdictions; no county or coordinates are available.",
            "No calibrated prediction interval is provided.",
            "This model is an educational estimate, not an appraisal or financial advice.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(
        "Selected %s by validation RMSE $%.0f; independent ZIP test RMSE $%.0f, R2 %.3f",
        best_name,
        float(comparison.loc[0, "validation_rmse_usd"]),
        test_metrics["rmse_usd"],
        test_metrics["r2"],
    )
    return comparison, importance, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--importance", type=Path, default=DEFAULT_IMPORTANCE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--max-sample-rows", type=int, default=MAX_SAMPLE_ROWS)
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    comparison, _, summary = run_kaggle_training(
        input_path=args.input,
        model_path=args.model,
        comparison_path=args.comparison,
        importance_path=args.importance,
        summary_path=args.summary,
        locations_path=args.locations,
        predictions_path=args.predictions,
        figures_dir=args.figures_dir,
        max_sample_rows=args.max_sample_rows,
        random_state=args.random_state,
    )
    print(comparison.to_string(index=False))
    print(
        f"\nSelected: {summary['best_model']} | "
        f"test MAE ${summary['best_model_test_metrics']['mae_usd']:,.0f} | "
        f"test RMSE ${summary['best_model_test_metrics']['rmse_usd']:,.0f} | "
        f"test R2 {summary['best_model_test_metrics']['r2']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
