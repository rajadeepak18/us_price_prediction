"""Fit and evaluate a validation-weighted ML/comparable-property estimator."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from src.kaggle_data import DEFAULT_PROCESSED, PROJECT_ROOT, TARGET
from src.kaggle_improve import (
    DEFAULT_COMPARISON as DEFAULT_CANDIDATE_COMPARISON,
    FEATURES,
    MIN_SUBGROUP_ROWS,
    RANDOM_SEED,
    _feature_importance_rows,
    build_candidate_pipelines,
)
from src.kaggle_prediction_service import (
    DEFAULT_MODEL_PATH as DEFAULT_BASELINE_MODEL,
)
from src.kaggle_train import (
    geographic_group_labels,
    geographic_train_validation_test_indices,
    load_training_frame,
    regression_metrics,
    sample_by_state,
)
from src.kaggle_hybrid_prediction_service import (
    DEFAULT_HYBRID_ARTIFACT_PATH,
    MIN_COMPARABLES,
    ComparablePropertyEstimator,
    HybridPredictionService,
)

DEFAULT_PREVIOUSLY_SELECTED_MODEL = PROJECT_ROOT / "models" / "kaggle_improved_model.joblib"
DEFAULT_EVALUATION = PROJECT_ROOT / "reports" / "hybrid_evaluation_report.json"
DEFAULT_MODEL_COMPARISON = PROJECT_ROOT / "reports" / "hybrid_ml_model_comparison.csv"
DEFAULT_STATE_PERFORMANCE = PROJECT_ROOT / "reports" / "hybrid_state_performance.csv"
DEFAULT_PRICE_RANGE_PERFORMANCE = PROJECT_ROOT / "reports" / "hybrid_price_range_performance.csv"
DEFAULT_FEATURE_IMPORTANCE = PROJECT_ROOT / "reports" / "hybrid_feature_importance.csv"
DEFAULT_VALIDATION_PREDICTIONS = PROJECT_ROOT / "reports" / "hybrid_validation_predictions.csv"
DEFAULT_TEST_PREDICTIONS = PROJECT_ROOT / "reports" / "hybrid_test_predictions.csv"
DEFAULT_MAX_SAMPLE_ROWS = 100_000
WEIGHT_GRID = tuple(round(value, 2) for value in np.linspace(0, 1, 21))
LOGGER = logging.getLogger(__name__)

MODEL_FAMILIES = (
    "xgboost",
    "catboost",
    "random_forest",
    "hist_gradient_boosting",
    "extra_trees",
)


def metrics_with_percentage_error(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    if (
        actual_array.ndim != 1
        or predicted_array.ndim != 1
        or len(actual_array) != len(predicted_array)
        or not len(actual_array)
        or not np.isfinite(actual_array).all()
        or not np.isfinite(predicted_array).all()
        or np.any(actual_array <= 0)
    ):
        raise ValueError("Metrics require aligned, finite predictions and positive prices")
    values = regression_metrics(actual_array, predicted_array)
    values["median_absolute_percentage_error_pct"] = float(
        np.median(np.abs(actual_array - predicted_array) / actual_array) * 100
    )
    return values


def _estimate_comparables(
    estimator: ComparablePropertyEstimator,
    features: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        estimator.estimate(features.iloc[[index]].loc[:, FEATURES])
        for index in range(len(features))
    ]
    return pd.DataFrame(rows, index=features.index)


def _blend_predictions(
    model_predictions: Sequence[float],
    comparable_predictions: Sequence[float | None],
    model_weight: float,
) -> np.ndarray:
    model_values = np.asarray(model_predictions, dtype=float)
    comparable_values = pd.to_numeric(
        pd.Series(comparable_predictions),
        errors="coerce",
    ).to_numpy(dtype=float)
    if len(model_values) != len(comparable_values):
        raise ValueError("Model and comparable predictions must be aligned")
    has_comparable = np.isfinite(comparable_values) & (comparable_values > 0)
    blended = model_values.copy()
    blended[has_comparable] = (
        model_weight * model_values[has_comparable]
        + (1 - model_weight) * comparable_values[has_comparable]
    )
    return blended


def _residual_band(
    actual: Sequence[float],
    predicted: Sequence[float],
    *,
    minimum_rows: int = MIN_SUBGROUP_ROWS,
) -> dict[str, Any]:
    residuals = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < minimum_rows:
        raise ValueError(
            f"At least {minimum_rows} validation residuals are required for calibration"
        )
    return {
        "residual_p10_usd": float(np.quantile(residuals, 0.10)),
        "residual_p90_usd": float(np.quantile(residuals, 0.90)),
        "validation_records": int(len(residuals)),
    }


def _prediction_bounds(
    predictions: Sequence[float],
    has_comparables: Sequence[bool],
    bands: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.asarray(predictions, dtype=float)
    comparable_mask = np.asarray(has_comparables, dtype=bool)
    if len(predicted) != len(comparable_mask):
        raise ValueError("Prediction and comparable masks must be aligned")
    lower = np.empty(len(predicted), dtype=float)
    upper = np.empty(len(predicted), dtype=float)
    for mask, key in (
        (comparable_mask, "with_comparables"),
        (~comparable_mask, "model_only"),
    ):
        band = bands.get(key) or bands["overall"]
        lower[mask] = np.maximum(1.0, predicted[mask] + band["residual_p10_usd"])
        upper[mask] = np.maximum(
            predicted[mask],
            predicted[mask] + band["residual_p90_usd"],
        )
    return lower, upper


def _group_performance(
    actual: pd.Series,
    predicted: np.ndarray,
    groups: pd.Series,
    *,
    name: str,
    comparable_counts: Sequence[int],
    minimum_rows: int = MIN_SUBGROUP_ROWS,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            name: groups.astype("string").fillna("Unknown").to_numpy(),
            "actual": actual.to_numpy(dtype=float),
            "predicted": np.asarray(predicted, dtype=float),
            "comparable_count": np.asarray(comparable_counts, dtype=int),
        }
    )
    rows: list[dict[str, Any]] = []
    for label, group in frame.groupby(name, sort=True, observed=True):
        if len(group) < minimum_rows:
            continue
        metrics = metrics_with_percentage_error(group["actual"], group["predicted"])
        rows.append(
            {
                name: str(label),
                "test_records": int(len(group)),
                "test_records_with_comparables": int(group["comparable_count"].gt(0).sum()),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def _candidate_model_rows(comparison_path: Path) -> pd.DataFrame:
    if not comparison_path.is_file():
        raise FileNotFoundError(
            f"Existing validation comparison is missing: {comparison_path}"
        )
    comparison = pd.read_csv(comparison_path)
    if not {"model", "validation_rmse_usd"}.issubset(comparison.columns):
        raise ValueError("Existing comparison lacks model selection metrics")
    selected = comparison.loc[
        comparison["model"].map(
            lambda value: any(str(value).startswith(family) for family in MODEL_FAMILIES)
        )
    ].copy()
    if selected.empty:
        raise ValueError("No requested model families were found in the prior comparison")
    selected["model_family"] = selected["model"].str.replace(
        r"_(log_target|original_target)$", "", regex=True
    )
    selected["target_transform"] = np.where(
        selected["model"].str.endswith("_log_target"),
        "log1p",
        "original",
    )
    selected["selected_for_hybrid"] = False
    return selected.sort_values("validation_rmse_usd", ignore_index=True)


def run_hybrid_training(
    *,
    input_path: Path = DEFAULT_PROCESSED,
    candidate_comparison_path: Path = DEFAULT_CANDIDATE_COMPARISON,
    previously_selected_model_path: Path = DEFAULT_PREVIOUSLY_SELECTED_MODEL,
    baseline_model_path: Path = DEFAULT_BASELINE_MODEL,
    artifact_path: Path = DEFAULT_HYBRID_ARTIFACT_PATH,
    evaluation_path: Path = DEFAULT_EVALUATION,
    model_comparison_path: Path = DEFAULT_MODEL_COMPARISON,
    state_performance_path: Path = DEFAULT_STATE_PERFORMANCE,
    price_range_path: Path = DEFAULT_PRICE_RANGE_PERFORMANCE,
    importance_path: Path = DEFAULT_FEATURE_IMPORTANCE,
    validation_predictions_path: Path = DEFAULT_VALIDATION_PREDICTIONS,
    test_predictions_path: Path = DEFAULT_TEST_PREDICTIONS,
    max_sample_rows: int = DEFAULT_MAX_SAMPLE_ROWS,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Choose ML from prior validation, tune blend on validation, evaluate test once."""
    candidate_comparison = _candidate_model_rows(Path(candidate_comparison_path))
    best_candidate = candidate_comparison.iloc[0]
    selected_model_name = str(best_candidate["model"])
    if not previously_selected_model_path.is_file():
        raise FileNotFoundError(
            f"Previously selected model not found: {previously_selected_model_path}"
        )
    if not baseline_model_path.is_file():
        raise FileNotFoundError(f"Baseline model not found: {baseline_model_path}")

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

    if selected_model_name == "extra_trees_original_target":
        model = joblib.load(previously_selected_model_path)
    else:
        model = build_candidate_pipelines(random_state)[selected_model_name]
        model.fit(X_train, y_train)
    model_validation_predictions = np.asarray(
        model.predict(X_validation),
        dtype=float,
    ).reshape(-1)
    model_test_predictions = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
    model_validation_metrics = metrics_with_percentage_error(
        y_validation,
        model_validation_predictions,
    )
    recorded_validation_rmse = float(best_candidate["validation_rmse_usd"])
    if not np.isclose(
        model_validation_metrics["rmse_usd"],
        recorded_validation_rmse,
        rtol=0.01,
    ):
        raise ValueError(
            "Selected model does not reproduce the saved validation score on the fixed split"
        )

    training_reference = sample.iloc[train_idx].loc[:, [*FEATURES, TARGET]].copy()
    comparable_estimator = ComparablePropertyEstimator(training_reference)
    LOGGER.info("Finding training-only validation comparables for %s rows", len(X_validation))
    validation_comparables = _estimate_comparables(comparable_estimator, X_validation)
    validation_comparable_prices = validation_comparables["price_usd"].to_numpy(dtype=float)
    validation_has_comparables = (
        np.isfinite(validation_comparable_prices)
        & (validation_comparable_prices > 0)
    )
    if not validation_has_comparables.any():
        raise ValueError(
            "No validation records have enough comparable training properties to tune a blend"
        )

    weight_scores: list[dict[str, Any]] = []
    for model_weight in WEIGHT_GRID:
        predictions = _blend_predictions(
            model_validation_predictions,
            validation_comparable_prices,
            model_weight,
        )
        metrics = metrics_with_percentage_error(y_validation, predictions)
        weight_scores.append(
            {
                "model_weight": float(model_weight),
                "comparable_weight": float(1 - model_weight),
                **{f"validation_{key}": value for key, value in metrics.items()},
            }
        )
    weight_scores.sort(
        key=lambda row: (
            row["validation_mae_usd"],
            -row["model_weight"],
        )
    )
    selected_weight = float(weight_scores[0]["model_weight"])
    validation_hybrid_predictions = _blend_predictions(
        model_validation_predictions,
        validation_comparable_prices,
        selected_weight,
    )
    validation_hybrid_metrics = metrics_with_percentage_error(
        y_validation,
        validation_hybrid_predictions,
    )

    validation_residuals = y_validation.to_numpy() - validation_hybrid_predictions
    overall_band = _residual_band(y_validation, validation_hybrid_predictions)
    with_comparable_mask = validation_has_comparables
    without_comparable_mask = ~validation_has_comparables
    residual_bands = {
        "overall": overall_band,
        "with_comparables": (
            _residual_band(
                y_validation.to_numpy()[with_comparable_mask],
                validation_hybrid_predictions[with_comparable_mask],
            )
            if int(with_comparable_mask.sum()) >= MIN_SUBGROUP_ROWS
            else overall_band
        ),
        "model_only": (
            _residual_band(
                y_validation.to_numpy()[without_comparable_mask],
                validation_hybrid_predictions[without_comparable_mask],
            )
            if int(without_comparable_mask.sum()) >= MIN_SUBGROUP_ROWS
            else overall_band
        ),
    }
    validation_lower, validation_upper = _prediction_bounds(
        validation_hybrid_predictions,
        validation_has_comparables,
        residual_bands,
    )

    artifact = {
        "model": model,
        "reference_data": training_reference,
        "model_name": selected_model_name.replace("_", " ").title(),
        "model_weight": selected_weight,
        "residual_bands": residual_bands,
        "minimum_comparables": MIN_COMPARABLES,
        "range_coverage": 0.8,
        "model_selection_metric": "validation RMSE (USD)",
        "blend_selection_metric": "validation MAE (USD)",
        "training_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
        "test_rows": int(len(test_idx)),
    }
    service = HybridPredictionService(artifact)
    LOGGER.info("Finding training-only test comparables for %s rows", len(X_test))
    test_comparables = _estimate_comparables(comparable_estimator, X_test)
    test_comparable_prices = test_comparables["price_usd"].to_numpy(dtype=float)
    test_has_comparables = np.isfinite(test_comparable_prices) & (test_comparable_prices > 0)
    test_hybrid_predictions = _blend_predictions(
        model_test_predictions,
        test_comparable_prices,
        selected_weight,
    )
    test_lower, test_upper = _prediction_bounds(
        test_hybrid_predictions,
        test_has_comparables,
        residual_bands,
    )
    validation_interval_evaluation = {
        "records": int(len(y_validation)),
        "empirical_coverage_pct": float(
            (
                (y_validation.to_numpy() >= validation_lower)
                & (y_validation.to_numpy() <= validation_upper)
            ).mean()
            * 100
        ),
        "mean_width_usd": float(np.mean(validation_upper - validation_lower)),
    }
    test_interval_evaluation = {
        "records": int(len(y_test)),
        "empirical_coverage_pct": float(
            (
                (y_test.to_numpy() >= test_lower)
                & (y_test.to_numpy() <= test_upper)
            ).mean()
            * 100
        ),
        "mean_width_usd": float(np.mean(test_upper - test_lower)),
    }

    baseline = joblib.load(baseline_model_path)
    baseline_validation_predictions = np.asarray(
        baseline.predict(X_validation), dtype=float
    ).reshape(-1)
    baseline_test_predictions = np.asarray(baseline.predict(X_test), dtype=float).reshape(-1)
    previous_model = joblib.load(previously_selected_model_path)
    previous_test_predictions = np.asarray(
        previous_model.predict(X_test), dtype=float
    ).reshape(-1)

    test_metrics = {
        "baseline_xgboost": metrics_with_percentage_error(
            y_test, baseline_test_predictions
        ),
        "previous_extra_trees": metrics_with_percentage_error(
            y_test, previous_test_predictions
        ),
        "selected_machine_learning": metrics_with_percentage_error(
            y_test, model_test_predictions
        ),
        "hybrid": metrics_with_percentage_error(y_test, test_hybrid_predictions),
        "comparable_only": (
            metrics_with_percentage_error(
                y_test.to_numpy()[test_has_comparables],
                test_comparable_prices[test_has_comparables],
            )
            if test_has_comparables.any()
            else None
        ),
    }
    validation_metrics = {
        "baseline_xgboost": metrics_with_percentage_error(
            y_validation, baseline_validation_predictions
        ),
        "selected_machine_learning": model_validation_metrics,
        "hybrid": validation_hybrid_metrics,
        "comparable_only": metrics_with_percentage_error(
            y_validation.to_numpy()[validation_has_comparables],
            validation_comparable_prices[validation_has_comparables],
        ),
    }

    test_state_performance = _group_performance(
        y_test,
        test_hybrid_predictions,
        X_test["state"],
        name="state",
        comparable_counts=test_comparables["comparable_count"].to_numpy(),
    )
    price_range = pd.cut(
        y_test,
        bins=[0, 100_000, 250_000, 500_000, 1_000_000, float("inf")],
        labels=["<$100k", "$100k-$250k", "$250k-$500k", "$500k-$1m", ">$1m"],
        include_lowest=True,
    )
    test_price_performance = _group_performance(
        y_test,
        test_hybrid_predictions,
        pd.Series(price_range, index=y_test.index),
        name="actual_price_range",
        comparable_counts=test_comparables["comparable_count"].to_numpy(),
    )
    validation_prediction_frame = pd.DataFrame(
        {
            "actual_price_usd": y_validation.to_numpy(),
            "model_price_usd": model_validation_predictions,
            "comparable_price_usd": validation_comparable_prices,
            "hybrid_price_usd": validation_hybrid_predictions,
            "lower_price_usd": validation_lower,
            "upper_price_usd": validation_upper,
            "residual_usd": validation_residuals,
            "comparable_count": validation_comparables["comparable_count"].to_numpy(),
            "comparison_level": validation_comparables["location_level"].to_numpy(),
            "state": X_validation["state"].astype(str).to_numpy(),
        }
    )
    test_prediction_frame = pd.DataFrame(
        {
            "actual_price_usd": y_test.to_numpy(),
            "model_price_usd": model_test_predictions,
            "comparable_price_usd": test_comparable_prices,
            "hybrid_price_usd": test_hybrid_predictions,
            "lower_price_usd": test_lower,
            "upper_price_usd": test_upper,
            "residual_usd": y_test.to_numpy() - test_hybrid_predictions,
            "comparable_count": test_comparables["comparable_count"].to_numpy(),
            "comparison_level": test_comparables["location_level"].to_numpy(),
            "comparison_location": test_comparables["location"].to_numpy(),
            "state": X_test["state"].astype(str).to_numpy(),
        }
    )
    selected_candidate_comparison = candidate_comparison.copy()
    selected_candidate_comparison.loc[
        selected_candidate_comparison["model"].eq(selected_model_name),
        "selected_for_hybrid",
    ] = True
    importance_rows = _feature_importance_rows(selected_model_name, model)
    importance = pd.DataFrame(importance_rows).sort_values(
        "importance",
        ascending=False,
        ignore_index=True,
    )

    output_paths = [
        artifact_path,
        evaluation_path,
        model_comparison_path,
        state_performance_path,
        price_range_path,
        importance_path,
        validation_predictions_path,
        test_predictions_path,
    ]
    for path in output_paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path, compress=3)
    selected_candidate_comparison.to_csv(model_comparison_path, index=False)
    test_state_performance.to_csv(state_performance_path, index=False)
    test_price_performance.to_csv(price_range_path, index=False)
    importance.to_csv(importance_path, index=False)
    validation_prediction_frame.to_csv(validation_predictions_path, index=False)
    test_prediction_frame.to_csv(test_predictions_path, index=False)

    state_examples: list[dict[str, Any]] = []
    for state in ("FLORIDA", "TEXAS", "CALIFORNIA", "ARIZONA", "NEW YORK"):
        state_indices = np.flatnonzero(X_test["state"].astype(str).eq(state).to_numpy())
        if not len(state_indices):
            continue
        state_test = X_test.iloc[state_indices]
        ordinary = state_test.loc[
            state_test["living_area_sqft"].between(900, 3_000)
            & state_test["bedrooms"].between(1, 5)
        ]
        position = (
            X_test.index.get_loc(ordinary.index[0])
            if not ordinary.empty
            else int(state_indices[0])
        )
        feature_row = X_test.iloc[[position]].loc[:, FEATURES]
        estimate = service.predict(feature_row)
        state_examples.append(
            {
                "state": state,
                "actual_price_usd": float(y_test.iloc[position]),
                "model_price_usd": estimate["model_price_usd"],
                "comparable_price_usd": estimate["comparable_price_usd"],
                "hybrid_price_usd": estimate["estimated_price_usd"],
                "comparable_count": estimate["comparable_count"],
                "comparison_level": estimate["comparison_level"],
                "comparison_location": estimate["comparison_location"],
                "absolute_percentage_error_pct": float(
                    abs(y_test.iloc[position] - estimate["estimated_price_usd"])
                    / y_test.iloc[position]
                    * 100
                ),
            }
        )

    results: dict[str, Any] = {
        "dataset": "Kaggle USA Real Estate Dataset, version 25",
        "source_url": "https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset",
        "sample_rows": int(len(sample)),
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(validation_idx)),
        "test_rows": int(len(test_idx)),
        "split_method": (
            "Deterministic state-stratified sample; train/validation/test groups are "
            "disjoint by state+ZIP (or state+city where ZIP is unavailable)."
        ),
        "ml_model_selection": {
            "selected_model": selected_model_name,
            "selection_metric": "validation RMSE (USD)",
            "validation_rmse_usd": float(model_validation_metrics["rmse_usd"]),
            "comparison_candidates": [
                "XGBoost",
                "CatBoost",
                "Random Forest",
                "HistGradientBoosting",
                "the previously selected Extra Trees benchmark",
            ],
            "target_transforms_compared": ["original", "log1p"],
            "reason": (
                "The saved validation comparison selected the lowest-RMSE supported "
                "candidate; Extra Trees is retained as a candidate because it was the "
                "previously selected model and outperformed the four requested families."
            ),
        },
        "blend": {
            "model_weight": selected_weight,
            "comparable_weight": float(1 - selected_weight),
            "selection_metric": "validation MAE (USD)",
            "validation_metrics": validation_metrics["hybrid"],
            "candidate_weights": weight_scores,
            "comparable_minimum_records": MIN_COMPARABLES,
            "comparable_count_validation": int(validation_has_comparables.sum()),
            "comparable_coverage_validation_pct": float(
                validation_has_comparables.mean() * 100
            ),
            "comparable_count_test": int(test_has_comparables.sum()),
            "comparable_coverage_test_pct": float(test_has_comparables.mean() * 100),
            "comparable_search_order": [
                "same ZIP",
                "same city",
                "same state",
            ],
            "similarity_constraints": {
                "living_area_ratio": "0.5x through 2.0x",
                "bedroom_difference": "at most 2 when both values are known",
                "bathroom_difference": "at most 1.5 when both values are known",
                "lot_area_ratio": "0.1x through 10x when both values are known",
                "records_used_for_estimate": "up to the 50 nearest in feature space",
                "price_aggregation": "weighted median, with exponential similarity weights",
            },
            "reference_records": (
                "Training split only. Validation and test target prices are never used "
                "to produce their comparable estimates."
            ),
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "residual_range": {
            "method": (
                "Empirical 10th and 90th percentiles of signed validation residuals "
                "(actual minus hybrid estimate), giving a central 80% validation band."
            ),
            "coverage_target": 0.8,
            "bands": residual_bands,
            "validation_interval_evaluation": validation_interval_evaluation,
            "independent_test_interval_evaluation": test_interval_evaluation,
            "not_a_confidence_interval": True,
            "geographic_caveat": (
                "Validation/test ZIP groups are unseen in training, so same-ZIP "
                "comparable performance is not directly calibrated; held-out estimates "
                "use city/state fallback when available."
            ),
        },
        "state_performance_file": str(
            Path(state_performance_path).relative_to(PROJECT_ROOT)
        ),
        "price_range_performance_file": str(
            Path(price_range_path).relative_to(PROJECT_ROOT)
        ),
        "feature_importance_file": str(Path(importance_path).relative_to(PROJECT_ROOT)),
        "validation_predictions_file": str(
            Path(validation_predictions_path).relative_to(PROJECT_ROOT)
        ),
        "test_predictions_file": str(Path(test_predictions_path).relative_to(PROJECT_ROOT)),
        "state_holdout_examples": state_examples,
        "geographic_coverage": {
            "county_available": False,
            "coordinates_available": False,
            "property_type_available": False,
            "training_locations_only": True,
        },
        "limitations": [
            "Source prices labeled sold are not independently verified as completed transactions.",
            "The source has no county, coordinates, year built, or property type.",
            "The comparable reference contains training rows only; held-out ZIPs require city/state fallback.",
            "A validation-residual range is empirical and is not a confidence interval.",
            "Thin local coverage and extreme prices can still produce large errors.",
            "The output is an approximate data-driven estimate, not an appraisal or guaranteed sale price.",
        ],
    }
    Path(evaluation_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOGGER.info(
        "Hybrid weights: ML %.2f / comparable %.2f; validation MAE $%.0f; "
        "test MAE $%.0f, RMSE $%.0f, R2 %.3f",
        selected_weight,
        1 - selected_weight,
        validation_hybrid_metrics["mae_usd"],
        test_metrics["hybrid"]["mae_usd"],
        test_metrics["hybrid"]["rmse_usd"],
        test_metrics["hybrid"]["r2"],
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--candidate-comparison", type=Path, default=DEFAULT_CANDIDATE_COMPARISON)
    parser.add_argument("--previous-model", type=Path, default=DEFAULT_PREVIOUSLY_SELECTED_MODEL)
    parser.add_argument("--baseline-model", type=Path, default=DEFAULT_BASELINE_MODEL)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_HYBRID_ARTIFACT_PATH)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--model-comparison", type=Path, default=DEFAULT_MODEL_COMPARISON)
    parser.add_argument("--state-performance", type=Path, default=DEFAULT_STATE_PERFORMANCE)
    parser.add_argument("--price-range", type=Path, default=DEFAULT_PRICE_RANGE_PERFORMANCE)
    parser.add_argument("--importance", type=Path, default=DEFAULT_FEATURE_IMPORTANCE)
    parser.add_argument("--validation-predictions", type=Path, default=DEFAULT_VALIDATION_PREDICTIONS)
    parser.add_argument("--test-predictions", type=Path, default=DEFAULT_TEST_PREDICTIONS)
    parser.add_argument("--max-sample-rows", type=int, default=DEFAULT_MAX_SAMPLE_ROWS)
    parser.add_argument("--random-state", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    results = run_hybrid_training(
        input_path=args.input,
        candidate_comparison_path=args.candidate_comparison,
        previously_selected_model_path=args.previous_model,
        baseline_model_path=args.baseline_model,
        artifact_path=args.artifact,
        evaluation_path=args.evaluation,
        model_comparison_path=args.model_comparison,
        state_performance_path=args.state_performance,
        price_range_path=args.price_range,
        importance_path=args.importance,
        validation_predictions_path=args.validation_predictions,
        test_predictions_path=args.test_predictions,
        max_sample_rows=args.max_sample_rows,
        random_state=args.random_state,
    )
    print(json.dumps(results["test_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
