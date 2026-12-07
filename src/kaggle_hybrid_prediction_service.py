"""Hybrid model/comparable-property estimates for supported Kaggle locations."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.kaggle_data import PROJECT_ROOT, TARGET
from src.kaggle_prediction_service import MODEL_FEATURES, predict_price

DEFAULT_HYBRID_ARTIFACT_PATH = PROJECT_ROOT / "models" / "kaggle_hybrid_model.joblib"
MIN_COMPARABLES = 5
MAX_COMPARABLES_USED = 50


def _normalized_text(value: Any, *, uppercase: bool = False) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text.upper() if uppercase else text.casefold()


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


class ComparablePropertyEstimator:
    """Find nearby-in-feature-space records, preferring ZIP then city then state."""

    def __init__(
        self,
        reference_data: pd.DataFrame,
        *,
        minimum_comparables: int = MIN_COMPARABLES,
        maximum_comparables_used: int = MAX_COMPARABLES_USED,
    ) -> None:
        if minimum_comparables < 1 or maximum_comparables_used < minimum_comparables:
            raise ValueError("Comparable record limits are invalid")
        required = {*MODEL_FEATURES, TARGET}
        missing = sorted(required - set(reference_data.columns))
        if missing:
            raise ValueError(
                f"Comparable reference data is missing columns: {', '.join(missing)}"
            )
        reference = reference_data.loc[:, [*MODEL_FEATURES, TARGET]].copy()
        reference[TARGET] = pd.to_numeric(reference[TARGET], errors="coerce")
        reference["living_area_sqft"] = pd.to_numeric(
            reference["living_area_sqft"], errors="coerce"
        )
        reference = reference.loc[
            reference[TARGET].gt(0)
            & np.isfinite(reference[TARGET])
            & reference["living_area_sqft"].gt(0)
            & np.isfinite(reference["living_area_sqft"])
            & reference["state"].notna()
        ].copy()
        if reference.empty:
            raise ValueError("No valid training records are available for comparison")

        reference["_state_key"] = reference["state"].map(
            lambda value: _normalized_text(value, uppercase=True)
        )
        reference["_city_key"] = reference["city"].map(_normalized_text)
        reference["_zip_key"] = reference["zip_code"].map(
            lambda value: str(value).strip() if not pd.isna(value) else ""
        )
        self.reference_data = reference.reset_index(drop=True)
        self.minimum_comparables = minimum_comparables
        self.maximum_comparables_used = maximum_comparables_used
        self._by_zip = {
            (state, zip_code): group.reset_index(drop=True)
            for (state, zip_code), group in self.reference_data.loc[
                self.reference_data["_zip_key"].str.fullmatch(r"\d{5}", na=False)
            ].groupby(["_state_key", "_zip_key"], observed=True, sort=False)
        }
        self._by_city = {
            (state, city): group.reset_index(drop=True)
            for (state, city), group in self.reference_data.loc[
                self.reference_data["_city_key"].ne("")
            ].groupby(["_state_key", "_city_key"], observed=True, sort=False)
        }
        self._by_state = {
            state: group.reset_index(drop=True)
            for state, group in self.reference_data.groupby(
                "_state_key", observed=True, sort=False
            )
        }

    def estimate(self, features: pd.DataFrame) -> dict[str, Any]:
        if tuple(features.columns) != MODEL_FEATURES or len(features) != 1:
            raise ValueError("Comparable inputs must match one model feature row")
        query = features.iloc[0]
        state = _normalized_text(query["state"], uppercase=True)
        city = _normalized_text(query["city"])
        zip_code = _normalized_text(query["zip_code"])
        if not state:
            raise ValueError("A state is required to search comparable records")

        search_pools: list[tuple[str, str, pd.DataFrame | None]] = []
        if re.fullmatch(r"\d{5}", zip_code):
            search_pools.append(
                ("zip", zip_code, self._by_zip.get((state, zip_code)))
            )
        if city:
            search_pools.append(("city", city, self._by_city.get((state, city))))
        search_pools.append(("state", state, self._by_state.get(state)))

        for level, location_key, pool in search_pools:
            if pool is None or pool.empty:
                continue
            selected, distances = self._similar_records(pool, query)
            if len(selected) < self.minimum_comparables:
                continue
            nearest_positions = np.argsort(distances, kind="stable")[
                : self.maximum_comparables_used
            ]
            nearest = selected.iloc[nearest_positions]
            nearest_distances = distances[nearest_positions]
            price = self._weighted_median(
                _numeric_column(nearest, TARGET),
                np.exp(-nearest_distances),
            )
            return {
                "price_usd": price,
                "comparable_count": int(len(nearest)),
                "eligible_comparable_count": int(len(selected)),
                "location_level": level,
                "location": self._location_label(level, location_key, query),
                "mean_similarity_distance": float(np.mean(nearest_distances)),
            }
        return {
            "price_usd": None,
            "comparable_count": 0,
            "eligible_comparable_count": 0,
            "location_level": None,
            "location": "No sufficiently similar training records",
            "mean_similarity_distance": None,
        }

    def _similar_records(
        self,
        candidates: pd.DataFrame,
        query: pd.Series,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        mask = np.ones(len(candidates), dtype=bool)
        distance_squared = np.zeros(len(candidates), dtype=float)
        component_count = np.zeros(len(candidates), dtype=float)

        query_area = float(query["living_area_sqft"])
        candidate_area = _numeric_column(candidates, "living_area_sqft")
        area_valid = np.isfinite(candidate_area) & (candidate_area > 0)
        area_ratio = np.divide(
            candidate_area,
            query_area,
            out=np.full(len(candidates), np.nan),
            where=area_valid & (query_area > 0),
        )
        mask &= area_valid & (area_ratio >= 0.5) & (area_ratio <= 2.0)
        area_distance = np.log(area_ratio)
        distance_squared += np.square(area_distance / math.log(2.0))
        component_count += 1

        for column, maximum_difference, missing_penalty in (
            ("bedrooms", 2.0, 0.6),
            ("bathrooms", 1.5, 0.6),
        ):
            query_value = pd.to_numeric(pd.Series([query[column]]), errors="coerce").iloc[0]
            if pd.isna(query_value):
                continue
            candidate_values = _numeric_column(candidates, column)
            known = np.isfinite(candidate_values)
            difference = np.abs(candidate_values - float(query_value))
            mask &= ~known | (difference <= maximum_difference)
            scaled = np.where(known, difference / maximum_difference, missing_penalty)
            distance_squared += np.square(scaled)
            component_count += 1

        query_lot = pd.to_numeric(
            pd.Series([query["lot_area_acres"]]), errors="coerce"
        ).iloc[0]
        if not pd.isna(query_lot) and float(query_lot) > 0:
            candidate_lot = _numeric_column(candidates, "lot_area_acres")
            lot_known = np.isfinite(candidate_lot) & (candidate_lot > 0)
            lot_ratio = np.divide(
                candidate_lot,
                float(query_lot),
                out=np.full(len(candidates), np.nan),
                where=lot_known,
            )
            mask &= ~lot_known | ((lot_ratio >= 0.1) & (lot_ratio <= 10.0))
            lot_distance = np.where(
                lot_known,
                np.abs(np.log(np.where(lot_known, lot_ratio, 1.0))) / math.log(10.0),
                0.5,
            )
            distance_squared += np.square(lot_distance)
            component_count += 1

        prices = _numeric_column(candidates, TARGET)
        mask &= np.isfinite(prices) & (prices > 0)
        selected = candidates.loc[mask]
        if selected.empty:
            return selected, np.empty(0, dtype=float)
        distances = np.sqrt(
            distance_squared[mask] / np.maximum(component_count[mask], 1)
        )
        return selected, distances

    @staticmethod
    def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
        if not len(values) or len(values) != len(weights):
            raise ValueError("Weighted median requires aligned nonempty values and weights")
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        sorted_weights = weights[order]
        cutoff = float(sorted_weights.sum()) / 2
        position = int(np.searchsorted(np.cumsum(sorted_weights), cutoff, side="left"))
        estimate = float(sorted_values[min(position, len(sorted_values) - 1)])
        if not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("Comparable estimate was not finite and positive")
        return estimate

    @staticmethod
    def _location_label(level: str, key: str, query: pd.Series) -> str:
        state = str(query["state"]).strip()
        city = "" if pd.isna(query["city"]) else str(query["city"]).strip()
        if level == "zip":
            locality = f"{city}, " if city else ""
            return f"ZIP {key} · {locality}{state}"
        if level == "city":
            return f"{city}, {state}"
        return state


class HybridPredictionService:
    """Apply the saved ML/comparable blend and validation-residual range."""

    def __init__(self, artifact: dict[str, Any]) -> None:
        required = {
            "model",
            "reference_data",
            "model_name",
            "model_weight",
            "residual_bands",
            "minimum_comparables",
        }
        missing = sorted(required - set(artifact))
        if missing:
            raise ValueError(f"Hybrid model artifact is missing fields: {', '.join(missing)}")
        self.model = artifact["model"]
        if not callable(getattr(self.model, "predict", None)):
            raise ValueError("Hybrid model artifact does not contain a prediction model")
        self.model_name = str(artifact["model_name"])
        self.model_weight = float(artifact["model_weight"])
        if not math.isfinite(self.model_weight) or not 0 <= self.model_weight <= 1:
            raise ValueError("Hybrid model weight must be between zero and one")
        self.residual_bands = artifact["residual_bands"]
        if not isinstance(self.residual_bands, dict) or "overall" not in self.residual_bands:
            raise ValueError("Hybrid model artifact must include an overall residual band")
        for band_name, band in self.residual_bands.items():
            if not isinstance(band, dict):
                raise ValueError(f"Residual band {band_name!r} must be a mapping")
            try:
                lower_residual = float(band["residual_p10_usd"])
                upper_residual = float(band["residual_p90_usd"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Residual band {band_name!r} is missing valid quantiles"
                ) from error
            if (
                not math.isfinite(lower_residual)
                or not math.isfinite(upper_residual)
                or lower_residual > upper_residual
            ):
                raise ValueError(f"Residual band {band_name!r} has invalid quantiles")
        self.minimum_comparables = int(artifact["minimum_comparables"])
        self.comparables = ComparablePropertyEstimator(
            artifact["reference_data"],
            minimum_comparables=self.minimum_comparables,
        )
        self.range_coverage = float(artifact.get("range_coverage", 0.8))
        if not math.isfinite(self.range_coverage) or not 0 < self.range_coverage < 1:
            raise ValueError("Hybrid model range coverage must be between zero and one")

    def predict(self, features: pd.DataFrame) -> dict[str, Any]:
        if tuple(features.columns) != MODEL_FEATURES or len(features) != 1:
            raise ValueError("Prediction input columns do not match the saved model schema")
        model_price = predict_price(self.model, features)
        comparable = self.comparables.estimate(features)
        has_comparables = comparable["price_usd"] is not None
        if has_comparables:
            comparable_price = float(comparable["price_usd"])
            estimate = (
                self.model_weight * model_price
                + (1 - self.model_weight) * comparable_price
            )
        else:
            comparable_price = None
            estimate = model_price

        band_key = "with_comparables" if has_comparables else "model_only"
        band = self.residual_bands.get(band_key) or self.residual_bands["overall"]
        lower = max(1.0, estimate + float(band["residual_p10_usd"]))
        upper = max(estimate, estimate + float(band["residual_p90_usd"]))
        if not all(math.isfinite(value) for value in (estimate, lower, upper)):
            raise ValueError("Hybrid estimate or validation range is not finite")
        if estimate <= 0:
            raise ValueError("Hybrid estimate must be positive")

        count = int(comparable["comparable_count"])
        level = comparable["location_level"]
        if level == "zip" and count >= 20:
            reliability = "Moderate · ZIP-level support"
        elif level in {"zip", "city"} and count >= 10:
            reliability = "Moderate · similar local records"
        elif level == "zip":
            reliability = "Limited · ZIP-level support"
        elif level == "city":
            reliability = "Limited · city-level fallback"
        elif level == "state":
            reliability = "Limited · state-level fallback"
        else:
            reliability = "Low · model only"

        return {
            "estimated_price_usd": float(estimate),
            "model_price_usd": float(model_price),
            "comparable_price_usd": comparable_price,
            "lower_price_usd": float(min(lower, estimate)),
            "upper_price_usd": float(max(upper, estimate)),
            "comparable_count": count,
            "comparison_level": level,
            "comparison_location": comparable["location"],
            "reliability": reliability,
            "model_name": self.model_name,
            "model_weight": self.model_weight if has_comparables else 1.0,
            "comparable_weight": 1 - self.model_weight if has_comparables else 0.0,
            "range_coverage": self.range_coverage,
            "range_method": (
                "Validation residual 10th–90th percentile band; empirical, not a "
                "confidence interval."
            ),
        }


def load_hybrid_service(
    artifact_path: Path = DEFAULT_HYBRID_ARTIFACT_PATH,
) -> HybridPredictionService:
    artifact_path = Path(artifact_path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved hybrid model not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict):
        raise ValueError("Saved hybrid artifact must contain a model bundle")
    return HybridPredictionService(artifact)
