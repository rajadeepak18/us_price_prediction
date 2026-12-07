import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.kaggle_data import TARGET
from src.kaggle_hybrid_prediction_service import (
    DEFAULT_HYBRID_ARTIFACT_PATH,
    ComparablePropertyEstimator,
    HybridPredictionService,
    load_hybrid_service,
)
from src.kaggle_prediction_service import (
    DEFAULT_LOCATIONS_PATH,
    MODEL_FEATURES,
    build_prediction_features,
    load_location_inventory,
)


class ConstantModel:
    def __init__(self, value=300_000.0):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


def _reference_rows(count=6):
    rows = []
    for index in range(count):
        rows.append(
            {
                "bedrooms": 3,
                "bathrooms": 2,
                "living_area_sqft": 1_500 + index * 30,
                "lot_area_acres": 0.2,
                "state": "TEXAS",
                "city": "Example City",
                "zip_code": "75001",
                TARGET: 280_000 + index * 10_000,
            }
        )
    return pd.DataFrame(rows)


def _query(*, city="Example City", zip_code="75001", living_area=1_600):
    return pd.DataFrame(
        [
            {
                "bedrooms": 3,
                "bathrooms": 2,
                "living_area_sqft": living_area,
                "lot_area_acres": 0.2,
                "state": "TEXAS",
                "city": city,
                "zip_code": zip_code,
            }
        ],
        columns=MODEL_FEATURES,
    )


def _service(reference, *, model_weight=0.4):
    return HybridPredictionService(
        {
            "model": ConstantModel(),
            "reference_data": reference,
            "model_name": "Test Model",
            "model_weight": model_weight,
            "residual_bands": {
                "overall": {"residual_p10_usd": -20_000, "residual_p90_usd": 30_000},
                "with_comparables": {
                    "residual_p10_usd": -15_000,
                    "residual_p90_usd": 25_000,
                },
                "model_only": {
                    "residual_p10_usd": -20_000,
                    "residual_p90_usd": 30_000,
                },
            },
            "minimum_comparables": 5,
        }
    )


class ComparablePropertyTests(unittest.TestCase):
    def test_prefers_zip_and_reports_number_actually_used(self):
        estimator = ComparablePropertyEstimator(_reference_rows())

        result = estimator.estimate(_query())

        self.assertEqual(result["location_level"], "zip")
        self.assertEqual(result["comparable_count"], 6)
        self.assertEqual(result["eligible_comparable_count"], 6)
        self.assertGreater(result["price_usd"], 0)

    def test_falls_back_to_city_then_state(self):
        estimator = ComparablePropertyEstimator(_reference_rows())

        city_result = estimator.estimate(_query(zip_code="75002"))
        state_result = estimator.estimate(_query(city="Remote City", zip_code="75002"))

        self.assertEqual(city_result["location_level"], "city")
        self.assertEqual(state_result["location_level"], "state")

    def test_insufficient_or_dissimilar_records_do_not_create_comparable_estimate(self):
        insufficient = ComparablePropertyEstimator(_reference_rows(count=4))
        dissimilar_query = _query(living_area=8_000)

        result = insufficient.estimate(dissimilar_query)

        self.assertIsNone(result["price_usd"])
        self.assertEqual(result["comparable_count"], 0)

    def test_model_only_fallback_returns_validation_based_range(self):
        service = _service(_reference_rows(count=4))

        result = service.predict(_query())

        self.assertEqual(result["estimated_price_usd"], 300_000)
        self.assertIsNone(result["comparable_price_usd"])
        self.assertEqual(result["model_weight"], 1.0)
        self.assertLessEqual(result["lower_price_usd"], result["estimated_price_usd"])
        self.assertGreaterEqual(result["upper_price_usd"], result["estimated_price_usd"])
        self.assertEqual(result["reliability"], "Low · model only")

    def test_small_zip_comparable_set_is_marked_limited(self):
        result = _service(_reference_rows(count=5)).predict(_query())

        self.assertEqual(result["comparable_count"], 5)
        self.assertEqual(result["reliability"], "Limited · ZIP-level support")

    def test_artifact_rejects_malformed_validation_ranges(self):
        artifact = {
            "model": ConstantModel(),
            "reference_data": _reference_rows(),
            "model_name": "Test Model",
            "model_weight": 0.5,
            "residual_bands": {
                "overall": {"residual_p10_usd": 10, "residual_p90_usd": -10}
            },
            "minimum_comparables": 5,
        }
        with self.assertRaisesRegex(ValueError, "invalid quantiles"):
            HybridPredictionService(artifact)


class SavedHybridArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.locations = load_location_inventory(DEFAULT_LOCATIONS_PATH)
        cls.service = load_hybrid_service(DEFAULT_HYBRID_ARTIFACT_PATH)
        cls.project_root = Path(__file__).resolve().parents[1]

    def test_saved_artifact_and_measured_evaluation_exist(self):
        self.assertTrue(DEFAULT_HYBRID_ARTIFACT_PATH.is_file())
        report_path = self.project_root / "reports" / "hybrid_evaluation_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["ml_model_selection"]["selected_model"], "extra_trees_original_target")
        self.assertTrue(report["residual_range"]["not_a_confidence_interval"])
        self.assertLessEqual(
            report["blend"]["validation_metrics"]["mae_usd"],
            report["validation_metrics"]["selected_machine_learning"]["mae_usd"],
        )
        self.assertLess(
            report["test_metrics"]["hybrid"]["mae_usd"],
            report["test_metrics"]["previous_extra_trees"]["mae_usd"],
        )
        self.assertLess(
            report["test_metrics"]["hybrid"]["rmse_usd"],
            report["test_metrics"]["previous_extra_trees"]["rmse_usd"],
        )

    def test_predictions_work_for_five_represented_states(self):
        for state in ("FLORIDA", "TEXAS", "CALIFORNIA", "ARIZONA", "NEW YORK"):
            with self.subTest(state=state):
                locations = self.locations.loc[
                    self.locations["state"].astype("string").eq(state)
                ].dropna(subset=["city", "zip_code"])
                self.assertFalse(locations.empty, f"No supported locations for {state}")
                location = locations.iloc[0]
                features = build_prediction_features(
                    self.locations,
                    state=state,
                    city=str(location["city"]),
                    zip_code=str(location["zip_code"]),
                    bedrooms=3,
                    bathrooms=2,
                    living_area_sqft=1_600,
                    lot_area_acres=0.2,
                )
                result = self.service.predict(features)
                self.assertTrue(np.isfinite(result["estimated_price_usd"]))
                self.assertGreater(result["estimated_price_usd"], 0)
                self.assertGreater(result["comparable_count"], 0)
                self.assertLessEqual(result["lower_price_usd"], result["estimated_price_usd"])
                self.assertGreaterEqual(result["upper_price_usd"], result["estimated_price_usd"])
                self.assertEqual(result["model_name"], "Extra Trees Original Target")

    def test_missing_optional_inputs_and_unsupported_locations(self):
        supported_state = "TEXAS"
        features = build_prediction_features(
            self.locations,
            state=supported_state,
            city=None,
            zip_code=None,
            bedrooms=None,
            bathrooms=None,
            living_area_sqft=1_600,
            lot_area_acres=None,
        )
        self.assertTrue(np.isfinite(self.service.predict(features)["estimated_price_usd"]))
        with self.assertRaisesRegex(ValueError, "outside model training coverage"):
            build_prediction_features(
                self.locations,
                state="ALASKA",
                city=None,
                zip_code=None,
                bedrooms=3,
                bathrooms=2,
                living_area_sqft=1_600,
            )


if __name__ == "__main__":
    unittest.main()
