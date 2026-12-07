import unittest

import joblib
import pandas as pd

from src.feature_engineering import ENGINEERED_MODEL_FEATURES
from src.prediction_service import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    build_prediction_features,
    load_reference_data,
    predict_price,
)


class PredictionServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference_data = load_reference_data()
        cls.model = joblib.load(DEFAULT_MODEL_PATH)
        cls.base_input = {
            "state": "FL",
            "county": "Miami-Dade",
            "city": "Miami",
            "zip_code": "33125",
            "living_area_sqft": 1500,
            "lot_area_sqft": 5000,
            "year_built": 2000,
            "property_use_code": "001",
            "improvement_quality_code": "3",
        }

    def test_builds_exact_model_schema_and_generates_saved_model_prediction(self) -> None:
        features = build_prediction_features(
            self.reference_data,
            **self.base_input,
        )

        self.assertEqual(tuple(features.columns), ENGINEERED_MODEL_FEATURES)
        self.assertNotIn("bedrooms", features.columns)
        prediction = predict_price(self.model, features)
        self.assertGreater(prediction, 0)

    def test_missing_zip_and_lot_area_are_accepted_by_fitted_pipeline(self) -> None:
        values = {**self.base_input, "zip_code": None, "lot_area_sqft": None}
        features = build_prediction_features(self.reference_data, **values)

        self.assertTrue(pd.isna(features.loc[0, "zip_code"]))
        self.assertTrue(pd.isna(features.loc[0, "lot_area_sqft"]))
        self.assertGreater(predict_price(self.model, features), 0)

    def test_rejects_unsupported_state_and_zip_city_pair(self) -> None:
        with self.assertRaisesRegex(ValueError, "only in Florida"):
            build_prediction_features(
                self.reference_data,
                **{**self.base_input, "state": "CA"},
            )
        with self.assertRaisesRegex(ValueError, "not recorded for Miami"):
            build_prediction_features(
                self.reference_data,
                **{**self.base_input, "zip_code": "33141"},
            )

    def test_rejects_invalid_area_and_out_of_sample_category(self) -> None:
        with self.assertRaisesRegex(ValueError, "Living area must be"):
            build_prediction_features(
                self.reference_data,
                **{**self.base_input, "living_area_sqft": 0},
            )
        with self.assertRaisesRegex(ValueError, "(?i)property-use code"):
            build_prediction_features(
                self.reference_data,
                **{**self.base_input, "property_use_code": "999"},
            )

    def test_rejects_non_integer_build_year(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole number"):
            build_prediction_features(
                self.reference_data,
                **{**self.base_input, "year_built": 2000.5},
            )

    def test_only_reads_existing_project_artifacts(self) -> None:
        self.assertTrue(DEFAULT_DATA_PATH.is_file())
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
