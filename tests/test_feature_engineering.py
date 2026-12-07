import unittest

import pandas as pd

from src.feature_engineering import (
    ENGINEERED_MODEL_FEATURES,
    build_engineered_preprocessor,
    engineer_features,
    feature_engineering_summary,
)
from src.preprocess import make_model_inputs


def make_processed_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": ["FL", "FL", "FL"],
            "county_code": ["23", "23", "23"],
            "feature_assessment_year": [2026, 2026, 2026],
            "city": ["Miami", "Miami", "Miami Beach"],
            "zip_code": ["33101", "33101", "33139"],
            "property_use_code": ["001", "001", "004"],
            "improvement_quality_code": ["3", "3", "4"],
            "living_area_sqft": [1200, 1000, 1500],
            "lot_area_sqft": [6000, None, 7500],
            "year_built": [1990, 2027, 1980],
            "effective_year_built": [1990, 2027, 1980],
            "sale_year": [2026, 2026, 2025],
            "sale_month": [2, 3, 10],
            "sale_qualification_code": ["01", "01", "01"],
            "price_usd": [100000, 200000, 300000],
            "price_outlier_flag": [False, False, False],
            "temporal_model_eligible": [True, True, False],
        }
    )


class FeatureEngineeringTests(unittest.TestCase):
    def test_creates_age_and_ratio_only_for_temporally_eligible_rows(self) -> None:
        engineered = engineer_features(make_processed_frame())

        self.assertEqual(len(engineered), 2)
        self.assertEqual(engineered.loc[0, "house_age_at_sale"], 36)
        self.assertAlmostEqual(
            engineered.loc[0, "lot_to_living_area_ratio"], 5.0
        )
        self.assertTrue(pd.isna(engineered.loc[1, "house_age_at_sale"]))
        self.assertTrue(pd.isna(engineered.loc[1, "lot_to_living_area_ratio"]))

    def test_model_inputs_exclude_target_and_analysis_only_metrics(self) -> None:
        engineered = engineer_features(make_processed_frame())
        features, target = make_model_inputs(
            engineered, feature_columns=ENGINEERED_MODEL_FEATURES
        )

        self.assertEqual(tuple(features.columns), ENGINEERED_MODEL_FEATURES)
        self.assertEqual(len(features), len(target))
        self.assertNotIn("price_usd", features.columns)
        self.assertNotIn("sale_year", features.columns)
        self.assertNotIn("price_per_sqft", features.columns)

    def test_engineered_preprocessor_handles_missing_ratio(self) -> None:
        engineered = engineer_features(make_processed_frame())
        features, _ = make_model_inputs(
            engineered, feature_columns=ENGINEERED_MODEL_FEATURES
        )

        transformed = build_engineered_preprocessor().fit_transform(features)

        self.assertEqual(transformed.shape[0], 2)
        self.assertGreater(transformed.shape[1], 4)

    def test_feature_summary_reports_only_valid_feature_counts(self) -> None:
        engineered = engineer_features(make_processed_frame())
        summary = feature_engineering_summary(
            source_rows=3,
            engineered=engineered,
        )

        self.assertEqual(summary["input_rows"], 3)
        self.assertEqual(summary["temporally_eligible_rows"], 2)
        self.assertEqual(summary["house_age_missing_count"], 1)
        self.assertEqual(summary["lot_to_living_area_ratio_missing_count"], 1)
        self.assertNotIn("price_per_sqft", summary["model_features"])


if __name__ == "__main__":
    unittest.main()
