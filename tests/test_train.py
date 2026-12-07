import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import build_engineered_preprocessor
from src.train import regression_metrics, zip_group_holdout_indices, zip_group_labels


class TrainingTests(unittest.TestCase):
    def test_holdout_keeps_each_zip_in_only_one_partition(self) -> None:
        features = pd.DataFrame(
            {
                "zip_code": [
                    "33101",
                    "33101",
                    "33102",
                    "33102",
                    "33103",
                    "33103",
                    None,
                    None,
                ]
            }
        )
        target = pd.Series([100, 110, 120, 130, 140, 150, 160, 170])

        train_indices, test_indices = zip_group_holdout_indices(
            features,
            target,
            test_size=0.34,
            random_state=7,
        )
        groups = zip_group_labels(features)

        self.assertTrue(
            set(groups.iloc[train_indices]).isdisjoint(
                set(groups.iloc[test_indices])
            )
        )

    def test_rmsle_clips_negative_predictions_without_clipping_other_metrics(self) -> None:
        metrics = regression_metrics([100, 400], [-20, 250])

        self.assertEqual(metrics["mae_usd"], 135.0)
        self.assertAlmostEqual(
            metrics["rmse_usd"],
            np.sqrt(((100 - (-20)) ** 2 + (400 - 250) ** 2) / 2),
        )
        self.assertTrue(np.isfinite(metrics["rmsle"]))

    def test_dense_engineered_preprocessing_supports_catboost_input(self) -> None:
        features = pd.DataFrame(
            {
                "living_area_sqft": [1000, 1500],
                "lot_area_sqft": [4000, None],
                "house_age_at_sale": [30, 50],
                "lot_to_living_area_ratio": [4.0, None],
                "state": ["FL", "FL"],
                "city": ["Miami", "Dade City"],
                "zip_code": ["33101", "33525"],
                "property_use_code": ["001", "004"],
                "improvement_quality_code": ["3", "4"],
            }
        )
        features["zip_code"] = pd.Series(["33101", pd.NA], dtype="string")

        transformed = build_engineered_preprocessor(
            dense_output=True
        ).fit_transform(features)

        self.assertIsInstance(transformed, np.ndarray)
        self.assertEqual(transformed.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
