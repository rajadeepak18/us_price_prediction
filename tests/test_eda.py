import unittest

import pandas as pd

from src.eda import aggregate_group_medians, prepare_eda_data


class EdaTests(unittest.TestCase):
    def test_prepare_eda_data_keeps_only_temporally_eligible_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "price_usd": [100000, 200000, 300000],
                "sale_year": [2025, 2026, 2026],
                "sale_month": [12, 1, 2],
                "feature_assessment_year": [2026, 2026, 2026],
                "temporal_model_eligible": [False, False, True],
                "price_outlier_flag": [False, False, True],
                "property_use_code": ["001", "001", "004"],
                "city": ["City A", "City A", "City B"],
                "zip_code": ["11111", "11111", "22222"],
                "living_area_sqft": [1000, 1200, 1400],
                "lot_area_sqft": [3000, 3500, None],
                "year_built": [1980, 1990, 2000],
                "effective_year_built": [1980, 1990, 2000],
            }
        )

        prepared = prepare_eda_data(frame)

        self.assertEqual(prepared.index.tolist(), [2])
        self.assertEqual(prepared.loc[2, "price_usd"], 300000)

    def test_group_summary_applies_minimum_count_and_reports_median(self) -> None:
        frame = pd.DataFrame(
            {
                "city": ["A", "A", "A", "B", "B"],
                "price_usd": [10, 20, 30, 100, 200],
            }
        )

        summary = aggregate_group_medians(
            frame, "city", minimum_count=3, top_n=5
        )

        self.assertEqual(summary["city"].tolist(), ["A"])
        self.assertEqual(summary.loc[0, "sale_count"], 3)
        self.assertEqual(summary.loc[0, "median_price_usd"], 20)


if __name__ == "__main__":
    unittest.main()
