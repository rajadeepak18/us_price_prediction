import unittest

import pandas as pd

from src.preprocess import (
    MODEL_FEATURES,
    NAL_FEATURE_COLUMNS,
    build_feature_preprocessor,
    clean_sales_frames,
    filter_temporally_eligible_sales,
    flag_iqr_outliers,
    make_model_inputs,
)


def make_nal_frame(zip_code: str = "33101") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "ASMNT_YR": "2026",
                "TOT_LVG_AREA": "1200",
                "LND_SQFOOT": "5000",
                "ACT_YR_BLT": "1990",
                "EFF_YR_BLT": "1995",
                "IMP_QUAL": "3",
                "PHY_CITY": "Miami",
                "PHY_ZIPCD": zip_code,
            }
        ],
        columns=NAL_FEATURE_COLUMNS,
    )


def make_sdf_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "DOR_UC": "001",
                "SALE_PRC": "100000",
                "SALE_YR": "2025",
                "SALE_MO": "6",
                "QUAL_CD": "01",
                "VI_CD": "I",
            },
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "DOR_UC": "001",
                "SALE_PRC": "0",
                "SALE_YR": "2025",
                "SALE_MO": "6",
                "QUAL_CD": "01",
                "VI_CD": "I",
            },
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "DOR_UC": "001",
                "SALE_PRC": "200000",
                "SALE_YR": "2025",
                "SALE_MO": "6",
                "QUAL_CD": "11",
                "VI_CD": "I",
            },
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "DOR_UC": "011",
                "SALE_PRC": "300000",
                "SALE_YR": "2025",
                "SALE_MO": "6",
                "QUAL_CD": "01",
                "VI_CD": "I",
            },
            {
                "CO_NO": "23",
                "PARCEL_ID": "parcel-1",
                "DOR_UC": "001",
                "SALE_PRC": "400000",
                "SALE_YR": "2025",
                "SALE_MO": "6",
                "QUAL_CD": "01",
                "VI_CD": "V",
            },
        ]
    )


class PreprocessTests(unittest.TestCase):
    def test_removes_invalid_unqualified_and_nonresidential_sales(self) -> None:
        cleaned, audit = clean_sales_frames(
            make_nal_frame(), make_sdf_frame(), current_year=2026
        )

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "price_usd"], 100000)
        self.assertEqual(audit["invalid_or_nonpositive_price_rows_removed"], 1)
        self.assertEqual(audit["sales_outside_included_qualification_codes_removed"], 1)
        self.assertEqual(
            audit["rows_outside_supported_residential_codes_removed"], 1
        )
        self.assertEqual(audit["nonimproved_or_unknown_rows_removed"], 1)
        self.assertNotIn("PARCEL_ID", cleaned.columns)

    def test_invalid_zip_becomes_missing_and_state_is_known(self) -> None:
        cleaned, _ = clean_sales_frames(
            make_nal_frame("123"), make_sdf_frame().iloc[:1], current_year=2026
        )

        self.assertTrue(pd.isna(cleaned.loc[0, "zip_code"]))
        self.assertEqual(cleaned.loc[0, "state"], "FL")

    def test_temporal_filter_excludes_older_and_ambiguous_january_sales(self) -> None:
        frame = pd.DataFrame(
            {
                "sale_year": [2025, 2026, 2026],
                "sale_month": [12, 1, 2],
                "feature_assessment_year": [2026, 2026, 2026],
            }
        )

        eligible = filter_temporally_eligible_sales(frame)

        self.assertEqual(eligible.index.tolist(), [2])

    def test_model_inputs_exclude_target_and_post_sale_metadata(self) -> None:
        row = {column: "value" for column in MODEL_FEATURES}
        row.update(
            {
                "price_usd": 100000,
                "sale_year": 2026,
                "sale_month": 2,
                "feature_assessment_year": 2026,
                "price_outlier_flag": False,
            }
        )

        features, target = make_model_inputs(pd.DataFrame([row]))

        self.assertEqual(tuple(features.columns), MODEL_FEATURES)
        self.assertEqual(target.iloc[0], 100000)
        self.assertNotIn("price_usd", features.columns)
        self.assertNotIn("sale_year", features.columns)
        self.assertNotIn("price_outlier_flag", features.columns)

    def test_conflicting_parcel_features_raise_instead_of_arbitrary_join(self) -> None:
        nal = pd.concat([make_nal_frame(), make_nal_frame()], ignore_index=True)
        nal.loc[1, "TOT_LVG_AREA"] = "1400"

        with self.assertRaisesRegex(ValueError, "conflicting feature rows"):
            clean_sales_frames(nal, make_sdf_frame().iloc[:1], current_year=2026)

    def test_iqr_detection_flags_but_does_not_remove_outlier(self) -> None:
        values = pd.Series([10, 10, 10, 10, 100])
        flags, lower, upper = flag_iqr_outliers(values)

        self.assertEqual(int(flags.sum()), 1)
        self.assertTrue(flags.iloc[-1])
        self.assertEqual(lower, 10)
        self.assertEqual(upper, 10)
        self.assertEqual(len(values), 5)

    def test_model_preprocessor_fits_numeric_and_categorical_features(self) -> None:
        frame = pd.DataFrame(
            {
                "living_area_sqft": [1000, 1500],
                "lot_area_sqft": [4000, 5000],
                "year_built": [1980, 1990],
                "effective_year_built": [1980, 1990],
                "state": ["FL", "FL"],
                "city": ["Miami", "Dade City"],
                "zip_code": ["33101", "33525"],
                "property_use_code": ["001", "004"],
                "vacant_improved_code": ["I", "I"],
                "improvement_quality_code": ["3", "4"],
            }
        )
        transformed = build_feature_preprocessor().fit_transform(frame)

        self.assertEqual(transformed.shape[0], 2)
        self.assertGreater(transformed.shape[1], 4)


if __name__ == "__main__":
    unittest.main()
