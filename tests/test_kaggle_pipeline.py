import unittest
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collection import download_dataset
from src.kaggle_data import OUTPUT_COLUMNS, clean_kaggle_chunk
from src.kaggle_prediction_service import (
    DEFAULT_LOCATIONS_PATH,
    DEFAULT_MODEL_PATH,
    MODEL_FEATURES,
    build_prediction_features,
    load_location_inventory,
    load_model,
    predict_price,
)
from src.kaggle_train import (
    geographic_group_labels,
    geographic_train_validation_test_indices,
    load_training_frame,
    sample_by_state,
)
from src.kaggle_improve import (
    DERIVED_NUMERIC_FEATURES,
    ResidentialFeatureEngineer,
)


class KaggleCleaningTests(unittest.TestCase):
    def test_selects_sold_rows_and_retains_high_price_records(self) -> None:
        source = pd.DataFrame(
            {
                "status": ["sold", "for_sale", "sold", "sold"],
                "price": ["1800000000", "450000", "0", "750000"],
                "bed": ["0", "3", "2", "-1"],
                "bath": ["1", "2", "1", "2"],
                "acre_lot": ["0.25", "0.5", "0.2", "0.1"],
                "city": ["Example", "Example", "Example", None],
                "state": ["Texas", "Texas", "Texas", "New Brunswick"],
                "zip_code": ["7501", "75001", "75001", "E3B1A1"],
                "house_size": ["1200", "1500", "1000", "1300"],
            }
        )

        cleaned, audit = clean_kaggle_chunk(source)

        self.assertEqual(list(cleaned.columns), list(OUTPUT_COLUMNS))
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "price_usd"], 1_800_000_000.0)
        self.assertEqual(cleaned.loc[0, "zip_code"], "07501")
        self.assertEqual(cleaned.loc[0, "bedrooms"], 0)
        self.assertEqual(audit["output_rows"], 1)

    def test_invalid_numeric_property_values_become_missing(self) -> None:
        source = pd.DataFrame(
            {
                "status": ["sold"],
                "price": ["300000"],
                "bed": ["-1"],
                "bath": ["not-known"],
                "acre_lot": ["0"],
                "city": ["Sample"],
                "state": ["Florida"],
                "zip_code": ["33125"],
                "house_size": ["-50"],
            }
        )

        cleaned, _ = clean_kaggle_chunk(source)

        self.assertTrue(pd.isna(cleaned.loc[0, "bedrooms"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "bathrooms"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "lot_area_acres"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "living_area_sqft"]))

    def test_implausible_room_counts_become_missing_without_dropping_price(self) -> None:
        source = pd.DataFrame(
            {
                "status": ["sold"],
                "price": ["500000"],
                "bed": ["444"],
                "bath": ["222"],
                "acre_lot": ["0.1"],
                "city": ["Sample"],
                "state": ["Florida"],
                "zip_code": ["33125"],
                "house_size": ["1800"],
            }
        )

        cleaned, audit = clean_kaggle_chunk(source)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "price_usd"], 500000)
        self.assertTrue(pd.isna(cleaned.loc[0, "bedrooms"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "bathrooms"]))
        self.assertEqual(audit["invalid_property_values"]["bedrooms"], 1)
        self.assertEqual(audit["invalid_property_values"]["bathrooms"], 1)

    def test_existing_archive_is_verified_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            archive_path = Path(temporary_directory) / "existing.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("source.csv", "state,price\nTexas,300000\n")
            before = archive_path.read_bytes()

            result = download_dataset(archive_path)

            self.assertEqual(result, archive_path)
            self.assertEqual(archive_path.read_bytes(), before)


class KaggleTrainingUtilityTests(unittest.TestCase):
    def test_geographic_splits_never_share_state_zip_groups(self) -> None:
        frame = load_training_frame()
        sample = sample_by_state(frame, max_rows=1500, minimum_per_state=10)
        features = sample[
            [
                "bedrooms",
                "bathrooms",
                "living_area_sqft",
                "lot_area_acres",
                "state",
                "city",
                "zip_code",
            ]
        ]
        target = sample["price_usd"]
        train, validation, test = geographic_train_validation_test_indices(
            features, target
        )
        groups = geographic_group_labels(features)

        self.assertTrue(set(groups.iloc[train]).isdisjoint(groups.iloc[validation]))
        self.assertTrue(set(groups.iloc[train]).isdisjoint(groups.iloc[test]))
        self.assertTrue(set(groups.iloc[validation]).isdisjoint(groups.iloc[test]))
        self.assertEqual(
            set(features.iloc[train]["state"]),
            set(features["state"]),
        )

    def test_sampling_is_repeatable_and_keeps_each_represented_state(self) -> None:
        frame = load_training_frame()
        first = sample_by_state(frame, max_rows=1200, minimum_per_state=5)
        second = sample_by_state(frame, max_rows=1200, minimum_per_state=5)

        self.assertTrue(first.equals(second))
        self.assertEqual(set(first["state"]), set(frame["state"]))


class KaggleFeatureEngineeringTests(unittest.TestCase):
    def test_derives_measurement_ratios_and_masks_extreme_area_without_dropping_row(self) -> None:
        source = pd.DataFrame(
            [
                {
                    "bedrooms": 2,
                    "bathrooms": 2,
                    "living_area_sqft": 2_000,
                    "lot_area_acres": 0.1,
                    "state": "TEXAS",
                    "city": "Example",
                    "zip_code": "75001",
                },
                {
                    "bedrooms": 2,
                    "bathrooms": 2,
                    "living_area_sqft": 60_000,
                    "lot_area_acres": 1,
                    "state": "TEXAS",
                    "city": "Example",
                    "zip_code": "75002",
                },
            ]
        )
        transformed = ResidentialFeatureEngineer().fit_transform(source)

        self.assertEqual(len(transformed), 2)
        self.assertEqual(tuple(DERIVED_NUMERIC_FEATURES), tuple(
            column for column in transformed.columns if column in DERIVED_NUMERIC_FEATURES
        ))
        self.assertEqual(transformed.loc[0, "living_area_per_bedroom_sqft"], 1000)
        self.assertEqual(transformed.loc[0, "living_area_per_bathroom_sqft"], 1000)
        self.assertEqual(transformed.loc[0, "bathrooms_per_bedroom"], 1)
        self.assertTrue(pd.isna(transformed.loc[1, "living_area_sqft"]))
        self.assertTrue(pd.isna(transformed.loc[1, "living_area_per_bedroom_sqft"]))


class KagglePredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.locations = load_location_inventory(DEFAULT_LOCATIONS_PATH)
        cls.model = load_model(DEFAULT_MODEL_PATH)
        project_root = Path(__file__).resolve().parents[1]
        evaluation_path = project_root / "reports" / "improved_evaluation_report.json"
        if evaluation_path.is_file():
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            cls.production_model = load_model(project_root / evaluation["production_model_path"])
        else:
            cls.production_model = cls.model
        observed = cls.locations.dropna(subset=["city", "zip_code"]).iloc[0]
        cls.base_input = {
            "state": str(observed["state"]),
            "city": str(observed["city"]),
            "zip_code": str(observed["zip_code"]),
            "bedrooms": 3,
            "bathrooms": 2,
            "living_area_sqft": 1500,
            "lot_area_acres": 0.25,
        }

    def test_saved_pipeline_predicts_from_exact_model_schema(self) -> None:
        features = build_prediction_features(self.locations, **self.base_input)

        self.assertEqual(tuple(features.columns), MODEL_FEATURES)
        self.assertNotIn("county", features.columns)
        self.assertNotIn("year_built", features.columns)
        self.assertGreater(predict_price(self.model, features), 0)

    def test_predictions_work_for_three_supported_states(self) -> None:
        for state in ("CALIFORNIA", "FLORIDA", "TEXAS"):
            with self.subTest(state=state):
                locations = self.locations.loc[
                    self.locations["state"].astype("string").eq(state)
                ].dropna(subset=["city", "zip_code"])
                self.assertFalse(locations.empty, f"No training locations for {state}")
                location = locations.iloc[0]
                features = build_prediction_features(
                    self.locations,
                    state=state,
                    city=str(location["city"]),
                    zip_code=str(location["zip_code"]),
                    bedrooms=3,
                    bathrooms=2,
                    living_area_sqft=1500,
                    lot_area_acres=None,
                )
                estimate = predict_price(self.production_model, features)
                self.assertTrue(np.isfinite(estimate))
                self.assertGreater(estimate, 0)

    def test_missing_zip_lot_and_optional_rooms_are_supported(self) -> None:
        features = build_prediction_features(
            self.locations,
            **{
                **self.base_input,
                "city": None,
                "zip_code": None,
                "bedrooms": None,
                "bathrooms": None,
                "lot_area_acres": None,
            },
        )

        self.assertTrue(pd.isna(features.loc[0, "city"]))
        self.assertTrue(pd.isna(features.loc[0, "zip_code"]))
        self.assertTrue(pd.isna(features.loc[0, "lot_area_acres"]))
        self.assertTrue(np.isfinite(predict_price(self.production_model, features)))

    def test_rejects_unseen_locations_and_invalid_measurements(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside model training coverage"):
            build_prediction_features(
                self.locations,
                **{**self.base_input, "state": "ALASKA"},
            )
        with self.assertRaisesRegex(ValueError, "ZIP code must contain"):
            build_prediction_features(
                self.locations,
                **{**self.base_input, "zip_code": "1234"},
            )
        with self.assertRaisesRegex(ValueError, "Living area must be positive"):
            build_prediction_features(
                self.locations,
                **{**self.base_input, "living_area_sqft": 0},
            )
        with self.assertRaisesRegex(ValueError, "outside model training coverage"):
            build_prediction_features(
                self.locations,
                **{**self.base_input, "zip_code": "99999"},
            )

    def test_saved_artifacts_exist(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())
        self.assertTrue(DEFAULT_LOCATIONS_PATH.is_file())

    def test_selected_production_model_artifact_loads(self) -> None:
        root = Path(__file__).resolve().parents[1]
        evaluation_path = root / "reports" / "improved_evaluation_report.json"
        if evaluation_path.is_file():
            report = json.loads(evaluation_path.read_text(encoding="utf-8"))
            artifact = root / report["production_model_path"]
            model = load_model(artifact)
            self.assertTrue(artifact.is_file())
            self.assertTrue(np.isfinite(predict_price(
                model,
                build_prediction_features(self.locations, **self.base_input),
            )))
            if report["improvement_accepted"]:
                self.assertEqual(artifact.name, "kaggle_improved_model.joblib")
        else:
            self.assertTrue(DEFAULT_MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
