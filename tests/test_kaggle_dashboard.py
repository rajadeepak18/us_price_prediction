import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class KaggleDashboardTests(unittest.TestCase):
    def test_dashboard_pages_render_without_errors(self) -> None:
        script = Path(__file__).resolve().parents[1] / "app" / "kaggle_app.py"
        app = AppTest.from_file(str(script), default_timeout=60).run()
        self.assertEqual(
            len(app.exception),
            0,
            msg=f"Dashboard raised: {[error.message for error in app.exception]}",
        )

        for page in (
            "Home",
            "House Price Prediction",
            "Data Analysis",
            "Model Performance",
            "Dataset Information",
            "About Project",
        ):
            app.sidebar.radio[0].set_value(page).run()
            self.assertEqual(
                len(app.exception),
                0,
                msg=f"{page} raised: {[error.message for error in app.exception]}",
            )

    def test_prediction_form_runs_the_saved_pipeline(self) -> None:
        script = Path(__file__).resolve().parents[1] / "app" / "kaggle_app.py"
        app = AppTest.from_file(str(script), default_timeout=60).run()
        app.sidebar.radio[0].set_value("House Price Prediction").run()
        app.button[0].click().run()

        self.assertEqual(
            len(app.exception),
            0,
            msg=f"Prediction page raised: {[error.message for error in app.exception]}",
        )
        self.assertTrue(app.success)
        self.assertTrue(
            any(metric.label == "Estimated house price" for metric in app.metric)
        )
        self.assertTrue(
            any("Comparable properties used" == metric.label for metric in app.metric)
        )
        self.assertTrue(any("Approximate empirical range" in value.value for value in app.info))

    def test_state_selection_updates_city_and_zip_options(self) -> None:
        from src.kaggle_prediction_service import (
            available_cities,
            available_states,
            available_zip_codes,
            load_location_inventory,
        )

        script = Path(__file__).resolve().parents[1] / "app" / "kaggle_app.py"
        locations = load_location_inventory()
        app = AppTest.from_file(str(script), default_timeout=60).run()
        app.sidebar.radio[0].set_value("House Price Prediction").run()

        state_widget = next(
            widget for widget in app.selectbox
            if widget.label == "State / jurisdiction"
        )
        self.assertGreater(len(state_widget.options), 1)
        self.assertIn("TEXAS", state_widget.options)
        state_widget.set_value("TEXAS")
        app.run()

        city_widget = next(
            widget for widget in app.selectbox if widget.label.startswith("City")
        )
        zip_widget = next(
            widget for widget in app.selectbox if widget.label.startswith("ZIP code")
        )
        self.assertEqual(
            set(city_widget.options[1:]),
            set(available_cities(locations, "TEXAS")),
        )
        expected_zips = available_zip_codes(locations, "TEXAS")
        self.assertTrue(set(zip_widget.options[1:]).issubset(set(expected_zips)))
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
