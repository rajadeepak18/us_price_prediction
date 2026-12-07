import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_pages_charts_and_prediction_form_render(self) -> None:
        script = Path(__file__).resolve().parents[1] / "app" / "app.py"
        app = AppTest.from_file(str(script), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get("plotly_chart")), 1)

        expected_charts = {
            "House price prediction": 0,
            "Data analysis": 3,
            "Model performance": 1,
            "About project": 0,
            "Home dashboard": 1,
        }
        for page, chart_count in expected_charts.items():
            app.sidebar.radio[0].set_value(page).run()
            self.assertEqual(
                len(app.exception),
                0,
                msg=f"{page} raised: {[error.message for error in app.exception]}",
            )
            self.assertEqual(len(app.get("plotly_chart")), chart_count)

            if page == "House price prediction":
                app.button[0].click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(
                    any(
                        metric.label == "Estimated 2026 sale price"
                        for metric in app.metric
                    )
                )
                self.assertTrue(app.success)


if __name__ == "__main__":
    unittest.main()
