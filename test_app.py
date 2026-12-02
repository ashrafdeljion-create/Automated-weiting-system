import os
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import pandas as pd
import pyreadstat
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_modular_benchmark_file_routes_source_and_exports_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            survey_path = os.path.join(temp_dir, "survey.sav")
            pyreadstat.write_sav(
                pd.DataFrame({"sex": ["Female"] * 8 + ["Male"] * 2}),
                survey_path,
            )
            with open(survey_path, "rb") as survey_file:
                survey_bytes = survey_file.read()

        benchmark = {
            "source_name": "StatsSA_MYPE_2026",
            "release_year": 2026,
            "universe_definition": "Adults 18+",
            "marginal_targets": {
                "Sex": {"Female": 0.5, "Male": 0.5},
            },
        }
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.session_state["benchmark_source"] = "Upload modular benchmark sources"
        app.session_state["weighting_method"] = "Raking / RIM (IPF)"
        app.session_state["modular_variables"] = ["sex"]
        app.file_uploader[0].set_value(
            ("survey.sav", survey_bytes, "application/octet-stream")
        ).run()
        app.file_uploader[1].set_value(
            (
                "mype.json",
                json.dumps(benchmark).encode("utf-8"),
                "application/json",
            )
        ).run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(app.success)
        self.assertEqual(len(app.download_button), 4)

    def test_custom_weighting_methods_render_diagnostics_and_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            survey_path = os.path.join(temp_dir, "survey.sav")
            pyreadstat.write_sav(
                pd.DataFrame(
                    {
                        "sex": ["Female"] * 8 + ["Male"] * 2,
                        "age_group": ["20-29"] * 5 + ["30-39"] * 5,
                    }
                ),
                survey_path,
                column_labels={
                    "sex": "Respondent sex",
                    "age_group": "Age group",
                },
            )
            with open(survey_path, "rb") as survey_file:
                survey_bytes = survey_file.read()

        methods = [
            "Post-stratification (joint cells)",
            "Raking / RIM (IPF)",
            "Linear / GREG calibration (Samplics)",
            "Logit calibration (bounded)",
        ]
        for method in methods:
            with self.subTest(method=method):
                app = AppTest.from_file("app.py", default_timeout=30).run()
                app.session_state["benchmark_source"] = "Enter target percentages"
                app.session_state["weighting_method"] = method
                app.session_state["custom_variables"] = ["sex"]
                app.file_uploader[0].set_value(
                    ("survey.sav", survey_bytes, "application/octet-stream")
                ).run()
                self.assertFalse(app.exception)

                app.button[0].click().run()

                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(app.success)
                self.assertGreaterEqual(len(app.metric), 6)
                self.assertEqual(len(app.download_button), 4)

    def test_target_csv_uploader_is_visible_before_variable_selection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            survey_path = os.path.join(temp_dir, "survey.sav")
            pyreadstat.write_sav(
                pd.DataFrame({"sex": ["Female"] * 8 + ["Male"] * 2}),
                survey_path,
            )
            with open(survey_path, "rb") as survey_file:
                survey_bytes = survey_file.read()

        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.session_state["benchmark_source"] = "Upload target CSV"
        app.session_state["weighting_method"] = "Raking / RIM (IPF)"
        app.session_state["custom_variables"] = []
        app.file_uploader[0].set_value(
            ("survey.sav", survey_bytes, "application/octet-stream")
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 2)

        app.multiselect(key="custom_variables").select("sex").run()
        target_csv = (
            b"variable,category,target_percent\n"
            b"sex,Female,50\n"
            b"sex,Male,50\n"
        )
        app.file_uploader[1].set_value(
            ("targets.csv", target_csv, "text/csv")
        ).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(app.success)

    def test_margin_csv_explains_method_and_works_with_raking(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            survey_path = os.path.join(temp_dir, "survey.sav")
            survey_data = pd.DataFrame(
                [
                    {"E8_NEW": age_group, "E2": sex}
                    for age_group, sex in product(range(1, 7), (1, 2))
                ]
            )
            pyreadstat.write_sav(survey_data, survey_path)
            with open(survey_path, "rb") as survey_file:
                survey_bytes = survey_file.read()

        target_bytes = Path(__file__).with_name("Target.csv").read_bytes()
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.session_state["benchmark_source"] = "Upload target CSV"
        app.session_state["weighting_method"] = "Post-stratification (joint cells)"
        app.session_state["custom_variables"] = []
        app.file_uploader[0].set_value(
            ("survey.sav", survey_bytes, "application/octet-stream")
        ).run()
        app.multiselect(key="custom_variables").set_value(["E8_NEW", "E2"]).run()
        app.file_uploader[1].set_value(
            ("Target.csv", target_bytes, "text/csv")
        ).run()

        self.assertTrue(
            any("Raking / RIM or calibration" in item.value for item in app.error)
        )

        app.selectbox(key="weighting_method").select("Raking / RIM (IPF)").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(app.success)


if __name__ == "__main__":
    unittest.main()
