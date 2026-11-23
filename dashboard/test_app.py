"""Headless checks for the dashboard. Run from the project folder:
    python -m unittest dashboard/test_app.py

Each test runs the whole app with Streamlit's AppTest and fails on any exception.
Files are hidden or added only for the test and always put back afterwards.
"""
import shutil
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "dashboard" / "app.py")
REPORTS = ROOT / "reports"


def run_app():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    return app


class DashboardTest(unittest.TestCase):
    def test_all_files_present(self):
        app = run_app()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(len(app.tabs), 4)

    def test_part2_missing(self):
        path = REPORTS / "part2_baseline.json"
        hidden = path.with_suffix(".hidden")
        if not path.exists():
            self.skipTest("part2_baseline.json is not present")
        path.rename(hidden)
        try:
            app = run_app()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any("Rithik" in i.value for i in app.info))
        finally:
            hidden.rename(path)

    def test_part3_present(self):
        if not (REPORTS / "part3_combined.json").exists():
            self.skipTest("part3_combined.json is not present")
        app = run_app()
        self.assertFalse(app.exception, app.exception)
        self.assertTrue(any("Hypothesis" in w.value for w in list(app.warning) + list(app.success)))

    def test_part3_missing(self):
        path = REPORTS / "part3_combined.json"
        if not path.exists():
            self.skipTest("part3_combined.json is not present")
        hidden = path.with_suffix(".hidden")
        path.rename(hidden)
        try:
            app = run_app()
            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any("Akshit" in i.value for i in app.info))
        finally:
            hidden.rename(path)

if __name__ == "__main__":
    unittest.main()
