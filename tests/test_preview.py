"""Exercise portable forecasting without installing the optional ML stack."""

import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from apex_predict.demo import FIELDS
from apex_predict.portable import FormState, PreviewPredictor


def make_rows():
    rows = []
    for event in range(10):
        for index, driver in enumerate(("driver_z", "driver_a", "driver_c", "driver_d")):
            position = (index + event) % 4 + 1
            rows.append({
                "season": 2024, "round": event + 1,
                "race_name": f"Fixture Race {event + 1}",
                "date": (date(2024, 3, 1) + timedelta(days=event * 14)).isoformat(),
                "circuit_id": "fixture", "driver_id": driver, "driver_name": driver.title(),
                "constructor_id": f"team_{index // 2}", "constructor_name": f"Team {index // 2}",
                "grid": index + 1, "position": position,
                "points": (25, 18, 15, 12)[position - 1], "status": "Finished",
            })
    return rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "races.csv"
        self.rows = make_rows()
        write_rows(self.path, self.rows)

    def test_constructor_scenario_does_not_mutate_default_history(self):
        predictor = PreviewPredictor(self.path)
        entries = [{"driver_id": row["driver_id"], "grid": row["grid"]} for row in self.rows[:4]]
        before = predictor.predict(entries, "fixture")
        scenario = [dict(row) for row in entries]
        scenario[0]["constructor_id"] = "team_1"
        predictor.predict(scenario, "fixture")
        self.assertEqual(before, predictor.predict(entries, "fixture"))
        self.assertEqual(predictor.drivers["driver_z"]["constructor_id"], "team_0")
        self.assertNotIn("constructor_id", entries[0])

    def test_tied_validation_scores_do_not_use_finishing_order(self):
        # With equal strengths and equal pit-lane starts, the ID tie-breaker
        # must be independent of the final-position ordering in a result CSV.
        for row in self.rows:
            row["grid"] = 0
        write_rows(self.path, self.rows)
        with patch.object(FormState, "scores", return_value=[.25] * 4):
            evaluation = PreviewPredictor(self.path).model_info["evaluation"]
        self.assertTrue(evaluation)
        for event in evaluation:
            self.assertEqual(event["predicted_winner"], "Driver_A")
            self.assertFalse(event["baseline_correct"])

    def test_tied_predictions_do_not_depend_on_request_order(self):
        predictor = PreviewPredictor(self.path)
        entries = [{"driver_id": row["driver_id"], "grid": row["grid"]} for row in self.rows[:4]]
        with patch.object(FormState, "scores", return_value=[.25] * 4):
            forward = predictor.predict(entries, "fixture")["predictions"]
            reversed_input = predictor.predict(entries[::-1], "fixture")["predictions"]
        self.assertEqual([r["driver_id"] for r in forward], [r["driver_id"] for r in reversed_input])


if __name__ == "__main__":
    unittest.main()
