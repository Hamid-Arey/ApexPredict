"""Tests that also run without installing the scientific Python dependencies."""

import csv
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from apex_predict.demo import generate_demo
from apex_predict.ingest import fetch_results, fetch_season
from apex_predict.portable import PreviewPredictor, validate_csv
from apex_predict.service import PredictionService


def api_page(results, total):
    return {
        "MRData": {
            "total": str(total),
            "RaceTable": {
                "Races": [
                    {
                        "season": "2024",
                        "round": "1",
                        "raceName": "Test Grand Prix",
                        "date": "2024-03-02",
                        "Circuit": {"circuitId": "test_circuit"},
                        "Results": results,
                    }
                ] if results else [],
            },
        }
    }


def api_result(number):
    return {
        "Driver": {"driverId": f"driver_{number}", "givenName": "Driver", "familyName": str(number)},
        "Constructor": {"constructorId": "test_team", "name": "Test Team"},
        "grid": str(number),
        "position": str(number),
        "points": "0",
        "status": "Finished",
    }


class DemoDatasetTests(unittest.TestCase):
    def test_generator_is_reproducible_and_explicitly_synthetic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "races.csv"
            generate_demo(path)
            original = path.read_bytes()
            generate_demo(path)
            self.assertEqual(path.read_bytes(), original)
            metadata = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["kind"], "demo")
            self.assertIn("synthetic", metadata["description"].lower())
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 66 * 20)
            events = {(row["season"], row["round"]) for row in rows}
            self.assertEqual(len(events), 66)
            for season, race_round in events:
                event = [row for row in rows if (row["season"], row["round"]) == (season, race_round)]
                self.assertEqual(sum(row["position"] == "1" for row in event), 1)
                self.assertEqual(len({row["driver_id"] for row in event}), 20)


class HistoricalImportTests(unittest.TestCase):
    @patch("apex_predict.ingest.time.sleep")
    @patch("apex_predict.ingest._get_json")
    def test_pagination_merges_results_split_across_pages(self, get_json, _sleep):
        get_json.side_effect = [
            api_page([api_result(1), api_result(2)], 4),
            api_page([api_result(3), api_result(4)], 4),
        ]
        rows = fetch_season(2024)
        self.assertEqual([row["driver_id"] for row in rows], [f"driver_{i}" for i in range(1, 5)])
        self.assertIn("offset=0", get_json.call_args_list[0].args[0])
        self.assertIn("offset=2", get_json.call_args_list[1].args[0])

    @patch("apex_predict.ingest.time.sleep")
    @patch("apex_predict.ingest._get_json")
    def test_incomplete_paginated_season_is_rejected(self, get_json, _sleep):
        get_json.side_effect = [api_page([api_result(1)], 4), api_page([], 4)]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            fetch_season(2024)

    @patch("apex_predict.ingest.fetch_season", side_effect=RuntimeError("offline"))
    def test_download_failure_preserves_existing_data(self, _fetch):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "races.csv"
            path.write_bytes(b"existing dataset")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                fetch_results(2024, 2024, path)
            self.assertEqual(path.read_bytes(), b"existing dataset")

    @patch("apex_predict.ingest.time.sleep")
    @patch("apex_predict.ingest.fetch_season")
    def test_later_season_failure_does_not_activate_partial_import(self, fetch, _sleep):
        fetch.side_effect = [[{"partial": "season"}], RuntimeError("second season failed")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "races.csv"
            path.write_bytes(b"original complete dataset")
            metadata = path.with_name("metadata.json")
            metadata.write_text('{"kind":"demo"}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "second season failed"):
                fetch_results(2023, 2024, path)
            self.assertEqual(path.read_bytes(), b"original complete dataset")
            self.assertEqual(json.loads(metadata.read_text(encoding="utf-8"))["kind"], "demo")


class PreviewForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "races.csv"
        generate_demo(cls.path)
        cls.predictor = PreviewPredictor(cls.path)
        cls.entries = [
            {"driver_id": "max_verstappen", "grid": 1},
            {"driver_id": "norris", "grid": 2},
            {"driver_id": "leclerc", "grid": 3},
            {"driver_id": "hamilton", "grid": 4},
        ]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_preview_probabilities_form_one_winner_distribution(self):
        forecast = self.predictor.predict(self.entries, "monza")
        probabilities = [row["win_probability"] for row in forecast["predictions"]]
        self.assertEqual(len(probabilities), 4)
        self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities))
        self.assertAlmostEqual(sum(probabilities), 1)
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertEqual(self.predictor.model_info["engine"], "heuristic")
        self.assertFalse(self.predictor.model_info["is_trained"])

    def test_invalid_forecasts_are_rejected(self):
        scenarios = [
            self.entries[:1],
            [self.entries[0], {**self.entries[1], "driver_id": "max_verstappen"}],
            [self.entries[0], {**self.entries[1], "grid": 1}],
            [{**self.entries[0], "grid": -1}, self.entries[1]],
            [{**self.entries[0], "grid": 61}, self.entries[1]],
            [{**self.entries[0], "grid": True}, self.entries[1]],
            [{**self.entries[0], "grid": 1.5}, self.entries[1]],
            [{**self.entries[0], "driver_id": "unknown"}, self.entries[1]],
            [{**self.entries[0], "constructor_id": "unknown"}, self.entries[1]],
        ]
        for entries in scenarios:
            with self.subTest(entries=entries):
                with self.assertRaises(ValueError):
                    self.predictor.predict(entries, "monza")
        with self.assertRaises(ValueError):
            self.predictor.predict(self.entries, "unknown_circuit")

    def test_final_race_outcomes_do_not_change_prior_or_current_forecast(self):
        with self.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        latest = max((row["season"], int(row["round"])) for row in rows)
        for row in rows:
            if (row["season"], int(row["round"])) == latest:
                row["position"] = str(21 - int(row["position"]))
                row["points"] = "0"
        alternate = self.path.with_name("changed.csv")
        with alternate.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        changed = PreviewPredictor(alternate)
        original_evaluation = self.predictor.model_info["evaluation"]
        changed_evaluation = changed.model_info["evaluation"]
        self.assertEqual(original_evaluation[:-1], changed_evaluation[:-1])
        self.assertEqual(original_evaluation[-1]["predicted_winner"], changed_evaluation[-1]["predicted_winner"])
        self.assertNotEqual(original_evaluation[-1]["actual_winner"], changed_evaluation[-1]["actual_winner"])

    def test_csv_validator_rejects_duplicate_driver_and_missing_header(self):
        with self.assertRaises(ValueError):
            validate_csv(b"season,round\n2024,1\n")
        content = self.path.read_bytes()
        duplicated = content + content.splitlines()[1] + b"\n"
        with self.assertRaises(ValueError):
            validate_csv(duplicated)


class DatasetServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "races.csv"
        generate_demo(self.path)
        self.service = PredictionService(self.path, preview=True)
        self.entries = [
            {"driver_id": "max_verstappen", "grid": 1},
            {"driver_id": "norris", "grid": 2},
        ]

    def tearDown(self):
        self.directory.cleanup()

    def test_dashboard_and_prediction_share_the_active_dataset(self):
        dashboard = self.service.dashboard()
        self.assertEqual(dashboard["dataset"]["kind"], "demo")
        self.assertEqual(dashboard["dataset"]["races"], 66)
        self.assertEqual(dashboard["dataset"]["rows"], 1320)
        self.assertEqual(dashboard["model"]["engine"], "heuristic")
        forecast = self.service.predict(self.entries, "monza")
        self.assertEqual(forecast["context"]["data_kind"], "demo")
        self.assertAlmostEqual(sum(row["win_probability"] for row in forecast["predictions"]), 1)

    def test_invalid_upload_preserves_data_metadata_and_predictor(self):
        original = self.service.export()
        metadata = self.path.with_name("metadata.json").read_bytes()
        predictor = self.service.predictor
        with self.assertRaises(ValueError):
            self.service.replace_data(b"season,round\n2024,1\n")
        self.assertEqual(self.service.export(), original)
        self.assertEqual(self.path.with_name("metadata.json").read_bytes(), metadata)
        self.assertIs(self.service.predictor, predictor)
        self.assertTrue(self.service.predict(self.entries, "monza")["predictions"])

    def test_candidate_training_failure_preserves_the_active_state(self):
        original = self.service.export()
        metadata = self.path.with_name("metadata.json").read_bytes()
        predictor = self.service.predictor
        with patch.object(self.service, "_build_predictor", side_effect=ValueError("candidate training failed")):
            with self.assertRaisesRegex(ValueError, "candidate training failed"):
                self.service.replace_data(original)
        self.assertEqual(self.service.export(), original)
        self.assertEqual(self.path.with_name("metadata.json").read_bytes(), metadata)
        self.assertIs(self.service.predictor, predictor)

    def test_successful_upload_replaces_forecasts_and_marks_source_unverified(self):
        replacement = self.service.export().replace(b"Max Verstappen", b"Example Driver")
        result = self.service.replace_data(replacement)
        self.assertEqual(result["dataset"]["kind"], "custom")
        self.assertIn("not verified", result["dataset"]["source"])
        self.assertEqual(self.service.export(), replacement)
        forecast = self.service.predict(self.entries, "monza")
        driver = next(row for row in forecast["predictions"] if row["driver_id"] == "max_verstappen")
        self.assertEqual(driver["driver_name"], "Example Driver")
        self.assertEqual(forecast["context"]["data_kind"], "custom")
        self.assertEqual(self.service.train()["dataset"]["kind"], "custom")

    def test_filesystem_commit_failure_preserves_metadata_and_active_model(self):
        original = self.service.export()
        metadata_path = self.path.with_name("metadata.json")
        metadata = metadata_path.read_bytes()
        predictor = self.service.predictor
        replace = os.replace

        def deny_active_dataset(source, destination):
            if Path(destination) == self.path:
                raise PermissionError("Active dataset is locked")
            return replace(source, destination)

        with patch("apex_predict.service.os.replace", side_effect=deny_active_dataset):
            with self.assertRaises(PermissionError):
                self.service.replace_data(original)
        self.assertEqual(self.service.export(), original)
        self.assertEqual(metadata_path.read_bytes(), metadata)
        self.assertIs(self.service.predictor, predictor)


if __name__ == "__main__":
    unittest.main()
