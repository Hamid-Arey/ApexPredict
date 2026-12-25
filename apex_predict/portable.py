"""Dependency-free preview. Its fixed form/grid heuristic is NOT a trained ML model."""
from __future__ import annotations

import csv
import io
import math
from collections import defaultdict, deque
from datetime import date
from pathlib import Path

from .demo import FIELDS


def validate_csv(content: bytes) -> list[dict]:
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        if not reader.fieldnames or set(FIELDS) - set(reader.fieldnames):
            raise ValueError("CSV must include: " + ", ".join(FIELDS))
        rows = []
        events: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for line, raw in enumerate(reader, 2):
            if None in raw:
                raise ValueError(f"CSV row {line} has extra fields.")
            row = {key: (raw.get(key) or "").strip() for key in FIELDS}
            if not all(row.values()):
                raise ValueError(f"CSV row {line} contains missing values.")
            for key in ("season", "round", "grid", "position"):
                number = float(row[key])
                if not math.isfinite(number) or number != int(number):
                    raise ValueError(f"'{key}' must be a finite whole number (row {line}).")
                row[key] = int(number)
            row["points"] = float(row["points"])
            if not math.isfinite(row["points"]) or row["points"] < 0:
                raise ValueError(f"Points must be a finite nonnegative number (row {line}).")
            if not 1950 <= row["season"] <= 2100 or row["round"] < 1 or row["position"] < 1:
                raise ValueError(f"Invalid season, round or position (row {line}).")
            if not 0 <= row["grid"] <= 60:
                raise ValueError(f"Starting grid must be between 0 and 60 (row {line}).")
            parsed = date.fromisoformat(row["date"])
            if parsed.isoformat() != row["date"] or parsed.year != row["season"]:
                raise ValueError(f"Date must be YYYY-MM-DD and belong to its season (row {line}).")
            if any(len(str(row[key])) > 200 for key in FIELDS):
                raise ValueError(f"CSV row {line} contains an excessively long value.")
            rows.append(row)
            events[(row["season"], row["round"])].append(row)
        if len(events) < 6:
            raise ValueError("Provide at least 6 complete races for chronological evaluation.")
        for event in events.values():
            size = len(event)
            if not 2 <= size <= 60:
                raise ValueError("Every race must contain between 2 and 60 driver results.")
            if len({r["driver_id"] for r in event}) != size:
                raise ValueError("A driver appears more than once in the same race.")
            if {r["position"] for r in event} != set(range(1, size + 1)):
                raise ValueError("Every race needs complete, unique classified positions 1 through field size.")
            for key in ("race_name", "date", "circuit_id"):
                if len({r[key] for r in event}) != 1:
                    raise ValueError(f"Each race must have one consistent {key}.")
        return sorted(rows, key=lambda r: (r["date"], r["season"], r["round"], r["position"]))
    except (UnicodeError, csv.Error, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid UTF-8 race CSV: {exc}") from exc


def group_events(rows: list[dict]) -> list[list[dict]]:
    events: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        events.setdefault((row["season"], row["round"]), []).append(row)
    return list(events.values())


class FormState:
    def __init__(self):
        self.driver = defaultdict(lambda: deque(maxlen=5))
        self.team = defaultdict(lambda: deque(maxlen=10))
        self.circuit = defaultdict(lambda: deque(maxlen=5))

    @staticmethod
    def mean(values, default=.5):
        return sum(values) / len(values) if values else default

    def scores(self, entries: list[dict], circuit_id: str) -> list[float]:
        size = len(entries)
        scores = []
        for row in entries:
            grid = row["grid"] or size + 1
            scores.append(4.0 * (1 - (grid - 1) / max(size - 1, 1))
                          + 3.0 * self.mean(self.driver[row["driver_id"]])
                          + 1.5 * self.mean(self.team[row["constructor_id"]])
                          + .6 * self.mean(self.circuit[(row["driver_id"], circuit_id)]))
        # Stable softmax produces one categorical winner distribution per race.
        weights = [math.exp(score - max(scores)) for score in scores]
        return [weight / sum(weights) for weight in weights]

    def update(self, event: list[dict]):
        for row in event:
            performance = 1 - (row["position"] - 1) / max(len(event) - 1, 1)
            self.driver[row["driver_id"]].append(performance)
            self.team[row["constructor_id"]].append(performance)
            self.circuit[(row["driver_id"], row["circuit_id"])].append(performance)


class PreviewPredictor:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows = validate_csv(self.path.read_bytes())
        self.events = group_events(self.rows)
        self.drivers = {row["driver_id"]: row for row in self.rows}
        self.state = FormState()
        cutoff = max(4, int(len(self.events) * .8))
        evaluation, losses, briers = [], [], []
        for index, event in enumerate(self.events):
            if index >= cutoff:
                probabilities = self.state.scores(event, event[0]["circuit_id"])
                order = sorted(range(len(event)), key=lambda k: (-probabilities[k], event[k]["grid"] or len(event) + 1, event[k]["driver_id"]))
                winner_index = next(k for k, row in enumerate(event) if row["position"] == 1)
                winner, pick = event[winner_index], event[order[0]]
                pole = min(event, key=lambda row: (row["grid"] or len(event) + 1, row["driver_id"]))
                evaluation.append({"race_name": event[0]["race_name"], "date": event[0]["date"],
                    "season": event[0]["season"], "round": event[0]["round"],
                    "predicted_winner": pick["driver_name"], "actual_winner": winner["driver_name"],
                    "correct": pick["driver_id"] == winner["driver_id"],
                    "top3_correct": winner_index in order[:3],
                    "baseline_correct": pole["driver_id"] == winner["driver_id"],
                    "winner_probability": probabilities[order[0]]})
                losses.append(-math.log(max(probabilities[winner_index], 1e-15)))
                briers.append(sum((p - (k == winner_index)) ** 2 for k, p in enumerate(probabilities)))
            self.state.update(event)
        count = len(evaluation)
        self.model_info = {
            "name": "Form + grid preview", "engine": "heuristic", "is_trained": False,
            "trained_races": cutoff, "validation_races": count,
            "winner_accuracy": sum(r["correct"] for r in evaluation) / count,
            "top3_accuracy": sum(r["top3_correct"] for r in evaluation) / count,
            "baseline_accuracy": sum(r["baseline_correct"] for r in evaluation) / count,
            "log_loss": sum(losses) / count, "brier_score": sum(briers) / count,
            "features": ["Starting grid", "Driver form (last 5)", "Constructor form (last 10)", "Circuit form"],
            "evaluation": evaluation,
            "evaluation_method": "Chronological final 20% of races; fixed heuristic, no fitting. Prior results update after each event.",
            "limitations": "Preview uses fixed weights, not machine learning. Install requirements.txt to use the trained classifier."
        }

    def predict(self, entries: list[dict], circuit_id: str) -> dict:
        if circuit_id not in {r["circuit_id"] for r in self.rows}:
            raise ValueError("Choose a circuit present in the dataset.")
        if not isinstance(entries, list) or not 2 <= len(entries) <= 30:
            raise ValueError("Provide between 2 and 30 drivers.")
        enriched, seen_drivers, seen_grids = [], set(), set()
        known_teams = {row["constructor_id"]: row["constructor_name"] for row in self.rows}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Every grid entry must be an object.")
            driver_id = entry.get("driver_id")
            if not isinstance(driver_id, str) or driver_id not in self.drivers or driver_id in seen_drivers:
                raise ValueError("Every driver must be known and appear only once.")
            grid = entry.get("grid")
            if isinstance(grid, bool) or not isinstance(grid, int) or not 1 <= grid <= 30:
                raise ValueError("Grid positions must be whole numbers from 1 to 30.")
            if grid and grid in seen_grids:
                raise ValueError("Starting positions must be unique. Multiple pit-lane starts (0) are allowed.")
            row = dict(self.drivers[driver_id])
            constructor_id = entry.get("constructor_id") or row["constructor_id"]
            if not isinstance(constructor_id, str) or constructor_id not in known_teams:
                raise ValueError("Choose a constructor present in the dataset.")
            row.update(grid=grid, constructor_id=constructor_id, constructor_name=known_teams[constructor_id])
            enriched.append(row)
            seen_drivers.add(driver_id)
            if grid:
                seen_grids.add(grid)
        probabilities = self.state.scores(enriched, circuit_id)
        predictions = [{key: row[key] for key in ("driver_id", "driver_name", "constructor_id", "constructor_name", "grid")}
                       | {"win_probability": probability} for row, probability in zip(enriched, probabilities)]
        predictions.sort(key=lambda row: (-row["win_probability"], row["grid"], row["driver_id"]))
        for index, row in enumerate(predictions, 1):
            row["predicted_position"] = index
        return {"predictions": predictions, "circuit_id": circuit_id,
                "disclaimer": "Fixed form/grid heuristic preview; winner shares are uncalibrated estimates. Ranking is not a full finishing-order model."}
