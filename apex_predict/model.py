"""Event-aware winner modelling and an API-friendly forecasting service."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import DataValidationError, load_results
from .features import FEATURE_COLUMNS, build_training_features, completed_history


def _new_estimator() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=110, max_leaf_nodes=7,
        min_samples_leaf=12, l2_regularization=2.0,
        early_stopping=False, random_state=42,
    )


def _normalize(probabilities: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-9, 1)
    return values / values.sum()


def _podium_probabilities(strengths: np.ndarray) -> np.ndarray:
    """Top-three inclusion probability under a Plackett-Luce ranking model.

    This is derived from winner strengths, not a separately calibrated podium
    classifier. The explicit three-place enumeration is small for an F1 grid.
    """
    size = len(strengths)
    if size <= 3:
        return np.ones(size, dtype=float)
    result = strengths.copy()
    for first in range(size):
        first_remaining = max(1.0 - strengths[first], 1e-12)
        for second in range(size):
            if second == first:
                continue
            joint = strengths[first] * strengths[second] / first_remaining
            result[second] += joint
            third_remaining = max(1.0 - strengths[first] - strengths[second], 1e-12)
            for third in range(size):
                if third != first and third != second:
                    result[third] += joint * strengths[third] / third_remaining
    return np.clip(result, 0, 1)


class RacePredictor:
    """Train from a CSV and forecast scenarios after its latest completed race.

    Evaluation holds out whole, chronologically later races. The evaluated
    model is fit on the earlier races only; the production model is then refit
    on all supplied results. No random row split or current finishing position
    is used. Forecasts are exploratory and are not betting recommendations.
    """

    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path)
        self.refresh()

    def refresh(self) -> None:
        results = load_results(self.data_path)
        events = results[["season", "round", "date"]].drop_duplicates().reset_index(drop=True)
        if len(events) < 6:
            raise DataValidationError("At least six complete races are required to train and evaluate the model.")
        x, y, rows = build_training_features(results)
        test_races = max(1, math.ceil(len(events) * 0.2))
        split_index = len(events) - test_races
        training_keys = set(map(tuple, events.iloc[:split_index][["season", "round"]].to_numpy()))
        train_mask = np.array([(row.season, row.round) in training_keys for row in rows.itertuples(index=False)])
        validation_model = _new_estimator().fit(x.loc[train_mask], y.loc[train_mask])
        raw_test = validation_model.predict_proba(x.loc[~train_mask])[:, 1]
        test_rows = rows.loc[~train_mask].copy()
        test_rows["_probability"] = raw_test
        top1: list[float] = []
        top3: list[float] = []
        log_losses: list[float] = []
        brier_scores: list[float] = []
        baseline: list[float] = []
        evaluations: list[dict] = []
        for _, event in test_rows.groupby(["date", "season", "round"], sort=False):
            probabilities = _normalize(event["_probability"].to_numpy())
            actual = event["position"].eq(1).to_numpy()
            # Stable tie-breaking follows grid order and then driver ID.
            driver_ids = event["driver_id"].to_numpy()
            grids = event["grid"].where(event["grid"] > 0, len(event) + 1).to_numpy()
            ranked = np.lexsort((driver_ids, grids, -probabilities))
            winner_index = int(np.flatnonzero(actual)[0])
            correct = float(ranked[0] == winner_index)
            top1.append(correct)
            top3.append(float(winner_index in ranked[:3]))
            log_losses.append(float(-np.log(max(probabilities[winner_index], 1e-12))))
            brier_scores.append(float(np.sum((probabilities - actual.astype(float)) ** 2)))
            pole_index = int(np.lexsort((driver_ids, grids))[0])
            baseline.append(float(pole_index == winner_index))
            actual_winner = event.iloc[winner_index]
            predicted_winner = event.iloc[int(ranked[0])]
            evaluations.append({
                "season": int(actual_winner.season), "round": int(actual_winner["round"]),
                "race_name": str(actual_winner.race_name), "date": str(actual_winner.date),
                "actual_winner": str(actual_winner.driver_name),
                "predicted_winner": str(predicted_winner.driver_name), "correct": bool(correct),
                "winner_probability": round(float(probabilities[int(ranked[0])]), 6),
            })
        metadata_path = self.data_path.with_name("metadata.json")
        provenance: dict[str, Any] = {}
        if metadata_path.exists():
            try:
                loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    provenance = loaded
            except (OSError, ValueError):
                pass
        self.results = results
        self.events = events
        self.provenance = provenance
        self.history = completed_history(results)
        self.model = _new_estimator().fit(x, y)
        self._drivers = self._driver_summaries()
        self._driver_lookup = {row["driver_id"]: row for row in self._drivers}
        self._constructor_lookup = {
            str(row.constructor_id): str(row.constructor_name)
            for row in results.drop_duplicates("constructor_id", keep="last").itertuples(index=False)
        }
        self.model_info = {
            "name": "Histogram gradient boosting", "algorithm": "HistGradientBoostingClassifier",
            "version": "1.0.0", "seed": 42,
            "features": FEATURE_COLUMNS.copy(), "feature_count": len(FEATURE_COLUMNS),
            "training_races": int(split_index), "test_races": int(test_races),
            "train_rows": int(train_mask.sum()), "test_rows": int((~train_mask).sum()),
            "production_training_races": int(len(events)),
            "train_period": {"from": str(events.iloc[0].date), "to": str(events.iloc[split_index - 1].date)},
            "test_period": {"from": str(events.iloc[split_index].date), "to": str(events.iloc[-1].date)},
            "evaluation_method": "Chronological holdout of the latest 20% of complete races; training uses earlier races only. Pre-race form updates after every completed event.",
            "metrics": {
                "top1_accuracy": float(np.mean(top1)), "top3_accuracy": float(np.mean(top3)),
                "log_loss": float(np.mean(log_losses)), "brier_score": float(np.mean(brier_scores)),
                "baseline_accuracy": float(np.mean(baseline)),
            },
            "baseline": {"name": "First starting position", "top1_accuracy": float(np.mean(baseline))},
            "evaluation_races": evaluations,
            "probability_method": "Binary winner scores are normalized across the supplied field; estimates are not calibrated guarantees. Podium chances use a Plackett-Luce ranking assumption.",
            "limitations": [
                "Starting grid must be known; forecasts are for races after the latest dataset result.",
                "Weather, tyre strategy, live telemetry, penalties and mechanical failures are not modelled.",
                "Historical patterns may change after driver transfers and regulation changes.",
            ],
            "data_kind": str(provenance.get("kind", "custom")),
        }

    def _driver_summaries(self) -> list[dict[str, Any]]:
        summaries = []
        for driver_id, driver in self.results.groupby("driver_id", sort=False):
            latest = driver.iloc[-1]
            summaries.append({
                "driver_id": str(driver_id), "driver_name": str(latest.driver_name),
                "constructor_id": str(latest.constructor_id), "constructor_name": str(latest.constructor_name),
                "starts": int(len(driver)), "wins": int(driver.position.eq(1).sum()),
                "podiums": int(driver.position.le(3).sum()), "points": float(driver.points.sum()),
                "average_finish": round(float(driver.position.mean()), 2),
                "recent_form": round(float(driver.tail(5).position.mean()), 2),
                "recent_results": [int(value) for value in driver.tail(5).position],
            })
        return sorted(summaries, key=lambda row: (-row["wins"], -row["points"], row["driver_name"]))

    def dashboard(self) -> dict[str, Any]:
        """Return JSON-ready source information, history and model evaluation."""
        results = self.results
        last_event = results[(results.season == self.events.iloc[-1].season) & (results["round"] == self.events.iloc[-1]["round"])]
        default_grid = []
        ordered_last = last_event.assign(_grid=last_event.grid.where(last_event.grid > 0, len(last_event) + 1)).sort_values(["_grid", "driver_id"])
        for number, row in enumerate(ordered_last.itertuples(index=False), start=1):
            default_grid.append({
                "driver_id": str(row.driver_id), "driver_name": str(row.driver_name),
                "constructor_id": str(row.constructor_id), "constructor_name": str(row.constructor_name),
                "grid": number,
            })
        circuits = []
        for circuit_id, races in results.groupby("circuit_id", sort=False):
            latest = races.iloc[-1]
            circuits.append({
                "circuit_id": str(circuit_id),
                "circuit_name": str(circuit_id).replace("_", " ").title(),
                "race_name": str(latest.race_name),
                "races": int(races[["season", "round"]].drop_duplicates().shape[0]),
            })
        recent_races = []
        for _, event in results.groupby(["date", "season", "round"], sort=False):
            podium = event.sort_values("position").head(3)
            winner = podium.iloc[0]
            recent_races.append({
                "season": int(winner.season), "round": int(winner["round"]),
                "race_name": str(winner.race_name), "date": str(winner.date),
                "circuit_id": str(winner.circuit_id), "winner": str(winner.driver_name),
                "winner_id": str(winner.driver_id), "podium": podium.driver_name.astype(str).tolist(),
            })
        seasons = sorted(int(value) for value in results.season.unique())
        return {
            "overview": {
                "total_races": int(len(self.events)), "total_drivers": int(results.driver_id.nunique()),
                "total_seasons": len(seasons), "seasons": seasons, "total_results": int(len(results)),
                "date_from": str(results.date.min()), "date_to": str(results.date.max()),
                "data_kind": str(self.provenance.get("kind", "custom")),
                "data_source": str(self.provenance.get("source", "User-supplied CSV; provenance not verified")),
            },
            "drivers": self._drivers,
            "constructors": [{"constructor_id": key, "constructor_name": value} for key, value in self._constructor_lookup.items()],
            "circuits": sorted(circuits, key=lambda row: row["circuit_name"]),
            "recent_races": recent_races[-12:][::-1], "model": self.model_info,
            "default_grid": default_grid, "default_circuit": str(last_event.iloc[0].circuit_id),
        }

    def predict(self, entries: list[dict[str, Any]], circuit_id: str) -> dict[str, Any]:
        """Forecast a user-supplied starting field using completed-event history."""
        if not isinstance(entries, list) or not 2 <= len(entries) <= 30:
            raise ValueError("Provide a field of 2 to 30 drivers.")
        known_circuits = set(self.results.circuit_id)
        if circuit_id not in known_circuits:
            raise ValueError("Choose a circuit present in the dataset.")
        seen_drivers: set[str] = set()
        seen_grids: set[int] = set()
        prepared = []
        feature_rows = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Every entry must be an object containing driver_id and grid.")
            driver_id = entry.get("driver_id")
            if not isinstance(driver_id, str) or driver_id not in self._driver_lookup:
                raise ValueError(f"Unknown driver: {driver_id}.")
            if driver_id in seen_drivers:
                raise ValueError(f"Duplicate driver: {driver_id}.")
            grid = entry.get("grid")
            if isinstance(grid, bool) or not isinstance(grid, (int, np.integer)) or not 1 <= grid <= 30:
                raise ValueError("Starting grid positions must be whole numbers from 1 to 30.")
            if int(grid) in seen_grids:
                raise ValueError("Starting grid positions must be unique.")
            driver = self._driver_lookup[driver_id]
            constructor_id = entry.get("constructor_id", driver["constructor_id"])
            if not isinstance(constructor_id, str) or constructor_id not in self._constructor_lookup:
                raise ValueError(f"Unknown constructor: {constructor_id}.")
            seen_drivers.add(driver_id)
            seen_grids.add(int(grid))
            prepared.append({
                "driver_id": driver_id, "driver_name": driver["driver_name"],
                "constructor_id": constructor_id, "constructor_name": self._constructor_lookup[constructor_id],
                "grid": int(grid), "recent_form": driver["recent_form"], "career_wins": driver["wins"],
            })
            feature_rows.append(self.history.features(driver_id, constructor_id, circuit_id, int(grid), len(entries)))
        frame = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS, dtype=float)
        probabilities = _normalize(self.model.predict_proba(frame)[:, 1])
        podium_probabilities = _podium_probabilities(probabilities)
        for index, driver in enumerate(prepared):
            driver["win_probability"] = float(probabilities[index])
            driver["podium_probability"] = float(podium_probabilities[index])
        predictions = sorted(prepared, key=lambda driver: (-driver["win_probability"], driver["grid"], driver["driver_id"]))
        for rank, driver in enumerate(predictions, start=1):
            driver["predicted_position"] = rank
        return {
            "predictions": predictions, "circuit_id": circuit_id, "model_version": "1.0.0",
            "data_kind": str(self.provenance.get("kind", "custom")),
            "as_of": str(self.results.date.max()),
            "disclaimer": "Exploratory statistical estimates; race outcomes are uncertain. Podium chances assume a Plackett-Luce ranking model.",
        }
