"""Chronological feature snapshots: a result only informs later events."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "grid_fraction", "front_row", "driver_form", "driver_points_form",
    "driver_win_rate", "driver_podium_rate", "constructor_form",
    "constructor_points_form", "circuit_form", "experience",
]


@dataclass
class HistoryState:
    """Only completed events are stored here; there are no driver ID features."""

    driver_results: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=5)))
    constructor_results: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=10)))
    circuit_results: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=5)))
    starts: dict = field(default_factory=lambda: defaultdict(int))
    wins: dict = field(default_factory=lambda: defaultdict(int))
    podiums: dict = field(default_factory=lambda: defaultdict(int))

    @staticmethod
    def _mean(history: list | deque, index: int, default: float) -> float:
        return float(np.mean([row[index] for row in history])) if history else default

    def features(self, driver_id: str, constructor_id: str, circuit_id: str,
                 grid: int, field_size: int) -> dict[str, float]:
        driver = self.driver_results[driver_id]
        constructor = self.constructor_results[constructor_id]
        circuit = self.circuit_results[(driver_id, circuit_id)]
        starts = self.starts[driver_id]
        # Weak priors let debutants receive a forecast without inventing wins.
        denominator = starts + 10
        effective_grid = grid if grid > 0 else field_size + 1
        return {
            "grid_fraction": float((effective_grid - 1) / max(field_size - 1, 1)),
            "front_row": float(0 < grid <= 2),
            "driver_form": self._mean(driver, 0, 0.5),
            "driver_points_form": self._mean(driver, 1, 0.15),
            "driver_win_rate": float((self.wins[driver_id] + 0.5) / denominator),
            "driver_podium_rate": float((self.podiums[driver_id] + 1.5) / denominator),
            "constructor_form": self._mean(constructor, 0, 0.5),
            "constructor_points_form": self._mean(constructor, 1, 0.15),
            "circuit_form": self._mean(circuit, 0, self._mean(driver, 0, 0.5)),
            "experience": float(np.log1p(starts)),
        }

    def update(self, event: pd.DataFrame) -> None:
        size = len(event)
        for row in event.itertuples(index=False):
            # One means the best finishing position; zero means the last.
            performance = float(1 - (row.position - 1) / max(size - 1, 1))
            value = (performance, float(row.points) / 26.0)
            self.driver_results[row.driver_id].append(value)
            self.constructor_results[row.constructor_id].append(value)
            self.circuit_results[(row.driver_id, row.circuit_id)].append(value)
            self.starts[row.driver_id] += 1
            self.wins[row.driver_id] += int(row.position == 1)
            self.podiums[row.driver_id] += int(row.position <= 3)


def build_training_features(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return pre-race numerical features, winner labels, and aligned result rows.

    All drivers' feature rows for an event are computed first. Only then is the
    complete event applied to the history. This avoids both future-event leakage
    and within-event constructor leakage. Actual starting grid is known before
    the race; final position, points and status never appear as current inputs.
    """
    ordered = results.sort_values(["date", "season", "round", "position"], kind="stable").reset_index(drop=True)
    state = HistoryState()
    rows: list[dict[str, float]] = []
    for _, event in ordered.groupby(["date", "season", "round"], sort=False):
        for row in event.itertuples(index=False):
            rows.append(state.features(row.driver_id, row.constructor_id, row.circuit_id, int(row.grid), len(event)))
        state.update(event)
    return (
        pd.DataFrame(rows, columns=FEATURE_COLUMNS, dtype=float),
        ordered["position"].eq(1).astype(int).rename("winner"),
        ordered,
    )


def completed_history(results: pd.DataFrame) -> HistoryState:
    """Construct the state available after the latest result in the dataset."""
    state = HistoryState()
    ordered = results.sort_values(["date", "season", "round", "position"], kind="stable")
    for _, event in ordered.groupby(["date", "season", "round"], sort=False):
        state.update(event)
    return state
