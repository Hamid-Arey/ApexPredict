"""Read and validate the documented, race-result CSV format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "season", "round", "race_name", "date", "circuit_id", "driver_id",
    "driver_name", "constructor_id", "constructor_name", "grid",
    "position", "points", "status",
]


class DataValidationError(ValueError):
    """The supplied race history cannot be safely used for modelling."""


def load_results(path: str | Path) -> pd.DataFrame:
    """Load result rows, preserving full races and rejecting ambiguous history.

    ``position`` means the final classified position, including nonfinishers.
    ``grid=0`` is permitted for a pit-lane or unallocated historical start.
    """
    try:
        frame = pd.read_csv(path, dtype={name: "string" for name in (
            "race_name", "circuit_id", "driver_id", "driver_name",
            "constructor_id", "constructor_name", "status",
        )})
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise DataValidationError(f"Could not read race CSV: {exc}") from exc
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise DataValidationError(f"Missing required CSV columns: {', '.join(missing)}")
    frame = frame[REQUIRED_COLUMNS].copy()
    if frame.empty:
        raise DataValidationError("Race CSV contains no result rows.")
    if frame.isna().any().any():
        columns = frame.columns[frame.isna().any()].tolist()
        raise DataValidationError(f"Missing values in: {', '.join(columns)}")
    for name in ("race_name", "circuit_id", "driver_id", "driver_name", "constructor_id", "constructor_name", "status"):
        frame[name] = frame[name].astype(str).str.strip()
        if frame[name].eq("").any():
            raise DataValidationError(f"Column '{name}' contains blank values.")
    for name in ("season", "round", "grid", "position", "points"):
        values = pd.to_numeric(frame[name], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise DataValidationError(f"Column '{name}' must contain finite numbers.")
        if name != "points" and not np.equal(values, np.floor(values)).all():
            raise DataValidationError(f"Column '{name}' must contain whole numbers.")
        frame[name] = values.astype(float if name == "points" else int)
    if not frame["season"].between(1950, 2100).all():
        raise DataValidationError("Season must be between 1950 and 2100.")
    if (frame["round"] < 1).any() or (frame["position"] < 1).any():
        raise DataValidationError("Round and final position must be positive.")
    if not frame["grid"].between(0, 60).all() or (frame["points"] < 0).any():
        raise DataValidationError("Grid must be between 0 and 60; points cannot be negative.")
    parsed_dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        raise DataValidationError("Race dates must use YYYY-MM-DD format.")
    if (parsed_dates.dt.year != frame["season"]).any():
        raise DataValidationError("Each race date must belong to its season.")
    frame["date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    event_keys = ["season", "round"]
    if frame.duplicated(event_keys + ["driver_id"]).any():
        raise DataValidationError("A driver appears more than once in the same race.")
    if frame.duplicated(event_keys + ["position"]).any():
        raise DataValidationError("Final classified positions must be unique within a race.")
    events = frame.groupby(event_keys, sort=False)
    if not events.size().between(2, 60).all():
        raise DataValidationError("Each race needs between 2 and 60 driver results.")
    for _, event in events:
        if set(event["position"]) != set(range(1, len(event) + 1)):
            raise DataValidationError("Each race needs complete classified positions from 1 through its field size.")
    winners = frame["position"].eq(1).groupby([frame["season"], frame["round"]]).sum()
    if not winners.eq(1).all():
        raise DataValidationError("Each race must have exactly one winner (position 1).")
    for name in ("race_name", "date", "circuit_id"):
        if events[name].nunique().gt(1).any():
            raise DataValidationError(f"Each race must have one consistent '{name}'.")
    return frame.sort_values(["date", "season", "round", "position"], kind="stable").reset_index(drop=True)

