"""One application contract shared by the FastAPI and standard-library servers."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from .demo import CIRCUITS, DRIVERS, generate_demo
from .portable import PreviewPredictor, group_events, validate_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "races.csv"
MAX_UPLOAD = 8 * 1024 * 1024


def ml_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("pandas", "numpy", "sklearn"))


def _atomic_write(path: Path, content: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".upload-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class PredictionService:
    def __init__(self, data_path: Path | str | None = None, preview: bool = False):
        self.path = Path(data_path) if data_path else DEFAULT_DATA
        if not self.path.exists():
            if data_path is not None:
                raise FileNotFoundError(f"Dataset does not exist: {self.path}")
            generate_demo(self.path)
        self.preview = preview or not ml_available()
        self.lock = threading.RLock()
        self.rows = validate_csv(self.path.read_bytes())
        self.predictor = self._build_predictor(self.path)

    def _build_predictor(self, path: Path):
        if self.preview:
            return PreviewPredictor(path)
        from .model import RacePredictor
        return RacePredictor(path)

    def _metadata(self):
        try:
            metadata = json.loads(self.path.with_name("metadata.json").read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                return {}
            return metadata
        except (OSError, ValueError):
            return {}

    def _model(self):
        model = dict(self.predictor.model_info)
        metrics = model.get("metrics", {})
        model.update(
            engine="heuristic" if self.preview else "machine_learning",
            is_trained=not self.preview,
            trained_races=model.get("trained_races", model.get("training_races", 0)),
            validation_races=model.get("validation_races", model.get("test_races", 0)),
            winner_accuracy=model.get("winner_accuracy", metrics.get("top1_accuracy", 0)),
            top3_accuracy=model.get("top3_accuracy", metrics.get("top3_accuracy", 0)),
            baseline_accuracy=model.get("baseline_accuracy", metrics.get("baseline_accuracy", 0)),
            log_loss=model.get("log_loss", metrics.get("log_loss", 0)),
            brier_score=model.get("brier_score", metrics.get("brier_score", 0)),
            evaluation=model.get("evaluation", model.get("evaluation_races", [])),
            data_kind=self._metadata().get("kind", "custom"),
        )
        return model

    def dashboard(self):
        with self.lock:
            events = group_events(self.rows)
            metadata = self._metadata()
            catalog = {row[0]: row for row in DRIVERS}
            colors = {row[2]: row[6] for row in DRIVERS}
            country_lookup = {row[0]: row[2] for row in CIRCUITS}
            grouped = {}
            for row in self.rows:
                grouped.setdefault(row["driver_id"], []).append(row)
            drivers = []
            for driver_id, history in grouped.items():
                latest = history[-1]
                identity = catalog.get(driver_id)
                drivers.append({key: latest[key] for key in ("driver_id", "driver_name", "constructor_id", "constructor_name")} | {
                    "code": identity[5] if identity else latest["driver_name"].split()[-1][:3].upper(),
                    "number": identity[4] if identity else None,
                    "color": colors.get(latest["constructor_id"], "#9299a7"),
                    "starts": len(history), "wins": sum(row["position"] == 1 for row in history),
                    "podiums": sum(row["position"] <= 3 for row in history),
                    "points": sum(row["points"] for row in history),
                    "recent_form": sum(row["position"] for row in history[-5:]) / len(history[-5:]),
                    "recent_results": [row["position"] for row in history[-5:]],
                })
            drivers.sort(key=lambda row: (-row["wins"], -row["points"], row["driver_id"]))
            circuits_by_id = {}
            for event in events:
                row = event[0]
                circuit = circuits_by_id.setdefault(row["circuit_id"], {
                    "circuit_id": row["circuit_id"], "name": row["race_name"], "circuit_name": row["circuit_id"].replace("_", " ").title(),
                    "country": country_lookup.get(row["circuit_id"], ""), "races": 0})
                circuit["races"] += 1
            latest_event = events[-1]
            last = latest_event[0]
            seasons = sorted({row["season"] for row in self.rows})
            latest_race = {key: last[key] for key in ("season", "round", "race_name", "date", "circuit_id")}
            default_grid = [{key: row[key] for key in ("driver_id", "driver_name", "constructor_id", "constructor_name")}
                            | {"grid": index} for index, row in enumerate(sorted(latest_event, key=lambda row: (row["grid"] or 61, row["driver_id"])), 1)]
            recent = [{key: event[0][key] for key in ("season", "round", "race_name", "date", "circuit_id")}
                      | {"winner": event[0]["driver_name"], "winner_id": event[0]["driver_id"],
                         "podium": [r["driver_name"] for r in event[:3]]} for event in reversed(events[-12:])]
            return {
                "dataset": {"source": metadata.get("source", "User-supplied CSV; provenance not verified"),
                    "kind": metadata.get("kind", "custom"), "description": metadata.get("description", "User-provided race results."),
                    "races": len(events), "rows": len(self.rows), "drivers": len(drivers), "seasons": seasons,
                    "date_from": self.rows[0]["date"], "date_to": last["date"], "last_race": latest_race,
                    "last_updated": metadata.get("last_updated", datetime.fromtimestamp(self.path.stat().st_mtime, timezone.utc).isoformat())},
                "model": self._model(), "drivers": drivers,
                "constructors": list({row["constructor_id"]: {"constructor_id": row["constructor_id"], "constructor_name": row["constructor_name"]} for row in self.rows}.values()),
                "circuits": list(circuits_by_id.values()), "default_grid": default_grid,
                "default_circuit_id": "monza" if "monza" in circuits_by_id else last["circuit_id"],
                "latest_race": latest_race, "recent_races": recent,
            }

    def predict(self, entries: list[dict], circuit_id: str):
        with self.lock:
            result = self.predictor.predict(entries, circuit_id)
            for row in result["predictions"]:
                row["position"] = row["predicted_position"]
            result.update(model=self._model(), context={"as_of": self.rows[-1]["date"], "data_kind": self._metadata().get("kind", "custom"), "circuit_id": circuit_id})
            return result

    def train(self):
        with self.lock:
            rows = validate_csv(self.path.read_bytes())
            predictor = self._build_predictor(self.path)
            self.rows, self.predictor = rows, predictor
            return self.dashboard()

    def replace_data(self, content: bytes):
        if len(content) > MAX_UPLOAD:
            raise ValueError("CSV upload exceeds the 8 MB limit.")
        rows = validate_csv(content)
        with self.lock:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".upload-", suffix=".csv", delete=False) as stream:
                candidate = Path(stream.name)
                stream.write(content)
            try:
                predictor = self._build_predictor(candidate)
                metadata = {"kind": "custom", "source": "User-supplied CSV; provenance not verified",
                            "last_updated": datetime.now(timezone.utc).isoformat(),
                            "description": "Uploaded race results. Verify their origin before interpreting performance."}
                # Train and validate entirely before touching the active dataset.
                metadata_path = self.path.with_name("metadata.json")
                previous_metadata = metadata_path.read_bytes() if metadata_path.exists() else None
                _atomic_write(metadata_path, (json.dumps(metadata, indent=2) + "\n").encode())
                try:
                    os.replace(candidate, self.path)
                except OSError:
                    # A failed CSV commit must not relabel the still-active data.
                    if previous_metadata is None:
                        metadata_path.unlink(missing_ok=True)
                    else:
                        _atomic_write(metadata_path, previous_metadata)
                    raise
                if hasattr(predictor, "data_path"):
                    predictor.data_path = self.path
                if hasattr(predictor, "path"):
                    predictor.path = self.path
                if hasattr(predictor, "provenance"):
                    predictor.provenance = metadata
                self.rows, self.predictor = rows, predictor
            finally:
                candidate.unlink(missing_ok=True)
            return self.dashboard()

    def export(self) -> bytes:
        with self.lock:
            return self.path.read_bytes()
