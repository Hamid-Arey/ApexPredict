"""Deterministic, explicitly synthetic sample. No invented results passed off as history."""
from __future__ import annotations

import csv
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

FIELDS = ["season", "round", "race_name", "date", "circuit_id", "driver_id",
          "driver_name", "constructor_id", "constructor_name", "grid", "position", "points", "status"]

DRIVERS = [
    ("max_verstappen", "Max Verstappen", "red_bull", "Red Bull Racing", 1, "VER", "#3671c6", 1.00),
    ("perez", "Sergio Pérez", "red_bull", "Red Bull Racing", 11, "PER", "#3671c6", .70),
    ("norris", "Lando Norris", "mclaren", "McLaren", 4, "NOR", "#ff8700", .84),
    ("piastri", "Oscar Piastri", "mclaren", "McLaren", 81, "PIA", "#ff8700", .75),
    ("leclerc", "Charles Leclerc", "ferrari", "Ferrari", 16, "LEC", "#e8002d", .83),
    ("sainz", "Carlos Sainz", "ferrari", "Ferrari", 55, "SAI", "#e8002d", .77),
    ("hamilton", "Lewis Hamilton", "mercedes", "Mercedes", 44, "HAM", "#27f4d2", .80),
    ("russell", "George Russell", "mercedes", "Mercedes", 63, "RUS", "#27f4d2", .77),
    ("alonso", "Fernando Alonso", "aston_martin", "Aston Martin", 14, "ALO", "#229971", .69),
    ("stroll", "Lance Stroll", "aston_martin", "Aston Martin", 18, "STR", "#229971", .48),
    ("gasly", "Pierre Gasly", "alpine", "Alpine", 10, "GAS", "#ff87bc", .51),
    ("ocon", "Esteban Ocon", "alpine", "Alpine", 31, "OCO", "#ff87bc", .49),
    ("albon", "Alex Albon", "williams", "Williams", 23, "ALB", "#64c4ff", .48),
    ("sargeant", "Logan Sargeant", "williams", "Williams", 2, "SAR", "#64c4ff", .32),
    ("tsunoda", "Yuki Tsunoda", "rb", "RB", 22, "TSU", "#6692ff", .48),
    ("ricciardo", "Daniel Ricciardo", "rb", "RB", 3, "RIC", "#6692ff", .46),
    ("hulkenberg", "Nico Hülkenberg", "haas", "Haas", 27, "HUL", "#b6babd", .45),
    ("magnussen", "Kevin Magnussen", "haas", "Haas", 20, "MAG", "#b6babd", .40),
    ("bottas", "Valtteri Bottas", "sauber", "Kick Sauber", 77, "BOT", "#52e252", .42),
    ("zhou", "Zhou Guanyu", "sauber", "Kick Sauber", 24, "ZHO", "#52e252", .34),
]

CIRCUITS = [
    ("bahrain", "Bahrain Grand Prix", "Bahrain"), ("jeddah", "Saudi Arabian Grand Prix", "Saudi Arabia"),
    ("albert_park", "Australian Grand Prix", "Australia"), ("suzuka", "Japanese Grand Prix", "Japan"),
    ("shanghai", "Chinese Grand Prix", "China"), ("miami", "Miami Grand Prix", "United States"),
    ("imola", "Emilia Romagna Grand Prix", "Italy"), ("monaco", "Monaco Grand Prix", "Monaco"),
    ("villeneuve", "Canadian Grand Prix", "Canada"), ("catalunya", "Spanish Grand Prix", "Spain"),
    ("red_bull_ring", "Austrian Grand Prix", "Austria"), ("silverstone", "British Grand Prix", "United Kingdom"),
    ("hungaroring", "Hungarian Grand Prix", "Hungary"), ("spa", "Belgian Grand Prix", "Belgium"),
    ("zandvoort", "Dutch Grand Prix", "Netherlands"), ("monza", "Italian Grand Prix", "Italy"),
    ("baku", "Azerbaijan Grand Prix", "Azerbaijan"), ("marina_bay", "Singapore Grand Prix", "Singapore"),
    ("americas", "United States Grand Prix", "United States"), ("rodriguez", "Mexico City Grand Prix", "Mexico"),
    ("interlagos", "São Paulo Grand Prix", "Brazil"), ("yas_marina", "Abu Dhabi Grand Prix", "United Arab Emirates"),
]


def generate_demo(path: Path) -> None:
    """Write a reproducible demonstration corpus (not actual F1 race results)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    points = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for season in range(2022, 2025):
            for round_number, (circuit_id, name, _) in enumerate(CIRCUITS, 1):
                performance = {d[0]: d[7] + .09 * math.sin(round_number / 4 + index) + rng.gauss(0, .12)
                               for index, d in enumerate(DRIVERS)}
                qualifying = sorted(DRIVERS, key=lambda d: performance[d[0]] + rng.gauss(0, .11), reverse=True)
                grids = {d[0]: index + 1 for index, d in enumerate(qualifying)}
                dnfs = {d[0] for d in DRIVERS if rng.random() < .065}
                finish = sorted(DRIVERS, key=lambda d: performance[d[0]] - .016 * grids[d[0]]
                                + rng.gauss(0, .13) - (2 if d[0] in dnfs else 0), reverse=True)
                for position, driver in enumerate(finish, 1):
                    writer.writerow(dict(zip(FIELDS, [season, round_number, name,
                        (date(season, 3, 3) + timedelta(days=(round_number - 1) * 12)).isoformat(),
                        circuit_id, *driver[:4], grids[driver[0]], position,
                        points[position - 1] if position <= 10 else 0,
                        "Retired" if driver[0] in dnfs else "Finished"])))
    path.with_name("metadata.json").write_text(json.dumps({
        "kind": "demo", "source": "Generated demonstration data (seed 42)",
        "description": "Synthetic outcomes, dates, and entries. Driver and circuit names are illustrative; this is not F1 history.",
        "seasons": [2022, 2023, 2024], "generator_seed": 42,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate_demo(Path(__file__).resolve().parents[1] / "data" / "races.csv")

