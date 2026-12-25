"""Small deterministic historical fixtures; no network or bundled data mutation."""

import csv
from datetime import date, timedelta

import pytest


@pytest.fixture
def history_rows():
    """Vary winners, teams, grids and retirements across independent race events."""
    rows = []
    drivers = [
        ("driver_a", "Alex Archer", "team_red", "Red Racing"),
        ("driver_b", "Blake Brooks", "team_red", "Red Racing"),
        ("driver_c", "Casey Chen", "team_blue", "Blue Racing"),
        ("driver_d", "Drew Diaz", "team_blue", "Blue Racing"),
        ("driver_e", "Elliot Evans", "team_green", "Green Racing"),
        ("driver_f", "Frankie Fox", "team_green", "Green Racing"),
    ]
    for season in (2023, 2024):
        for race_round in range(1, 13):
            race_index = (season - 2023) * 12 + race_round - 1
            race_date = date(season, 3, 1) + timedelta(days=(race_round - 1) * 14)
            for index, (driver_id, driver_name, team_id, team_name) in enumerate(drivers):
                grid = ((index + race_index) % len(drivers)) + 1
                position = ((index + race_index // 2) % len(drivers)) + 1
                rows.append(
                    {
                        "season": season,
                        "round": race_round,
                        "race_name": f"Fixture Grand Prix {race_round}",
                        "date": race_date.isoformat(),
                        "circuit_id": f"circuit_{race_round % 3}",
                        "driver_id": driver_id,
                        "driver_name": driver_name,
                        "constructor_id": team_id,
                        "constructor_name": team_name,
                        "grid": grid,
                        "position": position,
                        "points": [25, 18, 15, 12, 10, 8][position - 1],
                        "status": "Engine" if position == 6 and race_round % 4 == 0 else "Finished",
                    }
                )
    return rows


@pytest.fixture
def results_csv(tmp_path, history_rows):
    path = tmp_path / "races.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)
    return path


@pytest.fixture
def prediction_entries():
    return [
        {"driver_id": f"driver_{letter}", "grid": index + 1}
        for index, letter in enumerate("abcdef")
    ]
