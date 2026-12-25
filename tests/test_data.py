import csv

import pytest

from apex_predict.data import DataValidationError, load_results


def test_loads_complete_results(results_csv):
    results = load_results(results_csv)
    assert len(results) == 144
    assert results[["season", "round"]].drop_duplicates().shape[0] == 24
    assert results["driver_id"].nunique() == 6
    assert (results.groupby(["season", "round"])["position"].min() == 1).all()


def test_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("season,round\n2024,1\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_results(path)


def test_rejects_duplicate_driver_in_race(tmp_path, history_rows):
    path = tmp_path / "duplicates.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows([*history_rows, history_rows[0]])
    with pytest.raises(DataValidationError):
        load_results(path)


def test_rejects_non_numeric_finishing_positions(tmp_path, history_rows):
    path = tmp_path / "invalid_position.csv"
    history_rows[0]["position"] = "winner"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)
    with pytest.raises(DataValidationError):
        load_results(path)


def test_rejects_incomplete_classified_field(tmp_path, history_rows):
    path = tmp_path / "incomplete.csv"
    complete_rows = [
        row for row in history_rows
        if not (row["season"] == 2023 and row["round"] == 1 and row["position"] == 3)
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(complete_rows)
    with pytest.raises(DataValidationError):
        load_results(path)
