"""Predictions must describe one valid, complete race field."""

import math

import pytest

from apex_predict.model import RacePredictor


@pytest.fixture
def predictor(results_csv):
    return RacePredictor(results_csv)


def test_predictions_are_finite_normalized_and_ranked(predictor, prediction_entries):
    result = predictor.predict(prediction_entries, "circuit_1")
    predictions = result["predictions"]
    probabilities = [row["win_probability"] for row in predictions]
    assert len(predictions) == len(prediction_entries)
    assert {row["driver_id"] for row in predictions} == {
        row["driver_id"] for row in prediction_entries
    }
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities == sorted(probabilities, reverse=True)
    podium = [row["podium_probability"] for row in predictions]
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in podium)
    assert sum(podium) == pytest.approx(3.0)


def test_evaluation_reserves_complete_later_races(predictor):
    info = predictor.model_info
    assert info["training_races"] == 19
    assert info["test_races"] == 5
    assert info["train_rows"] == 19 * 6
    assert info["test_rows"] == 5 * 6
    assert info["production_training_races"] == 24
    assert info["train_period"]["to"] < info["test_period"]["from"]
    evaluations = info["evaluation_races"]
    assert len(evaluations) == 5
    assert len({(race["season"], race["round"]) for race in evaluations}) == 5
    assert all(race["date"] >= info["test_period"]["from"] for race in evaluations)
    metrics = info["metrics"]
    assert all(math.isfinite(value) for value in metrics.values())
    assert 0 <= metrics["top1_accuracy"] <= metrics["top3_accuracy"] <= 1
    assert 0 <= metrics["baseline_accuracy"] <= 1
    assert metrics["log_loss"] >= 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[:1],
        lambda rows: [rows[0], {**rows[1], "driver_id": rows[0]["driver_id"]}],
        lambda rows: [rows[0], {**rows[1], "grid": rows[0]["grid"]}],
        lambda rows: [{**rows[0], "grid": 0}, rows[1]],
        lambda rows: [{**rows[0], "grid": 31}, rows[1]],
        lambda rows: [{**rows[0], "driver_id": "unknown_driver"}, rows[1]],
    ],
    ids=["one-driver", "duplicate-driver", "duplicate-grid", "grid-zero", "grid-too-large", "unknown-driver"],
)
def test_rejects_invalid_prediction_grids(predictor, prediction_entries, mutate):
    with pytest.raises(ValueError):
        predictor.predict(mutate(prediction_entries), "circuit_1")
