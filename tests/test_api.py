"""Exercise the public endpoints against an isolated temporary dataset."""

import pytest
from fastapi.testclient import TestClient

from apex_predict.api import create_app


@pytest.fixture
def client(results_csv):
    with TestClient(create_app(data_path=results_csv)) as test_client:
        yield test_client


def test_dashboard_and_forecast(client, prediction_entries):
    assert client.get("/api/health").status_code == 200
    dashboard = client.get("/api/dashboard")
    assert dashboard.status_code == 200
    assert dashboard.json()["drivers"]
    forecast = client.post(
        "/api/predict",
        json={"circuit_id": "circuit_1", "entries": prediction_entries},
    )
    assert forecast.status_code == 200
    probabilities = [row["win_probability"] for row in forecast.json()["predictions"]]
    assert sum(probabilities) == pytest.approx(1.0)


def test_failed_upload_preserves_dataset_and_prediction(client, results_csv, prediction_entries):
    original_bytes = results_csv.read_bytes()
    response = client.post(
        "/api/data/upload",
        files={"file": ("invalid.csv", b"season,round\n2024,1\n", "text/csv")},
    )
    assert response.status_code in (400, 422)
    assert results_csv.read_bytes() == original_bytes
    assert client.post(
        "/api/predict", json={"circuit_id": "circuit_1", "entries": prediction_entries}
    ).status_code == 200


def test_duplicate_grid_is_client_error(client, prediction_entries):
    prediction_entries[1]["grid"] = prediction_entries[0]["grid"]
    response = client.post(
        "/api/predict", json={"circuit_id": "circuit_1", "entries": prediction_entries}
    )
    assert response.status_code in (400, 422)


def test_export_produces_csv(client):
    response = client.get("/api/data/export")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "driver_id" in response.text.splitlines()[0]
