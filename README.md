# ApexPredict F1

A Python application for exploring Formula 1 race-winner forecasts. Edit a starting grid, compare driver win probabilities, inspect chronological validation results, and replace the dataset with your own race history.

**The bundled dataset is synthetic demonstration data.** It uses familiar driver and team names, but its results are generated examples, not actual Formula 1 results. Forecasts and metrics from that dataset demonstrate the software; they do not establish predictive performance on real races.

## Run the dashboard

Python 3.11 or newer is required. From the project folder:

```powershell
python run.py
```

Open the local URL printed in the terminal. The launcher can run a dependency-free preview when the scientific Python packages are unavailable. Preview predictions use a transparent heuristic; the interface identifies that engine. Install the dependencies below to use the trained machine-learning model.

## Install the full Python application

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
```

On macOS or Linux, replace `.venv\Scripts\python` with `.venv/bin/python`.

The full application uses Pandas for validation and aggregation, NumPy for numerical feature processing, scikit-learn histogram gradient boosting for prediction, and FastAPI for the local API. The frontend uses HTML, CSS, and JavaScript without a build step or external CDN.

## Use historical race data

Import race results from the [Jolpica F1 API](https://api.jolpi.ca/ergast/f1/):

```powershell
python -m apex_predict fetch --start 2022 --end 2024
```

This command needs internet access. Restart or retrain the application after importing new results. Review the dataset source shown in the dashboard before interpreting any metrics.

You can also upload a CSV of up to 8 MB in the Dataset view. Use one row per driver per race, with this header:

```csv
season,round,race_name,date,circuit_id,driver_id,driver_name,constructor_id,constructor_name,grid,position,points,status
```

Requirements:

- `date` uses `YYYY-MM-DD` and belongs to `season`.
- `(season, round)` identifies one complete race with a consistent date, circuit, and name.
- Each driver appears once per race; include the complete classified field with unique positions from 1 through the field size, including nonfinishers.
- `grid` and `position` are integers; historical `grid=0` represents a pit-lane or unallocated start.
- `points` is a finite nonnegative number, and all required fields contain values.
- Supply at least six races to train and evaluate the full model.

The application validates a replacement dataset before activating it. Export the current CSV from the Dataset view to see the expected structure or keep a copy.

## How forecasting works

The full model derives numerical features from information available before each race: starting grid, recent driver and constructor results, historical win and podium rates, prior circuit performance, and race experience. All drivers in an event receive features before that event updates the history. Current-race finishing positions and points are targets or future history, never inputs to that same race's forecast.

Evaluation reserves later **whole races** as a chronological holdout. Earlier held-out results may inform subsequent races' rolling history, matching how completed races become known over time; the classifier is trained on the earlier training partition. The dashboard compares its winner selection with a pole-position baseline. Top-three accuracy measures whether the eventual winner appears among the model's three highest-ranked candidates; it does not measure predicted podium order.

After evaluation, the production model trains on all available historical results. Its driver scores are normalized across the submitted grid to sum to 100%. These are model estimates, not guaranteed or externally calibrated probabilities. Change the grid and run the forecast again to explore a scenario.

Race results are not raw telemetry. This project does not ingest high-frequency car sensors, live weather, practice timing, tyre strategy, or in-race telemetry. Forecast quality depends on data coverage and freshness, and real historical validation is needed before making performance claims.

## API

The local application exposes:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Check application status |
| GET | `/api/dashboard` | Dataset, drivers, circuits, and model evaluation |
| POST | `/api/predict` | Forecast an edited starting grid |
| POST | `/api/model/train` | Reload data and retrain |
| POST | `/api/data/upload` | Validate and import multipart CSV field `file` |
| GET | `/api/data/export` | Download the active CSV |

Example prediction body:

```json
{
  "circuit_id": "monza",
  "entries": [
    {"driver_id": "max_verstappen", "grid": 1},
    {"driver_id": "leclerc", "grid": 2}
  ]
}
```

Use identifiers returned by `/api/dashboard` for the active dataset. A forecast requires at least two known drivers, unique drivers, and unique starting positions. `constructor_id` may be supplied for each entry to model a team change.

## Tests

With the full dependencies installed:

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

The tests use temporary synthetic histories, leaving the active dataset unchanged. They cover CSV validation, same-event and future-result leakage, normalized forecasts, invalid grid rejection, API responses, and preservation of the current data after a failed upload.

Preview forecasts, HTTP endpoints, dataset transactions, demo generation, and historical import checks also run with Python alone:

```powershell
python -m unittest discover -s tests -p test_stdlib.py -v
python -m unittest discover -s tests -p test_preview.py -v
python -m unittest discover -s tests -p test_http.py -v
```

## Portfolio description

> Built a Python Formula 1 forecasting application using Pandas and NumPy to validate race-result data and derive pre-race form features; implemented race-winner estimates, chronological model evaluation, and an interactive simulation dashboard.

Add a measured accuracy figure only after evaluating a documented real historical dataset, and include the evaluation period and baseline with that result.
