"""FastAPI interface for the trained model. Start with python run.py."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.concurrency import run_in_threadpool

from .service import MAX_UPLOAD, ROOT, PredictionService


class GridEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    driver_id: str = Field(min_length=1, max_length=200)
    constructor_id: str | None = Field(default=None, max_length=200)
    grid: StrictInt = Field(ge=1, le=30)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    circuit_id: str = Field(min_length=1, max_length=200)
    entries: list[GridEntry] = Field(min_length=2, max_length=30)


def create_app(data_path: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        application.state.service = await run_in_threadpool(PredictionService, data_path)
        yield

    application = FastAPI(title="ApexPredict F1", version="1.0.0", lifespan=lifespan,
                          description="Scenario forecasts and chronological evaluation of Formula 1 race results.")

    @application.get("/api/health")
    def health():
        return {"status": "ok", "engine": "heuristic" if application.state.service.preview else "machine_learning"}

    @application.get("/api/dashboard")
    def dashboard():
        return application.state.service.dashboard()

    @application.post("/api/predict")
    def predict(payload: ForecastRequest):
        try:
            return application.state.service.predict([row.model_dump(exclude_none=True) for row in payload.entries], payload.circuit_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/model/train")
    def train():
        try:
            return application.state.service.train()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/data/upload")
    async def upload(file: UploadFile = File(...)):
        try:
            content = await file.read(MAX_UPLOAD + 1)
            if len(content) > MAX_UPLOAD:
                raise HTTPException(status_code=413, detail="CSV upload exceeds the 8 MB limit.")
            return await run_in_threadpool(application.state.service.replace_data, content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    @application.get("/api/data/export")
    def export():
        return Response(application.state.service.export(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="apexpredict-races.csv"'})

    @application.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    application.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return application


app = create_app()

