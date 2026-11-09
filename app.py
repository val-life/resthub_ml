"""FastAPI wrapper for the packaged recommendation inference pipeline."""

from __future__ import annotations

import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


SERVER_DIR = Path(__file__).resolve().parent
load_dotenv(SERVER_DIR / ".env", override=False)
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from adapter import (  # noqa: E402
    assessment_to_model_record,
    load_strategy_catalog,
    prediction_response,
)
from inference.predictor import RecommendationPipeline  # noqa: E402


logger = logging.getLogger("resthub.ml_server")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

MODEL_VERSION = "stage1_73_full_data+stage2_latest"
ARTIFACT_DIR = SERVER_DIR / "artifacts"
STRATEGY_CATALOG_PATH = SERVER_DIR / "strategy_catalog.json"
EXPECTED_SERVICE_TOKEN = os.getenv("ML_SERVICE_TOKEN", "").strip()
SERVICE_HOST = os.getenv("ML_SERVICE_HOST", "127.0.0.1").strip() or "127.0.0.1"
SERVICE_PORT = int(os.getenv("PORT") or os.getenv("ML_SERVICE_PORT", "8001"))


class PredictionRequest(BaseModel):
    """The nested request emitted by the web backend's PredictionRequest."""

    model_config = ConfigDict(extra="ignore")

    student_meta: dict[str, Any] = Field(default_factory=dict)
    traq_scores: dict[str, Any] = Field(default_factory=dict)
    demographics: dict[str, Any] = Field(default_factory=dict)
    first_round: dict[str, Any] = Field(default_factory=dict)
    second_round: dict[str, Any] = Field(default_factory=dict)
    third_round: dict[str, Any] = Field(default_factory=dict)


class StrategyRecommendation(BaseModel):
    strategy: str
    description: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    recommended_strategies: list[StrategyRecommendation]
    model_version: str
    feature_summary: dict[str, Any]


class AvailabilityResponse(BaseModel):
    state: Literal["available", "unavailable"]


def verify_service_token(
    authorization: str | None = Header(default=None),
) -> str:
    if not EXPECTED_SERVICE_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="ML service token is not configured.",
        )
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing.")

    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid authorization format.")
    token = parts[1].strip()
    if not secrets.compare_digest(token, EXPECTED_SERVICE_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid token.")
    return token


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    app.state.strategy_catalog = None
    try:
        app.state.strategy_catalog = load_strategy_catalog(STRATEGY_CATALOG_PATH)
        app.state.predictor = RecommendationPipeline.load(ARTIFACT_DIR)
        logger.info("Loaded model bundle %s", MODEL_VERSION)
    except Exception:
        logger.exception("Could not load the packaged model bundle.")
    yield
    app.state.predictor = None


app = FastAPI(
    title="ReST Hub ML Server",
    description="Personalized strategy recommendations from the packaged model bundle.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> JSONResponse:
    loaded = getattr(request.app.state, "predictor", None) is not None
    ready = loaded and bool(EXPECTED_SERVICE_TOKEN)
    body = {
        "status": "ok" if ready else "unavailable",
        "stage1_loaded": loaded,
        "stage2_loaded": loaded,
        "model_version": MODEL_VERSION if loaded else None,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.post(
    "/stage2/availability",
    response_model=AvailabilityResponse,
)
def stage2_availability(
    request: Request,
    # _token: str = Depends(verify_service_token),
) -> AvailabilityResponse:
    loaded = getattr(request.app.state, "predictor", None) is not None
    return AvailabilityResponse(state="available" if loaded else "unavailable")


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request: Request,
    # _token: str = Depends(verify_service_token),
) -> dict[str, Any]:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="ML model is unavailable.")

    try:
        raw_record = assessment_to_model_record(payload.model_dump())
        batch = predictor.predict(pd.DataFrame([raw_record]))
        return prediction_response(
            batch,
            request.app.state.strategy_catalog,
            MODEL_VERSION,
        )
    except (TypeError, ValueError) as exc:
        logger.warning("Prediction input could not be processed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=422,
            detail="Assessment values could not be processed.",
        ) from exc
    except Exception as exc:
        logger.exception("ML prediction failed.")
        raise HTTPException(status_code=500, detail="ML prediction failed.") from exc


if __name__ == "__main__":
    uvicorn.run(app, host=SERVICE_HOST, port=SERVICE_PORT)
