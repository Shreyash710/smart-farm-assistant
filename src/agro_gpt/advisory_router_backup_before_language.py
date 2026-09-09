from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .recommendation_engine import AgriRecommendationEngine
from .gemini_bridge import get_chat_response


logger = logging.getLogger("agro_gpt")

router = APIRouter(
    tags=["AgroGPT"],
)

_engine: Optional[AgriRecommendationEngine] = None


class SensorReadings(BaseModel):
    soil_moisture: Optional[float] = Field(
        None,
        description="Soil moisture percentage",
    )
    temperature: Optional[float] = Field(
        None,
        description="Air temperature in Celsius",
    )


class WeatherInfo(BaseModel):
    condition: Optional[str] = Field(
        None,
        description="e.g. clear, rainy",
    )
    forecast: Optional[str] = Field(
        None,
        description="e.g. rain expected in 24h",
    )


class AdvisoryRequest(BaseModel):
    crop: Optional[str] = None
    disease: Optional[str] = None

    weather: WeatherInfo = Field(
        default_factory=WeatherInfo,
    )

    sensor_readings: SensorReadings = Field(
        default_factory=SensorReadings,
    )

    query: Optional[str] = Field(
        None,
        description="Optional farmer question",
    )


class AdvisoryResponse(BaseModel):
    recommendation: dict
    chatbot_reply: str


def load_advisory_engine() -> None:
    global _engine

    dataset_dir = os.environ.get(
        "AGRO_DATASET_DIR",
        "./dataset/archive",
    )

    logger.info(
        "Loading AgroGPT engine from %s",
        dataset_dir,
    )

    _engine = AgriRecommendationEngine(
        dataset_dir=dataset_dir,
    )

    logger.info("AgroGPT engine ready.")


@router.get("/advisory/health")
def advisory_health() -> dict:
    return {
        "status": "ok",
        "engine_loaded": _engine is not None,
    }


@router.post(
    "/advisory",
    response_model=AdvisoryResponse,
)
def get_advisory(
    req: AdvisoryRequest,
) -> AdvisoryResponse:

    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="AgroGPT engine is not loaded yet.",
        )

    payload = req.model_dump(
        exclude={"query"},
    )

    try:
        recommendation = (
            _engine.generate_recommendation(
                payload,
            )
        )
    except Exception as exc:
        logger.exception(
            "AgroGPT recommendation engine failed",
        )
        raise HTTPException(
            status_code=500,
            detail=f"Recommendation engine error: {exc}",
        ) from exc

    try:
        chatbot_reply = get_chat_response(
            recommendation,
            user_query=req.query,
        )
    except Exception as exc:
        logger.exception(
            "AgroGPT Gemini bridge failed",
        )
        raise HTTPException(
            status_code=502,
            detail=f"Gemini call failed: {exc}",
        ) from exc

    return AdvisoryResponse(
        recommendation=recommendation,
        chatbot_reply=chatbot_reply,
    )
