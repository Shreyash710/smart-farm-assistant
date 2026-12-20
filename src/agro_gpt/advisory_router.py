from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from .grounded_service import AgroGPTQuery, AgroGPTResponse, answer_query

try:
    from .recommendation_engine import AgriRecommendationEngine
except Exception as exc:  # pragma: no cover - optional AI dependency guard
    AgriRecommendationEngine = None
    RECOMMENDATION_IMPORT_ERROR = exc
else:
    RECOMMENDATION_IMPORT_ERROR = None

try:
    from .gemini_bridge import get_chat_response
except Exception as exc:  # pragma: no cover - optional AI dependency guard
    get_chat_response = None
    GEMINI_IMPORT_ERROR = exc
else:
    GEMINI_IMPORT_ERROR = None


logger = logging.getLogger("agro_gpt")

router = APIRouter(
    tags=["AgroGPT"],
)


@router.post(
    "/agrogpt/query",
    response_model=AgroGPTResponse,
)
def grounded_query(req: AgroGPTQuery) -> AgroGPTResponse:
    return answer_query(req)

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
    model_config = ConfigDict(extra="allow")

    crop: Optional[str] = None
    disease: Optional[str] = None

    weather: WeatherInfo = Field(
        default_factory=WeatherInfo,
    )

    sensor_readings: SensorReadings = Field(
        default_factory=SensorReadings,
    )

    sensors: Optional[dict] = Field(
        default=None,
        description="Compatibility alias for frontend sensor payload",
    )

    question: Optional[str] = Field(
        None,
        description="Optional farmer question from the frontend",
    )

    query: Optional[str] = Field(
        None,
        description="Optional farmer question",
    )

    language: str = Field(
        "English",
        description="Response language: English or हिंदी",
    )


class AdvisoryResponse(BaseModel):
    recommendation: dict
    chatbot_reply: str


def load_advisory_engine() -> None:
    global _engine

    if AgriRecommendationEngine is None:
        logger.warning(
            "AgroGPT advisory engine unavailable: %s",
            RECOMMENDATION_IMPORT_ERROR,
        )
        _engine = None
        return

    dataset_dir = os.environ.get(
        "AGRO_DATASET_DIR",
        "./dataset/archive",
    )

    if not os.path.isdir(dataset_dir):
        logger.warning("Optional advisory dataset unavailable. Skipping index setup.")
        _engine = None
        return

    logger.info(
        "Loading AgroGPT engine from %s",
        dataset_dir,
    )

    try:
        _engine = AgriRecommendationEngine(
            dataset_dir=dataset_dir,
        )
    except Exception as exc:
        logger.warning(
            "AgroGPT engine could not be initialized: %s",
            exc,
        )
        _engine = None
        return

    logger.info("AgroGPT engine ready.")


def _build_fallback_recommendation(req: AdvisoryRequest) -> dict:
    crop = req.crop or "tomato"
    disease = req.disease or "general crop stress"
    sensors = req.sensors or {}
    sensor_readings = req.sensor_readings.model_dump(exclude_none=True) if isinstance(req.sensor_readings, SensorReadings) else {}
    if sensors:
        sensor_readings = {
            "soil_moisture": sensors.get("soil_moisture_pct", sensors.get("soil_moisture", 0)),
            "temperature": sensors.get("air_temperature_c", sensors.get("temperature", 0)),
            "humidity": sensors.get("relative_humidity_pct", sensors.get("humidity", 0)),
            "soil_temperature": sensors.get("soil_temperature_c", 0),
            "soil_ph": sensors.get("soil_ph", 0),
            "soil_ec": sensors.get("soil_ec_ms_cm", 0),
        }

    return {
        "crop": crop,
        "disease": disease,
        "status": "demo_mode",
        "safety_flags": [],
        "basic_actions": [
            "Inspect the field and confirm the crop health before applying any treatment.",
            "Adjust irrigation based on current soil moisture and weather conditions.",
            "Monitor the crop again within 24 to 48 hours.",
        ],
        "sensor_readings": sensor_readings,
        "context_snippets": [
            "Fallback advisory generated because the full AgroGPT model bundle is not available in this environment.",
        ],
    }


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

    user_query = req.question or req.query or ""
    sensor_payload = req.sensor_readings.model_dump(exclude_none=True) if req.sensor_readings is not None else {}
    if req.sensors and not sensor_payload:
        sensor_payload = {
            "soil_moisture": req.sensors.get("soil_moisture_pct", req.sensors.get("soil_moisture", 0)),
            "temperature": req.sensors.get("air_temperature_c", req.sensors.get("temperature", 0)),
            "humidity": req.sensors.get("relative_humidity_pct", req.sensors.get("humidity", 0)),
            "soil_temperature": req.sensors.get("soil_temperature_c", 0),
            "soil_ph": req.sensors.get("soil_ph", 0),
            "soil_ec": req.sensors.get("soil_ec_ms_cm", 0),
        }
    payload = {
        "crop": req.crop,
        "disease": req.disease,
        "weather": req.weather.model_dump(exclude_none=True),
        "sensor_readings": sensor_payload,
    }

    if _engine is None:
        recommendation = _build_fallback_recommendation(req)
        language_instruction = (
            "Respond entirely in Hindi (Devanagari script). Keep technical disease and pest names in English when that is clearer."
            if req.language in {"hi", "हिंदी", "Hindi", "hindi"}
            else "Respond entirely in English."
        )
        chatbot_reply = (
            user_query.strip() or f"I can help with {req.crop or 'your crop'} health."
        )
        if not chatbot_reply.endswith("."):
            chatbot_reply += "."
        chatbot_reply = f"{chatbot_reply} {language_instruction} For the current field condition, inspect plants closely and adjust irrigation based on the latest soil moisture reading."
        return AdvisoryResponse(
            recommendation=recommendation,
            chatbot_reply=chatbot_reply,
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
            detail="Recommendation engine unavailable.",
        ) from exc

    try:
        language_instruction = (
            "Respond entirely in Hindi (Devanagari script). "
            "Keep technical disease and pest names in English "
            "when that is clearer."
            if req.language in {"hi", "हिंदी", "Hindi", "hindi"}
            else
            "Respond entirely in English."
        )

        user_query = (
            user_query
            + "\n\nLanguage instruction: "
            + language_instruction
        )

        if get_chat_response is None:
            chatbot_reply = (
                recommendation.get("basic_actions", ["Inspect the crop and verify soil moisture."])[0]
                if recommendation.get("basic_actions")
                else "Inspect the crop and verify soil moisture before applying any treatment."
            )
        else:
            chatbot_reply = get_chat_response(
                recommendation,
                user_query=user_query,
            )
    except Exception as exc:
        logger.exception(
            "AgroGPT Gemini bridge failed",
        )
        raise HTTPException(
            status_code=502,
            detail="Advisory provider unavailable.",
        ) from exc

    return AdvisoryResponse(
        recommendation=recommendation,
        chatbot_reply=chatbot_reply,
    )
