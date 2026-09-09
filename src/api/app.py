from __future__ import annotations

import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import UUID

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contracts.scan_result import ModelMetadata, ScanResult
from model_registry import get_model_metadata

from agro_gpt.advisory_router import (
    router as agro_gpt_router,
    load_advisory_engine,
)

from sensors.simulator import SensorReading
from sensors.context import (
    SensorReading as ContextSensorReading,
    readings_from_scan,
)

from field.history import (
    database_path,
    get_history,
    get_field,
    get_field_history,
    get_scan_by_id,
    get_history_summary,
    save_scan,
    list_fields,
)
from field.memory import compare_scans
from risk import assess_field_risk

from vision.crop_registry import (
    get_crop,
    list_crops,
)

from vision.field_scan_v6 import (
    run_scan,
)


# =========================================================
# APP
# =========================================================

app = FastAPI(
    title="Smart Farm Vision API",
    version="0.8.0",
    description=(
        "Multi-crop Smart Farm field health "
        "assessment API with live sensors, "
        "irrigation advisory, and field history."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    agro_gpt_router,
)


@app.on_event("startup")
def startup_event():
    load_advisory_engine()


# =========================================================
# LIVE SENSOR STATE
# =========================================================

_sensor_lock = Lock()

_latest_sensor: SensorReading | None = None

_latest_sensor_timestamp: datetime | None = None

MAX_SENSOR_AGE_SECONDS = 120


# =========================================================
# SENSOR MODEL
# =========================================================

class SensorPayload(BaseModel):

    soil_moisture: float
    temperature: float
    humidity: float
    soil_temperature: float
    ph: float
    ec: float


# =========================================================
# SENSOR HELPERS
# =========================================================

def validate_sensor_values(
    payload: SensorPayload,
) -> None:

    if not 0.0 <= payload.soil_moisture <= 100.0:

        raise HTTPException(
            status_code=400,
            detail=(
                "soil_moisture must be "
                "between 0 and 100."
            ),
        )

    if not 0.0 <= payload.humidity <= 100.0:

        raise HTTPException(
            status_code=400,
            detail=(
                "humidity must be "
                "between 0 and 100."
            ),
        )

    if not 0.0 <= payload.ph <= 14.0:

        raise HTTPException(
            status_code=400,
            detail=(
                "ph must be "
                "between 0 and 14."
            ),
        )

    if payload.ec < 0.0:

        raise HTTPException(
            status_code=400,
            detail=(
                "ec must be "
                "greater than or equal to 0."
            ),
        )


def payload_to_sensor(
    payload: SensorPayload,
) -> SensorReading:

    return SensorReading(
        soil_moisture_pct=
            float(
                payload.soil_moisture
            ),

        air_temperature_c=
            float(
                payload.temperature
            ),

        relative_humidity_pct=
            float(
                payload.humidity
            ),

        soil_temperature_c=
            float(
                payload.soil_temperature
            ),

        soil_ph=
            float(
                payload.ph
            ),

        soil_ec_ms_cm=
            float(
                payload.ec
            ),
    )


def sensor_to_dict(
    sensor: SensorReading,
) -> dict[str, float]:

    return {
        "soil_moisture_pct":
            float(
                sensor.soil_moisture_pct
            ),

        "air_temperature_c":
            float(
                sensor.air_temperature_c
            ),

        "relative_humidity_pct":
            float(
                sensor.relative_humidity_pct
            ),

        "soil_temperature_c":
            float(
                sensor.soil_temperature_c
            ),

        "soil_ph":
            float(
                sensor.soil_ph
            ),

        "soil_ec_ms_cm":
            float(
                sensor.soil_ec_ms_cm
            ),
    }


def save_sensor(
    sensor: SensorReading,
) -> datetime:

    global _latest_sensor
    global _latest_sensor_timestamp

    timestamp = datetime.now(
        timezone.utc
    )

    with _sensor_lock:

        _latest_sensor = sensor

        _latest_sensor_timestamp = (
            timestamp
        )

    return timestamp


def get_latest_sensor() -> tuple[
    SensorReading,
    datetime,
]:

    with _sensor_lock:

        if (
            _latest_sensor is None
            or _latest_sensor_timestamp is None
        ):

            raise HTTPException(
                status_code=404,
                detail=(
                    "No live sensor reading is available. "
                    "POST a reading to /sensors first."
                ),
            )

        now = datetime.now(
            timezone.utc
        )

        age_seconds = (
            now
            - _latest_sensor_timestamp
        ).total_seconds()

        if (
            age_seconds
            > MAX_SENSOR_AGE_SECONDS
        ):

            raise HTTPException(
                status_code=409,
                detail={
                    "message":
                        "Live sensor reading is stale.",

                    "age_seconds":
                        round(
                            age_seconds,
                            2,
                        ),

                    "max_age_seconds":
                        MAX_SENSOR_AGE_SECONDS,

                    "action":
                        "Send a fresh reading to "
                        "/sensors before scanning.",
                },
            )

        return (
            _latest_sensor,
            _latest_sensor_timestamp,
        )


# =========================================================
# HEALTH
# =========================================================

@app.get("/health")
def health():

    return {
        "status":
            "ok",

        "service":
            "smart-farm-vision-api",

        "version":
            "0.8.0",
    }


# =========================================================
# CROPS
# =========================================================

@app.get("/crops")
def crops():

    return {
        "crops":
            list_crops(),
    }


@app.get("/crops/{crop}")
def crop_info(
    crop: str,
):

    crop_key = (
        crop
        .strip()
        .lower()
    )

    try:

        bundle = get_crop(
            crop_key
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


    def model_info(
        path,
    ):

        return {
            "configured":
                path is not None,

            "exists":
                (
                    path is not None
                    and path.exists()
                ),

            "path":
                (
                    str(path)
                    if path is not None
                    else None
                ),
        }


    return {
        "crop":
            crop_key,

        "name":
            bundle.name,

        "components": {
            "disease":
                model_info(
                    bundle.disease_model
                ),

            "nutrient":
                model_info(
                    bundle.nutrient_model
                ),

            "pest":
                model_info(
                    bundle.pest_model
                ),
        },
    }


# =========================================================
# LIVE SENSORS
# =========================================================

@app.get("/sensors")
def sensors():

    with _sensor_lock:

        if (
            _latest_sensor is None
            or _latest_sensor_timestamp is None
        ):

            return {
                "available":
                    False,

                "source":
                    "none",

                "sensor":
                    None,

                "timestamp":
                    None,

                "age_seconds":
                    None,

                "max_age_seconds":
                    MAX_SENSOR_AGE_SECONDS,

                "stale":
                    True,
            }

        now = datetime.now(
            timezone.utc
        )

        age_seconds = (
            now
            - _latest_sensor_timestamp
        ).total_seconds()

        stale = (
            age_seconds
            > MAX_SENSOR_AGE_SECONDS
        )

        return {
            "available":
                True,

            "source":
                "esp32",

            "sensor":
                sensor_to_dict(
                    _latest_sensor
                ),

            "timestamp":
                _latest_sensor_timestamp.isoformat(),

            "age_seconds":
                round(
                    age_seconds,
                    2,
                ),

            "max_age_seconds":
                MAX_SENSOR_AGE_SECONDS,

            "stale":
                stale,
        }


@app.post("/sensors")
def update_sensors(
    payload: SensorPayload,
):

    validate_sensor_values(
        payload
    )

    sensor = payload_to_sensor(
        payload
    )

    timestamp = save_sensor(
        sensor
    )

    return {
        "status":
            "ok",

        "message":
            "Live sensor reading updated.",

        "source":
            "esp32",

        "timestamp":
            timestamp.isoformat(),

        "age_seconds":
            0.0,

        "max_age_seconds":
            MAX_SENSOR_AGE_SECONDS,

        "stale":
            False,

        "sensor":
            sensor_to_dict(
                sensor
            ),
    }


@app.post("/sensors/reset")
def reset_sensors():

    global _latest_sensor
    global _latest_sensor_timestamp

    with _sensor_lock:

        _latest_sensor = None

        _latest_sensor_timestamp = None

    return {
        "status":
            "ok",

        "message":
            "Live sensor reading cleared.",
    }


# =========================================================
# HISTORY
# =========================================================

@app.get("/history")
def history(
    crop: str | None = None,
    limit: int = 100,
):

    if crop:

        crop = (
            crop
            .strip()
            .lower()
        )

        if crop not in list_crops():

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported crop '{crop}'."
                ),
            )

    return {
        "crop":
            crop,

        "limit":
            limit,

        "records":
            get_history(
                crop=crop,
                limit=limit,
            ),
    }


@app.get("/history/summary")
def history_summary(
    crop: str | None = None,
):

    if crop:

        crop = (
            crop
            .strip()
            .lower()
        )

        if crop not in list_crops():

            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported crop '{crop}'."
                ),
            )

    return {
        "crop":
            crop,

        "summary":
            get_history_summary(
                crop=crop
            ),
    }


@app.get("/history/database")
def history_database():

    return {
        "database":
            database_path(),
    }


@app.get("/fields")
def fields():
    return {"fields": list_fields()}


@app.get("/fields/{field_id}")
def field_detail(field_id: str):
    try:
        field_uuid = UUID(field_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid field ID.") from exc
    record = get_field(str(field_uuid))
    if record is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    return record


@app.get("/fields/{field_id}/history")
def field_history(field_id: str, limit: int = 50):
    try:
        field_uuid = UUID(field_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid field ID.") from exc
    if get_field(str(field_uuid)) is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    return {"field_id": str(field_uuid), "records": get_field_history(str(field_uuid), limit)}


@app.get("/fields/{field_id}/risk")
def field_risk(field_id: str):
    try:
        field_uuid = UUID(field_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid field ID.") from exc
    if get_field(str(field_uuid)) is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    records = get_field_history(str(field_uuid), limit=50)
    scans = [record["scan"] for record in records if record.get("scan")]
    return assess_field_risk(field_uuid, scans).model_dump(mode="json")


@app.get("/fields/{field_id}/sensors", response_model=list[ContextSensorReading])
def field_sensors(field_id: str):
    try:
        field_uuid = UUID(field_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid field ID.") from exc
    if get_field(str(field_uuid)) is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    records = get_field_history(str(field_uuid), limit=50)
    if not records:
        return []
    return [
        reading
        for record in records
        for reading in readings_from_scan(record.get("scan", {}), field_uuid)
    ]


@app.get("/fields/{field_id}/sensors/latest", response_model=list[ContextSensorReading])
def latest_field_sensors(field_id: str):
    try:
        field_uuid = UUID(field_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid field ID.") from exc
    if get_field(str(field_uuid)) is None:
        raise HTTPException(status_code=404, detail="Field not found.")
    records = get_field_history(str(field_uuid), limit=1)
    if not records:
        return []
    return readings_from_scan(records[0].get("scan", {}), field_uuid)


@app.get("/history/compare")
def history_compare(previous_scan_id: str, current_scan_id: str):
    previous = get_scan_by_id(previous_scan_id)
    current = get_scan_by_id(current_scan_id)
    if previous is None or current is None:
        raise HTTPException(status_code=404, detail="Both scans must exist.")
    return compare_scans(previous, current).model_dump(mode="json")


# =========================================================
# SCAN
# =========================================================

@app.post("/scan")
async def scan_endpoint(

    image: UploadFile = File(...),

    crop: str = Form("tomato"),

    soil_moisture: float = Form(40.0),
    soil_moisture_pct: float | None = Form(None),

    temperature: float = Form(27.0),
    air_temperature_c: float | None = Form(None),

    humidity: float = Form(55.0),
    relative_humidity_pct: float | None = Form(None),

    soil_temperature: float = Form(25.0),
    soil_temperature_c: float | None = Form(None),

    ph: float = Form(6.5),
    soil_ph: float | None = Form(None),

    ec: float = Form(0.8),
    soil_ec_ms_cm: float | None = Form(None),

    pest_confidence: float = Form(0.70),

    sensor_mode: str = Form("manual"),
    mode: str | None = Form(None),
    field_id: str | None = Form(None),
):

    # =====================================================
    # IMAGE
    # =====================================================

    if not image.filename:

        raise HTTPException(
            status_code=400,
            detail="Image filename is missing.",
        )

    extension = Path(
        image.filename
    ).suffix.lower()

    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported image type: "
                f"{extension}"
            ),
        )


    # =====================================================
    # SENSOR MODE / FIELD-ALIAS COMPATIBILITY
    # =====================================================

    if soil_moisture_pct is not None:
        soil_moisture = soil_moisture_pct
    if air_temperature_c is not None:
        temperature = air_temperature_c
    if relative_humidity_pct is not None:
        humidity = relative_humidity_pct
    if soil_temperature_c is not None:
        soil_temperature = soil_temperature_c
    if soil_ph is not None:
        ph = soil_ph
    if soil_ec_ms_cm is not None:
        ec = soil_ec_ms_cm
    if mode is not None:
        sensor_mode = mode

    normalized_field_id = None
    if field_id is not None and field_id.strip():
        try:
            normalized_field_id = str(UUID(field_id.strip()))
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid field ID.",
            ) from exc
        if get_field(normalized_field_id) is None:
            raise HTTPException(status_code=404, detail="Field not found.")

    sensor_mode = (
        sensor_mode
        .strip()
        .lower()
    )

    if sensor_mode not in {
        "manual",
        "live",
    }:

        raise HTTPException(
            status_code=400,
            detail=(
                "sensor_mode must be "
                "'manual' or 'live'."
            ),
        )


    # =====================================================
    # SENSOR
    # =====================================================

    sensor_timestamp = None

    if sensor_mode == "live":

        (
            sensor,
            sensor_timestamp,
        ) = get_latest_sensor()

        sensor_source = "esp32"

    else:

        payload = SensorPayload(

            soil_moisture=
                soil_moisture,

            temperature=
                temperature,

            humidity=
                humidity,

            soil_temperature=
                soil_temperature,

            ph=
                ph,

            ec=
                ec,
        )

        validate_sensor_values(
            payload
        )

        sensor = payload_to_sensor(
            payload
        )

        sensor_source = "manual"


    # =====================================================
    # PEST CONFIDENCE
    # =====================================================

    if not 0.0 <= pest_confidence <= 1.0:

        raise HTTPException(
            status_code=400,
            detail=(
                "pest_confidence must "
                "be between 0 and 1."
            ),
        )


    # =====================================================
    # CROP
    # =====================================================

    crop_key = (
        crop
        .strip()
        .lower()
    )

    if crop_key not in list_crops():

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported crop '{crop}'. "
                f"Available crops: "
                f"{', '.join(list_crops())}"
            ),
        )

    try:

        bundle = get_crop(
            crop_key
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


    if (
        bundle.disease_model is None
        or not bundle.disease_model.exists()
    ):

        raise HTTPException(
            status_code=503,
            detail=(
                f"Disease model is unavailable "
                f"for crop '{crop_key}'."
            ),
        )


    # =====================================================
    # TEMPORARY FILE
    # =====================================================

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension,
        ) as temp_file:

            temp_path = Path(
                temp_file.name
            )

            shutil.copyfileobj(
                image.file,
                temp_file,
            )


        # =================================================
        # RUN SCAN
        # =================================================

        result = run_scan(

            image_path=
                temp_path,

            crop_name=
                crop_key,

            sensor=
                sensor,

            pest_confidence=
                pest_confidence,
        )

        # Validate and enrich the real pipeline output before serialization.
        contract = ScanResult.from_legacy(result)
        model_metadata = []
        for task, checkpoint in (
            ("disease_classification", bundle.disease_model),
            ("nutrient_classification", bundle.nutrient_model),
            ("object_detection", bundle.pest_model),
        ):
            metadata = get_model_metadata(
                checkpoint_path=checkpoint,
                crop=crop_key,
                task=task,
            )
            if metadata is not None:
                model_metadata.append(metadata)
        contract.model_metadata = [
            ModelMetadata.model_validate(item)
            for item in model_metadata
        ]
        result = contract.legacy_payload()


        # =================================================
        # METADATA
        # =================================================

        result["crop"] = (
            crop_key
        )

        result["image"] = (
            image.filename
        )

        result["sensor_source"] = (
            sensor_source
        )

        result["sensor_mode"] = (
            sensor_mode
        )

        result["sensor_timestamp"] = (

            sensor_timestamp.isoformat()

            if sensor_timestamp is not None

            else None
        )

        result["api_version"] = (
            "0.8.0"
        )
        result["field_id"] = normalized_field_id


        # =================================================
        # SAVE HISTORY
        # =================================================

        try:

            history_id = save_scan(
                result
            )

            result["history_id"] = (
                history_id
            )

        except Exception as history_exc:

            # History should never make a
            # successful AI scan fail.
            result["history_warning"] = (
                f"History logging failed: "
                f"{history_exc}"
            )


        return result


    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


    except RuntimeError as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Scan failed: {exc}"
            ),
        ) from exc


    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Unexpected scan failure: "
                f"{exc}"
            ),
        ) from exc


    finally:

        if (
            temp_path is not None
            and temp_path.exists()
        ):

            temp_path.unlink(
                missing_ok=True
            )


# =========================================================
# ROOT
# =========================================================

@app.get("/")
def root():

    return {
        "service":
            "smart-farm-vision-api",

        "version":
            "0.8.0",

        "status":
            "ok",

        "endpoints": {

            "health":
                "/health",

            "crops":
                "/crops",

            "crop_info":
                "/crops/{crop}",

            "sensors":
                "/sensors",

            "sensor_update":
                "/sensors",

            "sensor_reset":
                "/sensors/reset",

            "scan":
                "/scan",

            "history":
                "/history",

            "history_summary":
                "/history/summary",

            "history_database":
                "/history/database",
        },

        "supported_crops":
            list_crops(),

        "sensor_modes": [
            "manual",
            "live",
        ],
    }