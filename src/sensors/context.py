from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from math import isfinite
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


SENSOR_FRESHNESS_SECONDS = 120


class SensorQuality(StrEnum):
    GOOD = "GOOD"
    WARNING = "WARNING"
    INVALID = "INVALID"
    STALE = "STALE"


class SensorFreshness(StrEnum):
    FRESH = "FRESH"
    STALE = "STALE"
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"


class SensorReading(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    sensor_id: str | None = None
    field_id: UUID
    sensor_type: str
    value: float | None
    unit: str
    recorded_at: datetime | None
    quality: SensorQuality
    freshness: SensorFreshness
    source: str


_SENSOR_DEFINITIONS: tuple[tuple[str, str, str, float, float | None], ...] = (
    ("soil_moisture_pct", "soil_moisture", "%", 0.0, 100.0),
    ("air_temperature_c", "air_temperature", "degC", -50.0, 70.0),
    ("relative_humidity_pct", "relative_humidity", "%", 0.0, 100.0),
    ("soil_temperature_c", "soil_temperature", "degC", -50.0, 70.0),
    ("soil_ph", "soil_ph", "pH", 0.0, 14.0),
    ("soil_ec_ms_cm", "soil_ec", "mS/cm", 0.0, 20.0),
)


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)


def readings_from_scan(
    scan: dict[str, Any],
    field_id: UUID,
    *,
    now: datetime | None = None,
) -> list[SensorReading]:
    sensors = scan.get("sensors")
    if not isinstance(sensors, dict):
        return []
    current_time = now or datetime.now(timezone.utc)
    source = str(scan.get("sensor_source") or scan.get("sensor_mode") or "scan")
    field_match = scan.get("field_id") in (None, str(field_id))
    recorded_at = _parse_timestamp(scan.get("sensor_timestamp")) or _parse_timestamp(
        scan.get("timestamp")
    )
    readings: list[SensorReading] = []
    for key, sensor_type, unit, minimum, maximum in _SENSOR_DEFINITIONS:
        raw_value = sensors.get(key)
        valid = (
            field_match
            and isinstance(raw_value, (int, float))
            and not isinstance(raw_value, bool)
        )
        value = float(raw_value) if valid else None
        if value is not None and not isfinite(value):
            valid = False
        if value is not None and (value < minimum or (maximum is not None and value > maximum)):
            valid = False
        if not valid:
            readings.append(
                SensorReading(
                    field_id=field_id,
                    sensor_type=sensor_type,
                    value=None,
                    unit=unit,
                    recorded_at=recorded_at,
                    quality=SensorQuality.INVALID,
                    freshness=SensorFreshness.INVALID,
                    source=source,
                )
            )
            continue
        if recorded_at is None:
            freshness = SensorFreshness.UNKNOWN
            quality = SensorQuality.WARNING
        else:
            age_seconds = (current_time - recorded_at).total_seconds()
            if age_seconds < 0 or age_seconds <= SENSOR_FRESHNESS_SECONDS:
                freshness = SensorFreshness.FRESH
                quality = SensorQuality.GOOD
            else:
                freshness = SensorFreshness.STALE
                quality = SensorQuality.STALE
        readings.append(
            SensorReading(
                field_id=field_id,
                sensor_type=sensor_type,
                value=value,
                unit=unit,
                recorded_at=recorded_at,
                quality=quality,
                freshness=freshness,
                source=source,
            )
        )
    return readings


def sensor_warnings(readings: list[SensorReading]) -> list[str]:
    warnings: list[str] = []
    if not readings:
        return ["No sensor readings are available for this field."]
    if any(item.freshness in {SensorFreshness.STALE, SensorFreshness.UNKNOWN} for item in readings):
        warnings.append("Some sensor readings are stale or have unknown freshness.")
    if any(item.quality == SensorQuality.INVALID for item in readings):
        warnings.append("Some sensor readings are invalid and were excluded.")
    if not any(item.freshness == SensorFreshness.FRESH for item in readings):
        warnings.append("No fresh sensor readings are available for this field.")
    return warnings
