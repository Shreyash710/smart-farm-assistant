from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from field.history import get_field, get_field_history
from field.memory import compare_scans
from risk import assess_field_risk
from sensors.context import SensorReading


class GroundingEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: str
    source_id: str
    label: str
    detail: str


class GroundingContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    field: dict[str, Any] | None = None
    crop_cycle: dict[str, Any] | None = None
    latest_scan: dict[str, Any] | None = None
    recent_scans: list[dict[str, Any]] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    trends: list[dict[str, Any]] = Field(default_factory=list)
    risk_assessment: dict[str, Any] | None = None
    model_metadata: list[dict[str, Any]] = Field(default_factory=list)
    image_quality: dict[str, Any] | None = None
    sensor_readings: list[SensorReading] = Field(default_factory=list)
    sensor_warnings: list[str] = Field(default_factory=list)
    evidence: list[GroundingEvidence] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def build_grounding_context(field_id: UUID | str | None) -> GroundingContext:
    if field_id is None:
        return GroundingContext()

    normalized_id = str(field_id)
    field = get_field(normalized_id)
    if field is None:
        return GroundingContext()

    records = get_field_history(normalized_id, limit=50)
    scans = [record.get("scan", {}) for record in records if record.get("scan")]
    latest = scans[0] if scans else None
    previous = scans[1] if len(scans) > 1 else None
    trends: list[dict[str, Any]] = []
    if latest is not None:
        comparison = compare_scans(previous, latest)
        trends.append(comparison.model_dump(mode="json"))

    risk = assess_field_risk(UUID(normalized_id), scans).model_dump(mode="json")
    typed_risk = assess_field_risk(UUID(normalized_id), scans)
    observations = [
        observation
        for record in records
        for observation in record.get("observations", [])
    ]
    metadata = latest.get("model_metadata", []) if latest else []
    evidence: list[GroundingEvidence] = []
    if latest and latest.get("scan_id"):
        evidence.append(
            GroundingEvidence(
                source_type="scan",
                source_id=str(latest["scan_id"]),
                label="Latest scan",
                detail=f"Scan recorded for {latest.get('crop', field.get('crop', 'the field'))}.",
            )
        )
    for trend in trends:
        if trend.get("previous_scan_id"):
            evidence.append(
                GroundingEvidence(
                    source_type="comparison",
                    source_id=str(trend["current_scan_id"]),
                    label="Previous scan comparison",
                    detail="Trend and not-detected semantics come from compare_scans().",
                )
            )
    for factor in risk.get("factors", []):
        evidence.append(
            GroundingEvidence(
                source_type="risk_factor",
                source_id=normalized_id,
                label=str(factor.get("name", "Risk factor")),
                detail=str(factor.get("reason", "")),
            )
        )
    for reading in typed_risk.sensor_readings:
        if reading.recorded_at is not None:
            evidence.append(
                GroundingEvidence(
                    source_type="sensor",
                    source_id=f"{reading.sensor_type}:{reading.recorded_at.isoformat()}",
                    label=reading.sensor_type,
                    detail=(
                        f"{reading.value} {reading.unit}; "
                        f"{reading.freshness.value}; source={reading.source}; "
                        f"recorded_at={reading.recorded_at.isoformat()}."
                    ),
                )
            )

    return GroundingContext(
        field=field,
        latest_scan=latest,
        recent_scans=scans,
        observations=observations,
        trends=trends,
        risk_assessment=risk,
        model_metadata=metadata,
        image_quality=latest.get("image_quality") if latest else None,
        sensor_readings=typed_risk.sensor_readings,
        sensor_warnings=[
            warning for warning in typed_risk.warnings
            if "sensor" in warning.lower()
        ],
        evidence=evidence,
    )
