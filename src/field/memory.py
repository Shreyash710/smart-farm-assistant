from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field as PydanticField, field_validator


class Trend(StrEnum):
    STABLE = "STABLE"
    IMPROVING = "IMPROVING"
    WORSENING = "WORSENING"
    NEW = "NEW"
    RESOLVED = "RESOLVED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class Farm(BaseModel):
    farm_id: UUID = PydanticField(default_factory=uuid4)
    name: str
    location: str | None = None
    created_at: datetime = PydanticField(default_factory=lambda: datetime.now(timezone.utc))
    fields: list[UUID] = PydanticField(default_factory=list)


class Field(BaseModel):
    field_id: UUID = PydanticField(default_factory=uuid4)
    farm_id: UUID
    name: str
    crop: str
    area: float | None = None
    location: str | None = None
    created_at: datetime = PydanticField(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("crop")
    @classmethod
    def normalize_crop(cls, value: str) -> str:
        value = value.strip().lower()
        if not value or len(value) > 64:
            raise ValueError("crop must be a non-empty value no longer than 64 characters")
        return value


class CropCycle(BaseModel):
    cycle_id: UUID = PydanticField(default_factory=uuid4)
    field_id: UUID
    crop: str
    label: str
    created_at: datetime = PydanticField(default_factory=lambda: datetime.now(timezone.utc))


class Scan(BaseModel):
    scan_id: UUID
    field_id: UUID | None = None
    crop_cycle_id: UUID | None = None
    schema_version: str
    timestamp: datetime
    crop: str


class Observation(BaseModel):
    observation_id: UUID = PydanticField(default_factory=uuid4)
    scan_id: UUID
    kind: str
    name: str
    value: float | str | bool | None = None
    confidence: float | None = None
    status: str | None = None
    details: dict[str, Any] = PydanticField(default_factory=dict)


class Intervention(BaseModel):
    intervention_id: UUID = PydanticField(default_factory=uuid4)
    field_id: UUID
    description: str
    created_at: datetime = PydanticField(default_factory=lambda: datetime.now(timezone.utc))


class FollowUp(BaseModel):
    follow_up_id: UUID = PydanticField(default_factory=uuid4)
    field_id: UUID
    due_at: datetime
    reason: str
    completed: bool = False


class ScanComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    previous_scan_id: str | None
    current_scan_id: str
    new_findings: list[str] = PydanticField(default_factory=list)
    persistent_findings: list[str] = PydanticField(default_factory=list)
    not_detected_now: list[str] = PydanticField(default_factory=list)
    risk_change: str = "UNCHANGED"
    quality_change: str = "UNCHANGED"
    model_change: bool = False
    warnings: list[str] = PydanticField(default_factory=list)


def _finding_names(scan: dict[str, Any]) -> set[str]:
    formal = scan.get("findings", [])
    if formal:
        return {
            f"{item.get('category', 'finding')}:{item.get('name', 'unknown')}"
            for item in formal
            if isinstance(item, dict) and item.get("name")
        }
    vision = scan.get("vision", {})
    names: set[str] = set()
    for category in ("disease", "nutrient"):
        item = vision.get(category, {})
        if item.get("class"):
            names.add(f"{category}:{item['class']}")
    for item in vision.get("pests", []):
        if item.get("class"):
            names.add(f"pest:{item['class']}")
    return names


def compare_scans(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> ScanComparison:
    current_names = _finding_names(current)
    previous_names = _finding_names(previous or {})
    previous_risk = str(
        (previous or {}).get("risk", {}).get(
            "level", (previous or {}).get("overall_risk", {}).get("level", "")
        )
    ).upper()
    current_risk = str(
        current.get("risk", {}).get(
            "level", current.get("overall_risk", {}).get("level", "")
        )
    ).upper()
    risk_order = {"LOW": 0, "MODERATE": 1, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    if previous_risk not in risk_order or current_risk not in risk_order:
        risk_change = "INSUFFICIENT_DATA"
    elif risk_order[current_risk] > risk_order[previous_risk]:
        risk_change = "INCREASED"
    elif risk_order[current_risk] < risk_order[previous_risk]:
        risk_change = "DECREASED"
    else:
        risk_change = "UNCHANGED"
    previous_quality = (previous or {}).get("image_quality", {})
    current_quality = current.get("image_quality", {})
    quality_change = "UNCHANGED"
    if previous_quality and current_quality:
        old = bool(previous_quality.get("acceptable", True))
        new = bool(current_quality.get("acceptable", True))
        quality_change = "IMPROVED" if new and not old else "DEGRADED" if old and not new else "UNCHANGED"
    previous_models = {
        (item.get("model_name"), item.get("model_version"))
        for item in (previous or {}).get("model_metadata", [])
        if isinstance(item, dict)
    }
    current_models = {
        (item.get("model_name"), item.get("model_version"))
        for item in current.get("model_metadata", [])
        if isinstance(item, dict)
    }
    return ScanComparison(
        previous_scan_id=(previous or {}).get("scan_id"),
        current_scan_id=str(current.get("scan_id", "")),
        new_findings=sorted(current_names - previous_names),
        persistent_findings=sorted(current_names & previous_names),
        not_detected_now=sorted(previous_names - current_names),
        risk_change=risk_change,
        quality_change=quality_change,
        model_change=bool(previous_models and current_models and previous_models != current_models),
        warnings=(
            ["Absence means not detected in this scan; it does not establish resolution."]
            if previous_names - current_names
            else []
        ),
    )


def classify_trend(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    finding: str,
) -> Trend:
    if previous is None:
        return Trend.INSUFFICIENT_DATA
    old = finding in _finding_names(previous)
    new = finding in _finding_names(current)
    if new and not old:
        return Trend.NEW
    if old and new:
        return Trend.STABLE
    if old and not new:
        return Trend.INSUFFICIENT_DATA
    return Trend.INSUFFICIENT_DATA
