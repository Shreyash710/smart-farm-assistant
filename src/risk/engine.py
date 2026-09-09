from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from field.memory import compare_scans
from sensors.context import (
    SensorFreshness,
    SensorReading,
    sensor_warnings,
    readings_from_scan,
)


RULE_VERSION = "1.0.0"


class RiskLevel(StrEnum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class RiskFactor(BaseModel):
    name: str
    contribution: int
    reason: str
    evidence: list[str] = Field(default_factory=list)


class RiskAssessment(BaseModel):
    schema_version: str = "1.0"
    field_id: UUID
    evaluated_at: datetime
    risk_score: int
    risk_level: RiskLevel
    factors: list[RiskFactor]
    warnings: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    rule_version: str = RULE_VERSION
    sensor_readings: list[SensorReading] = Field(default_factory=list)


def _risk_level(score: int) -> RiskLevel:
    if score < 25:
        return RiskLevel.LOW
    if score < 50:
        return RiskLevel.MODERATE
    if score < 75:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


def _findings(scan: dict[str, Any]) -> list[dict[str, Any]]:
    findings = scan.get("findings")
    if isinstance(findings, list):
        return [item for item in findings if isinstance(item, dict) and item.get("name")]
    return []


def _quality_ok(scan: dict[str, Any]) -> bool:
    quality = scan.get("image_quality")
    return isinstance(quality, dict) and quality.get("acceptable") is True


def _models(scan: dict[str, Any]) -> set[tuple[Any, Any]]:
    return {
        (item.get("model_name"), item.get("model_version"))
        for item in scan.get("model_metadata", [])
        if isinstance(item, dict)
    }


def assess_field_risk(
    field_id: UUID,
    scans: list[dict[str, Any]],
) -> RiskAssessment:
    evaluated_at = datetime.now(timezone.utc)
    if not scans:
        return RiskAssessment(
            field_id=field_id,
            evaluated_at=evaluated_at,
            risk_score=0,
            risk_level=RiskLevel.INSUFFICIENT_DATA,
            factors=[],
            warnings=["No scan evidence is available for this field."],
        )
    current = scans[0]
    sensor_readings = readings_from_scan(current, field_id)
    if not _quality_ok(current):
        return RiskAssessment(
            field_id=field_id,
            evaluated_at=evaluated_at,
            risk_score=0,
            risk_level=RiskLevel.INSUFFICIENT_DATA,
            factors=[],
            warnings=["Current scan quality is insufficient for risk assessment."],
            sensor_readings=sensor_readings,
        )
    factors: list[RiskFactor] = []
    warnings: list[str] = []
    evidence: list[str] = [str(current.get("scan_id", "current scan"))]
    warnings.extend(sensor_warnings(sensor_readings))
    fresh_sensor_readings = [
        item for item in sensor_readings
        if item.freshness == SensorFreshness.FRESH
        and item.quality.value == "GOOD"
    ]
    if fresh_sensor_readings:
        factors.append(RiskFactor(
            name="fresh_sensor_context",
            contribution=0,
            reason="Fresh valid sensor evidence is available; no biological risk contribution is inferred.",
            evidence=[
                f"sensor:{item.sensor_type}:{item.recorded_at.isoformat()}"
                for item in fresh_sensor_readings
                if item.recorded_at is not None
            ],
        ))
    findings = _findings(current)
    if findings:
        contribution = min(20, len(findings) * 10)
        factors.append(RiskFactor(
            name="current_findings",
            contribution=contribution,
            reason=f"{len(findings)} finding(s) are present in the current scan.",
            evidence=[str(item["name"]) for item in findings],
        ))
    previous = scans[1] if len(scans) > 1 else None
    if previous is None:
        warnings.append("A single scan cannot establish a longitudinal trend.")
    else:
        comparison = compare_scans(previous, current)
        if comparison.persistent_findings:
            factors.append(RiskFactor(
                name="persistent_findings",
                contribution=20,
                reason="Finding(s) are present in consecutive valid scans.",
                evidence=comparison.persistent_findings,
            ))
        if comparison.risk_change == "INCREASED":
            factors.append(RiskFactor(
                name="increasing_risk",
                contribution=20,
                reason="Reported scan risk increased compared with the previous scan.",
                evidence=[previous.get("scan_id", ""), current.get("scan_id", "")],
            ))
        elif comparison.risk_change == "DECREASED":
            factors.append(RiskFactor(
                name="decreasing_risk",
                contribution=-10,
                reason="Reported scan risk decreased compared with the previous scan.",
                evidence=[previous.get("scan_id", ""), current.get("scan_id", "")],
            ))
        if comparison.model_change:
            warnings.append(
                "Model/version changed; biological trend comparisons are limited."
            )
            evidence.append("model_version_change")
    severity = [
        item for item in findings
        if str(item.get("details", {}).get("severity", "")).upper()
        in {"HIGH", "CRITICAL"}
    ]
    if severity:
        factors.append(RiskFactor(
            name="high_severity_finding",
            contribution=25,
            reason="A finding explicitly reports HIGH or CRITICAL severity.",
            evidence=[str(item["name"]) for item in severity],
        ))
    if len(findings) >= 2:
        factors.append(RiskFactor(
            name="multiple_concurrent_findings",
            contribution=10,
            reason="Multiple findings are present in the current scan.",
            evidence=[str(item["name"]) for item in findings],
        ))
    reported_level = str(
        current.get("risk", {}).get(
            "level", current.get("overall_risk", {}).get("level", "")
        )
    ).upper()
    reported_contribution = {"MODERATE": 15, "MEDIUM": 15, "HIGH": 30, "CRITICAL": 45}.get(
        reported_level, 0
    )
    if reported_contribution:
        factors.append(RiskFactor(
            name="reported_scan_risk",
            contribution=reported_contribution,
            reason=f"The current ScanResult reports {reported_level} risk.",
            evidence=[reported_level],
        ))
    score = max(0, min(100, sum(factor.contribution for factor in factors)))
    return RiskAssessment(
        field_id=field_id,
        evaluated_at=evaluated_at,
        risk_score=score,
        risk_level=_risk_level(score) if previous is not None else RiskLevel.INSUFFICIENT_DATA,
        factors=factors,
        warnings=warnings,
        evidence=evidence,
        sensor_readings=sensor_readings,
    )
