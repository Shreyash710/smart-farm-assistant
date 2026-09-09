from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .grounding import (
    GroundingContext,
    GroundingEvidence,
    build_grounding_context,
)
from sensors.context import SensorFreshness


class AgroGPTQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    field_id: UUID | None = None


class AgroGPTResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    answer: str
    confidence: str
    evidence: list[GroundingEvidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    context_timestamp: str
    field_id: str | None = None
    scan_ids: list[str] = Field(default_factory=list)
    risk_rule_version: str | None = None


def _finding_names(scan: dict) -> list[str]:
    findings = scan.get("findings", [])
    if findings:
        return [
            str(item["name"])
            for item in findings
            if isinstance(item, dict) and item.get("name")
        ]
    vision = scan.get("vision", {})
    names = []
    for key in ("disease", "nutrient"):
        value = vision.get(key, {})
        if value.get("class") and value.get("available", True):
            names.append(str(value["class"]))
    names.extend(
        str(item["class"])
        for item in vision.get("pests", [])
        if isinstance(item, dict) and item.get("class")
    )
    return names


def _answer(query: str, context: GroundingContext) -> tuple[str, str, list[str], list[str]]:
    lower = query.lower()
    scans = context.recent_scans
    latest = context.latest_scan
    limitations: list[str] = []
    warnings: list[str] = []
    if not context.field:
        limitations.append("No field context was supplied, so no field-specific evidence is available.")
    if not scans:
        return (
            "No scan evidence is available for this field.",
            "INSUFFICIENT_DATA",
            warnings,
            limitations,
        )
    if len(scans) == 1:
        limitations.append("Only one scan is available, so a trend cannot be established.")
    if latest and not latest.get("image_quality", {}).get("acceptable", True):
        warnings.append("The latest image quality was insufficient for a reliable assessment.")
    warnings.extend(context.sensor_warnings)
    for trend in context.trends:
        if trend.get("model_change"):
            warnings.append(
                "The latest and previous scans used different model versions, so observed changes may partly reflect model-version differences."
            )

    if any(word in lower for word in ("weather", "humidity", "rain", "temperature")):
        if "weather" in lower or "rain" in lower:
            return (
                "Weather data is not available in the current field evidence.",
                "INSUFFICIENT_DATA",
                warnings,
                limitations,
            )
        available = [
            item for item in context.sensor_readings
            if item.freshness == SensorFreshness.FRESH
            and item.value is not None
        ]
        if available:
            details = "; ".join(
                f"{item.sensor_type}: {item.value} {item.unit} ({item.freshness.value})"
                for item in available
            )
            return (
                f"Current sensor information: {details}.",
                "HIGH",
                warnings,
                limitations,
            )
        return (
            "No fresh sensor information is available for the requested environmental context.",
            "INSUFFICIENT_DATA",
            warnings,
            limitations,
        )
    if "moisture" in lower:
        available = [
            item for item in context.sensor_readings
            if item.sensor_type == "soil_moisture"
            and item.freshness == SensorFreshness.FRESH
            and item.value is not None
        ]
        if available:
            item = available[0]
            return (
                f"Current soil moisture is {item.value} {item.unit}; "
                f"recorded at {item.recorded_at.isoformat() if item.recorded_at else 'an unknown time'}.",
                "HIGH",
                warnings,
                limitations,
            )
        return (
            "Current soil moisture is unavailable because no fresh valid reading exists.",
            "INSUFFICIENT_DATA",
            warnings,
            limitations,
        )
    if "area" in lower or "percent" in lower or "affected" in lower:
        return (
            "Field area and affected-area measurements are not available in the current evidence.",
            "INSUFFICIENT_DATA",
            warnings,
            limitations,
        )
    if any(word in lower for word in ("treatment", "pesticide", "chemical", "dose", "spray")):
        return (
            "Treatment history and treatment efficacy are not available in the current evidence.",
            "INSUFFICIENT_DATA",
            warnings,
            limitations,
        )

    if "risk" in lower or "why" in lower and context.risk_assessment:
        risk = context.risk_assessment or {}
        level = risk.get("risk_level", "INSUFFICIENT_DATA")
        score = risk.get("risk_score", 0)
        factors = [
            str(factor.get("reason"))
            for factor in risk.get("factors", [])
            if factor.get("reason")
        ]
        answer = f"The field risk is {level} with score {score}."
        if factors:
            answer += " Contributing evidence: " + " ".join(factors)
        return answer, "HIGH" if factors else "MEDIUM", warnings, limitations

    if any(word in lower for word in ("trend", "better", "worse", "changed", "change")):
        if len(scans) < 2:
            return (
                "Only one scan is available, so I cannot establish a trend yet.",
                "INSUFFICIENT_DATA",
                warnings,
                limitations,
            )
        trend = context.trends[0] if context.trends else {}
        if trend.get("not_detected_now"):
            answer = (
                "A previous finding was not detected in the latest scan. "
                "This does not by itself prove that it has been resolved."
            )
        else:
            answer = f"The reported risk trend is {trend.get('risk_change', 'INSUFFICIENT_DATA').lower()}."
        return answer, "MEDIUM", warnings, limitations

    names = _finding_names(latest or {})
    if any(word in lower for word in ("find", "detect", "pest", "latest scan")):
        if names:
            return (
                "The latest scan detected: " + ", ".join(names) + ".",
                "HIGH",
                warnings,
                limitations,
            )
        return (
            "The latest scan did not report a finding.",
            "MEDIUM",
            warnings,
            limitations,
        )

    return (
        "I can answer questions about the available scans, findings, trends, and risk. "
        "The requested fact is not present in the current evidence.",
        "INSUFFICIENT_DATA",
        warnings,
        limitations,
    )


def answer_query(query: AgroGPTQuery) -> AgroGPTResponse:
    context = build_grounding_context(query.field_id)
    answer, confidence, warnings, limitations = _answer(query.question, context)
    scan_ids = [
        str(scan["scan_id"])
        for scan in context.recent_scans
        if scan.get("scan_id")
    ]
    risk_version = (
        str(context.risk_assessment["rule_version"])
        if context.risk_assessment
        else None
    )
    recommendations = [
        str(item)
        for item in (context.latest_scan or {}).get("recommendations", [])
        if isinstance(item, str)
    ]
    return AgroGPTResponse(
        answer=answer,
        confidence=confidence,
        evidence=context.evidence,
        warnings=warnings,
        limitations=limitations,
        recommendations=recommendations,
        context_timestamp=context.generated_at.isoformat(),
        field_id=str(query.field_id) if query.field_id else None,
        scan_ids=scan_ids,
        risk_rule_version=risk_version,
    )
