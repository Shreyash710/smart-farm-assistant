from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Finding(BaseModel):
    model_config = ConfigDict(extra="allow")

    category: str
    name: str
    confidence: float | None = None
    status: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    source: str | None = None
    value: Any = None


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_name: str
    model_version: str | None = None
    crop: str | None = None
    checkpoint_identifier: str | None = None
    task: str | None = None


class ScanResult(BaseModel):
    """Versioned scan envelope while retaining the legacy response payload."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "2.0"
    scan_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    crop: str
    image_quality: dict[str, Any]
    findings: list[Finding]
    risk: dict[str, Any]
    recommendations: list[str]
    evidence: list[Evidence]
    model_metadata: list[ModelMetadata]
    diagnostics: dict[str, Any]

    @classmethod
    def from_legacy(cls, result: dict[str, Any]) -> "ScanResult":
        vision = result.get("vision", {})
        findings: list[Finding] = []
        for category in ("disease", "nutrient"):
            component = vision.get(category, {})
            if component.get("class") is not None:
                findings.append(
                    Finding(
                        category=category,
                        name=str(component["class"]),
                        confidence=component.get("confidence"),
                        status=component.get("status"),
                        details=component,
                    )
                )
        for pest in vision.get("pests", []):
            findings.append(
                Finding(
                    category="pest",
                    name=str(pest.get("class", "unknown")),
                    confidence=pest.get("confidence"),
                    details=pest,
                )
            )

        metadata = result.get("model_metadata", [])
        if isinstance(metadata, dict):
            metadata = list(metadata.values())
        metadata = [
            item if isinstance(item, ModelMetadata) else ModelMetadata.model_validate(item)
            for item in metadata
        ]

        formal = {
            "schema_version": str(result.get("schema_version", "2.0")),
            "scan_id": str(result.get("scan_id", uuid4())),
            "timestamp": result.get("timestamp", datetime.now(timezone.utc)),
            "crop": str(result.get("crop", "unknown")),
            "image_quality": result.get("image_quality", {}),
            "findings": findings,
            "risk": result.get("risk", result.get("overall_risk", {})),
            "recommendations": result.get(
                "recommendations",
                [result["recommendation"]]
                if result.get("recommendation")
                else [],
            ),
            "evidence": result.get("evidence", []),
            "model_metadata": metadata,
            "diagnostics": result.get(
                "diagnostics",
                {
                    "warnings": result.get("warnings", []),
                    "sensor_source": result.get("sensor_source"),
                },
            ),
        }
        formal.update(result)
        return cls(**formal)

    def legacy_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible payload including all legacy keys."""
        return self.model_dump(mode="json")
