from datetime import datetime, timezone
from uuid import uuid4

from risk import RiskLevel, assess_field_risk


def scan(
    names: list[str],
    *,
    level: str = "LOW",
    quality: bool = True,
    severity: str | None = None,
    model_version: str = "1.0.0",
    scan_id: str | None = None,
) -> dict:
    return {
        "scan_id": scan_id or str(uuid4()),
        "schema_version": "2.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "crop": "banana",
        "image_quality": {"acceptable": quality},
        "findings": [
            {
                "category": "pest",
                "name": name,
                "confidence": 0.8,
                "details": {"severity": severity} if severity else {},
            }
            for name in names
        ],
        "risk": {"level": level},
        "model_metadata": [
            {"model_name": "banana-pest", "model_version": model_version}
        ],
    }


def test_risk_levels_are_deterministic_and_explainable():
    field_id = uuid4()
    assert assess_field_risk(field_id, [scan([]), scan([])]).risk_level is RiskLevel.LOW
    moderate = assess_field_risk(field_id, [scan(["Aphid"], level="MODERATE"), scan([])])
    assert moderate.risk_level is RiskLevel.MODERATE
    assert any(f.name == "current_findings" for f in moderate.factors)
    high = assess_field_risk(
        field_id,
        [scan(["Aphid"], level="HIGH", severity="HIGH"), scan([], level="HIGH")],
    )
    assert high.risk_level is RiskLevel.HIGH
    critical = assess_field_risk(
        field_id,
        [scan(["Aphid", "Lacewing"], level="CRITICAL", severity="CRITICAL"), scan([])],
    )
    assert critical.risk_level is RiskLevel.CRITICAL
    assert {factor.name for factor in critical.factors} >= {
        "high_severity_finding",
        "multiple_concurrent_findings",
        "reported_scan_risk",
    }
    assert assess_field_risk(field_id, [scan(["Aphid"]) ]).risk_level is RiskLevel.INSUFFICIENT_DATA


def test_temporal_factors_and_model_warning():
    field_id = uuid4()
    previous = scan(["Aphid"], level="LOW", model_version="1.0.0", scan_id="old")
    current = scan(["Aphid"], level="HIGH", model_version="2.0.0", scan_id="new")
    result = assess_field_risk(field_id, [current, previous])
    assert result.risk_score == 80
    assert "model/version changed; biological trend comparisons are limited." in " ".join(
        result.warnings
    ).lower()
    assert any(f.name == "persistent_findings" for f in result.factors)
    assert any(f.name == "increasing_risk" for f in result.factors)


def test_low_quality_and_disappeared_findings_are_honest():
    field_id = uuid4()
    result = assess_field_risk(
        field_id,
        [scan([], quality=False), scan(["Aphid"])],
    )
    assert result.risk_level is RiskLevel.INSUFFICIENT_DATA
    assert result.risk_score == 0
    assert "insufficient" in result.warnings[0].lower()
