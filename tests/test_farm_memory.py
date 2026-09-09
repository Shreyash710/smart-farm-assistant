from datetime import datetime, timezone

from field.memory import CropCycle, Farm, Field, Trend, classify_trend, compare_scans


def scan(scan_id: str, names: list[str], risk: str = "LOW") -> dict:
    return {
        "scan_id": scan_id,
        "schema_version": "2.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "crop": "banana",
        "findings": [
            {"category": "pest", "name": name, "confidence": 0.8}
            for name in names
        ],
        "risk": {"level": risk},
        "image_quality": {"acceptable": True},
        "model_metadata": [{"model_name": "banana-pest", "model_version": "1.0.0"}],
    }


def test_domain_associations_are_stable():
    farm = Farm(name="Demo")
    field = Field(farm_id=farm.farm_id, name="North", crop="BANANA")
    cycle = CropCycle(field_id=field.field_id, crop=field.crop, label="Banana 2026")
    assert field.crop == "banana"
    assert cycle.field_id == field.field_id


def test_scan_comparison_covers_new_persistent_and_missing():
    comparison = compare_scans(
        scan("old", ["Aphid", "Lacewing"]),
        scan("new", ["Aphid", "Leaf Caterpillar"], "HIGH"),
    )
    assert comparison.new_findings == ["pest:Leaf Caterpillar"]
    assert comparison.persistent_findings == ["pest:Aphid"]
    assert comparison.not_detected_now == ["pest:Lacewing"]
    assert comparison.risk_change == "INCREASED"
    assert comparison.warnings


def test_trends_require_prior_history():
    current = scan("new", ["Aphid"])
    assert classify_trend(None, current, "pest:Aphid") is Trend.INSUFFICIENT_DATA
    assert classify_trend(scan("old", ["Aphid"]), current, "pest:Aphid") is Trend.STABLE
    assert classify_trend(scan("old", ["Aphid"]), scan("new", []), "pest:Aphid") is Trend.INSUFFICIENT_DATA
