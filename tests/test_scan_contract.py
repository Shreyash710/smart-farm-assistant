from contracts.scan_result import ScanResult


def test_legacy_payload_is_accepted_by_scan_result():
    result = ScanResult.from_legacy(
        {
            "crop": "banana",
            "image_quality": {"acceptable": True},
            "vision": {
                "disease": {
                    "class": "Healthy",
                    "confidence": 0.9,
                    "status": "CONFIDENT",
                },
                "nutrient": {"available": False},
                "pests": [],
            },
            "overall_risk": {"score": 0, "level": "LOW"},
            "recommendation": "Continue monitoring.",
        }
    )
    payload = result.legacy_payload()
    for field in (
        "schema_version",
        "scan_id",
        "timestamp",
        "crop",
        "image_quality",
        "findings",
        "risk",
        "recommendations",
        "evidence",
        "model_metadata",
        "diagnostics",
    ):
        assert field in payload
    assert "vision" in payload
    assert ScanResult.model_validate(payload).crop == "banana"
