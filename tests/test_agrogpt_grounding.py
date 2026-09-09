from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from api.app import app
from contracts.scan_result import ScanResult
from field import history
from field.memory import Farm, Field


def _seed(tmp_path: Path, *, scans: int = 2, model_version: str | list[str] = "1.0.0"):
    history.DB_DIR = tmp_path
    history.DB_PATH = tmp_path / "history.db"
    farm = Farm(name="Grounded Farm")
    field = Field(farm_id=farm.farm_id, name="North", crop="banana")
    history.save_farm(farm)
    history.save_field(field)
    for index in range(scans):
        result = ScanResult(
            scan_id=str(uuid4()),
            crop="banana",
            image_quality={"acceptable": True},
            findings=[{
                "category": "pest",
                "name": "Aphid",
                "confidence": 0.8,
                "status": "detected",
                "details": {},
            }],
            risk={"level": "HIGH" if index == 0 else "MODERATE"},
            recommendations=["Inspect affected leaves."],
            evidence=[],
            model_metadata=[{
                "model_name": "banana-pest",
                "model_version": (
                    model_version[index]
                    if isinstance(model_version, list)
                    else model_version
                ),
            }],
            diagnostics={},
            field_id=field.field_id,
        ).legacy_payload()
        history.save_scan(result)
    return field


def test_grounded_latest_scan_and_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    field = _seed(tmp_path, scans=2)
    response = TestClient(app).post(
        "/agrogpt/query",
        json={"field_id": str(field.field_id), "question": "What did you find in my latest scan?"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "Aphid" in payload["answer"]
    assert payload["confidence"] == "HIGH"
    assert payload["scan_ids"]
    assert payload["recommendations"] == ["Inspect affected leaves."]
    assert all(item["source_id"] in payload["scan_ids"] or item["source_type"] == "risk_factor" for item in payload["evidence"])


def test_grounded_questions_report_missing_facts(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    field = _seed(tmp_path, scans=1)
    client = TestClient(app)
    for question, phrase in [
        ("What is the weather?", "Weather data is not available"),
        ("What pesticide should I use?", "Treatment history and treatment efficacy"),
        ("What percentage of the field is affected?", "Field area and affected-area"),
    ]:
        payload = client.post(
            "/agrogpt/query",
            json={"field_id": str(field.field_id), "question": question},
        ).json()
        assert phrase in payload["answer"]
        assert payload["confidence"] == "INSUFFICIENT_DATA"


def test_grounded_single_scan_and_no_context(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    _seed(tmp_path, scans=1)
    client = TestClient(app)
    payload = client.post(
        "/agrogpt/query",
        json={"question": "Is the field getting better or worse?"},
    ).json()
    assert payload["confidence"] == "INSUFFICIENT_DATA"
    assert payload["field_id"] is None
    assert payload["limitations"]


def test_grounded_model_change_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    field = _seed(tmp_path, scans=2, model_version=["1.0.0", "1.1.0"])
    payload = TestClient(app).post(
        "/agrogpt/query",
        json={"field_id": str(field.field_id), "question": "Is the field getting better or worse?"},
    ).json()
    assert any("different model versions" in warning for warning in payload["warnings"])
