from pathlib import Path

from fastapi.testclient import TestClient

from api import app as app_module
from field import history
from field.memory import Farm, Field
from contracts.scan_result import ScanResult


def test_field_endpoints_return_history_and_typed_risk(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", Path(tmp_path))
    monkeypatch.setattr(history, "DB_PATH", Path(tmp_path) / "history.db")
    farm = Farm(name="Test Farm")
    field = Field(farm_id=farm.farm_id, name="North", crop="banana")
    history.save_farm(farm)
    history.save_field(field)
    result = ScanResult(
        crop="banana",
        image_quality={"acceptable": True},
        findings=[],
        risk={"level": "LOW"},
        recommendations=[],
        evidence=[],
        model_metadata=[],
        diagnostics={},
        field_id=str(field.field_id),
    ).legacy_payload()
    history.save_scan(result)
    client = TestClient(app_module.app)
    field_id = str(field.field_id)
    assert client.get("/fields").status_code == 200
    assert client.get(f"/fields/{field_id}").status_code == 200
    assert client.get(f"/fields/{field_id}/history").status_code == 200
    risk_response = client.get(f"/fields/{field_id}/risk")
    assert risk_response.status_code == 200
    assert risk_response.json()["field_id"] == field_id
    assert risk_response.json()["risk_level"] == "INSUFFICIENT_DATA"
    assert client.get("/fields/not-a-uuid").status_code == 400
