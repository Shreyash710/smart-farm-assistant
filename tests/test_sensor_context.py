from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import app
from contracts.scan_result import ScanResult
from field import history
from field.memory import Farm, Field
from risk import assess_field_risk
from sensors.context import (
    SensorFreshness,
    SensorQuality,
    readings_from_scan,
)


def _scan(field: Field, *, recorded_at: datetime, soil_moisture=31.0, quality=True):
    return ScanResult(
        crop="banana",
        timestamp=recorded_at,
        image_quality={"acceptable": quality},
        findings=[],
        risk={"level": "LOW"},
        recommendations=[],
        evidence=[],
        model_metadata=[],
        diagnostics={},
        field_id=str(field.field_id),
        sensors={
            "soil_moisture_pct": soil_moisture,
            "air_temperature_c": 27.0,
            "relative_humidity_pct": 60.0,
            "soil_temperature_c": 25.0,
            "soil_ph": 6.5,
            "soil_ec_ms_cm": 0.8,
        },
        sensor_source="manual",
    ).legacy_payload()


def _seed(tmp_path: Path, scan: dict):
    history.DB_DIR = tmp_path
    history.DB_PATH = tmp_path / "history.db"
    farm = Farm(name="Sensor Farm")
    field = Field(farm_id=farm.farm_id, name="North", crop="banana")
    history.save_farm(farm)
    history.save_field(field)
    history.save_scan(scan)
    return field


def test_fresh_valid_sensor_evidence_reaches_risk(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    farm = Farm(name="Sensor Farm")
    field = Field(farm_id=farm.farm_id, name="North", crop="banana")
    recorded_at = datetime.now(timezone.utc)
    readings = readings_from_scan(_scan(field, recorded_at=recorded_at), field.field_id, now=recorded_at)
    assert all(item.quality == SensorQuality.GOOD for item in readings)
    assert all(item.freshness == SensorFreshness.FRESH for item in readings)
    risk = assess_field_risk(field.field_id, [_scan(field, recorded_at=recorded_at)])
    assert any(factor.name == "fresh_sensor_context" for factor in risk.factors)
    assert all(factor.contribution == 0 for factor in risk.factors if factor.name == "fresh_sensor_context")


def test_stale_and_invalid_sensors_are_warned_and_excluded():
    from uuid import uuid4

    field = Field(farm_id=uuid4(), name="North", crop="banana")
    field_id = field.field_id
    stale = readings_from_scan(
        _scan(
            field,
            recorded_at=datetime.now(timezone.utc) - timedelta(minutes=5),
        ),
        field_id,
    )
    assert all(item.freshness == SensorFreshness.STALE for item in stale)
    invalid_scan = _scan(
        field,
        recorded_at=datetime.now(timezone.utc),
        soil_moisture=150,
    )
    invalid = readings_from_scan(invalid_scan, field_id)
    assert invalid[0].quality == SensorQuality.INVALID
    risk = assess_field_risk(field_id, [invalid_scan])
    sensor_factor = next(
        factor for factor in risk.factors if factor.name == "fresh_sensor_context"
    )
    assert not any("soil_moisture" in item for item in sensor_factor.evidence)
    assert any("invalid" in warning.lower() for warning in risk.warnings)


def test_field_sensor_endpoints_and_grounded_sensor_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_DIR", tmp_path)
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "history.db")
    farm = Farm(name="Sensor Farm")
    field = Field(farm_id=farm.farm_id, name="North", crop="banana")
    history.save_farm(farm)
    history.save_field(field)
    history.save_scan(_scan(field, recorded_at=datetime.now(timezone.utc)))
    client = TestClient(app)
    sensors = client.get(f"/fields/{field.field_id}/sensors/latest")
    assert sensors.status_code == 200
    assert any(item["sensor_type"] == "soil_moisture" for item in sensors.json())
    answer = client.post(
        "/agrogpt/query",
        json={"field_id": str(field.field_id), "question": "Is the soil moisture current?"},
    )
    assert answer.status_code == 200
    assert "31.0" in answer.json()["answer"]
