from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from contracts.scan_result import ScanResult
from field.memory import CropCycle, Farm, Field


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

DB_DIR = (
    PROJECT_ROOT
    / "data"
    / "field_history"
)

DB_PATH = (
    DB_DIR
    / "smart_farm_history.db"
)


# =========================================================
# DATABASE
# =========================================================

def _connect() -> sqlite3.Connection:

    DB_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        DB_PATH,
        check_same_thread=False,
    )

    connection.row_factory = (
        sqlite3.Row
    )

    return connection


def init_database() -> None:

    with _connect() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS field_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                crop TEXT NOT NULL,
                image TEXT,

                sensor_source TEXT,
                sensor_mode TEXT,

                soil_moisture_pct REAL,
                air_temperature_c REAL,
                relative_humidity_pct REAL,
                soil_temperature_c REAL,
                soil_ph REAL,
                soil_ec_ms_cm REAL,

                disease TEXT,
                disease_confidence REAL,

                nutrient TEXT,
                nutrient_confidence REAL,

                pest TEXT,
                pest_confidence REAL,
                pest_count INTEGER,

                environmental_risk REAL,
                water_stress REAL,
                heat_stress REAL,
                waterlogging REAL,

                irrigation_status TEXT,
                irrigation_score REAL,
                irrigation_required INTEGER,

                overall_risk REAL,
                overall_level TEXT,

                raw_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS farms (
                farm_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                location TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS fields (
                field_id TEXT PRIMARY KEY,
                farm_id TEXT NOT NULL REFERENCES farms(farm_id),
                name TEXT NOT NULL,
                crop TEXT NOT NULL,
                area REAL,
                location TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS crop_cycles (
                cycle_id TEXT PRIMARY KEY,
                field_id TEXT NOT NULL REFERENCES fields(field_id),
                crop TEXT NOT NULL,
                label TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                observation_id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                value TEXT,
                confidence REAL,
                status TEXT,
                details_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_observations_scan
            ON observations(scan_id)
            """
        )
        existing = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(field_scans)")
        }
        for column, definition in (
            ("schema_version", "TEXT"),
            ("scan_id", "TEXT"),
            ("field_id", "TEXT"),
            ("crop_cycle_id", "TEXT"),
        ):
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE field_scans ADD COLUMN {column} {definition}"
                )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_field_scans_timestamp
            ON field_scans(timestamp)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_field_scans_crop
            ON field_scans(crop)
            """
        )

        connection.commit()


# =========================================================
# HELPERS
# =========================================================

def _safe_float(
    value: Any,
) -> float | None:

    if value is None:
        return None

    try:
        return float(value)

    except (
        TypeError,
        ValueError,
    ):
        return None


def _extract_top_prediction(
    component: dict[str, Any],
) -> tuple[str | None, float | None]:

    if not isinstance(
        component,
        dict,
    ):
        return None, None

    name = component.get(
        "class"
    )

    confidence = _safe_float(
        component.get(
            "confidence"
        )
    )

    return (
        str(name)
        if name is not None
        else None,
        confidence,
    )


def _extract_pest_summary(
    pests: Any,
) -> tuple[
    str | None,
    float | None,
    int,
]:

    if not isinstance(
        pests,
        list,
    ) or not pests:

        return (
            None,
            None,
            0,
        )

    valid_pests = [
        pest
        for pest in pests
        if isinstance(
            pest,
            dict,
        )
    ]

    if not valid_pests:

        return (
            None,
            None,
            0,
        )

    best = max(
        valid_pests,
        key=lambda item:
            _safe_float(
                item.get(
                    "confidence"
                )
            )
            or 0.0,
    )

    return (
        (
            str(
                best.get(
                    "class"
                )
            )
            if best.get(
                "class"
            ) is not None
            else None
        ),
        _safe_float(
            best.get(
                "confidence"
            )
        ),
        len(
            valid_pests
        ),
    )


# =========================================================
# SAVE SCAN
# =========================================================

def save_scan(
    result: dict[str, Any],
) -> int:

    init_database()

    vision = result.get(
        "vision",
        {},
    )

    sensors = result.get(
        "sensors",
        {},
    )

    environment = result.get(
        "environmental_risk",
        {},
    )

    irrigation = result.get(
        "irrigation_advisory",
        {},
    )

    overall = result.get(
        "overall_risk",
        {},
    )

    disease_name, disease_conf = (
        _extract_top_prediction(
            vision.get(
                "disease",
                {},
            )
        )
    )

    nutrient_name, nutrient_conf = (
        _extract_top_prediction(
            vision.get(
                "nutrient",
                {},
            )
        )
    )

    pest_name, pest_conf, pest_count = (
        _extract_pest_summary(
            vision.get(
                "pests",
                [],
            )
        )
    )

    contract = ScanResult.from_legacy(result)
    timestamp = contract.timestamp.isoformat()

    raw_json = json.dumps(
        result,
        ensure_ascii=False,
    )

    with _connect() as connection:

        cursor = connection.execute(
            """
            INSERT INTO field_scans (
                timestamp,
                crop,
                image,

                sensor_source,
                sensor_mode,

                soil_moisture_pct,
                air_temperature_c,
                relative_humidity_pct,
                soil_temperature_c,
                soil_ph,
                soil_ec_ms_cm,

                disease,
                disease_confidence,

                nutrient,
                nutrient_confidence,

                pest,
                pest_confidence,
                pest_count,

                environmental_risk,
                water_stress,
                heat_stress,
                waterlogging,

                irrigation_status,
                irrigation_score,
                irrigation_required,

                overall_risk,
                overall_level,

                raw_json,
                schema_version,
                scan_id,
                field_id,
                crop_cycle_id
            )
            VALUES (
                ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?,
                ?, ?, ?, ?
            )
            """,
            (
                timestamp,

                str(
                    result.get(
                        "crop",
                        "",
                    )
                ),

                result.get(
                    "image"
                ),

                result.get(
                    "sensor_source"
                ),

                result.get(
                    "sensor_mode"
                ),

                _safe_float(
                    sensors.get(
                        "soil_moisture_pct"
                    )
                ),

                _safe_float(
                    sensors.get(
                        "air_temperature_c"
                    )
                ),

                _safe_float(
                    sensors.get(
                        "relative_humidity_pct"
                    )
                ),

                _safe_float(
                    sensors.get(
                        "soil_temperature_c"
                    )
                ),

                _safe_float(
                    sensors.get(
                        "soil_ph"
                    )
                ),

                _safe_float(
                    sensors.get(
                        "soil_ec_ms_cm"
                    )
                ),

                disease_name,

                disease_conf,

                nutrient_name,

                nutrient_conf,

                pest_name,

                pest_conf,

                pest_count,

                _safe_float(
                    environment.get(
                        "overall_risk"
                    )
                ),

                _safe_float(
                    environment.get(
                        "water_stress"
                    )
                ),

                _safe_float(
                    environment.get(
                        "heat_stress"
                    )
                ),

                _safe_float(
                    environment.get(
                        "waterlogging"
                    )
                ),

                irrigation.get(
                    "status"
                ),

                _safe_float(
                    irrigation.get(
                        "score"
                    )
                ),

                int(
                    bool(
                        irrigation.get(
                            "irrigate",
                            False,
                        )
                    )
                ),

                _safe_float(
                    overall.get(
                        "score"
                    )
                ),

                overall.get(
                    "level"
                ),

                raw_json,
                contract.schema_version,
                contract.scan_id,
                result.get("field_id"),
                result.get("crop_cycle_id"),
            ),
        )

        connection.commit()

        for finding in contract.findings:
            connection.execute(
                """
                INSERT INTO observations (
                    observation_id, scan_id, kind, name, value,
                    confidence, status, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    contract.scan_id,
                    finding.category,
                    finding.name,
                    json.dumps(finding.details, ensure_ascii=False),
                    finding.confidence,
                    finding.status,
                    json.dumps(finding.details, ensure_ascii=False),
                ),
            )
        connection.execute(
            """
            INSERT INTO observations (
                observation_id, scan_id, kind, name, value,
                confidence, status, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                contract.scan_id,
                "risk",
                "overall",
                json.dumps(contract.risk, ensure_ascii=False),
                None,
                contract.risk.get("level") if isinstance(contract.risk, dict) else None,
                json.dumps(contract.risk, ensure_ascii=False),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


# =========================================================
# HISTORY QUERY
# =========================================================

def get_history(
    crop: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:

    init_database()

    limit = max(
        1,
        min(
            int(limit),
            1000,
        ),
    )

    with _connect() as connection:

        if crop:

            rows = connection.execute(
                """
                SELECT *
                FROM field_scans
                WHERE crop = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (
                    crop.lower(),
                    limit,
                ),
            ).fetchall()

        else:

            rows = connection.execute(
                """
                SELECT *
                FROM field_scans
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (
                    limit,
                ),
            ).fetchall()

    records = []
    for row in rows:
        record = dict(row)
        try:
            formal = json.loads(record["raw_json"])
        except (TypeError, json.JSONDecodeError):
            formal = {}
        record["scan"] = formal
        record["schema_version"] = formal.get("schema_version", record.get("schema_version"))
        record["scan_id"] = formal.get("scan_id", record.get("scan_id"))
        record["observations"] = _observations_for(record["scan_id"])
        records.append(record)
    return records


def _observations_for(scan_id: str | None) -> list[dict[str, Any]]:
    if not scan_id:
        return []
    init_database()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM observations WHERE scan_id = ? ORDER BY rowid",
            (scan_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_scan_by_id(scan_id: str) -> dict[str, Any] | None:
    init_database()
    with _connect() as connection:
        row = connection.execute(
            "SELECT raw_json FROM field_scans WHERE scan_id = ? LIMIT 1",
            (scan_id,),
        ).fetchone()
    if row is None:
        return None
    return json.loads(row["raw_json"])


# =========================================================
# SUMMARY
# =========================================================

def get_history_summary(
    crop: str | None = None,
) -> dict[str, Any]:

    init_database()

    with _connect() as connection:

        if crop:

            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS scans,
                    AVG(soil_moisture_pct)
                        AS avg_moisture,
                    AVG(air_temperature_c)
                        AS avg_temperature,
                    AVG(overall_risk)
                        AS avg_risk,
                    AVG(irrigation_score)
                        AS avg_irrigation_score,
                    SUM(irrigation_required)
                        AS irrigation_events
                FROM field_scans
                WHERE crop = ?
                """,
                (
                    crop.lower(),
                ),
            ).fetchone()

        else:

            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS scans,
                    AVG(soil_moisture_pct)
                        AS avg_moisture,
                    AVG(air_temperature_c)
                        AS avg_temperature,
                    AVG(overall_risk)
                        AS avg_risk,
                    AVG(irrigation_score)
                        AS avg_irrigation_score,
                    SUM(irrigation_required)
                        AS irrigation_events
                FROM field_scans
                """
            ).fetchone()

    return {
        "scans":
            int(
                row["scans"]
                or 0
            ),

        "avg_moisture":
            _safe_float(
                row["avg_moisture"]
            ),

        "avg_temperature":
            _safe_float(
                row["avg_temperature"]
            ),

        "avg_risk":
            _safe_float(
                row["avg_risk"]
            ),

        "avg_irrigation_score":
            _safe_float(
                row["avg_irrigation_score"]
            ),

        "irrigation_events":
            int(
                row["irrigation_events"]
                or 0
            ),
    }


# =========================================================
# DATABASE LOCATION
# =========================================================

def database_path() -> str:

    init_database()

    return str(
        DB_PATH
    )


# =========================================================
# DOMAIN PERSISTENCE
# =========================================================

def save_farm(farm: Farm) -> str:
    init_database()
    with _connect() as connection:
        connection.execute(
            "INSERT INTO farms (farm_id, name, location, created_at) VALUES (?, ?, ?, ?)",
            (str(farm.farm_id), farm.name, farm.location, farm.created_at.isoformat()),
        )
    return str(farm.farm_id)


def save_field(field: Field) -> str:
    init_database()
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM farms WHERE farm_id = ?", (str(field.farm_id),)
        ).fetchone() is None:
            raise ValueError(f"Farm {field.farm_id} does not exist")
        connection.execute(
            """
            INSERT INTO fields
                (field_id, farm_id, name, crop, area, location, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(field.field_id), str(field.farm_id), field.name, field.crop,
                field.area, field.location, field.created_at.isoformat(),
            ),
        )
    return str(field.field_id)


def save_crop_cycle(cycle: CropCycle) -> str:
    init_database()
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM fields WHERE field_id = ?", (str(cycle.field_id),)
        ).fetchone() is None:
            raise ValueError(f"Field {cycle.field_id} does not exist")
        connection.execute(
            """
            INSERT INTO crop_cycles
                (cycle_id, field_id, crop, label, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(cycle.cycle_id), str(cycle.field_id), cycle.crop,
                cycle.label, cycle.created_at.isoformat(),
            ),
        )
    return str(cycle.cycle_id)


def list_fields() -> list[dict[str, Any]]:
    init_database()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM fields ORDER BY created_at, field_id"
        ).fetchall()
    return [dict(row) for row in rows]


def get_field(field_id: str) -> dict[str, Any] | None:
    init_database()
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT f.*, farm.name AS farm_name
            FROM fields AS f
            JOIN farms AS farm ON farm.farm_id = f.farm_id
            WHERE f.field_id = ?
            """,
            (field_id,),
        ).fetchone()
    return dict(row) if row else None


def get_field_history(field_id: str, limit: int = 50) -> list[dict[str, Any]]:
    init_database()
    limit = max(1, min(int(limit), 1000))
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM field_scans
            WHERE field_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (field_id, limit),
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        try:
            record["scan"] = json.loads(record["raw_json"])
        except (TypeError, json.JSONDecodeError):
            record["scan"] = {}
        record["observations"] = _observations_for(record.get("scan_id"))
        records.append(record)
    return records


# =========================================================
# INIT
# =========================================================

init_database()