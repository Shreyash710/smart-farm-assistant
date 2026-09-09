from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REGISTRY_ROOT = Path(__file__).resolve().parents[2] / "model_registry"


def load_registry(root: Path = REGISTRY_ROOT) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.glob("*.json")):
        if path.name == "schema.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record["_registry_file"] = str(path)
        records.append(record)
    return records


def get_model_metadata(
    *,
    checkpoint_path: Path | None,
    crop: str,
    task: str | None = None,
) -> dict[str, Any] | None:
    resolved = checkpoint_path.resolve() if checkpoint_path else None
    for record in load_registry():
        registered = record.get("checkpoint_path")
        registered_path = (
            REGISTRY_ROOT.parent / registered
            if registered
            else None
        )
        if registered_path and resolved and registered_path.resolve() == resolved:
            return {
                "model_name": record.get("model_name"),
                "model_version": record.get("model_version"),
                "crop": crop,
                "checkpoint_identifier": registered,
                "task": task or record.get("task"),
            }
    return None


def validate_registry(records: list[dict[str, Any]] | None = None) -> None:
    """Reject duplicate model identities and invalid class lists."""
    records = load_registry() if records is None else records
    identities: set[tuple[str, str | None]] = set()
    for record in records:
        identity = (record.get("model_name"), record.get("model_version"))
        if identity in identities:
            raise ValueError(f"Duplicate model identity: {identity}")
        identities.add(identity)
        classes = record.get("classes")
        if not isinstance(classes, list) or len(classes) != len(set(classes)):
            raise ValueError(f"Invalid class list for {identity}")
