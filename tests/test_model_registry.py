import json

from model_registry import load_registry, validate_registry
from vision.evaluation_contract import evaluation_result


def test_registry_has_unique_versions_and_valid_classes():
    records = load_registry()
    validate_registry(records)
    assert any(record["model_name"] == "banana-pest" for record in records)


def test_evaluation_output_is_machine_readable():
    result = evaluation_result(
        config={"model_name": "example", "seed": 42},
        metrics={"precision": 0.5, "recall": 0.25},
    )
    json.dumps(result)
    assert result["schema_version"] == "1.0"
    assert "false_positives" in result
