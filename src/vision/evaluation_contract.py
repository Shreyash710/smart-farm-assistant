from __future__ import annotations

from typing import Any


def evaluation_result(
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    per_class: dict[str, Any] | None = None,
    confusion_matrix: list[list[int]] | None = None,
    per_image: list[dict[str, Any]] | None = None,
    false_positives: list[dict[str, Any]] | None = None,
    false_negatives: list[dict[str, Any]] | None = None,
    pr_curves: dict[str, Any] | None = None,
    confidence_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the stable, JSON-serializable evaluation output envelope."""
    return {
        "schema_version": "1.0",
        "config": config,
        "metrics": metrics,
        "per_class": per_class or {},
        "confusion_matrix": confusion_matrix,
        "pr_curves": pr_curves,
        "confidence_analysis": confidence_analysis,
        "per_image": per_image or [],
        "false_positives": false_positives or [],
        "false_negatives": false_negatives or [],
    }
