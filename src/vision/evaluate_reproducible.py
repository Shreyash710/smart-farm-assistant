"""Small configuration-driven evaluation output writer.

The model-specific runners remain responsible for inference. This module gives
them one stable JSON and human-readable summary format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vision.evaluation_contract import evaluation_result


def write_evaluation(
    *,
    output_dir: Path,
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
    result = evaluation_result(
        config=config,
        metrics=metrics,
        per_class=per_class,
        confusion_matrix=confusion_matrix,
        per_image=per_image,
        false_positives=false_positives,
        false_negatives=false_negatives,
        pr_curves=pr_curves,
        confidence_analysis=confidence_analysis,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "Model evaluation",
        f"model: {config.get('model_name', 'unknown')}",
        f"dataset: {config.get('dataset_name', 'unknown')}",
    ]
    for key in ("precision", "recall", "map50", "map50_95"):
        if key in metrics:
            lines.append(f"{key}: {metrics[key]}")
    (output_dir / "summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    write_evaluation(
        output_dir=args.output_dir,
        config=payload["config"],
        metrics=payload["metrics"],
        per_class=payload.get("per_class"),
        confusion_matrix=payload.get("confusion_matrix"),
        per_image=payload.get("per_image"),
        false_positives=payload.get("false_positives"),
        false_negatives=payload.get("false_negatives"),
        pr_curves=payload.get("pr_curves"),
        confidence_analysis=payload.get("confidence_analysis"),
    )


if __name__ == "__main__":
    main()
