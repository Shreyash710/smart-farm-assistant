from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    class_id: int
    box: Box
    confidence: float = 1.0


def iou(left: Box, right: Box) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def match_detections(
    ground_truth: Iterable[Detection],
    predictions: Iterable[Detection],
    *,
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[Detection, Detection, float]], list[Detection], list[Detection]]:
    """Deterministically perform class-aware, one-to-one greedy matching."""
    truth = list(ground_truth)
    predicted = sorted(
        predictions,
        key=lambda item: (-item.confidence, item.class_id, item.box),
    )
    used_truth: set[int] = set()
    matches: list[tuple[Detection, Detection, float]] = []
    for prediction in predicted:
        candidates = [
            (iou(prediction.box, target.box), index, target)
            for index, target in enumerate(truth)
            if index not in used_truth
            and target.class_id == prediction.class_id
        ]
        if not candidates:
            continue
        score, index, target = max(candidates, key=lambda item: (item[0], -item[1]))
        if score >= iou_threshold:
            used_truth.add(index)
            matches.append((target, prediction, score))
    unmatched_truth = [
        target for index, target in enumerate(truth) if index not in used_truth
    ]
    matched_predictions = {id(prediction) for _, prediction, _ in matches}
    unmatched_predictions = [
        prediction for prediction in predicted if id(prediction) not in matched_predictions
    ]
    return matches, unmatched_truth, unmatched_predictions


def deduplicate_detections(
    predictions: Iterable[Detection],
    *,
    iou_threshold: float = 0.5,
) -> tuple[list[Detection], int]:
    """Apply deterministic, class-aware greedy NMS and return duplicate count."""
    kept: list[Detection] = []
    duplicates = 0
    for prediction in sorted(
        predictions,
        key=lambda item: (-item.confidence, item.class_id, item.box),
    ):
        if any(
            prediction.class_id == existing.class_id
            and iou(prediction.box, existing.box) >= iou_threshold
            for existing in kept
        ):
            duplicates += 1
        else:
            kept.append(prediction)
    return kept, duplicates


def object_scale(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
