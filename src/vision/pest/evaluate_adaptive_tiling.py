from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from vision.pest.banana_annotations import read_polygon_labels
from vision.pest.small_object_evaluation import (
    Detection,
    deduplicate_detections,
    match_detections,
    object_scale,
)


CLASS_NAMES = ["Aphid", "Lacewing", "Leaf Caterpillar"]
DATASET = Path(
    r"C:\Users\shrey\Downloads\SIH26180_project_scaffold"
    r"\sih26180_project_data_backup\banana_pest"
)
CHECKPOINT = Path("models/multi_crop_pest/banana/best.pt")
OUTPUT = Path("experiments/banana/exp06_adaptive_tiling")
IOU_THRESHOLD = 0.5
CONFIDENCE = 0.25
TILE_SIZE = 400
TILE_STRIDE = 240


def labels_for(image: Path) -> list[Detection]:
    label_path = DATASET / "test" / "labels" / f"{image.stem}.txt"
    return [
        Detection(obj.class_id, obj.bbox)
        for obj in read_polygon_labels(label_path)
    ]


def result_detections(
    result,
    *,
    image_width: int,
    image_height: int,
    x_offset: int = 0,
    y_offset: int = 0,
) -> list[Detection]:
    detections = []
    for box, class_id, confidence in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.cls.cpu().numpy().astype(int),
        result.boxes.conf.cpu().numpy(),
    ):
        x1, y1, x2, y2 = box
        detections.append(
            Detection(
                int(class_id),
                (
                    (x1 + x_offset) / image_width,
                    (y1 + y_offset) / image_height,
                    (x2 + x_offset) / image_width,
                    (y2 + y_offset) / image_height,
                ),
                float(confidence),
            )
        )
    return detections


def tiled_detections(model: YOLO, image: Image.Image) -> tuple[list[Detection], int, int]:
    width, height = image.size
    raw: list[Detection] = []
    for y_offset in (0, height - TILE_SIZE):
        for x_offset in (0, width - TILE_SIZE):
            tile = image.crop((x_offset, y_offset, x_offset + TILE_SIZE, y_offset + TILE_SIZE))
            result = model.predict(
                source=np.asarray(tile),
                imgsz=640,
                device=0,
                conf=CONFIDENCE,
                iou=0.45,
                verbose=False,
            )[0]
            raw.extend(
                result_detections(
                    result,
                    image_width=width,
                    image_height=height,
                    x_offset=x_offset,
                    y_offset=y_offset,
                )
            )
    merged, duplicates = deduplicate_detections(raw, iou_threshold=IOU_THRESHOLD)
    return merged, len(raw), duplicates


def full_detections(model: YOLO, image: Image.Image) -> list[Detection]:
    result = model.predict(
        source=np.asarray(image),
        imgsz=640,
        device=0,
        conf=CONFIDENCE,
        iou=0.45,
        verbose=False,
    )[0]
    return result_detections(
        result,
        image_width=image.width,
        image_height=image.height,
    )


def summarize(
    image_records: list[dict],
    mode: str,
    *,
    include_scene_slices: bool = True,
) -> dict:
    truth = [item["truth"] for item in image_records]
    predictions = [item[mode] for item in image_records]
    all_truth = [box for boxes in truth for box in boxes]
    all_predictions = [box for boxes in predictions for box in boxes]
    matches = []
    missed = []
    false_positives = []
    for targets, predicted in zip(truth, predictions):
        current, missed_now, false_now = match_detections(
            targets, predicted, iou_threshold=IOU_THRESHOLD
        )
        matches.extend(current)
        missed.extend(missed_now)
        false_positives.extend(false_now)

    def slice_metrics(predicate):
        slice_truth = [
            box for boxes in truth for box in boxes if predicate(box.box)
        ]
        slice_matches = [
            match for match in matches
            if predicate(match[0].box) and predicate(match[1].box)
        ]
        slice_predictions = [
            box for boxes in predictions for box in boxes if predicate(box.box)
        ]
        return {
            "gt": len(slice_truth),
            "predictions": len(slice_predictions),
            "matched": len(slice_matches),
            "precision": len(slice_matches) / len(slice_predictions)
            if slice_predictions else 0.0,
            "recall": len(slice_matches) / len(slice_truth)
            if slice_truth else 0.0,
            "mean_matched_iou": sum(item[2] for item in slice_matches) / len(slice_matches)
            if slice_matches else 0.0,
        }

    def image_slice(predicate):
        selected = [
            item for item in image_records
            if predicate(len(item["truth"]))
        ]
        return summarize(selected, mode, include_scene_slices=False) if selected else {
            "gt": 0, "predictions": 0, "matched": 0,
            "precision": 0.0, "recall": 0.0, "mean_matched_iou": 0.0,
        }

    return {
        "gt": len(all_truth),
        "predictions": len(all_predictions),
        "matched": len(matches),
        "false_positives": len(false_positives),
        "precision": len(matches) / len(all_predictions) if all_predictions else 0.0,
        "recall": len(matches) / len(all_truth) if all_truth else 0.0,
        "mean_matched_iou": sum(item[2] for item in matches) / len(matches)
        if matches else 0.0,
        "small_objects": slice_metrics(lambda box: object_scale(box) < 0.01),
        "medium_objects": slice_metrics(
            lambda box: 0.01 <= object_scale(box) < 0.05
        ),
        "large_objects": slice_metrics(lambda box: object_scale(box) >= 0.05),
        **(
            {
                "sparse_scenes": image_slice(lambda count: count < 15),
                "crowded_scenes": image_slice(lambda count: count >= 15),
            }
            if include_scene_slices
            else {}
        ),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(CHECKPOINT))
    warmup_image = Image.open(
        sorted((DATASET / "test" / "images").glob("*"))[0]
    ).convert("RGB")
    full_detections(model, warmup_image)
    torch.cuda.synchronize()
    records = []
    for image_path in sorted((DATASET / "test" / "images").glob("*")):
        image = Image.open(image_path).convert("RGB")
        truth = labels_for(image_path)
        start = time.perf_counter()
        full = full_detections(model, image)
        torch.cuda.synchronize()
        full_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        tiled, raw_count, duplicates = tiled_detections(model, image)
        torch.cuda.synchronize()
        tiled_ms = (time.perf_counter() - start) * 1000
        difficult = len(full) >= 15
        records.append({
            "image": image_path.name,
            "truth": truth,
            "full": full,
            "tiled": tiled,
            "adaptive": tiled if difficult else full,
            "gate": "difficult_tiled" if difficult else "easy_full",
            "full_latency_ms": full_ms,
            "tiled_latency_ms": tiled_ms,
            "tile_raw_predictions": raw_count,
            "tile_duplicates_removed": duplicates,
        })

    def serializable(value):
        if isinstance(value, Detection):
            return {"class_id": value.class_id, "box": value.box, "confidence": value.confidence}
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, list):
            return [serializable(item) for item in value]
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        return value

    output = {
        "checkpoint": str(CHECKPOINT),
        "dataset": "banana_pest_v1",
        "test_images": len(records),
        "configuration": {
            "tile_grid": "2x2",
            "tile_size": TILE_SIZE,
            "tile_stride": TILE_STRIDE,
            "overlap": "25%",
            "confidence": CONFIDENCE,
            "deduplication_iou": IOU_THRESHOLD,
            "gate": "full-image detections >= 15 => tiled; otherwise full-image",
        },
        "full": summarize(records, "full"),
        "tiled": summarize(records, "tiled"),
        "adaptive": summarize(records, "adaptive"),
        "runtime": {
            "full_latency_ms_per_image": sum(item["full_latency_ms"] for item in records) / len(records),
            "tiled_latency_ms_per_image": sum(item["tiled_latency_ms"] for item in records) / len(records),
            "adaptive_latency_ms_per_image": sum(
                item["tiled_latency_ms"] if item["gate"] == "difficult_tiled"
                else item["full_latency_ms"] for item in records
            ) / len(records),
            "full_model_invocations": len(records),
            "tiled_model_invocations": len(records) * 4,
            "adaptive_model_invocations": sum(4 if item["gate"] == "difficult_tiled" else 1 for item in records),
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "deduplication": {
            "tile_raw_predictions": sum(
                item["tile_raw_predictions"] for item in records
            ),
            "tile_predictions_after_merge": sum(
                len(item["tiled"]) for item in records
            ),
            "duplicates_removed": sum(
                item["tile_duplicates_removed"] for item in records
            ),
        },
        "official_map": {
            "full": {
                "map50": 0.4728765062693538,
                "map50_95": 0.19872004155114378,
            },
            "tiled": None,
            "adaptive": None,
        },
        "images": serializable(records),
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(output, indent=2, default=float) + "\n"
    )
    print(json.dumps(output["runtime"], indent=2))
    print(
        json.dumps(
            {key: output[key] for key in ("full", "tiled", "adaptive")},
            indent=2,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
