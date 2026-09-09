from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from vision.pest.banana_annotations import read_polygon_labels

CLASSES = ["Aphid", "Lacewing", "Leaf Caterpillar"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_dataset(root: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "dataset_name": "banana_pest",
        "dataset_version": "v1",
        "source": str(root),
        "splits": {},
        "class_counts": Counter(),
        "images_by_class": Counter(),
        "dimensions": Counter(),
        "exact_duplicate_groups": [],
        "integrity": {
            "unmatched_images": [],
            "orphan_labels": [],
            "empty_labels": [],
            "malformed_labels": [],
        },
    }
    image_hashes: dict[str, list[str]] = defaultdict(list)

    for split in ("train", "valid", "test"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        images = sorted(
            path
            for path in image_dir.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        split_report = {
            "images": len(images),
            "labels": len(labels),
            "objects": 0,
            "class_counts": Counter(),
            "images_by_class": Counter(),
        }
        report["integrity"]["unmatched_images"].extend(
            f"{split}/{path.name}"
            for path in images
            if path.stem not in label_stems
        )
        report["integrity"]["orphan_labels"].extend(
            f"{split}/{path.name}"
            for path in labels
            if path.stem not in image_stems
        )

        for image_path in images:
            image_key = f"{split}/{image_path.name}"
            image_hashes[hashlib.sha256(image_path.read_bytes()).hexdigest()].append(
                image_key
            )
            with Image.open(image_path) as image:
                report["dimensions"][f"{image.width}x{image.height}"] += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            if not label_path.read_text(encoding="utf-8").strip():
                report["integrity"]["empty_labels"].append(str(label_path))
                continue
            try:
                objects = read_polygon_labels(label_path)
            except ValueError as exc:
                report["integrity"]["malformed_labels"].append(
                    {"path": str(label_path), "error": str(exc)}
                )
                continue
            split_report["objects"] += len(objects)
            seen_classes = set()
            for obj in objects:
                name = CLASSES[obj.class_id]
                split_report["class_counts"][name] += 1
                report["class_counts"][name] += 1
                seen_classes.add(name)
            for name in seen_classes:
                split_report["images_by_class"][name] += 1
                report["images_by_class"][name] += 1
        report["splits"][split] = split_report

    report["exact_duplicate_groups"] = [
        paths for paths in image_hashes.values() if len(paths) > 1
    ]
    report["class_counts"] = dict(report["class_counts"])
    report["images_by_class"] = dict(report["images_by_class"])
    report["dimensions"] = dict(report["dimensions"])
    for split_report in report["splits"].values():
        split_report["class_counts"] = dict(split_report["class_counts"])
        split_report["images_by_class"] = dict(split_report["images_by_class"])
    report["image_count"] = sum(
        split_report["images"] for split_report in report["splits"].values()
    )
    report["object_count"] = sum(
        split_report["objects"] for split_report in report["splits"].values()
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(audit_dataset(args.dataset_root), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
