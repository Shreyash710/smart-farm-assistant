import os
from pathlib import Path

import pytest
from PIL import Image

from vision.pest.audit_banana_dataset import audit_dataset


DATASET = Path(os.environ.get("BANANA_PEST_DATASET", "data/banana_pest"))


def test_audit_counts_and_duplicate_detection(tmp_path):
    for index, split in enumerate(("train", "valid", "test")):
        root = tmp_path / split
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        Image.new("RGB", (16, 16)).save(root / "images" / "leaf.png")
        (root / "labels" / "leaf.txt").write_text(
            f"{index} 0.1 0.1 0.9 0.1 0.5 0.9 0.1 0.1\n", encoding="utf-8"
        )
    report = audit_dataset(tmp_path)
    assert report["image_count"] == report["object_count"] == 3
    assert report["class_counts"] == {"Aphid": 1, "Lacewing": 1, "Leaf Caterpillar": 1}
    assert len(report["exact_duplicate_groups"]) == 1


def test_banana_dataset_integrity_snapshot():
    if not DATASET.exists() and "BANANA_PEST_DATASET" not in os.environ:
        pytest.skip("Set BANANA_PEST_DATASET to run the private dataset snapshot")
    report = audit_dataset(DATASET)
    assert report["image_count"] == 265
    assert report["object_count"] == 2912
    assert report["class_counts"] == {
        "Aphid": 2158,
        "Lacewing": 357,
        "Leaf Caterpillar": 397,
    }
    assert report["integrity"]["unmatched_images"] == []
    assert report["integrity"]["orphan_labels"] == []
    assert report["integrity"]["empty_labels"] == []
    assert report["integrity"]["malformed_labels"] == []
