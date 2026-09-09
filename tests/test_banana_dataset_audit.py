from pathlib import Path

from vision.pest.audit_banana_dataset import audit_dataset


DATASET = Path(
    r"C:\Users\shrey\Downloads\SIH26180_project_scaffold"
    r"\sih26180_project_data_backup\banana_pest"
)


def test_banana_dataset_integrity_snapshot():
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
