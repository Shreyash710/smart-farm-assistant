import pytest

from vision.pest.small_object_evaluation import (
    Detection,
    deduplicate_detections,
    match_detections,
)


def test_matching_is_class_aware_and_one_to_one():
    truth = [
        Detection(0, (0.1, 0.1, 0.2, 0.2)),
        Detection(1, (0.1, 0.1, 0.2, 0.2)),
    ]
    predictions = [
        Detection(0, (0.1, 0.1, 0.2, 0.2), 0.8),
        Detection(0, (0.1, 0.1, 0.2, 0.2), 0.7),
        Detection(1, (0.1, 0.1, 0.2, 0.2), 0.6),
    ]
    matches, missed, false_positives = match_detections(truth, predictions)
    assert len(matches) == 2
    assert len(missed) == 0
    assert len(false_positives) == 1


def test_deduplication_is_class_aware_and_confidence_ordered():
    predictions = [
        Detection(0, (0.0, 0.0, 0.5, 0.5), 0.6),
        Detection(0, (0.0, 0.0, 0.5, 0.5), 0.9),
        Detection(1, (0.0, 0.0, 0.5, 0.5), 0.5),
    ]
    kept, duplicates = deduplicate_detections(predictions)
    assert duplicates == 1
    assert kept[0].class_id == 0
    assert kept[0].confidence == pytest.approx(0.9)
    assert len(kept) == 2
