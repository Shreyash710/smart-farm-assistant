import pytest

from vision.pest.banana_annotations import parse_polygon_line


def test_polygon_conversion_uses_extrema_and_normalized_coordinates():
    obj = parse_polygon_line("2 0.2 0.3 0.8 0.3 0.8 0.9 0.2 0.9 0.2 0.3")
    assert obj.class_id == 2
    assert obj.bbox == (0.2, 0.3, 0.8, 0.9)
    assert obj.yolo_box[0] == 2
    assert obj.yolo_box[1:] == pytest.approx((0.5, 0.6, 0.6, 0.6))


def test_polygon_conversion_rejects_open_or_out_of_range_labels():
    with pytest.raises(ValueError, match="closed"):
        parse_polygon_line("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2")
    with pytest.raises(ValueError, match="normalized"):
        parse_polygon_line("0 0.1 0.1 1.2 0.1 1.2 0.2 0.1 0.2 0.1 0.1")
