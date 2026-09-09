from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolygonObject:
    class_id: int
    points: tuple[tuple[float, float], ...]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [point[0] for point in self.points]
        ys = [point[1] for point in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def yolo_box(self) -> tuple[int, float, float, float, float]:
        xmin, ymin, xmax, ymax = self.bbox
        return (
            self.class_id,
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            xmax - xmin,
            ymax - ymin,
        )


def parse_polygon_line(
    line: str,
    *,
    line_number: int | None = None,
) -> PolygonObject:
    fields = line.split()
    if len(fields) < 7 or len(fields[1:]) % 2:
        raise ValueError(
            f"Expected class id and at least three coordinate pairs"
            f"{f' on line {line_number}' if line_number else ''}."
        )
    try:
        class_id = int(fields[0])
        coordinates = tuple(float(value) for value in fields[1:])
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric polygon label"
            f"{f' on line {line_number}' if line_number else ''}."
        ) from exc

    if any(value < 0.0 or value > 1.0 for value in coordinates):
        raise ValueError(
            f"Polygon coordinates must be normalized to [0, 1]"
            f"{f' on line {line_number}' if line_number else ''}."
        )
    points = tuple(
        zip(coordinates[0::2], coordinates[1::2])
    )
    if points[0] != points[-1]:
        raise ValueError(
            f"Polygon must be explicitly closed"
            f"{f' on line {line_number}' if line_number else ''}."
        )
    obj = PolygonObject(class_id=class_id, points=points)
    if obj.bbox[2] <= obj.bbox[0] or obj.bbox[3] <= obj.bbox[1]:
        raise ValueError(
            f"Polygon has a degenerate bounding box"
            f"{f' on line {line_number}' if line_number else ''}."
        )
    return obj


def read_polygon_labels(
    label_path: Path,
    *,
    class_count: int = 3,
) -> list[PolygonObject]:
    objects = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        obj = parse_polygon_line(line, line_number=line_number)
        if not 0 <= obj.class_id < class_count:
            raise ValueError(f"Unknown class id {obj.class_id}.")
        objects.append(obj)
    return objects
