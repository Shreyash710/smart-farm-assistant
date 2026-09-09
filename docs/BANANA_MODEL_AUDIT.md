# Banana model and dataset audit

## Baseline

The production checkpoint is `models/multi_crop_pest/banana/best.pt` and is
registered as Banana pest v1.0.0. The supplied test measurements are:

| images | instances | precision | recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|
| 11 | 227 | 0.7532710710 | 0.5139579685 | 0.4728877567 | 0.1987373719 |

Classes are Aphid (2158 objects), Lacewing (357), and Leaf Caterpillar (397).

## Dataset audit status

The requested source directory
`..\sih26180_project_data_backup\banana_pest` is not present in this
checkout. Consequently, this phase does not claim results for duplicates,
leakage, malformed labels, image resolution, object sizes, or split counts.
No original dataset was modified. The known class counts above are recorded
as supplied project metadata, not recomputed here.

## Annotation conversion

The existing `src/vision/pest/prepare_yolo.py` conversion reads Pascal VOC
`xmin/ymin/xmax/ymax`, clamps coordinates to image bounds, rejects degenerate
boxes, and emits normalized YOLO center/width/height values. It does not
parse polygon geometry. A polygon-specific audit and retraining decision
therefore require the unavailable raw annotations; no conversion semantics
were changed in this phase.

## Promotion decision

No candidate was trained or promoted. Retraining is not justified solely by
the supplied aggregate metrics; it requires the missing dataset audit,
per-class metrics, and failure-case review first.
