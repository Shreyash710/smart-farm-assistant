# Banana Pest Detector Model Card

## Purpose

Detect Aphid, Lacewing, and Leaf Caterpillar instances in Banana crop images
for field-scan assistance.

## Model and data

- Model: YOLO11n object detector
- Version: banana-pest v1.0.0
- Checkpoint: `models/multi_crop_pest/banana/best.pt`
- Dataset: `banana_pest`, source version `v1`
- Input size: 640×640
- Classes: Aphid, Lacewing, Leaf Caterpillar
- Training configuration: 80 epochs, batch 8, patience 15, seed 42,
  confidence threshold 0.25

## Evaluation

The reproducible test run used 11 images and 227 instances:

| precision | recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.7576 | 0.4685 | 0.4679 | 0.2016 |

Per-class precision was Aphid 0.8420, Lacewing 0.9035, Leaf Caterpillar
0.5274. Per-class recall was Aphid 0.5329, Lacewing 0.4000, and Leaf
Caterpillar 0.4727.

## Intended and non-intended use

Use as decision support for inspecting Banana plants. Do not use it as a
standalone diagnosis, pesticide prescription, yield estimate, or guarantee of
absence of pests.

## Known limitations and failure modes

Recall and mAP50-95 are limited, especially for tiny and crowded objects.
The test set is small. Localization is materially weaker on representative
crowded scenes such as A12 and LC10. Confidence is not pest severity or crop
loss risk.

No candidate has been promoted. The production checkpoint is unchanged.
