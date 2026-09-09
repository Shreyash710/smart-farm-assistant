# Banana dataset audit

This audit reads, but does not modify, the source dataset at
`sih26180_project_data_backup/banana_pest`. Regenerate the machine-readable
report with:

```text
python -m vision.pest.audit_banana_dataset <dataset-root> <output.json>
```

## Dataset integrity

| split | images | objects | Aphid | Lacewing | Leaf Caterpillar |
|---|---:|---:|---:|---:|---:|
| train | 231 | 2,567 | 1,955 | 294 | 318 |
| valid | 23 | 118 | 66 | 28 | 24 |
| test | 11 | 227 | 137 | 35 | 55 |
| total | 265 | 2,912 | 2,158 | 357 | 397 |

All images are 640×640. Every image has one matching label, with no orphan
labels, empty labels, malformed records, or exact cross-split duplicates.
Object counts are highly variable: train ranges from 1 to 111 objects/image,
validation from 1 to 26, and test from 1 to 64. There are 1,847 objects with
bounding-box area below 1% of the image, so tiny-object behavior is a primary
risk.

Two cross-split pairs were flagged by a very strict perceptual hash check
(Hamming distance ≤2); one had identical perceptual hashes and one differed by
one bit. These require visual confirmation before being called leakage. Filename
base IDs did not repeat across splits.

The object distribution is imbalanced: Aphid is 74.1% of objects, Lacewing
12.3%, and Leaf Caterpillar 13.6%. This supports measuring class-specific
recall, but does not by itself justify additional oversampling.

## Annotation format

The Banana labels are normalized closed polygons:

```text
class_id x1 y1 x2 y2 ... xn yn x1 y1
```

The current `src/vision/pest/prepare_yolo.py` is an unrelated Pascal VOC/XML
IP102 converter and must not be used for this dataset. The deterministic
Banana conversion is implemented in
`src/vision/pest/banana_annotations.py`: it validates closure, class IDs, and
normalized coordinates, then derives a box from polygon extrema. The source
dataset remains untouched.

## Baseline and likely causes

The current checkpoint is evaluated at 640px on 11 test images. Repeated
evaluation measured precision 0.7576, recall 0.4685, mAP50 0.4679, and
mAP50-95 0.2016. Per-class precision was `[0.8420, 0.9035, 0.5274]` and
per-class recall `[0.5329, 0.4000, 0.4727]` in class order Aphid, Lacewing,
Leaf Caterpillar.

Representative greedy class-matched IoU analysis found:

| image | ground truth | predictions | mean matched IoU | IoU≥0.5 |
|---|---:|---:|---:|---:|
| A12 | 59 | 41 | 0.425 | 20 |
| L21 | 15 | 19 | 0.587 | 12 |
| LC10 | 51 | 73 | 0.432 | 23 |

A12 and LC10 are crowded and overwhelmingly tiny-object scenes. Their count
differences alone are not treated as failure labels; the IoU analysis shows
localization degradation. L21 is a useful counterexample with stronger
localization.

## Ranked experiments

1. **Highest value:** verify polygon-to-box targets and run a derived
   `banana_pest_v2` baseline with identical training configuration.
2. **High value:** compare image resolution and small-object settings, measuring
   tiny-object recall and mAP50-95.
3. **Medium value:** test targeted sampling or augmentation only after per-class
   and crowded-scene measurements confirm an imbalance effect.

No experiment was trained or promoted in this phase. The existing baseline
remains in production.
