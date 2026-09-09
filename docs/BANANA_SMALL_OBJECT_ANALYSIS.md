# Banana Small-Object and Adaptive Tiling Analysis

## Scope

This investigation evaluates the immutable YOLO11n 640px Banana production
checkpoint on the untouched 11-image, 227-instance test split. No model was
trained, no production routing was changed, and the source dataset was not
modified.

The standard Ultralytics benchmark remains authoritative for mAP:

- Precision: 0.7548
- Recall: 0.5156
- mAP50: 0.4729
- mAP50-95: 0.1987

The custom slice metrics below are diagnostic matching metrics, not official
mAP.

## Deterministic slice evaluator

`src/vision/pest/small_object_evaluation.py` performs:

- normalized-coordinate IoU;
- class-aware matching;
- confidence-descending deterministic ordering;
- one-to-one matching;
- IoU threshold 0.5;
- class-aware greedy duplicate suppression at IoU 0.5.

Object-area thresholds are measured as normalized bounding-box area:

- small: `< 1%`;
- medium: `1%` through `< 5%`;
- large: `>= 5%`.

Scene thresholds use ground-truth object count:

- sparse: `< 15` objects;
- crowded: `>= 15` objects.

## Baseline and tiled evaluation

The evaluator used one 2x2 tile configuration. Each 640x640 image is split
into four 400x400 tiles with a 240-pixel stride (25% overlap). Tile boxes are
mapped back to full-image normalized coordinates, then class-aware
deduplicated at IoU 0.5.

| Diagnostic metric | Full image | 2x2 tiled |
| --- | ---: | ---: |
| Predictions | 126 | 158 |
| Matched | 79 | 72 |
| Precision | 0.6270 | 0.4557 |
| Recall | 0.3480 | 0.3172 |
| Mean matched IoU | 0.6810 | 0.7018 |
| Small-object recall | 0.3892 | 0.4072 |
| Crowded-scene recall | 0.3463 | 0.3366 |

The tiled path improved small-object diagnostic recall slightly, but reduced
overall and crowded-scene recall while increasing false positives.

Official mAP for tiled inference was not claimed: the existing Ultralytics
validation protocol was not extended to tiled label transformation.

## Adaptive gate

The deterministic prototype uses only full-image output count:

`full detections >= 15 -> tiled; otherwise -> full image`

It tiled 6 of 11 images, resulting in 17 model invocations rather than 11.

| Diagnostic metric | Full image | Adaptive |
| --- | ---: | ---: |
| Precision | 0.6270 | 0.6090 |
| Recall | 0.3480 | 0.3568 |
| Mean matched IoU | 0.6810 | 0.7010 |
| Small-object recall | 0.3892 | 0.4132 |
| Crowded-scene recall | 0.3463 | 0.3561 |

The adaptive improvement is small and comes with lower precision and a
substantial invocation increase. It is not sufficient evidence for production
promotion.

## Runtime and false-positive behavior

Measured on CUDA device 0 after warmup:

- full-image latency: 51.5 ms/image;
- tiled latency: 169.9 ms/image;
- adaptive latency: 80.3 ms/image;
- full invocations: 11;
- tiled invocations: 44;
- adaptive invocations: 17;
- tile detections before merge: 223;
- detections after merge: 158;
- duplicates removed: 65.

Peak VRAM was approximately 79 MB allocated and 94 MB reserved during this
evaluation process. The production checkpoint SHA256 remained unchanged.

## Recommendation

**REJECT for production promotion.** The minimal tile strategy does not
provide a meaningful enough difficult-scene improvement to justify lower
precision, increased latency, and additional inference complexity. Keep the
normal YOLO11n 640px production path. A future investigation should first
address tile confidence/calibration and evaluate tiled predictions through a
formal benchmark protocol before considering another production experiment.
