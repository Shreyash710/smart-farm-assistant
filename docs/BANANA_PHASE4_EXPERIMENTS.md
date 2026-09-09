# Banana Phase 4 controlled experiments

## Environment constraint

An NVIDIA RTX 3050 Laptop GPU is visible to the host, but the active
environment has `torch 2.13.0+cpu` and `torch.cuda.is_available() == false`.
Therefore no training experiment was run, no candidate checkpoint was created,
and no baseline checkpoint was touched.

## Experiments

| experiment | intervention | status | decision |
|---|---|---|---|
| exp00 | frozen baseline verification | complete | baseline |
| exp01 | 640px vs 896px frozen inference | complete | INVESTIGATE |
| exp02 | one larger model | blocked | run after CUDA is available |
| exp03 | tiling/crop strategy | deferred | first validate GPU 896px candidate |
| exp04 | one balancing strategy | deferred | wait for prior evidence |
| exp05 | confidence/NMS matrix | complete | retain production defaults |

The complete 3×3 confidence/NMS matrix and the 640/896 resolution probe are
in `experiments/banana/exp05_inference_matrix/metrics.json`.

## Results

At 896px, confidence 0.25, NMS IoU 0.45:

| resolution | precision | recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 640 | 0.7544 | 0.5167 | 0.4728 | 0.1987 |
| 896 | 0.7429 | 0.6063 | 0.5427 | 0.2016 |

This is promising for small-object recall and mAP50, but it is not a trained
candidate and mAP50-95 barely changed. It cannot be promoted.

The inference matrix shows confidence 0.50 improves precision to about 0.81
but lowers recall to 0.46 and mAP50. The 0.25 threshold is therefore the
reasonable production trade-off. NMS changes within 0.45–0.70 do not produce
a consistent improvement across metrics.

## Promotion decision

**INVESTIGATE.** The best next experiment is one GPU-trained YOLO11n run at
896px with otherwise unchanged configuration, followed by the same untouched
test evaluation and small/crowded-object breakdown. If it does not improve
mAP50-95 and class-specific behavior without unacceptable cost, retain the
baseline.

## Next phase

Activate a CUDA-compatible environment, run exp01 training, then run exactly
one YOLO11s capacity comparison. Only after those results should tiling or
class-aware sampling be considered.
