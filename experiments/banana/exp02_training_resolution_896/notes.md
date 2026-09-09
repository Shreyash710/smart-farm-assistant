# Resolution experiment

This experiment trained YOLO11n at 896px using the repaired project-local CUDA
environment. The production 640px baseline checkpoint was not modified.

Evaluation used the untouched `banana_pest_v1` test split (11 images, 227
instances), CUDA device 0, confidence 0.25, IoU/NMS 0.45, and the same
Ultralytics validation protocol as the baseline.

Candidate headline metrics:

- Precision: 0.6686
- Recall: 0.3012
- mAP50: 0.2643
- mAP50-95: 0.1112

Compared with the frozen CUDA baseline (0.7548 / 0.5156 / 0.4729 / 0.1987),
the candidate regressed on every headline metric. Lacewing recall decreased
from 0.4286 to 0.3714, while Leaf Caterpillar recall decreased from 0.5091 to
0.1455. Localization IoU was similar (0.7217 baseline versus 0.7277
candidate), but this did not offset the detection recall loss. The candidate
also used more peak VRAM (587 MB allocated versus 326 MB in the measured
inference pass).

Decision: **REJECT**. Keep the immutable 640px production baseline. The
machine-readable headline results are in `metrics.json`; slice, localization,
latency, and VRAM measurements are in `slice_metrics.json`.

