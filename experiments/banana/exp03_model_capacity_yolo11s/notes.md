# YOLO11s model-capacity experiment

## Configuration

This is one controlled capacity experiment: YOLO11s at 640px. The dataset,
class mapping, seed, 80-epoch budget, patience, optimizer, learning rate,
augmentation, and test protocol match the established YOLO11n baseline.
Batch size remained 8; no VRAM adjustment was required.

The candidate was trained in the project-local CUDA environment on the
NVIDIA GeForce RTX 3050 Laptop GPU. The production checkpoint was not
modified.

## Authoritative test results

The same untouched `banana_pest_v1` test split was evaluated with Ultralytics
at `imgsz=640`, `conf=0.25`, `iou=0.45`, and CUDA device 0.

| Metric | YOLO11n baseline | YOLO11s candidate |
| --- | ---: | ---: |
| Precision | 0.7548 | 0.6993 |
| Recall | 0.5156 | 0.5688 |
| mAP50 | 0.4729 | 0.4784 |
| mAP50-95 | 0.1987 | 0.2011 |

Per-class candidate results:

- Aphid: precision 0.8257, recall 0.6569, mAP50 0.6403, mAP50-95 0.2975
- Lacewing: precision 0.8095, recall 0.4857, mAP50 0.4562, mAP50-95 0.1550
- Leaf Caterpillar: precision 0.4627, recall 0.5636, mAP50 0.3387, mAP50-95 0.1507

The candidate improves recall, including Lacewing and Leaf Caterpillar recall,
but precision falls materially and Leaf Caterpillar precision remains poor.
The mAP improvements are small.

## Runtime and decision

YOLO11s has 9,428,953 parameters versus 2,590,425 for YOLO11n and its
checkpoint is 19.18 MB versus 5.48 MB. Measured inference VRAM is 571 MB
allocated versus 326 MB, with approximately 22.2 ms/image versus 32.2
ms/image in the local measurement.

Decision: **INVESTIGATE**. The candidate is not promoted: quality gains are
not material across the headline metrics, precision regresses, and deployment
cost increases substantially. A larger controlled study or targeted
small-object strategy would be needed before reconsidering capacity.
