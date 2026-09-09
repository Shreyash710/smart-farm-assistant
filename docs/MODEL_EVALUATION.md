# Reproducible model evaluation

Model-specific inference scripts should write their results through
`vision.evaluate_reproducible.write_evaluation`. The output is a stable JSON
envelope containing configuration, overall metrics, per-class metrics,
confusion matrix, PR curves, confidence analysis, per-image results, false
positives, and false negatives. Unavailable analyses remain `null` or empty
lists.

The same writer also emits `summary.txt`. Evaluation is driven by the input
configuration and preserves the exact checkpoint and dataset identifiers
instead of relying on copied terminal output. GPU is not required by the
output or schema layer.

Promotion is deliberately multi-factor: a candidate must be compared with
the baseline on precision, recall, mAP50, mAP50-95, per-class performance, and
reviewed failure cases. A single improved metric is not sufficient.

The registered Banana baseline metrics are precision `0.7532710710`, recall
`0.5139579685`, mAP50 `0.4728877567`, and mAP50-95 `0.1987373719` on 11 images
and 227 instances.
