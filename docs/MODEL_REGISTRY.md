# Model registry

Production model identity is recorded as JSON under `model_registry/`. A
record uses the model name/version, task, crop, class list, checkpoint path,
dataset provenance, framework, inference defaults, status, and measured
metrics. Unknown provenance is explicitly `null`; it is never inferred from a
filename.

`src/model_registry/loader.py` loads records and validates model
name/version uniqueness and duplicate-free class lists. The scan API uses the
checkpoint path to attach `model_name`, `model_version`, `crop`, and
`checkpoint_identifier` to `ScanResult.model_metadata`.

The Banana detector is registered as `banana-pest` version `1.0.0`, and its
checkpoint is unchanged.
