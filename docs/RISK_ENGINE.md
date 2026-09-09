# Transparent Risk Engine

The Phase 6 risk engine is deterministic and is not an ML model. It evaluates
the most recent bounded field history using only persisted `ScanResult` data.
Rule version: **1.0.0**.

## Levels and thresholds

For a field with at least two acceptable scans:

- `LOW`: score `0-24`
- `MODERATE`: score `25-49`
- `HIGH`: score `50-74`
- `CRITICAL`: score `75-100`

The score is clamped to `0-100`.

## Factors

- Current findings: `+10` per finding, capped at `+20`.
- Persistent findings across consecutive scans: `+20`.
- Reported risk increasing: `+20`.
- Reported risk decreasing: `-10`.
- Explicit HIGH/CRITICAL finding severity: `+25`.
- Two or more concurrent findings: `+10`.
- Current ScanResult reported MODERATE/HIGH/CRITICAL risk: `+15/+30/+45`.

Every factor contains its contribution, reason, and evidence identifiers.

## Insufficient evidence

An empty history, a single scan, or a current unacceptable image quality
returns `INSUFFICIENT_DATA` with score `0`. The engine does not call a field
safe when evidence is inadequate.

## Temporal and model semantics

The engine reuses `compare_scans()`. A disappeared finding is “not detected in
this scan”, not proof of resolution. A model/version change produces a warning
and prevents the result from being interpreted as an unqualified biological
trend.

Confidence is not prevalence. The engine does not infer weather, field area,
spread rates, treatment efficacy, or economic loss.

Fresh valid sensor readings are represented by a `fresh_sensor_context` factor
with contribution `0`. Sensor data is provenance evidence only; no biological
effect is inferred. Stale, invalid, or missing sensor readings produce
warnings and do not increase risk.
