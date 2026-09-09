# Grounded AgroGPT

## Architecture

`POST /agrogpt/query` resolves an optional field ID, builds a read-only
`GroundingContext` from persisted field history, and returns a typed
`AgroGPTResponse`. The legacy `/advisory` endpoint remains unchanged for
backward compatibility.

Farm-specific answers are generated only from `ScanResult`, persisted
observations, `compare_scans()`, and `RiskAssessment`. The context retains scan
IDs, comparison IDs, and risk rule versions as provenance.

## Evidence and uncertainty

Confidence is semantic, not a probability:

- `HIGH`: a directly reported finding or risk factor supports the answer.
- `MEDIUM`: the answer is supported but depends on limited history.
- `INSUFFICIENT_DATA`: the requested fact is absent, the field has no scans, or
  a trend cannot be established.

One scan cannot establish a trend. A rejected image produces a warning. A
disappeared finding is reported as “not detected”, never as resolved. A model
version change is surfaced as a warning and is not treated as biological change.

Weather, field area, treatment history, efficacy, pesticide names, doses, and
economic outcomes are explicitly unavailable unless represented by existing
evidence.

## Recommendations and limitations

The grounded endpoint does not prescribe treatments. Existing ScanResult
recommendations may be displayed by clients, but unsupported interventions are
not generated. The typed response copies only those persisted recommendations.
General agricultural knowledge remains separate from
farm-specific evidence; this endpoint does not use general knowledge to fill
missing farm facts.

Sensor readings are included only when present in field scan evidence. Their
units, source, timestamp, and freshness are preserved. Stale or invalid
readings are reported as unavailable for current conditions; weather remains
unavailable because the repository has no weather source.
