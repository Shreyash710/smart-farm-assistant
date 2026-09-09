# Longitudinal Intelligence

`compare_scans(previous, current)` is a deterministic comparison foundation
for future alerts and AgroGPT context.

It reports:

- new findings;
- persistent findings;
- findings not detected now;
- risk increase/decrease/unchanged;
- image-quality change;
- model/version change;
- an explicit warning that absence means “not detected in this scan”, not
  eradication.

Finding presence is preferred to raw confidence for longitudinal reasoning.
Confidence is not prevalence, and comparisons are only as reliable as the
model and image-quality consistency.

Trend classification currently returns `NEW`, `STABLE`, `RESOLVED`,
`INSUFFICIENT_DATA`, or the reserved improvement/worsening values. A missing
finding is never presented as proven resolution by the comparison API.

History retrieval is bounded by the existing `limit` parameter (capped by the
storage layer), so a recent window does not load the entire farm history.
