# Farm Memory

Farm memory is an additive layer over the existing SQLite history database.
Legacy `field_scans` rows and their `raw_json` payloads are retained.

## Domain model

- `Farm` owns stable `Field` identities.
- `Field` stores crop and optional area/location.
- `CropCycle` groups scans without inventing planting dates.
- `Scan` is the formal versioned `ScanResult` identity.
- `Observation` normalizes findings and risk while retaining the source scan.
- `Intervention` and `FollowUp` are contracts for future workflows.

The current scan endpoint remains backward compatible. New farm/field/cycle
records can be created through the storage helpers, while unassigned legacy
scans remain valid.

## Lifecycle

`POST /scan` runs the production pipeline, validates `ScanResult`, persists the
complete legacy-compatible payload, and creates observations only from formal
findings and risk fields. `GET /history` returns bounded rows with the
normalized formal scan under `scan`, schema version, scan ID, and observations.

`GET /history/compare` compares two persisted scan IDs.

## Integrity

IDs are UUIDs in the domain models. A field cannot be stored for an unknown
farm, and a crop cycle cannot be stored for an unknown field. Existing history
rows are never deleted or rewritten.
