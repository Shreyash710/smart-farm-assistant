# Sensor Context

## Supported capabilities

The repository currently supports six scalar readings:

- soil moisture in `%`
- air temperature in `degC`
- relative humidity in `%`
- soil temperature in `degC`
- soil pH in `pH`
- soil electrical conductivity in `mS/cm`

Readings are accepted by the existing `/sensors` endpoint as an in-memory
live reading, and are also carried in `ScanResult.sensors`. Scan history
persists the values and the scan timestamp. The live endpoint identifies its
source as `esp32`; manual scan values use the existing `manual` source.
There is no sensor table or durable IoT ingestion pipeline.

## Contract and normalization

`src/sensors/context.py` exposes a typed `SensorReading`. Values are validated
against physical input bounds already enforced by the API. No value is clamped.
Invalid values become `INVALID` and are excluded from risk evidence.
Historical values are not rewritten.

Each normalized reading retains field ID, source, unit, recorded timestamp,
quality, and freshness. A scan timestamp is used for scan-captured readings
when a separate sensor timestamp is unavailable; an absent timestamp is
unknown rather than current.

## Freshness and quality

The existing live sensor age limit is 120 seconds, and the same threshold is
used for field-context readings:

- `FRESH`: valid and no more than 120 seconds old
- `STALE`: valid and older than 120 seconds
- `INVALID`: missing, non-numeric, non-finite, or outside bounds
- `UNKNOWN`: valid but without a timestamp

Quality is `GOOD` for fresh values, `STALE` for stale values, `INVALID` for
invalid values, and `WARNING` when freshness is unknown.

## Risk and AgroGPT

Fresh valid sensor evidence reaches `RiskAssessment` through a
`fresh_sensor_context` factor with contribution `0`. The factor proves
provenance without inventing biological relationships such as humidity causing
pest spread. Stale, invalid, or absent readings produce warnings and never
increase risk.

`GroundingContext.sensor_readings` preserves the same typed readings. Grounded
AgroGPT can report current soil moisture and other fresh environmental values,
while explicitly reporting stale/missing sensor data and unavailable weather.

Limitations: manual and simulated UI values are not physical measurements;
there is no durable sensor ingestion, calibration metadata, rainfall/light
support, or historical sensor stream beyond scan records.
