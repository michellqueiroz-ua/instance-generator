---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/urgency.py
description: Mean and spread of latest_departure minus time_stamp; not called by generation
---

# Urgency

Urgency: mean and standard deviation of `latest_departure - time_stamp` over requests with `time_stamp > 0`.

## Why this shape

Measures how much notice a dynamic request gives. A library function: generation no longer calls it.

## Shape

- `urgency(df)` (`urgency.py:9`).
- Its only call, for file names at `input_json.py:1274`, is inside a disabled string block.

## Connected to

- **joins:** nothing at runtime

## If you change this

- **Hits:** callers outside generation only (none in the repo).
- **Does not hit:** generation itself.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | read |

## See

- Source: `REQreate/urgency.py`
