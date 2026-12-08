---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/urgency.py
description: Mean and spread of latest_departure minus time_stamp over dynamic requests
---

# Urgency

Urgency: mean and standard deviation of `latest_departure - time_stamp` over requests with `time_stamp > 0`.

## Why this shape

Measures how much notice a dynamic request gives; used in instance names.

## Shape

- `urgency(df)` (`urgency.py:9`).
- Called for file names at `input_json.py:1270`.

## Connected to

- **joins:** [instance files](../outputs/instance-files.md) names

## If you change this

- **Hits:** file names that include urgency.
- **Does not hit:** generation itself.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | read |

## See

- Source: `REQreate/urgency.py`
