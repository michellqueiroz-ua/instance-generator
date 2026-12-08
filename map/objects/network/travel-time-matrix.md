---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/passenger_requests.py
description: Station-to-station travel times written with an instance when the config asks
---

# Travel-time matrix

The station travel-time matrix written beside an instance (CSV, and into the JSON as `travel_time_matrix`) when the config sets `travel_time_matrix`.

## Why this shape

Solvers need station-to-station times. Writing them with the instance means the solver does not rebuild the road graph. See `docs/TRAVEL_TIME_MATRICES.md` for the triangle inequality rules.

## Shape

- Config key read at `input_json.py:680`.
- Written to `<place>/travel_time_matrix/travel_time_matrix_<name>_<replica>.csv` and into the JSON (`passenger_requests.py:1182-1194`); optional graphml when the `graphml` parameter is true (`:1198-1234`).
- Also read by the [servable window](../metrics/servable-window.md) as the station time source (`servable_window.py:47`).
- Leftover: `make_travel_time_matrix.py` is a script hardcoded to Diest, Belgium (`make_travel_time_matrix.py:20`).

## Connected to

- **owned-by:** an instance's output files
- **joins:** [distance matrix](distance-matrix.md), [bus stations](bus-stations.md)
- **looks-like-but-is-not:** `LazyDistanceMatrix`, the in-memory one

## If you change this

- **Hits:** solver inputs, `scripts/check_triangle_inequality.py`, the servable window.
- **Does not hit:** request sampling.

## Surfaces

| Surface | Role |
|---|---|
| generation | write |
| C++ solver, servable window | read |

## See

- Source: `REQreate/passenger_requests.py`
