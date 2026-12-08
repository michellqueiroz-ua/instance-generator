---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/servable_window.py
description: Widens latest_arrival when no station pair can meet it, before files are written
---

# Servable window

Optional widening of `latest_arrival` so every request can be served from some origin stop to some destination stop.

## Why this shape

`latest_arrival` is drawn from door-to-door time, but the solver rides between stations; without this some requests are infeasible from the start (`servable_window.py:1-15`).

## Shape

- `station_time_source(network, ttm_dir)` (`:47`) picks the station time function.
- `widen_unservable_latest_arrival(requests, station_time, margin_s)` (`:70`) edits requests in place.
- On only when the config sets `servable_latest_arrival_margin` (`input_json.py:693-698`); applied at `passenger_requests.py:1100-1105`.
- Replaces the post-generation script `isa_set/fix_unservable.py`.

## Connected to

- **joins:** [passenger request](../requests/passenger-request.md), [travel-time matrix](../network/travel-time-matrix.md), [request invariants](../requests/request-invariants.md)

## If you change this

- **Hits:** `latest_arrival` in configs that set the margin.
- **Does not hit:** configs without the key (off by default).

## Surfaces

| Surface | Role |
|---|---|
| generation | write |

## See

- Source: `REQreate/servable_window.py`
