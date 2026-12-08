---
type: object
cluster: requests
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/passenger_requests.py
description: One request drawn attribute by attribute in GA order, seeded per request; written as instance JSON
---

# Passenger request

A passenger request: origin, destination, stops, times and any user attributes, drawn by `_generate_single_data_impl` and saved as one entry of the instance JSON.

## Why this shape

Each request has its own seed derived from request id, replica and config seed (`passenger_requests.py:212-233`), so outputs are reproducible and one request's retries do not shift the others.

## Shape

- Per replica: `_generate_requests` (`:770`) seeds numpy and random with `inst.seed*(replica+1)` (`:812-813`), fits time stamps to a target dynamism (`:973-990`), then draws each request (`:1077`).
- Per request: `_generate_single_data_impl` (`:209`) walks `sorted_attributes` (`:263`), sampling locations from zones, POIs, places or the polygon (`:283-466`) and values from scipy pdfs (`_sample_scipy_dist`, `:181`).
- Optional widening of `latest_arrival` by the [servable window](../metrics/servable-window.md) (`:1100-1105`).
- Written to `<place>/json_format/<folder>/<config>_<replica+1>.json` (`:1266-1269`).
- ODBRPFL uses `_check_subway_routes_serve_passenger` from [fixed lines](../network/fixed-lines.md).

## Connected to

- **owned-by:** an instance JSON (`requests` list)
- **joins:** [attribute graph](../config/attribute-graph.md), [Network](../network/network.md), [request invariants](request-invariants.md)
- **looks-like-but-is-not:** a CSV row (made later by [instance files](../outputs/instance-files.md))

## If you change this

- **Hits:** every instance's bytes; `tests/test_end_to_end_reproducibility.py` and the seeding tests will flag changes.
- **Does not hit:** network pickles.

## Surfaces

| Surface | Role |
|---|---|
| generation | write |
| JsonConverter, metrics, ISA features, solvers | read |

## See

- Source: `REQreate/passenger_requests.py`
