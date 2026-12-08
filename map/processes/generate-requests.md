---
type: process
status: verified
verified: 2026-12-08 @ 0b74f1d
consumes: [../objects/config/instance.md, ../objects/config/attribute-graph.md]
produces: [../objects/requests/passenger-request.md]
description: Instance.generate_requests drawing requests per replica
---

# Generate requests

Draw all requests for each replica and write one instance JSON per replica.

## Input → Movement → Output

Input is a filled `Instance` (network, GA, parameters, seed). Time stamps are fitted to a dynamism target, then each request is drawn attribute by attribute. Output is `<place>/json_format/<folder>/<config>_<n>.json`.

## Why this shape

Seeds are derived per request (and per attribute and location attempt), so a retry inside one request never shifts the others and the same config gives the same bytes.

## Steps

1. `Instance.generate_requests` loops replicas, adding `increment_seed` to `seed` each time (`REQreate/instance_class.py:116-122`).
2. `_generate_requests` seeds numpy and random (`REQreate/passenger_requests.py:812-813`), fits time stamps (`:973-990`).
3. Draw each request with `_generate_single_data_impl` (`:1077`; body `:209-760`).
4. Optional servable window (`:1100-1105`), optional travel-time matrix (`:1182-1234`), request plot (`:1261`).
5. Write the JSON (`:1266-1269`).

## If you change this

- **Hits:** every instance's bytes; `tests/test_end_to_end_reproducibility.py`; dynamism-target configs.
- **Does not hit:** network pickles.

## Surfaces

| Surface | Role |
|---|---|
| [generate an instance](generate-instance.md) | calls it |

## See

- Objects: [passenger request](../objects/requests/passenger-request.md), [dynamism](../objects/metrics/dynamism.md), [servable window](../objects/metrics/servable-window.md)
- Source: `REQreate/passenger_requests.py`
