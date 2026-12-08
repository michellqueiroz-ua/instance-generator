---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/schema/config.schema.json
description: The JSON a user writes; parsed by input_json, schema not enforced at generate time
---

# Instance config

The JSON configuration that describes an instance: network, problem, places, parameters, attributes, replicas, requests, filename keys.

## Why this shape

One file per instance family makes runs reproducible and batchable (`reqreate generate <folder>`).

## Shape

- Top-level keys read by `input_json`: `network` (`input_json.py:128`), `seed` (`:248`), `problem` (`:260`), `places` (`:274`), `parameters` (`:416`), `replicas` (`:641`), `requests` (`:647`), `instance_filename` (`:653`), `travel_time_matrix` (`:663`), `servable_latest_arrival_margin` (`:677`), `attributes` (`:683`), `method_pois` (`:1086`), `zone_probabilities` (`:1098`).
- Network-build keys (`get_fixed_lines`, `max_speed_factor`, `point`/`dist`, `exclude_places`, `areas`) only matter when no pickle exists (`input_json.py:174-232`).
- Schema: `REQreate/schema/config.schema.json`, validated by `config_schema.validate_config` (`config_schema.py:25`), also runnable as `python -m REQreate.config_schema <file>` (`:47`). Generation does not call it, so an invalid config fails later inside `input_json`.
- Human reference: `docs/CONFIG_REFERENCE.md`. The desktop app writes configs to `examples/webapp_instances/` (`webapp/core.py:24`).

## Connected to

- **owns:** [attribute graph](attribute-graph.md) via `attributes`
- **joins:** [Instance](instance.md), [app core](../app/app-core.md)
- **looks-like-but-is-not:** the instance JSON that generation writes (`json_format/`)

## If you change this

- **Hits:** `input_json`, the schema, `docs/CONFIG_REFERENCE.md`, the desktop app form and attribute library, and every config under `examples/` (thousands).
- **Does not hit:** an existing network pickle.

## Surfaces

| Surface | Role |
|---|---|
| users, desktop app | write |
| `input_json`, tests | read |

## See

- Source: `REQreate/input_json.py`
