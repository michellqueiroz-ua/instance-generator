---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/schema/config.schema.json
description: The JSON a user writes; checked against the schema, then parsed by input_json
---

# Instance config

The JSON configuration that describes an instance: network, problem, places, parameters, attributes, replicas, requests, filename keys.

## Why this shape

One file per instance family makes runs reproducible and batchable (`reqreate generate <folder>`).

## Shape

- Top-level keys read by `input_json`: `network` (`input_json.py:219`), `seed` (`:269`), `problem` (`:281`), `places` (`:295`), `parameters` (`:437`), `replicas` (`:662`), `requests` (`:668`), `instance_filename` (`:674`), `travel_time_matrix` (`:684`), `servable_latest_arrival_margin` (`:698`), `attributes` (`:704`), `method_pois` (`:1107`), `zone_probabilities` (`:1119`).
- Network-build keys (`get_fixed_lines`, `max_speed_factor`, `point`/`dist`, `exclude_places`, `areas`) only matter when no pickle exists: they are parsed by `_requested_network_options` (`input_json.py:78`); with a pickle, `_cached_network_warnings` (`:120`) logs every option the pickle does not match (`:245-246`).
- Schema: `REQreate/schema/config.schema.json`, validated by `config_schema.validate_config` (`config_schema.py:25`), also runnable as `python -m REQreate.config_schema <file>` (`:47`). `input_json` runs it first and raises with every error listed (`input_json.py:209-216`); unknown keys are rejected (`additionalProperties: false`). All 5,329 configs under `examples/` passed on 2026-12-08.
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
