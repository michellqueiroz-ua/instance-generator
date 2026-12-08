---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/schema/config.schema.json
description: The JSON a user writes; checked against the schema, then parsed by input_json
---

# Instance config

The JSON configuration that describes an instance: network, problem, places, parameters, attributes, replicas, requests, filename keys.

## Why this shape

One file per instance family makes runs reproducible and batchable (`reqreate generate <folder>`).

## Shape

- Top-level keys read by `input_json`: `network` (`input_json.py:215`), `seed` (`:265`), `problem` (`:277`), `places` (`:291`), `parameters` (`:433`), `replicas` (`:658`), `requests` (`:664`), `instance_filename` (`:670`), `travel_time_matrix` (`:680`), `servable_latest_arrival_margin` (`:694`), `attributes` (`:700`), `method_pois` (`:1103`), `zone_probabilities` (`:1115`).
- Network-build keys (`get_fixed_lines`, `max_speed_factor`, `point`/`dist`, `exclude_places`, `areas`) only matter when no pickle exists: they are parsed by `_requested_network_options` (`input_json.py:78`); with a pickle, `_cached_network_warnings` (`:120`) logs every option the pickle does not match (`:241-242`).
- Schema: `REQreate/schema/config.schema.json`, validated by `config_schema.validate_config` (`config_schema.py:25`), also runnable as `python -m REQreate.config_schema <file>` (`:47`). `input_json` runs it first and raises with every error listed (`input_json.py:205-212`); unknown keys are rejected (`additionalProperties: false`). All 5,329 configs under `examples/` passed on 2026-12-08.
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
