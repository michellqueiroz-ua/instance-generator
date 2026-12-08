---
type: process
status: verified
verified: 2026-12-08 @ 1b4d108
consumes: [../objects/config/instance-config.md, ../objects/network/network.md]
produces: [../objects/outputs/instance-files.md]
description: config JSON through input_json to instance files on disk
---

# Generate an instance

Read one config JSON and write its instance files, one set per replica.

## Input → Movement → Output

Input is a config file and an output folder name. `input_json` loads or builds the network, parses the config into an `Instance` and attribute graph, generates requests, converts to CSV and names files. Output is JSON, CSV, pickles and a features.csv row per replica.

## Why this shape

One function does the whole run so the CLI, the job queue, HPC scripts and CI all produce the same bytes from the same config.

## Steps

1. Load config (`REQreate/input_json.py:120-125`).
2. Network: load pickle into `Instance` (`:148-150`) or build it (`:220-235`).
3. Parse seed, problem, places, parameters, replicas, requests, filename keys (`:248-660`).
4. Build the attribute graph from `attributes` (`:661-1076`), POIs/zone probabilities on demand (`:1086-1111`), topological order (`:1114`).
5. Pickle parameters (`:1137-1141`); attach lazy matrices (`:1151-1156`); re-pickle network, write stations CSV (`:1166-1173`).
6. Generate requests for all replicas: [generate requests](generate-requests.md) (`:1199`).
7. For each replica JSON: convert to CSV (`:1236-1238`), compute name properties (`:1241-1260`), rename (`:1267-1270`), export ISA features (`:1274-1278`).

## If you change this

- **Hits:** every output; reproducibility tests; the smoke-test workflow; HPC scripts that call it.
- **Does not hit:** already generated instances.

## Surfaces

| Surface | Role |
|---|---|
| `reqreate generate`, job queue, `REQreate.py`, CI | call it |

## See

- Objects: [instance config](../objects/config/instance-config.md), [Instance](../objects/config/instance.md), [attribute graph](../objects/config/attribute-graph.md), [instance files](../objects/outputs/instance-files.md)
- Source: `REQreate/input_json.py`
