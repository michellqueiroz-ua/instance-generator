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

1. Load config and check it against the schema; any mismatch raises before anything else runs (`REQreate/input_json.py:198-212`).
2. Network: load pickle into `Instance` and warn about network options it will not follow (`:236-243`), or build it (`:248-252`).
3. Parse seed, problem, places, parameters, replicas, requests, filename keys (`:265-677`).
4. Build the attribute graph from `attributes` (`:678-1093`), POIs/zone probabilities on demand (`:1103-1128`), topological order (`:1131`).
5. Pickle parameters (`:1154-1158`); attach lazy matrices (`:1168-1173`); re-pickle network, write stations CSV (`:1183-1190`).
6. Generate requests for all replicas: [generate requests](generate-requests.md) (`:1217`).
7. For each replica JSON: convert to CSV (`:1253-1255`), compute name properties (`:1258-1277`), rename (`:1284-1287`), export ISA features (`:1291-1295`).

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
