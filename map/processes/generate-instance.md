---
type: process
status: verified
verified: 2026-12-08 @ 0b74f1d
consumes: [../objects/config/instance-config.md, ../objects/network/network.md]
produces: [../objects/outputs/instance-files.md]
description: config JSON through input_json to instance files on disk
---

# Generate an instance

Read one config JSON and write its instance files, one set per replica.

## Input → Movement → Output

Input is a config file and an output folder name. `input_json` loads or builds the network, parses the config into an `Instance` and attribute graph, generates requests, converts to CSV and names files `<config>_<replica>.csv`. Output is JSON, CSV, pickles and a features.csv row per replica.

## Why this shape

One function does the whole run so the CLI, the job queue, HPC scripts and CI all produce the same bytes from the same config.

## Steps

1. Load config and check it against the schema; any mismatch raises before anything else runs (`REQreate/input_json.py:202-216`).
2. Network: load pickle into `Instance` and warn about network options it will not follow (`:240-247`), or build it (`:252-256`).
3. Parse seed, problem, places, parameters, replicas, requests, filename keys (`:269-681`).
4. Build the attribute graph from `attributes` (`:682-1097`), POIs/zone probabilities on demand (`:1107-1132`), topological order (`:1135`).
5. Pickle parameters (`:1158-1162`). The block after it (`:1164-1196`: matrices, network re-pickle, stations CSV) is a disabled string; the matrices come from the network build (`REQreate/retrieve_network.py:547-549`).
6. Generate requests for all replicas: [generate requests](generate-requests.md) (`:1221`).
7. For each replica JSON: convert to CSV (`:1257-1259`), rename to `<config>_<replica>.csv` (`:1288-1292`; the metric-based naming at `:1264-1282` is a disabled string), export ISA features (`:1295-1299`).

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
