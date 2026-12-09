---
type: process
status: verified
verified: 2026-12-08 @ 0b74f1d
consumes: [../objects/requests/passenger-request.md]
produces: [../objects/metrics/isa-features.md]
description: ISA features per generated instance; the file-name metrics are disabled
---

# Compute metrics

Measure each generated instance for the ISA chapter: 21 features into features.csv.

## Input → Movement → Output

Input is a replica's JSON, after its CSV is renamed. The 21 ISA features are computed and appended to features.csv, keyed by the CSV name. Dynamism, urgency and geographic dispersion are not measured here: the loop that once put them in file names (`REQreate/input_json.py:1264-1282`) is a disabled string.

## Why this shape

Measuring at generation time keys features by the final file name, so later ISA steps join on it without renaming.

## Steps

1. `export_generated_instance_features` (`REQreate/input_json.py:1295-1299`) after the rename (`:1288-1293`).
2. Failures only print a warning (`REQreate/isa_features_hook.py:114-117`).

## If you change this

- **Hits:** features.csv and the ISA pipeline. Re-enabling the disabled naming block would change file names, and so `--skip-existing`, app discovery and features.csv keys.
- **Does not hit:** request values.

## Surfaces

| Surface | Role |
|---|---|
| [generate an instance](generate-instance.md) | calls it |
| `src/isa_pipeline.py` | reads features.csv |

## See

- Objects: [ISA features](../objects/metrics/isa-features.md), [instance files](../objects/outputs/instance-files.md)
- Source: `REQreate/input_json.py`
