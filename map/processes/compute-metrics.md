---
type: process
status: verified
verified: 2026-12-08 @ 1b4d108
consumes: [../objects/requests/passenger-request.md]
produces: [../objects/metrics/isa-features.md]
description: dynamism, urgency, dispersion and ISA features on a generated instance
---

# Compute metrics

Measure each generated instance: properties that go into its file name, and ISA features that go into features.csv.

## Input → Movement → Output

Input is a replica's CSV and JSON. Dynamism, urgency and geographic dispersion are measured when listed in `instance_filename`, and the 21 ISA features are computed. Output is the final CSV name and a row in features.csv.

## Why this shape

Measuring at generation time keys features by the final file name, so later ISA steps join on it without renaming.

## Steps

1. For each property in `inst.instance_filename` that is in `inst.properties` (`REQreate/input_json.py:1258-1277`): `dynamism2` (`:1265`), `urgency` (`:1270`), `geographic_dispersion` (`:1276`).
2. `export_generated_instance_features` (`:1291-1295`); failures only print a warning (`REQreate/isa_features_hook.py:114-117`).

## If you change this

- **Hits:** file names (and so `--skip-existing`), features.csv and the ISA pipeline.
- **Does not hit:** request values.

## Surfaces

| Surface | Role |
|---|---|
| [generate an instance](generate-instance.md) | calls it |
| `src/isa_pipeline.py` | reads features.csv |

## See

- Objects: [dynamism](../objects/metrics/dynamism.md), [urgency](../objects/metrics/urgency.md), [geographic dispersion](../objects/metrics/geographic-dispersion.md), [ISA features](../objects/metrics/isa-features.md)
- Source: `REQreate/input_json.py`
