---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/isa_features_hook.py
description: Appends 21 ISA features per generated instance to features.csv; skips quietly on failure
---

# ISA features hook

`export_generated_instance_features`: computes the 21 instance-space features for each generated instance and appends a row to `features.csv`.

## Why this shape

The ISA chapter needs features for every instance; doing it at generation time keys rows by the final CSV name.

## Shape

- `export_generated_instance_features(json_path, instance_ref, network_graph, vehicles, csv_path, on_duplicate)` (`isa_features_hook.py:38`).
- Finds the ISA code via repo root or `ISA_FEATURES_DIR` (`_ensure_isa_on_path`, `:33`); that folder is not in the wheel.
- Called for every replica at `input_json.py:1291-1295`.
- Any exception is caught and printed as `export skipped` (`:114-117`), so a missing ISA folder never fails generation.

## Connected to

- **joins:** `isa-features-plan-implementation/` (see its `START_HERE.md`)
- **looks-like-but-is-not:** the metrics in file names (dynamism, urgency, dispersion)

## If you change this

- **Hits:** `features.csv` used by `src/isa_pipeline.py` and the chapter.
- **Does not hit:** the instance files.

## Surfaces

| Surface | Role |
|---|---|
| generation | write features.csv |
| ISA pipeline | read |

## See

- Source: `REQreate/isa_features_hook.py`
