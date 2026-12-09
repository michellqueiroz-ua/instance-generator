---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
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
- Called for every replica at `input_json.py:1295-1299`.
- Any exception is caught and printed as `export skipped` (`:114-117`), so a missing ISA folder never fails generation.

## Connected to

- **joins:** `isa-features-plan-implementation/` (see its `START_HERE.md`)
- **looks-like-but-is-not:** dynamism, urgency and dispersion, which are no longer measured at generation time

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
