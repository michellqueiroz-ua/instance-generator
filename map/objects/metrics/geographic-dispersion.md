---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/geographic_dispersion.py
description: Spatial spread of simultaneous requests (Queiroz, Lucas and Sorensen 2024, 5.4)
---

# Geographic dispersion

Geographic dispersion `gd = mu + omega` of an instance CSV.

## Why this shape

Measures how far apart simultaneous requests are, so instance families can be compared. Generation no longer calls it. A binary search over sorted times replaced the all-pairs scan with identical results (PR 113).

## Shape

- `geographic_dispersion(inst, problem, filename1)` (`geographic_dispersion.py:44`) reads `<place>/csv_format/<file>`.
- Its call for file names at `input_json.py:1280` is inside a disabled string block, so generation does not compute it.
- Name collision: `syn_instances_literature.py:25` defines a different `geographic_dispersion(inst1)`.

## Connected to

- **joins:** [Network](../network/network.md) travel times, [instance files](../outputs/instance-files.md)
- **looks-like-but-is-not:** `syn_instances_literature.geographic_dispersion`

## If you change this

- **Hits:** `tests/test_dispersion_speedups.py` and callers outside generation.
- **Does not hit:** generation itself.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | read |

## See

- Source: `REQreate/geographic_dispersion.py`
