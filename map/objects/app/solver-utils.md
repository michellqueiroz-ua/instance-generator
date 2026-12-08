---
type: object
cluster: app
universe: leftover
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/webapp/solver_utils.py
description: Compiles and runs the optional C++ MDHODBRP-P solver; nothing in the app calls it now
---

# Solver utils

Helpers to find, compile (also via WSL) and run the optional C++ solver and parse its solution.

## Why this shape

Came from the Streamlit solver page; after the Tkinter swap no page imports it.

## Shape

- `_resolve_solver_source_dir` via `REQREATE_SOLVER_DIR`/`ODBRP_SOLVER_DIR` (`solver_utils.py:14`), `compile_solver` (`:93`), `compile_solver_wsl` (`:208`), `run_solver` (`:289`), `parse_solution` (`:527`).
- Only importer: `tests/test_solver_utils_paths.py`. `isa-features-plan-implementation/fleet_config.py` mentions `SolverConfig` in a docstring only.

## Connected to

- **looks-like-but-is-not:** part of the app UI

## If you change this

- **Hits:** its test.
- **Does not hit:** the app or generation.

## Surfaces

| Surface | Role |
|---|---|
| tests | read |

## See

- Source: `REQreate/webapp/solver_utils.py`
