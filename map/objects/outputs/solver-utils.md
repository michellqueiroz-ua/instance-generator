---
type: object
cluster: outputs
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/solver_utils.py
description: Compiles and runs the optional C++ MDHODBRP-P solver on instance files; not part of the app
---

# Solver utils

Helpers to find, compile (also via WSL) and run the optional C++ solver and parse its solution.

## Why this shape

Came from the Streamlit solver page. Since the Tkinter swap no page uses it, so it moved out of `webapp/` on 2026-12-08; `REQreate/webapp/solver_utils.py` is now a shim that aliases the old import path.

## Shape

- `_resolve_solver_source_dir` via `REQREATE_SOLVER_DIR`/`ODBRP_SOLVER_DIR` (`solver_utils.py:14`), `compile_solver` (`:93`), `compile_solver_wsl` (`:208`), `run_solver` (`:289`), `parse_solution` (`:527`).
- Importers: `tests/test_solver_utils_paths.py`. `isa-features-plan-implementation/fleet_config.py` takes the `SolverConfig` shape (`fleet_from_solver_config`) without importing it.

## Connected to

- **joins:** [instance files](instance-files.md) (reads the CSV and travel-time files)
- **looks-like-but-is-not:** part of the app UI

## If you change this

- **Hits:** its test and anyone running the solver through it (old `REQreate.webapp.solver_utils` imports still resolve).
- **Does not hit:** the app or generation.

## Surfaces

| Surface | Role |
|---|---|
| tests | read |

## See

- Source: `REQreate/solver_utils.py`
