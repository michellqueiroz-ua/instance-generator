---
type: object
cluster: config
universe: leftover
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/REQreate.py
description: REQreate.py, independent_jobs.sh and reqreate.slurm from the HPC era
---

# HPC entry points

Older ways of running generation on a cluster: `REQreate/REQreate.py`, `REQreate/independent_jobs.sh`, `REQreate/reqreate.slurm`.

## Why this shape

They predate the `reqreate` command. Agent rules say leave them alone unless an issue names them.

## Shape

- `REQreate.py` imports `input_json` (`REQreate.py:7`).
- Current HPC work for the ISA chapter is in `isa-features-plan-implementation/docs/11_hpc_runbook.md`.

## Connected to

- **looks-like-but-is-not:** [reqreate command](cli.md)

## If you change this

- **Hits:** HPC job scripts outside the repo that call them by path.
- **Does not hit:** the package or the desktop app.

## Surfaces

| Surface | Role |
|---|---|
| HPC jobs | run them by path |

## See

- Source: `REQreate/REQreate.py`
