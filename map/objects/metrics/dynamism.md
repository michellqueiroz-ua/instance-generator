---
type: object
cluster: metrics
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/dynamism.py
description: Degree of dynamism of time stamps; generation fits a target by bisection (PR 114)
---

# Dynamism

Degree of dynamism: how spread out request time stamps are over the horizon, in percent.

## Why this shape

It is a target in configs (`time_stamp.dynamism`) and also a measured property in file names, so the same `_rho` (`dynamism.py:12`) serves both.

## Shape

- Measure: `dynamism(list, ed, ld)` (`:54`), `dynamism2(dataframe, ed, ld)` (`:62`).
- Fit: `fit_dynamism(num_requests, ed, ld, target, draw)` (`:72`), a bounded bisection, used by `passenger_requests.py:973-990`.
- Known history: before PR 114, targets 2-99 produced 100% dynamism; target 1 looped forever. Whole-second stamps cap the reachable level when requests outnumber seconds.
- Measured for file names at `input_json.py:1265`.

## Connected to

- **joins:** [passenger request](../requests/passenger-request.md) time stamps, [instance files](../outputs/instance-files.md) names

## If you change this

- **Hits:** time stamps of every config with a dynamism target, and file names that include dynamism.
- **Does not hit:** locations or stops.

## Surfaces

| Surface | Role |
|---|---|
| generation | write (fit) and read (measure) |
| ISA features | read |

## See

- Source: `REQreate/dynamism.py`
