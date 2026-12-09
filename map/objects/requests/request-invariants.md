---
type: object
cluster: requests
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/invariants.py
description: Rules every generated request must satisfy; checked in tests, not during generation
---

# Request invariants

`validate_request_invariants`: time-window order, disjoint stop sets, finite values, and (with station times) servability.

## Why this shape

A broken request only shows up as a solver failure much later, so the rules are written down once and tests run them on real output.

## Shape

- `validate_request_invariants(requests, station_time=None, require_disjoint_stops=True)` returns violation dicts (`invariants.py:101`).
- Wrappers: `validate_instance_json` (`:224`), `validate_instance_csv` (`:233`), `assert_instance_invariants` (`:242`).
- Used by `tests/test_instance_invariants.py` and `tests/test_end_to_end_reproducibility.py`. `servable_window.py:23` imports it but does not call it.

## Connected to

- **joins:** [passenger request](passenger-request.md), [servable window](../metrics/servable-window.md)

## If you change this

- **Hits:** what the tests accept as a valid instance.
- **Does not hit:** generation output (nothing calls it at generation time).

## Surfaces

| Surface | Role |
|---|---|
| tests | read |

## See

- Source: `REQreate/invariants.py`
