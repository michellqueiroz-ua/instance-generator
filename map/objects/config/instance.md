---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/instance_class.py
description: One generation: loads the network pickle, holds seed, problem, replicas and parameters
---

# Instance

The `Instance` class: the object `input_json` fills from a config and then asks to generate requests.

## Why this shape

It keeps the network and the parsed config together so request generation takes one argument.

## Shape

- `__init__(folder_to_network)` loads `<place>/pickle/<place>.network.class.pkl` into `self.network` (`instance_class.py:23-43`), so a network must exist first.
- Fields: `seed`, `increment_seed`, `parameters` (dict), `properties = ['dynamism', 'urgency', 'geographic_dispersion']` (`:90`; only read by the disabled naming block in `input_json.py:1264-1282`), plus many interval fields set by `input_json`.
- `set_problem_type` accepts ODBRP, ODBRPFL, SBRP, DARP (`:97`).
- `generate_requests` loops replicas, bumping `seed` by `increment_seed` each time, and calls `_generate_requests` (`:116-122`).

## Connected to

- **owns:** [Network](../network/network.md), [attribute graph](attribute-graph.md)
- **joins:** [instance config](instance-config.md)
- **looks-like-but-is-not:** [Parameters class](parameters-class.md)

## If you change this

- **Hits:** seeding (changing the replica loop changes every output), request generation, metric naming.
- **Does not hit:** network building.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | write |
| `passenger_requests`, metrics | read |

## See

- Source: `REQreate/instance_class.py`
