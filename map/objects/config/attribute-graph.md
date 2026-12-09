---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/input_json.py
description: Directed graph of request attributes; topological order decides draw order
---

# Attribute graph (GA)

`inst.GA`: a networkx DiGraph with one node per request attribute and an edge from each attribute to those computed from it.

## Why this shape

Attributes can be expressions over other attributes, so they must be drawn in dependency order: `inst.sorted_attributes = list(nx.topological_sort(GA))` (`input_json.py:1135`).

## Shape

- Created at `input_json.py:682`, filled from `attributes` (`:704` onward), with pdfs, constraints, expressions and `dynamism` stored as node data (`:1039-1041`).
- `_add_attribute_dependencies` (`:154`) adds edges for expressions, constraints and `distance_decay_m`; `stops()` and `walk()` need `max_walking`/`walk_speed` (`IMPLICIT_ATTRIBUTES`, `:67`).
- A cycle makes `topological_sort` raise.

## Connected to

- **owned-by:** [Instance](instance.md) (`inst.GA`, `inst.sorted_attributes`)
- **joins:** [passenger request](../requests/passenger-request.md) (iterates `sorted_attributes`, `passenger_requests.py:263`)
- **looks-like-but-is-not:** `inst.parameters`, which holds instance-level values

## If you change this

- **Hits:** the order and values of every request attribute, and so the bytes of every instance.
- **Does not hit:** the network.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | write |
| request generation, dynamism fitting | read |

## See

- Source: `REQreate/input_json.py`
