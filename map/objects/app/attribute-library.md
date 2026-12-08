---
type: object
cluster: app
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/webapp/attribute_library.py
description: Ready-made attribute templates for ODBRP, DARP and patient transport used by the app form
---

# Attribute library

Templates of request attributes per problem type that the New instance form offers.

## Why this shape

Lets someone build a valid config without writing attribute JSON by hand.

## Shape

- `ODBRP_ATTRIBUTES` (`attribute_library.py:7`), `DARP_ATTRIBUTES` (`:240`), `PATIENT_TRANSPORT_ATTRIBUTES` (`:384`).
- `get_attributes_for_problem` (`:539`), `get_required_attributes` (`:550`), `build_attributes_list` (`:555`).

## Connected to

- **joins:** [app core](app-core.md), [attribute graph](../config/attribute-graph.md)

## If you change this

- **Hits:** configs made in the app.
- **Does not hit:** hand-written configs.

## Surfaces

| Surface | Role |
|---|---|
| desktop app | read |

## See

- Source: `REQreate/webapp/attribute_library.py`
