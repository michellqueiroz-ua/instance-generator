---
type: object
cluster: config
universe: ghost
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/parameters_class.py
description: Five-line wrapper that only exists to pickle inst.parameters
---

# Parameters class

`Parameters`: a class with one field, `parameters`, used only to pickle `inst.parameters` as `<name>.param.class.pkl`.

## Why this shape

No design reason survives; it is a pickle container.

## Shape

- Whole class: `parameters_class.py:1-5`.
- Only use: `input_json.py:1158-1162`.

## Connected to

- **owned-by:** nothing at runtime
- **looks-like-but-is-not:** `inst.parameters` (the real dict on [Instance](instance.md))

## If you change this

- **Hits:** anything that unpickles `.param.class.pkl` files (check ISA and HPC scripts before removing).
- **Does not hit:** generation itself.

## Surfaces

| Surface | Role |
|---|---|
| `input_json` | writes the pickle |
| unknown external readers | ask the owner |

## See

- Source: `REQreate/parameters_class.py`
