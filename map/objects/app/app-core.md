---
type: object
cluster: app
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/webapp/core.py
description: UI-free logic: form settings to config, saving configs, finding instances and networks
---

# App core

UI-free helpers behind the desktop app, testable without a display.

## Why this shape

Split out in PR 104 so the Tkinter swap only replaced the UI layer.

## Shape

- `InstanceSettings` (`core.py:44`) and `build_instance_config(settings)` (`:112`) turn the form into a config.
- `save_config` writes to `examples/webapp_instances/` (`CONFIG_DIR`, `:24`; `:171`).
- Discovery: `find_instance_folders` (`:279`), `find_network_files` (`:302`), `list_request_files` (`:273`); map prep `prepare_requests_for_map` (`:212`).

## Connected to

- **joins:** [attribute library](attribute-library.md), [instance files](../outputs/instance-files.md) layout

## If you change this

- **Hits:** what configs the app writes, and how it finds outputs (depends on folder names).
- **Does not hit:** the generator.

## Surfaces

| Surface | Role |
|---|---|
| desktop app | call it |

## See

- Source: `REQreate/webapp/core.py`
