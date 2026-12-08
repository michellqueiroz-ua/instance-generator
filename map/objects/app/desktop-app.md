---
type: object
cluster: app
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/webapp/app.py
description: Tkinter window with five pages; folder still named webapp from the Streamlit days
---

# Desktop app

The Tkinter desktop app opened by `reqreate app`.

## Why this shape

Replaced Streamlit (PR 109) so the tool runs locally without a server; long work goes to the job queue so the window stays responsive.

## Shape

- Pages: New instance, Networks, Queue, Instances, Documentation (`app.py:69`); classes at `:144`, `:570`, `:737`, `:845`, `:1370`.
- `ReqreateApp` (`:1405`) creates the job queue (`:1417-1419`); `main` at `:1550`.
- New instance builds a config with `build_instance_config` and submits it (`:531-539`).
- Style in `widgets.py` and `theme.py`; maps via `map_utils.py` (tkintermapview, hexbin heatmap).
- Tk tests need a display: `xvfb-run -a python -m pytest tests`.

## Connected to

- **owns:** [job queue](job-queue.md) handle
- **joins:** [app core](app-core.md), [attribute library](attribute-library.md)
- **looks-like-but-is-not:** a web app

## If you change this

- **Hits:** `tests/test_desktop_app.py`, `docs/DESKTOP_APP.md`.
- **Does not hit:** generation (it only writes configs and queues jobs).

## Surfaces

| Surface | Role |
|---|---|
| people | use it |

## See

- Source: `REQreate/webapp/app.py`
