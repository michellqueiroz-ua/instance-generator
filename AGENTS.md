# REQreate - agent entry file

REQreate generates instances for on-demand transport problems (DARP, ODBRP) from OpenStreetMap networks. Generation starts at `REQreate.input_json.input_json`; the CLI is `REQreate/cli.py` (`reqreate app|generate|network`); the Tkinter desktop app is `REQreate/webapp/app.py`, with UI-free logic in `REQreate/webapp/core.py`.

## Where to go

| If you are | Open |
|---|---|
| orienting, or about to change code | [map/CONTEXT.md](map/CONTEXT.md), then the cluster below |
| changing how networks are built or stored | [map/objects/network](map/objects/network/_index.md) |
| changing the config format or the entry point | [map/objects/config](map/objects/config/_index.md) |
| changing how requests are drawn or validated | [map/objects/requests](map/objects/requests/_index.md) |
| changing dynamism, urgency, dispersion or ISA features | [map/objects/metrics](map/objects/metrics/_index.md) |
| changing what lands on disk (JSON, CSV, pickles) | [map/objects/outputs](map/objects/outputs/_index.md) |
| changing the desktop app | [map/objects/app](map/objects/app/_index.md) |
| tracing a whole flow (build network, generate, run from app) | [map/processes](map/processes/_index.md) |
| about to change something and want to know what it hits | [map/effects](map/effects/CONTEXT.md) |
| working on the ISA chapter | [isa-features-plan-implementation/START_HERE.md](isa-features-plan-implementation/START_HERE.md) |
| contributing (branches, licences, tests) | the Contributing section of [README.md](README.md) |

## Names that collide

- "parameters": `inst.parameters` is a dict on `Instance`; `parameters_class.Parameters` is only a pickle wrapper for it.
- "geographic_dispersion": the live one is in `geographic_dispersion.py`; `syn_instances_literature.py` has a different function with the same name.
- "webapp": the folder name survives from Streamlit; it is now the Tkinter desktop app.

## Working rules

- Python 3.11+; dependencies in `pyproject.toml`.
- Tests: `python -m pytest tests` (Tk tests need a display: `xvfb-run -a python -m pytest tests`).
- No OpenStreetMap/Overpass access in agent environments. Tests build small synthetic `networkx.MultiDiGraph` graphs with `x`, `y` node attributes, `crs='epsg:4326'`, and `length`, `travel_time` edge attributes.
- Leave `REQreate/REQreate.py`, `REQreate/independent_jobs.sh`, `*.slurm` and `legacy/` alone unless an issue names them.
- Keep changes minimal and match the surrounding style.
