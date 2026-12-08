---
type: object
cluster: outputs
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/output_files.py
description: json_format, csv_format and pickle outputs of a generation, and how they are named
---

# Instance files

What one generation leaves under `<place>/`: instance JSONs, solver CSVs, pickles, images and optional travel-time matrices.

## Why this shape

JSON keeps everything; CSV is the column order the C++ ODBRP solver parser expects (`output_files.py:107-110`).

## Shape

- JSON: `<place>/json_format/<folder>/<config>_<n>.json` (`passenger_requests.py:1266`).
- CSV: `JsonConverter.convert_normal` (`output_files.py:102`) writes `<place>/csv_format/<folder>/...csv` (`input_json.py:1253-1255`); ODBRP uses a fixed column order (`output_files.py:109-158`).
- Renamed to `<config>_<replica>.csv` (`input_json.py:1284-1289`); `instance_filename` keys and properties feed the name (`:1134-1152`, `:1258-1277`).
- Pickles: `<place>/pickle/<name>.param.class.pkl` and the network pickle (`input_json.py:1156-1185`).
- Leftover: `json_to_csv.py` is a script hardcoded to Chicago (`json_to_csv.py:66`) and duplicates the unit helpers in `input_json.py:33-61`.

## Connected to

- **joins:** [passenger request](../requests/passenger-request.md), [map attribution](map-attribution.md), [desktop app](../app/desktop-app.md) Instances page
- **looks-like-but-is-not:** the [instance config](../config/instance-config.md)

## If you change this

- **Hits:** the C++ solver parser, `cli --skip-existing` (expects `<config>_1.csv`, `cli.py:88-93`), the desktop app's instance discovery (`webapp/core.py:257-302`), ISA features keys.
- **Does not hit:** the network.

## Surfaces

| Surface | Role |
|---|---|
| generation | write |
| solver, app, ISA scripts, CI smoke test | read |

## See

- Source: `REQreate/output_files.py`
