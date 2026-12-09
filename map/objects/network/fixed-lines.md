---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/fixed_lines.py
description: Public-transport fixed lines (OSM or DECONET) for ODBRPFL instances
---

# Fixed lines

Fixed public-transport lines added to a network when `get_fixed_lines` is `osm` or `deconet`, used by the ODBRPFL problem.

## Why this shape

ODBRPFL requests may ride a fixed line for part of the trip, so the network needs line geometry, stations and ETAs between them.

## Shape

- Build: `get_fixed_lines_osm` (`fixed_lines.py:735`) or `get_fixed_lines_deconet` (`:568`), chosen at `retrieve_network.py:472-491`.
- Network fields: `nodes_covered_fixed_lines`, `subway_lines` (`fixed_lines.py:56,110`).
- Request side: `_check_subway_routes_serve_passenger` (`:152`), imported by `passenger_requests.py:1`.
- Output: `.frn` file via `output_files.output_fixed_route_network` (`retrieve_network.py:231-236`).

## Connected to

- **owned-by:** [Network](network.md)
- **joins:** [bus stations](bus-stations.md) (`transform_fixed_routes_stations_in_bus_stations`, `:512`)
- **looks-like-but-is-not:** the bus stop table

## If you change this

- **Hits:** ODBRPFL instances only.
- **Does not hit:** ODBRP, DARP, SBRP and patient-transport instances.

## Surfaces

| Surface | Role |
|---|---|
| network build | write |
| request generation (ODBRPFL) | read |

## See

- Source: `REQreate/fixed_lines.py`
