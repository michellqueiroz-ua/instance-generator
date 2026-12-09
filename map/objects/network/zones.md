---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-09 @ 5ec87df
entity: REQreate/network_class.py
description: Grid or named zones used to bias where requests start and end
---

# Zones

The zone table `network.zones`: a 10x10 grid over the network plus any named zones a config adds.

## Why this shape

Zones let a config say "more demand here" (uneven demand, POI density, distance decay) without listing coordinates.

## Shape

- Grid: `divide_network_grid(rows, columns, ...)` (`network_class.py:375`), called with 10x10 at `retrieve_network.py:432`; saved to `<place>/csv/<place>.zones.csv`.
- Named zones from config `places`: `add_new_zone` (`network_class.py:488`, called at `input_json.py:426`).
- Stations per zone: `_stations_in_zones` (`network_class.py:23`).
- The older bounding-box zoning is archived in `legacy/retrieve_zones.py`.

## Connected to

- **owned-by:** [Network](network.md)
- **joins:** [POIs](pois.md) (`density_pois`), [bus stations](bus-stations.md)
- **looks-like-but-is-not:** `legacy/retrieve_zones.py`, an older bounding-box zoning

## If you change this

- **Hits:** zone-based sampling in [passenger request](../requests/passenger-request.md) (`_zone_bounds`, `_zone_stations`, `zones_near_point`).
- **Does not hit:** the network polygon.

## Surfaces

| Surface | Role |
|---|---|
| network build, configs | write |
| request generation | read |

## See

- Source: `REQreate/network_class.py`
