---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/network_class.py
description: Grid or named zones used to bias where requests start and end
---

# Zones

The zone table `network.zones`: a 10x10 grid over the network plus any named zones a config adds.

## Why this shape

Zones let a config say "more demand here" (uneven demand, POI density, distance decay) without listing coordinates.

## Shape

- Grid: `divide_network_grid(rows, columns, ...)` (`network_class.py:374`), called with 10x10 at `retrieve_network.py:395`; saved to `<place>/csv/<place>.zones.csv`.
- Named zones from config `places`: `add_new_zone` (`network_class.py:487`, called at `input_json.py:405`).
- Stations per zone: `_stations_in_zones` (`network_class.py:23`).
- Ghost: `retrieve_zones.py` is imported at `retrieve_network.py:63` but never called.

## Connected to

- **owned-by:** [Network](network.md)
- **joins:** [POIs](pois.md) (`density_pois`), [bus stations](bus-stations.md)
- **looks-like-but-is-not:** `retrieve_zones.retrieve_zones`, an older bounding-box zoning that is no longer used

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
