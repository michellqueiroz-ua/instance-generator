---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/retrieve_bus_stations.py
description: Bus stops from OSM highway=bus_stop, snapped to drive and walk nodes, then filtered
---

# Bus stations and stops

The stop table `network.bus_stations`: candidate stops from OpenStreetMap, each snapped to a drive node and a walk node.

## Why this shape

ODBRP requests are served stop to stop, so every request needs reachable stops near its origin and destination. Stops that cannot reach any other stop are removed so the solver never sees a dead stop.

## Shape

- Fetched with tag `highway=bus_stop` through `osm_features.features_in_area` (`retrieve_bus_stations.py:141-144`), deduplicated by `drop_repeated_stops` (`:111`), snapped with `nearest.nearest_nodes`.
- Built by `get_bus_stations_matrix_csv` (`:117`), called at `retrieve_network.py:336`.
- `filter_bus_stations` (`:28`) drops unreachable stops and zero-time duplicates; runs at `retrieve_network.py:457`.
- Configs can add stops with `places` entries of type stop: `network.add_new_stop` (`network_class.py:566`, called at `input_json.py:327`).
- Written to `<place>/csv/<place>.stations.csv` (`input_json.py:1171-1173`).
- Ghost: `stops_locations.py` (k-medoids stop placement, `cluster_travel_demand`) is star-imported at `retrieve_network.py:54` but never called. `assign_bus_stops_zones.py` is a standalone script.

## Connected to

- **owned-by:** [Network](network.md)
- **joins:** [zones](zones.md) via `_stations_in_zones` (`network_class.py:23`), [distance matrix](distance-matrix.md)
- **looks-like-but-is-not:** fixed-line stations ([fixed lines](fixed-lines.md)), which are merged in only for ODBRPFL

## If you change this

- **Hits:** station indices in every instance JSON/CSV (`stops_orgn`, `stops_dest`), the [servable window](../metrics/servable-window.md) and station travel-time matrices.
- **Does not hit:** the drive/walk graphs themselves.

## Surfaces

| Surface | Role |
|---|---|
| network build | write |
| request generation | read |
| C++ solver | reads the stations CSV |

## See

- Source: `REQreate/retrieve_bus_stations.py`
