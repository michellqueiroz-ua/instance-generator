---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/network_class.py
description: Road graphs, polygon, stations, zones, POIs and lazy matrices for one place; pickled and reused
---

# Network

The `Network` class: everything REQreate knows about one place, built once and reused by every instance generated there.

## Why this shape

Downloading and preparing OSM data takes minutes to hours, so a network is pickled to `<place>/pickle/<place>.network.class.pkl` and every later config for that place loads the pickle instead (`input_json.py:240`). Request generation then only reads from it.

## Shape

- Constructor fields: `place_name`, `G_drive`, `G_walk` (osmnx MultiDiGraphs), `polygon`, `bus_stations`, `num_stations`, `bus_stations_ids`, `node_list_darp` (`network_class.py:46-64`).
- Added later as attributes: `vehicle_speed` (`retrieve_network.py:421`), `build_options` (the normalised options it was built with, `network_build_options` at `retrieve_network.py:159`; set at `:422`; pickles made before 2026-12-08 lack it), `zones`, `schools`, `hospitals` (`retrieve_network.py:450-452`), `shortest_path_walk`, `shortest_path_drive`, `shortest_dist_drive` (`retrieve_network.py:547-549`), and fixed-line fields when `get_fixed_lines` is set.
- Lookups: `get_eta_walk` (`:68`), `_return_estimated_distance_drive` (`:119`), `_return_estimated_travel_time_drive` (`:135`), `return_estimated_travel_time_bus` (`:167`).
- Sampling: `_get_random_coord`, `_get_random_coord_circle`, `_get_random_coord_radius` (`:249-305`).
- Mutators used by configs: `divide_network_grid` (`:375`), `add_new_zone` (`:488`), `add_new_school` (`:544`), `add_new_stop` (`:567`).
- Pickled by `download_network_information` (`retrieve_network.py:563-566`), and saved again by `input_json` only when POI density or zone probabilities were added (`input_json.py:1130-1132`). Stops and zones a config adds are not saved back. A second save with matrices and stations in `input_json.py:1164-1196` sits inside a disabled string block.

## Connected to

- **owns:** [bus stations](bus-stations.md), [zones](zones.md), [POIs](pois.md), [distance matrix](distance-matrix.md), [fixed lines](fixed-lines.md)
- **owned-by:** [Instance](../config/instance.md) as `inst.network`
- **joins:** [passenger request](../requests/passenger-request.md) sampling, [geographic dispersion](../metrics/geographic-dispersion.md)
- **looks-like-but-is-not:** the osmnx graph itself: `G_drive`/`G_walk` are fields, `Network` is the wrapper

## If you change this

- **Hits:** every pickled network on disk (old pickles unpickle into the new class, so a renamed or removed attribute breaks them), [Instance](../config/instance.md) loading, request sampling, and the ISA scripts that load pickles (`isa-features-plan-implementation/isa_set/`).
- **Does not hit:** the config schema: network options are not re-read when a pickle exists (`input_json` only warns when they differ from `build_options`).

## Surfaces

| Surface | Role |
|---|---|
| `reqreate network`, `input_json` | write |
| `passenger_requests`, metrics, desktop app Networks page | read |
| ISA scripts on HPC | read pickles by path |

## See

- Source: `REQreate/network_class.py`
