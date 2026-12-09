---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/speed_info.py
description: Turns OSM maxspeed tags into edge travel_time on the drive graph
---

# Speed info

How drive-edge `travel_time` is set: from OSM `maxspeed` times `max_speed_factor`, or a fixed `vehicle_speed`.

## Why this shape

Every drive ETA comes from `travel_time`, so this is where fleet speed assumptions enter.

## Shape

- `_get_max_speed_road` (`speed_info.py:3`) parses `maxspeed`; `_calc_mean_max_speed` (`:61`) fills missing values with the network mean.
- Applied in `download_network_information` (`retrieve_network.py:379-417`): mode `max` uses `length / (max_speed * max_speed_factor)`, mode `set` uses `length / vehicle_speed`.
- Any other `vehicle_speed_data` value raises `ValueError` before downloading (`retrieve_network.py:262-263`). The removed Uber Movement speed path is in `legacy/uber_movement.py`.

## Connected to

- **owned-by:** [Network](network.md) `G_drive` edges
- **joins:** [distance matrix](distance-matrix.md) (drive travel_time)
- **looks-like-but-is-not:** `set_fixed_speed` on a cached network, which only sets `inst.network.vehicle_speed` and does not recompute edges (`input_json.py:248-250`); `input_json` warns about it

## If you change this

- **Hits:** all drive travel times in new networks.
- **Does not hit:** existing pickled networks (speeds are baked in at build time).

## Surfaces

| Surface | Role |
|---|---|
| network build | write |
| everything using drive times | read |

## See

- Source: `REQreate/speed_info.py`
