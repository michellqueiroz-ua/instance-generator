---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/compute_distance_matrix.py
description: Lazy shortest-path matrices (walk length, drive time, drive length) computed per origin row
---

# Distance matrix

`LazyDistanceMatrix`: shortest paths over a graph, computed one origin row at a time with scipy Dijkstra and cached.

## Why this shape

The old all-pairs DataFrame needed about 75 GB for a 26k-node city. The lazy matrix keeps the `matrix.loc[origin, "dest"]` syntax so callers did not change (`compute_distance_matrix.py:141-155`).

## Shape

- `LazyDistanceMatrix(G, weight, value_type)` (`:141`); caches up to `MAX_CACHED_ROWS = 5000` rows (`:107`).
- `get_within(origin, destination, limit)` (`:223`) caps walk searches.
- `_get_distance_matrix` (`:369`) builds three: walk length, drive travel_time (int), drive length.
- `travel_times_between` (`:336`) is used by the ISA station matrix (`isa_set/station_matrix.py:49`).
- Unreachable returns NaN; unknown node raises KeyError, like the old DataFrame.

## Connected to

- **owned-by:** [Network](network.md) (`shortest_path_walk`, `shortest_path_drive`, `shortest_dist_drive`)
- **joins:** [bus stations](bus-stations.md) filtering, [Network](network.md) ETA lookups
- **looks-like-but-is-not:** the [travel-time matrix](travel-time-matrix.md) files written into instances

## If you change this

- **Hits:** every ETA in request generation and dispersion; generation time and memory.
- **Does not hit:** instance output format (matrices are not written as such).

## Surfaces

| Surface | Role |
|---|---|
| network build, `input_json` | write |
| `network_class` lookups, ISA station matrix | read |

## See

- Source: `REQreate/compute_distance_matrix.py`
