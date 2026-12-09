---
type: process
status: verified
verified: 2026-12-08 @ 0b74f1d
consumes: [../objects/network/speed-info.md, ../objects/network/bus-stations.md]
produces: [../objects/network/network.md]
description: place name to OSM download to a pickled Network
---

# Build a network

Turn a place name (or point and radius) into a pickled `Network`.

## Input → Movement → Output

Input is a place name, optional point/dist, areas, exclusions and fixed-line choice. OSM graphs, stops, zones, schools and hospitals are downloaded and prepared. Output is `<place>/pickle/<place>.network.class.pkl` plus CSVs and images under `<place>/`.

## Why this shape

Building takes minutes to hours and needs OSM access, so it is done once and cached. Every later config for that place reuses the pickle and ignores its own network options.

## Steps

1. Entry: `reqreate network` (`REQreate/cli.py:118`) or `input_json` when no pickle exists (`REQreate/input_json.py:252-254`); both call `build_network` (`REQreate/retrieve_network.py:188`).
2. Polygon from place/areas/point, minus exclusions; walk and drive graphs, largest strongly connected component (`retrieve_network.py:330-367`).
3. Edge travel times from max speeds or a fixed speed (`:379-417`).
4. Bus stops (`:372`), `Network(...)` (`:420`), 10x10 zone grid (`:432`), schools (`:436`), hospitals (`:442`).
5. Lazy distance matrices (`:468`), optional fixed lines (`:472-491`), stop filtering (`:494`).
6. Pickle the network (`:563-566`).

## If you change this

- **Hits:** every future network and every instance built on it; the Networks page of the desktop app.
- **Does not hit:** networks already pickled, unless they are rebuilt.

## Surfaces

| Surface | Role |
|---|---|
| CLI, desktop app job queue, `input_json` | start it |
| OSM / Overpass | data source (not reachable from cloud agents) |

## See

- Objects: [Network](../objects/network/network.md), [bus stations](../objects/network/bus-stations.md), [zones](../objects/network/zones.md), [POIs](../objects/network/pois.md), [speed info](../objects/network/speed-info.md), [fixed lines](../objects/network/fixed-lines.md)
- Source: `REQreate/retrieve_network.py`
