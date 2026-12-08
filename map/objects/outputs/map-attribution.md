---
type: object
cluster: outputs
universe: live
status: verified
verified: 2026-12-08 @ 1b4d108
entity: REQreate/map_attribution.py
description: Adds the OpenStreetMap ODbL credit to every saved map image
---

# Map attribution

Helpers that stamp "Map data (c) OpenStreetMap contributors (ODbL)" on saved figures.

## Why this shape

ODbL requires attribution on maps made from OSM data; contributor rules require every saved map to go through here.

## Shape

- `OSM_ATTRIBUTION` (`map_attribution.py:6`), `add_osm_attribution(fig, ax)` (`:9`), `save_attributed_graph(G, filepath, **kw)` (`:38`).
- Used by network, stations, POIs, zones, fixed lines, requests plots and the desktop app heatmap (`webapp/map_utils.py:105`).

## Connected to

- **joins:** every module that saves a map image

## If you change this

- **Hits:** every saved map image.
- **Does not hit:** data files.

## Surfaces

| Surface | Role |
|---|---|
| all plotting code | call it |

## See

- Source: `REQreate/map_attribution.py`
