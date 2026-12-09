---
type: object
cluster: network
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/rank_model.py
description: Schools, hospitals and POI density per zone; POIs only downloaded when a config needs them
---

# Points of interest

Points of interest: schools and hospitals (always fetched) and the general POI density used by the rank model (fetched on demand).

## Why this shape

Schools and hospitals are destinations for SBRP and patient transport, so they are part of every network. General POIs cost tens of minutes to download, so `rank_model` only fetches them when a config uses `method_pois` or `zone_probabilities` (`rank_model.py:1-12`).

## Shape

- Schools: `retrieve_schools` (`retrieve_schools.py:11`), called at `retrieve_network.py:436`. Hospitals: `retrieve_hospitals` (`retrieve_hospitals.py:26`), called at `retrieve_network.py:442`; `hospital_lookups` (`retrieve_hospitals.py:12`) resolves names from configs.
- POI density: `add_poi_density` (`rank_model.py:49`) calls `get_POIs_matrix_csv` (`retrieve_POIs.py:48`); zone probabilities: `add_zone_probabilities` (`rank_model.py:62`).
- Triggered from `input_json.py:1107-1132`, which then re-pickles the network.

## Connected to

- **owned-by:** [Network](network.md) (`schools`, `hospitals`, and `density_pois` on `zones`)
- **joins:** [zones](zones.md), [passenger request](../requests/passenger-request.md) origin/destination sampling
- **looks-like-but-is-not:** `places` in a config, which are user-given coordinates

## If you change this

- **Hits:** SBRP and patient-transport configs that name schools or hospitals, zone-probability sampling.
- **Does not hit:** networks built without `method_pois` (no POI download).

## Surfaces

| Surface | Role |
|---|---|
| network build, `input_json` | write |
| request generation | read |

## See

- Source: `REQreate/rank_model.py`
