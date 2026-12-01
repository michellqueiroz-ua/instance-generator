# Chapter Experiments: Instance-Space Analysis for the H-ODBRP

This folder documents the experiments for the Springer chapter *"Instance-Space Analysis for the Heterogeneous On-Demand Bus Routing Problem (H-ODBRP)"*. It extends the original REQreate release (`queiroz2024reqreate`, Section 7). The generation, feature extraction, ISA pipeline, and HiGHS verification code live in this repository (`REQreate/`, `isa-features-plan-implementation/`, `src/isa_pipeline.py`, and `ci/highs_check/`).

## 1. What This Chapter Release Adds Beyond `queiroz2024reqreate`

Terminology: a **request set** is one sample of `5000` travel requests (`100` request sets total); an **instance** is one `(request set, fleet)` pair (`1000` instances total).

1. **Public-transport-aware OSM demand weighting:** Station-zone residential and attraction weights extracted from OpenStreetMap via `isa-features-plan-implementation/isa_set/zone_weights.py`, replacing uniform demand weights across stops.
2. **Fleet-parameterized instance generation and built-in servability check:** Separation of `100` request sets (`5000` requests each) from `10` fleet configurations per request set (`1000` instances total), paired with built-in servable latest-arrival widening (`REQreate/servable_window.py`).
3. **Instance-space analysis (ISA) pipeline (`instancespace 0.4.1`):** Extraction of `22` instance features—of which `15` enter the fixed-network chapter analysis (`Table~\ref{tab:features}`)—and MATILDA metadata/footprint evaluation comparing `SA1000` (`3` seeds per instance, `3000` runs) and `GR` (`1` seed per instance, `1000` runs), alongside the earlier `SA` baseline:
   - `coverage_ratio`: fraction of the request origin/destination bounding box (default `50x50` grid) within a `10`-minute walking radius of a bus stop (`833.33 m` at default `1.38889 m/s`).
   - `tw_tightness_factor`: mean of `(tw_end - tw_start) / min_trip_time` per request using the driving travel-time matrix (or road-graph Dijkstra).
   - `bsa_flexibility`: mean number of candidate stops per request endpoint within the `10`-minute walking threshold (`833.33 m` at default `1.38889 m/s`), averaged over all `2|R|` pickup and drop-off endpoints (`(|P_r| + |D_r|) / 2`).
4. **GTFS public-transit comparison and HiGHS exact-subproblem check:** Stop-to-stop GTFS fixed-route baseline comparison and a standalone pure-Python SciPy/HiGHS verification harness (`ci/highs_check/`) for the matheuristic subproblem MIP (`MDHODBRP_model_v2.cpp`).

## 2. The Instance Set and OSM Zone Weights

- **Network:** OpenStreetMap road network of the Capital Region of Denmark (`3515` bus stations as candidate pickup and drop-off stops).
- **Demand exclusions:** Zone weights exclude the municipalities of Copenhagen and Frederiksberg (`--central-only`); the underlying road network and station set are shared across all request sets.
- **Scale and constraints:** `100` request sets of `5000` requests each (`4 h` planning period), `10` fleets per request set (`1000` instances total), direct travel time accepted in `[300, 3600] s`, and zone-level distance decay with `L = 3 km`.
- **Built-in servable latest-arrival widening:** `REQreate/servable_window.py` (`margin_s = 300 s`, replacing post-generation `fix_unservable.py`) widens `latest_arrival` to `earliest_departure + best + margin_s` at generation time when no `(stops_orgn, stops_dest)` pair can meet the drawn window, ensuring JSON and CSV outputs agree.

Settings varying across request sets (`6`-dimensional Latin hypercube, `100` points):

| Setting | Range |
|---|---|
| Inbound share | `0` to `1` |
| Concentration | `0.1` to `1.5` |
| Peak spread (standard deviation of time stamps) | `20` to `120 min` |
| Urgency (reaction time), mean | `5` to `40 min` |
| Urgency, standard deviation | `1` to `10 min` |
| Arrival slack | `5` to `60 min` |

Settings varying across fleets (`2`-dimensional Latin hypercube, `1000` points, `10` fleets per request set):

| Setting | Range |
|---|---|
| Fleet size | `10` to `25%` of requests (`500` to `1250` vehicles) |
| Share of 8-seat vehicles | `0` to `100%` (remaining vehicles have `4` seats) |

Exact Overpass tag filters in `isa-features-plan-implementation/isa_set/zone_weights.py`:

```python
RESIDENTIAL_TAGS = {
    "building": [
        "apartments",
        "detached",
        "dormitory",
        "house",
        "residential",
        "semidetached_house",
        "terrace",
    ]
}

ATTRACTION_TAGS = {
    "amenity": [
        "bar", "cafe", "restaurant", "pub", "fast_food", "biergarten",
        "food_court", "ice_cream", "cinema", "theatre", "nightclub",
        "night_club", "casino", "arts_centre", "community_centre",
        "events_venue", "library", "marketplace", "social_centre",
    ],
    "shop": True,
    "tourism": [
        "aquarium", "attraction", "gallery", "museum",
        "theme_park", "zoo", "hotel", "hostel",
    ],
    "leisure": [
        "fitness_centre", "sports_centre", "swimming_pool",
        "stadium", "water_park", "bowling_alley",
    ],
}
```

## 3. Pipeline Order (8 Steps)

The design and batch scripts live in `isa-features-plan-implementation/isa_set/` (parameterized via `ISA_WORK` / `--work`):

1. **Network, travel-time matrix, and OSM zone weights:** Build the station network and `station_travel_time_matrix.{csv,npy}` (`isa_set/station_matrix.py`), then run `isa_set/zone_weights.py` (reads `<place>.zones.csv`, writes `<place>.zone_weights.csv`).
2. **Generate request sets and fleets:** Run `isa_set/make_batch.py` (reads `design.json` and zone weights -> writes batch generator configs and `design/batch_XX_fleets.json`), then generate the `100` request sets (`servable_window.py` widens any unservable windows inline before JSON/CSV export).
3. **Run static H-ODBRP heuristic solvers:** Generate the job table via `isa_set/make_solver_jobs.py` (optionally scoping variants with `--variants-instances` or appending extra `GR` seeds via `--gr-extra-seeds`) and run `SA1000` (`3` seeds per instance, `3000` runs) and `GR` (`1` seed per instance, `1000` runs) as single-threaded C++ jobs (`1` task per core).
4. **GTFS public-transit comparison:** Compute time-dependent shortest-path itineraries on the weekday GTFS timetable (`17 729` scheduled trips, `186` routes, `6438` stops) using generalized-time weights (`1.99` waiting, `1.5` transfer time, `6.14` driving-equivalent min per transfer).
5. **Compute and merge ISA features:** Run `isa_set/features_batch.py` (reads `design/batch_XX_fleets.json`, `json_format/<instance>.json`, and `station_travel_time_matrix.npy` -> writes `results/features_batch_XX_part*.csv` with `feature_*` columns) and merge/validate all `1000` rows via `isa_set/merge_features.py` into `results/features_batch_XX.csv`.
6. **Collect solver KPIs and performance matrices:** Run `isa_set/collect_batch.py` (reads `<work>/solver/batch_XX/results/<key>_<algo>_s<seed>.txt` and `results/features_batch_XX.csv`, keeping `GR` seeds up to `--gr-seeds-max` (default `1`) -> writes `solver_runs_batch_XX.csv`, `raw_results_{mean,best}_batch_XX.csv`, and normalized `perf_matrix_{mean,best}_batch_XX.csv` plus `served` and `quality` variants), and summarize `GR` seed variation via `isa_set/gr_replication.py`.
7. **Fit the instance space (`instancespace 0.4.1`):** Run `src/isa_pipeline.py --features <features.csv> --perf <perf_matrix.csv> --method package` (using `InstanceSpaceOptions` and `PerformanceOptions(max_perf=True, abs_perf=True, epsilon=0.95)`, or `--method pilot` for the pure-NumPy analytic fallback). `EXCLUDED_FEATURES` drops constant/dynamic columns by default (`--keep-dynamic` overrides).
8. **Matheuristic case study and open-source HiGHS check:** Run the `20`-instance matheuristic case study (`MDHODBRP-P`, Gurobi `11.0.2` external solver) and verify the exact subproblem formulation locally in open-source Python/SciPy/HiGHS via `ci/highs_check/test_highs_part05.py` (verifying part 5 optimum `14767`; see `ci/highs_check/README.md` for the `--same_station_gap 0` vs `1` equivalence proof).

Local offline test suites (run from repository root):

```bash
python -m pytest tests/ isa-features-plan-implementation/ ci/highs_check/test_highs_part05.py -q
```

## 4. Algorithms, Case Study, and HPC Environment

- **SA1000 and SA:** Simulated annealing (`queiroz2025evaluation`, `queiroz2026parallel`) inserting requests via randomized cheapest insertion followed by short annealing runs. In the final `SA1000` setup, `max_static_iterations` is `1000` (`3` seeds per instance, `3000` runs; performance averaged across seeds). In the earlier `SA` baseline (`max_static_iterations = 200`), runs stopped before a temperature update (constant temperature `1.3`).
- **GR:** Constructive greedy baseline (`--greedy_only`, `1` seed per instance, `1000` runs).
- **Exact-model matheuristic case study:** Starts from `SA`/`SA1000` seed `1`, selects a seed vehicle, its nearest neighbor by symmetric mean nearest-station driving travel time (`closeness`), pops farthest vehicles down to `1` if served requests exceed `10`, adds the largest idle vehicle when unserved requests exist, and fills remaining room (up to `3` nearby unserved requests) before solving with Gurobi `11.0.2` (`1 000 000 s` unserved penalty, `5 s` MIP limit per subproblem, `2.5 h` budget with `1 h` checkpoint) across `20` instances.
- **MATILDA settings:** `SIFTED` selects up to `6` features (with only served share yielding a valid space across the `15` features); `PILOT` computes the 2D linear projection; `TRACE` fits footprints with default purity threshold `0.55` and goodness threshold `epsilon = 0.05` (`max_perf=True`, `abs_perf=True`).
- **DTU HPC (LSF scheduler):** Request-set generation runs single-threaded (`16–42 min`, median `23 min` per request set); `SA1000` and `GR` run single-threaded (`1` task per core, memory per slot); the final `20`-instance matheuristic case study runs on `2` cores (`2.5 h` budget, `1 h` checkpoint, `5 s` per subproblem), while an earlier `4`-core script also supports `MEM_PER_SLOT=1GB`, `PART_TIME=20 s`, `BUDGET=3600 s`.

## 5. Licences, Attribution, and References

- **REQreate core & HiGHS check:** MIT License (`HiGHS` under `MIT` via `SciPy` under `BSD-3-Clause`).
- **OpenStreetMap data and map figures:** Open Database License (`ODbL`). Map figures and derived datasets require: `Map data © OpenStreetMap contributors, available under the Open Database License (ODbL)`.
- **`instancespace` (`0.4.1`):** `PolyForm Noncommercial License 1.0.0` (optional dependency, kept out of `pyproject.toml` and installed in a separate virtualenv).
- **External C++ solver (`MDHODBRP-P` / `Gurobi`):** Strictly optional and external to this repository.

References:
- Queiroz et al. (2024), REQreate (`queiroz2024reqreate`), *European Journal of Operational Research* 317(3):696–717.
- Queiroz et al. (2025), evaluation of SA (`queiroz2025evaluation`), *Computers & Operations Research* 182:107116.
- Queiroz et al. (2026), parallel SA (`queiroz2026parallel`), *Parallel Computing* 129:103212.
- Güzel et al. (2025) (`guzel2025instancespace`), MATILDA / `instancespace`, *SoftwareX* 31:102246.
- Smith-Miles and Muñoz (2023): see the chapter bibliography.
