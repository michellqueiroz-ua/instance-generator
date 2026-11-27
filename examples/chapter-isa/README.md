# Chapter experiments: instance-space analysis for the H-ODBRP

This folder describes the experiments of the book chapter "Instance-Space Analysis for the Heterogeneous On-Demand Bus Routing Problem". It is documentation only. The scripts live on the branch `isa-features`, and the code is not included in this folder. Statements marked UNSURE could not be verified from the chapter text, TOOLBOX.md or AGENTS.md.

## 1. What the chapter does

1. It generates 100 instances of the static H-ODBRP with REQreate, each paired with ten fleets (1000 instance-fleet pairs).
2. It describes every pair by 22 computed features, of which 15 vary across the fixed-network design and enter the chapter analysis (`Table~\ref{tab:features}`):
   - `coverage_ratio`: fraction of the request origin/destination bounding box (default 50x50 grid) within a 10-minute walking radius of a bus stop (`833.33 m` at default `1.38889 m/s`).
   - `tw_tightness_factor`: mean of `(tw_end - tw_start) / min_trip_time` per request using the driving travel-time matrix (or road-graph Dijkstra).
   - `bsa_flexibility`: mean number of candidate stops per request endpoint within the 10-minute walking threshold (`833.33 m` at default `1.38889 m/s`), averaged over all `2|R|` pickup and drop-off endpoints (`(|P_r| + |D_r|) / 2`).
3. It solves every pair with the final solver setup: `SA1000` (`3` seeds, 3000 runs) and `GR` (`1` seed, 1000 runs), alongside the earlier `SA` baseline.
4. It builds instance spaces with MATILDA (SIFTED, PILOT, TRACE) from the features and three performance measures.
5. It adds a case study with an exact-model matheuristic and a comparison with public transport (GTFS).

## 2. The instance set

- Network: road network of the Capital Region of Denmark from OpenStreetMap, with 3515 bus stations as candidate pickup and drop-off points.
- Demand excludes the municipalities of Copenhagen and Frederiksberg (the weights only; the network is the same for every instance).
- 100 instances, 5000 requests each, planning period 4 h, ten fleets per instance.
- Direct travel time of a request is accepted if it lies in [300, 3600] s. Trip length control uses a zone-level distance decay with L = 3 km.

Settings that vary between instances (six-dimensional Latin hypercube, 100 points):

| Setting | Range |
|---|---|
| Inbound share | 0 to 1 |
| Concentration | 0.1 to 1.5 |
| Peak spread (standard deviation of time stamps) | 20 to 120 min |
| Urgency (reaction time), mean | 5 to 40 min |
| Urgency, standard deviation | 1 to 10 min |
| Arrival slack | 5 to 60 min |

Settings that vary between fleets (two-dimensional Latin hypercube, 1000 points, one point per fleet size interval for every instance):

| Setting | Range |
|---|---|
| Fleet size | 10 to 25 % of the requests (500 to 1250 vehicles) |
| Share of 8-seat vehicles | 0 to 100 % (the rest have 4 seats) |

After generation, a small correction makes every request servable (76 of 500 000 requests in 47 instances, marked as pending in the chapter).

## 3. The pipeline, in order

Script names are from TOOLBOX.md. The generation and design scripts sit in `isa-features-plan-implementation/isa_set/` on the branch `isa-features`. The heavy steps (generation, features, solver runs) ran on the DTU HPC under the LSF scheduler. Each solver job used one core.

1. `make_batch.py`: input `design.json` (the ranges); output a batch with the instance settings and the fleets from the two Latin hypercubes.
2. `fix_unservable.py`: input the generated instances; output instances in which every request is servable (dry run by default, `--apply` keeps the original and writes a log).
3. `features_batch.py`: input the instances and fleets; output the features per pair. UNSURE: inputs and outputs are inferred from the TOOLBOX.md one-liner.
4. `merge_features.py`: input the per-pair feature files; output one merged feature table (1000 rows). Exact file format: not documented yet.
5. `make_solver_jobs.py`: input the batch; output the job table of solver rows (`SA1000` seeds 1 to 3, `GR` seed 1).
6. `collect_batch.py`: input the solver results; output the performance matrices. UNSURE: the matrices are the input of step 7 by inference.
7. `src/isa_pipeline.py`: input features and performance matrices; UNSURE: input is inferred; output the instance-space analysis. `EXCLUDED_FEATURES` lists the dropped features with reasons.

How to build and test (AGENTS.md, section 5): run `python -m pytest -q` inside `isa-features-plan-implementation`. Nothing heavy runs on a PC. Command-line options of each script beyond those in TOOLBOX.md: not documented yet.

## 4. Algorithms and case studies

**SA1000 and SA.** Simulated annealing (Queiroz et al. 2025, 2026). Requests are inserted one at a time by randomised cheapest insertion. Once more passengers than vehicles are inserted, a short annealing run follows each insertion. In the final `SA1000` setup, `max_static_iterations` is raised to `1000` so annealing updates take effect, running with `3` seeds per instance (`3000` runs). In the earlier `SA` baseline (`max_static_iterations = 200`), the only neighbourhood is the TRANSFER move and each run stops before a temperature update (constant temperature `1.3`). The solver is single-threaded.

**GR.** The same program with annealing switched off (`--greedy_only`), so it returns the constructed solution. One run (`1` seed) per pair (`1000` runs).

**Case study, exact-model matheuristic.** Starts from the SA solution with seed 1. It repeatedly picks one vehicle, its nearest other vehicle, one idle vehicle if any, and up to three nearby unserved requests (at most ten requests), and solves that part with Gurobi 11.0.2 (limit 20 s per part). A result is kept when the part gets cheaper. It charges 1 000 000 s per unserved request. It covers 20 pairs, with a budget of 2.5 h on 2 cores per pair. The chapter reports a mean fall in ride time per served passenger of 7.4 %, marked as pending.

**GTFS public transport comparison.** For every request, a time-dependent shortest-path search on the GTFS timetable (regular weekday, 17 729 scheduled trips, 186 routes, 6438 stops) gives the itinerary with the lowest generalised time. Waiting has weight 1.99, transfer time 1.5, and each transfer adds 6.14 driving-equivalent minutes. On-demand and public transport trips are compared in these units. The script name for this comparison is `gtfs_compare_on_hpc.ps1`, a local wrapper that is not in the repository.

## 5. Running the instance-space analysis with MATILDA

- Package: Python `instancespace` 0.4.1, the Python port of MATILDA, released under the PolyForm Noncommercial licence.
- Pipeline:
  - SIFTED selects the features that relate to performance and are not redundant (default: at most six).
  - PILOT projects the instances to two dimensions with a linear projection.
  - TRACE draws the footprints, the regions where an algorithm performs well, and removes areas with contradicting evidence (default purity threshold 0.55).
- Performance: normalised against the best algorithm per pair; good means at least 1 - epsilon with epsilon = 0.05. `SA1000` performance is the mean over `3` seeds (`GR` uses `1` seed). Three measures: served share, total ride time of served passengers, quality ratio.
- Result in the chapter: only the total ride time gives a space (SIFTED keeps six of 15 features). The spaces for served share and quality ratio could not be built.
- Input files: the package expects metadata with an instance id, feature columns and algorithm performance columns (UNSURE: exact column names, file format and package call are not documented yet; see `src/isa_pipeline.py`).
- Settings: the chapter uses the default settings of the package.

## 6. References

- Queiroz et al. 2024, REQreate (`queiroz2024reqreate`), European Journal of Operational Research 317.
- Queiroz et al. 2025, evaluation of the SA (`queiroz2025evaluation`), Computers & Operations Research 182, 107116.
- Queiroz et al. 2026 (`queiroz2026parallel`), Parallel Computing 129, 103212.
- Guezel et al. 2025 (cited as guzel2025instancespace in the chapter), the MATILDA / `instancespace` paper, SoftwareX 31:102246.
- Smith-Miles and Munoz 2023: see the chapter's reference list.
