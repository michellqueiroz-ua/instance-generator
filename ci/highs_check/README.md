# HiGHS check of the exact model

An independent check of the exact model `MDHODBRP_model_v2.cpp` (solved with Gurobi), using the open-source solver HiGHS. HiGHS is bundled with scipy.

- `highs_part_check.py` is a separate Python port of the same formulation. It contains no Gurobi code and is not given a Gurobi start solution.
- The instance is part 5 of the case-study run `cs_ample` on ISA_b04_i001_1 (Capital Region of Denmark): 9 synthetic REQreate requests and 2 vehicles with capacities 8 and 4.
  - `part05_requests.csv` holds the requests. Only the columns the model reads are kept, with no coordinates and no OSM ids.
  - `part05_travel_time.csv` holds the station travel times in seconds. The 64 stations are renumbered 0..63, with the depot as 0.
  - Travel times are derived from OpenStreetMap data, (c) OpenStreetMap contributors, ODbL.
- The test passes when HiGHS proves an optimum equal to the recorded Gurobi optimum **14767** (objective and bound, relative tolerance 1e-6). It also requires 9 requests served, 0 handed to a third party, and the same model size as in the Gurobi log (nodes 74, x 4558, variables 4724, rows 3879).
- Source of 14767: Gurobi 11.0.2 on the DTU HPC, 2026-11-21, files `part0005.results.txt` and `part0005.log` of the `cs_ample` run (status optimal, bound 14767, gap 0, root LP 14459, 65 branch-and-bound nodes).

## Run (from the repository root)

```powershell
powershell -ExecutionPolicy Bypass -File ci\highs_check\run_local.ps1
```

The script creates or reuses `ci\highs_check\.venv`, which git ignores. It uses Python 3.13 if `py -3.13` exists, otherwise another Python 3. It installs numpy 2.5.0 and scipy 1.18.0, runs `test_highs_part05.py`, and prints PASS or FAIL with the time. The solve takes about 25 s, and the first run also installs the packages.

To run without the script, use any Python that has numpy and scipy 1.18:

```powershell
python ci\highs_check\test_highs_part05.py
```
