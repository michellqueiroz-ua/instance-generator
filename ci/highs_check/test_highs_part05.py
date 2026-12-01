"""Local check (run_local.ps1): solve one tiny part of the case study with the open-source solver HiGHS and compare with Gurobi.

Instance: part 5 of the matheuristic run "cs_ample" on ISA_b04_i001_1 (Capital Region of Denmark), 9 synthetic
REQreate requests, 2 vehicles (capacities 8 and 4) at one depot. Only the columns the model reads are kept, and the
64 stations the part uses are renumbered 0..63 (depot = 0), with their station-to-station travel times (seconds, from
the OpenStreetMap drive network). No coordinates, no OSM ids.
Travel times derived from OpenStreetMap data, (c) OpenStreetMap contributors, ODbL.

Reference: Gurobi 11.0.2 on MDHODBRP_model_v2.cpp (DTU HPC, 2026-11-21) for this part,
files part0005.results.txt / part0005.log of the cs_ample run:
  status 2 (optimal), objective 14767, bound 14767, gap 0, served 9, third party 0;
  model size: requests 9, vehicles 2, nodes 74, x 4558, variables 4724, rows 3879;
  root LP 14459, 65 branch-and-bound nodes (so the optimum is not just the LP value).
HiGHS runs highs_part_check.py, an independent Python port of the same formulation (no Gurobi code, no Gurobi start).

same_station_gap cannot change this part's optimum: the search run passed --same_station_gap 0, this check uses the
default 1. The gap only enters as the travel time from a station to itself. No request has a station in both its
origin and destination lists, so time windows and ride lower bounds do not depend on it; gap 0 is a relaxation of
gap 1 (its optimum is not larger), and the Gurobi optimal routes never visit the same station twice in a row, so they are feasible
with gap 1 at cost 14767. Hence both optima are 14767.

Usage: python ci/highs_check/test_highs_part05.py   (needs numpy and scipy; exit code 0 = pass)
       python -m pytest ci/highs_check/test_highs_part05.py -v
"""
import csv, importlib.util, os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
GUROBI_OBJECTIVE = 14767
GUROBI_MODEL_SIZE = "requests 9  vehicles 2  nodes 74  x 4558  variables 4724  rows 3879"
TOL = 1e-6 * GUROBI_OBJECTIVE   # integer travel times: any real difference is >= 1


def _load_highs_part_check():
    spec = importlib.util.spec_from_file_location(
        "highs_part_check", os.path.join(HERE, "highs_part_check.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_part05():
    cmd = [sys.executable, os.path.join(HERE, "highs_part_check.py"),
           "--instance", os.path.join(HERE, "part05_requests.csv"),
           "--travel_time", os.path.join(HERE, "part05_travel_time.csv"),
           "--vehicles", "8:0,4:0", "--third_party_factor", "0", "--unserved_penalty", "1000000",
           "--time_limit", "120", "--mip_gap", "0"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    sec = time.time() - t0
    if p.returncode != 0:
        return sec, [f"highs_part_check.py exited with {p.returncode}"], p.stdout, p.stderr, p.returncode
    size = re.search(r"^(requests .* rows \d+)", p.stdout, re.M)
    st = re.search(r"^status (\d+)", p.stdout, re.M)
    obj = re.search(r"^objective ([-\d.e+]+)\s+bound ([-\d.e+]+)\s+served (\d+)\s+third_party (\d+)", p.stdout, re.M)
    errors = []
    if not size or size[1] != GUROBI_MODEL_SIZE:
        errors.append(f"model size {size and size[1]!r}, Gurobi log has {GUROBI_MODEL_SIZE!r}")
    if not st or st[1] != "0":
        errors.append(f"HiGHS status {st and st[1]} (0 = proven optimal); time limit reached or infeasible")
    if not obj:
        errors.append("no objective line in the output")
    else:
        val, bound, served, third = float(obj[1]), float(obj[2]), int(obj[3]), int(obj[4])
        if abs(val - GUROBI_OBJECTIVE) > TOL:
            errors.append(f"HiGHS objective {val} differs from Gurobi {GUROBI_OBJECTIVE}")
        if abs(bound - GUROBI_OBJECTIVE) > TOL:
            errors.append(f"HiGHS bound {bound} differs from Gurobi {GUROBI_OBJECTIVE} (optimum not proven)")
        if (served, third) != (9, 0):
            errors.append(f"served {served} third party {third}, Gurobi served 9 third party 0")
    return sec, errors, p.stdout, p.stderr, p.returncode


def test_part05_disjoint_stops():
    mod = _load_highs_part_check()
    reqs = mod.read_requests(os.path.join(HERE, "part05_requests.csv"))
    mod.validate_disjoint_stops(reqs)

    bad_overlap = [dict(row=0, id=0, so=[1, 2], sd=[2, 3])]
    try:
        mod.validate_disjoint_stops(bad_overlap)
    except ValueError as exc:
        assert "shares stations" in str(exc)
    else:
        raise AssertionError("expected ValueError for overlapping pickup and drop-off stops")

    for bad_empty in (
        [dict(row=0, id=1, so=[], sd=[2])],
        [dict(row=0, id=2, so=[1], sd=[])],
    ):
        try:
            mod.validate_disjoint_stops(bad_empty)
        except ValueError as exc:
            assert "empty stop list" in str(exc)
        else:
            raise AssertionError("expected ValueError for empty stop list")


def test_cli_rejects_overlapping_stops():
    with tempfile.TemporaryDirectory() as tmp:
        req_csv = os.path.join(tmp, "bad_req.csv")
        with open(req_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["", "earliest_departure", "latest_departure", "latest_arrival",
                        "direct_travel_time", "stops_orgn", "stops_dest"])
            w.writerow([0, 0, 100, 500, 100, "[1, 2]", "[2, 3]"])
        cmd = [
            sys.executable, os.path.join(HERE, "highs_part_check.py"),
            "--instance", req_csv,
            "--travel_time", os.path.join(HERE, "part05_travel_time.csv"),
            "--vehicles", "4:0",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert p.returncode != 0
        assert "shares stations" in (p.stderr + p.stdout)


def test_highs_part05():
    sec, errors, stdout, stderr, returncode = _run_part05()
    assert returncode == 0, f"exit {returncode}: {stderr}\n{stdout}"
    assert errors == [], "; ".join(errors)


def main():
    mod = _load_highs_part_check()
    mod.validate_disjoint_stops(mod.read_requests(os.path.join(HERE, "part05_requests.csv")))
    sec, errors, stdout, stderr, returncode = _run_part05()
    print(stdout, end="")
    if stderr and returncode != 0:
        print(stderr, file=sys.stderr)
    print(f"wall time {sec:.1f} s")
    if errors:
        sys.exit("FAIL: " + "; ".join(errors))
    print(f"PASS: HiGHS optimum {GUROBI_OBJECTIVE} (proven) equals the Gurobi optimum {GUROBI_OBJECTIVE}")


if __name__ == "__main__":
    main()
