"""Independent check of MDHODBRP_model_v2.cpp with the open-source solver HiGHS (scipy.optimize.milp).

A line-by-line port of the formulation in MDHODBRP_model_v2.cpp (lines 317-560): same nodes, same arcs, same
big-M rows, same objective (sum of ride times + z * (third_factor * direct time + unserved_penalty)).
Purpose: re-solve ONE part of a matheuristic run (parts/price_*.start.txt style inputs) and compare the optimum
with the Gurobi result, without Gurobi and without the HPC.

Usage (stdlib + numpy + scipy >= 1.9):
  python highs_part_check.py --instance inst.csv --travel_time tt.csv --vehicles 4:423,8:423 \
      --request_subset 3,7,12 --third_party_factor 0 --unserved_penalty 1000000 --same_station_gap 0 \
      [--start_file part.start.txt] [--fix_start] [--latest_arrival_shift 0] [--time_limit 60]
Options mirror the C++ program. --same_station_gap 0 needs --fix_start there; here too (the same cycle argument).
Output: objective, served / third-party counts, per-vehicle ride cost, solver status and bound.
"""
import argparse, csv, math, sys, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

INF = float("inf")
PICKUP, DROPOFF, START, END = 0, 1, 2, 3


def parse_list(s):
    for c in "[],":
        s = s.replace(c, " ")
    return [float(v) for v in s.split()]


def read_tt(path):
    rows = []
    with open(path, newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            rows.append([int(float(v)) for v in r[1:]])
    n = len(rows)
    assert all(len(r) == n for r in rows), "travel time matrix not square"
    return rows


def read_requests(path):
    reqs = []
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        col = {h: i for i, h in enumerate(header)}
        for name in ["earliest_departure", "latest_departure", "latest_arrival", "direct_travel_time", "stops_orgn", "stops_dest"]:
            assert name in col, f"no column {name}"
        for row, r in enumerate(x for x in rd if x and x != ["\r"]):
            reqs.append(dict(row=row, id=int(float(r[0])), ed=int(float(r[col["earliest_departure"]])),
                             ld=int(float(r[col["latest_departure"]])), la=int(float(r[col["latest_arrival"]])),
                             dtt=int(float(r[col["direct_travel_time"]])),
                             so=[int(v) for v in parse_list(r[col["stops_orgn"]])],
                             sd=[int(v) for v in parse_list(r[col["stops_dest"]])]))
    return reqs


def validate_disjoint_stops(reqs):
    """Assert every request has non-empty, disjoint pickup and drop-off stop sets (P_r \\cap D_r = \\emptyset)."""
    for rq in reqs:
        so = set(rq["so"])
        sd = set(rq["sd"])
        if not so or not sd:
            raise ValueError(
                f"request {rq['id']} (row {rq['row']}) has empty stop list: "
                f"stops_orgn={rq['so']}, stops_dest={rq['sd']}"
            )
        overlap = sorted(so & sd)
        if overlap:
            raise ValueError(
                f"request {rq['id']} (row {rq['row']}) shares stations between "
                f"pickup and drop-off stop lists: {overlap}"
            )


def parse_ints(s):
    return [int(v) for v in s.replace(",", " ").replace(":", " ").split()]


class Builder:
    def __init__(self):
        self.lb, self.ub, self.c, self.integ = [], [], [], []
        self.ri, self.ci, self.v, self.lo, self.hi = [], [], [], [], []
        self.nrows = 0

    def var(self, lb, ub, cost, integer=False):
        self.lb.append(lb); self.ub.append(ub); self.c.append(cost); self.integ.append(1 if integer else 0)
        return len(self.lb) - 1

    def row(self, terms, lo, hi):
        """terms: dict var -> coeff (merged)."""
        for j, a in terms.items():
            if a != 0:
                self.ri.append(self.nrows); self.ci.append(j); self.v.append(a)
        self.lo.append(lo); self.hi.append(hi)
        self.nrows += 1


def add(d, j, a):
    d[j] = d.get(j, 0) + a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True); ap.add_argument("--travel_time", required=True)
    ap.add_argument("--vehicles", required=True, help="capacity:depot,capacity:depot,...")
    ap.add_argument("--request_subset", default=""); ap.add_argument("--start_file", default="")
    ap.add_argument("--fix_start", action="store_true"); ap.add_argument("--same_station_gap", type=int, default=1)
    ap.add_argument("--third_party_factor", type=float, default=4.0); ap.add_argument("--unserved_penalty", type=float, default=0.0)
    ap.add_argument("--latest_arrival_shift", type=int, default=0); ap.add_argument("--hard_latest_departure", action="store_true")
    ap.add_argument("--time_limit", type=float, default=300); ap.add_argument("--mip_gap", type=float, default=1e-4)
    ap.add_argument("--no_third_party", action="store_true"); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.same_station_gap < 1 and not a.fix_start:
        sys.exit("--same_station_gap 0 is only allowed together with --fix_start (as in the C++ model)")
    tt = read_tt(a.travel_time)
    gap = a.same_station_gap
    tt1 = lambda p, q: gap if p == q else max(1, tt[p][q])
    allreq = read_requests(a.instance)
    for r in allreq:
        r["la"] += a.latest_arrival_shift
    subset = parse_ints(a.request_subset) if a.request_subset else None
    reqs = [allreq[i] for i in subset] if subset else allreq
    try:
        validate_disjoint_stops(reqs)
    except ValueError as exc:
        sys.exit(f"invalid request stop sets: {exc}")
    R = len(reqs)
    local = {r["row"]: i for i, r in enumerate(reqs)}
    # start file
    start_routes, start_third = {}, [False] * R
    if a.start_file:
        for line in open(a.start_file):
            w = line.split()
            if not w:
                continue
            if w[0] == "ROUTE":
                k = int(w[1]); lst = []
                for tok in w[2:]:
                    kind, rw, st = tok[0], *map(int, tok[2:].split(":"))
                    lst.append((PICKUP if kind == "P" else DROPOFF, rw, st))
                start_routes[k] = lst
            elif w[0] == "THIRDPARTY":
                start_third[local[int(w[1])]] = True
    # nodes: dict(kind, station, request, vehicle, q, early, late)
    nodes, O, D, horizon = [], [[] for _ in range(R)], [[] for _ in range(R)], 0
    for r, rq in enumerate(reqs):
        ko, kd = list(rq["so"]), list(rq["sd"])
        for s in ko:
            late = max(rq["la"] - tt1(s, t) for t in kd) if kd else -10**9
            if a.hard_latest_departure:
                late = min(late, rq["ld"])
            if rq["ed"] <= late:
                O[r].append(len(nodes)); nodes.append(dict(kind=PICKUP, st=s, req=r, q=1, early=rq["ed"], late=late))
        for t in kd:
            early = min(rq["ed"] + tt1(s, t) for s in ko) if ko else 10**9
            if early <= rq["la"]:
                D[r].append(len(nodes)); nodes.append(dict(kind=DROPOFF, st=t, req=r, q=-1, early=early, late=rq["la"]))
        horizon = max(horizon, rq["la"])
    request_nodes = len(nodes)
    spec = [tuple(map(int, p.split(":"))) for p in a.vehicles.split(",")]
    start, end, cap, typ = [], [], [], []
    for cp, dep in spec:
        start.append(len(nodes)); nodes.append(dict(kind=START, st=dep, req=-1, q=0, early=0, late=horizon))
        end.append(len(nodes)); nodes.append(dict(kind=END, st=dep, req=-1, q=0, early=0, late=10**9))
        cap.append(cp); typ.append(cp)
    V, N = len(spec), len(nodes)
    maxcap = max(cap)
    shared = []
    for i in range(request_nodes):
        for j in range(request_nodes):
            ni, nj = nodes[i], nodes[j]
            if i == j:
                continue
            if ni["req"] == nj["req"] and (ni["kind"] == nj["kind"] or (ni["kind"] == DROPOFF and nj["kind"] == PICKUP)):
                continue
            if ni["early"] + tt1(ni["st"], nj["st"]) > nj["late"]:
                continue
            shared.append((i, j))
    arcs = []
    for k in range(V):
        ar = list(shared)
        for r in range(R):
            for o in O[r]:
                if tt1(nodes[start[k]]["st"], nodes[o]["st"]) <= nodes[o]["late"]:
                    ar.append((start[k], o))
            for d in D[r]:
                ar.append((d, end[k]))
        ar.append((start[k], end[k]))
        arcs.append(ar)
    B = Builder()
    x = [[B.var(0, 1, 0, True) for _ in arcs[k]] for k in range(V)]
    out = [[{} for _ in range(N)] for _ in range(V)]
    inn = [[{} for _ in range(N)] for _ in range(V)]
    for k in range(V):
        for idx, (i, j) in enumerate(arcs[k]):
            add(out[k][i], x[k][idx], 1); add(inn[k][j], x[k][idx], 1)
    T = [B.var(n["early"], INF if n["kind"] == END else n["late"], 0) for n in nodes]
    Q = [B.var(0, 0 if n["kind"] == START else maxcap, 0) for n in nodes]
    ride = [B.var(0, max(0, rq["la"] - rq["ed"]), 1) for rq in reqs]
    z = []
    for r, rq in enumerate(reqs):
        servable = bool(O[r]) and bool(D[r])
        z.append(B.var(0 if servable else 1, 0 if a.no_third_party else 1,
                       a.third_party_factor * rq["dtt"] + a.unserved_penalty, True))

    def visits(i):
        d = {}
        for k in range(V):
            for j, c in out[k][i].items():
                add(d, j, c)
        return d

    def lin(*parts):  # parts: (coeff, dict) ; returns merged dict
        d = {}
        for c, e in parts:
            for j, v in e.items():
                add(d, j, c * v)
        return d

    for r in range(R):
        served = {}
        for k in range(V):
            pick, drop = {}, {}
            for o in O[r]:
                for j, c in out[k][o].items(): add(pick, j, c)
            for dn in D[r]:
                for j, c in out[k][dn].items(): add(drop, j, c)
            for j, c in pick.items(): add(served, j, c)
            B.row(lin((1, pick), (-1, drop)), 0, 0)
        add(served, z[r], 1)
        B.row(served, 1, 1)
    for k in range(V):
        B.row(dict(out[k][start[k]]), 1, 1)
        B.row(dict(inn[k][end[k]]), 1, 1)
        for i in range(request_nodes):
            B.row(lin((1, inn[k][i]), (-1, out[k][i])), 0, 0)
    used = [{} for _ in shared]
    for k in range(V):
        for ai in range(len(shared)):
            add(used[ai], x[k][ai], 1)

    def arc_rows(arc, use):
        i, j = arc
        ni, nj = nodes[i], nodes[j]
        if nj["kind"] == END:
            return
        t = tt1(ni["st"], nj["st"])
        M = ni["late"] + t - nj["early"]
        if M > 0:   # T_j >= T_i + t - M (1 - use)   <=>  T_j - T_i - M*use >= t - M
            d = {T[j]: 1}; add(d, T[i], -1)
            for v, c in use.items(): add(d, v, -M * c)
            B.row(d, t - M, INF)
        d = {Q[j]: 1}; add(d, Q[i], -1)    # Q_j - Q_i - (maxcap+1)*use >= q_j - (maxcap+1)
        for v, c in use.items(): add(d, v, -(maxcap + 1) * c)
        B.row(d, nj["q"] - (maxcap + 1), INF)

    for ai, arc in enumerate(shared):
        arc_rows(arc, used[ai])
    for k in range(V):
        for ai in range(len(shared), len(arcs[k])):
            arc_rows(arcs[k][ai], {x[k][ai]: 1})
    for i in range(request_nodes):
        d = {Q[i]: 1}
        for k in range(V):
            for j, c in inn[k][i].items():
                add(d, j, -(cap[k] - (1 if nodes[i]["kind"] == DROPOFF else 0)) * c)
        B.row(d, -INF, 0)
    for r in range(R):
        for o in O[r]:
            vo = visits(o)
            for dn in D[r]:
                vd = visits(dn)
                t = tt1(nodes[o]["st"], nodes[dn]["st"])
                M1 = nodes[o]["late"] + t - nodes[dn]["early"]
                # both = 2 - vo - vd
                if M1 > 0:   # T_d - T_o >= t - M1*both = t - 2*M1 + M1*vo + M1*vd
                    d = {T[dn]: 1}; add(d, T[o], -1)
                    for v, c in vo.items(): add(d, v, -M1 * c)
                    for v, c in vd.items(): add(d, v, -M1 * c)
                    B.row(d, t - 2 * M1, INF)
                M2 = nodes[dn]["late"] - nodes[o]["early"]
                # ride >= T_d - T_o - M2*both = T_d - T_o - 2*M2 + M2*vo + M2*vd
                d = {ride[r]: 1}; add(d, T[dn], -1); add(d, T[o], 1)
                for v, c in vo.items(): add(d, v, -M2 * c)
                for v, c in vd.items(): add(d, v, -M2 * c)
                B.row(d, -2 * M2, INF)
    for r in range(R):
        if not O[r] or not D[r]:
            continue
        by_drop, by_pick = {}, {}
        for dn in D[r]:
            best = min(tt1(nodes[o]["st"], nodes[dn]["st"]) for o in O[r])
            for v, c in visits(dn).items(): add(by_drop, v, best * c)
        for o in O[r]:
            best = min(tt1(nodes[o]["st"], nodes[dn]["st"]) for dn in D[r])
            for v, c in visits(o).items(): add(by_pick, v, best * c)
        for e in (by_drop, by_pick):
            d = {ride[r]: 1}
            for v, c in e.items(): add(d, v, -c)
            B.row(d, 0, INF)
    if not a.start_file:   # identical vehicles: unused ones come last
        for k in range(V - 1):
            if typ[k] == typ[k + 1] and nodes[start[k]]["st"] == nodes[start[k + 1]]["st"]:
                B.row({x[k][-1]: 1, x[k + 1][-1]: -1}, -INF, 0)
    if a.fix_start:
        assert a.start_file, "--fix_start needs --start_file"
        for k in range(V):
            seq = [start[k]]
            for kind, rw, st in start_routes.get(k, []):
                r = local[rw]
                found = [i for i in (O[r] if kind == PICKUP else D[r]) if nodes[i]["st"] == st]
                if not found:
                    sys.exit(f"start stop outside its time window: {kind} {rw} {st}")
                seq.append(found[0])
            seq.append(end[k])
            on = {(seq[s], seq[s + 1]) for s in range(len(seq) - 1)}
            for idx, arc in enumerate(arcs[k]):
                v = 1 if arc in on else 0
                B.lb[x[k][idx]] = B.ub[x[k][idx]] = v
        for r in range(R):
            B.lb[z[r]] = B.ub[z[r]] = 1 if start_third[r] else 0
    nv = len(B.lb)
    A = coo_matrix((B.v, (B.ri, B.ci)), shape=(B.nrows, nv)).tocsr()
    print(f"requests {R}  vehicles {V}  nodes {N}  x {sum(len(q) for q in arcs)}  variables {nv}  rows {B.nrows}")
    t0 = time.time()
    res = milp(c=np.array(B.c, float), constraints=LinearConstraint(A, np.array(B.lo, float), np.array(B.hi, float)),
               integrality=np.array(B.integ), bounds=Bounds(np.array(B.lb, float), np.array(B.ub, float)),
               options=dict(time_limit=a.time_limit, mip_rel_gap=a.mip_gap, disp=False))
    sec = time.time() - t0
    print(f"status {res.status} ({res.message}) seconds {sec:.1f}")
    if res.x is None:
        print("no solution"); return
    X = res.x
    handed = sum(1 for r in range(R) if X[z[r]] > 0.5)
    print(f"objective {res.fun:.1f}  bound {getattr(res, 'mip_dual_bound', float('nan')):.1f}  served {R - handed}  third_party {handed}")
    ride_total = 0.0
    for k in range(V):
        nxt = {arcs[k][i][0]: arcs[k][i][1] for i in range(len(arcs[k])) if X[x[k][i]] > 0.5}
        vc, i, steps = 0.0, nxt.get(start[k]), 0
        while i is not None and i != end[k] and steps <= N:
            if nodes[i]["kind"] == PICKUP:
                vc += X[ride[nodes[i]["req"]]]
            i = nxt.get(i); steps += 1
        ride_total += vc
        if a.verbose:
            i, steps = nxt.get(start[k]), 0
            while i is not None and i != end[k] and steps <= N:
                print(f"  STOP {k} {'PD'[nodes[i]['kind']]} row {reqs[nodes[i]['req']]['row']} station {nodes[i]['st']} T {X[T[i]]:.0f}")
                i = nxt.get(i); steps += 1
        print(f"VEHCOST {k} {vc:.1f}")
    print(f"ride total {ride_total:.1f}")


if __name__ == "__main__":
    main()
