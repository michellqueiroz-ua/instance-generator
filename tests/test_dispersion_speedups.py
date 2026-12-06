"""Geographic dispersion, dynamism and urgency speed-ups: same answers as the code they replaced."""

import math
import os
import random
import tempfile
import types
import unittest

import pandas as pd

from REQreate import dynamism as dyn
from REQreate import geographic_dispersion as gd
from REQreate import passenger_requests as pr


def old_rho(inst1, ed, ld):
    """dynamism() before the rewrite (it sorted the caller's list in place)."""
    Te = abs(ld - ed)
    inst1.sort()
    DELTA = [float(abs(inst1[k+1] - inst1[k])) for k in range(len(inst1)-1)]
    theta = Te/len(inst1)
    SIGMA = []
    for k in range(len(DELTA)):
        if k == 0 and DELTA[k] < theta:
            SIGMA.append(theta - DELTA[k])
        elif k > 0 and DELTA[k] < theta:
            SIGMA.append(theta - DELTA[k] + SIGMA[k-1]*((theta - DELTA[k])/theta))
        else:
            SIGMA.append(0)
    NEGSIGMA = []
    for k in range(len(DELTA)):
        if k > 0 and DELTA[k] < theta:
            NEGSIGMA.append(theta + SIGMA[k-1]*((theta - DELTA[k])/theta))
        else:
            NEGSIGMA.append(theta)
    return 1 - (sum(SIGMA)/sum(NEGSIGMA))


def old_omega_sum(df, problem, tt, dist, speed=7.22, gap=600):
    """The all-pairs neighbour term of geographic_dispersion() before the rewrite."""
    def mean5(values):
        values = sorted(values)[:5]
        avg = 0
        for v in values:
            avg += v
        return avg/len(values) if values else 0

    def stops(cell):
        return cell.strip('][').split(', ')

    sumnn = 0
    for i1, r1 in df.iterrows():
        ltro, ltrd = [], []
        for i2, r2 in df.iterrows():
            if i2 == i1:
                continue
            if problem == 'ODBRP':
                ed1, la1, ed2, la2 = r1.earliest_departure, r1.latest_arrival, r2.earliest_departure, r2.latest_arrival
                if ed1 - gap <= ed2 <= ed1 + gap: ltro.extend(stops(r2.stops_orgn))
                if ed1 - gap <= la2 <= ed1 + gap: ltro.extend(stops(r2.stops_dest))
                if la1 - gap <= la2 <= la1 + gap: ltrd.extend(stops(r2.stops_dest))
                if la1 - gap <= ed2 <= la1 + gap: ltrd.extend(stops(r2.stops_orgn))
            else:
                ed1, ed2 = r1.earliest_departure, r2.earliest_departure
                la1, la2 = ed1 + r1.direct_travel_time, ed2 + r2.direct_travel_time
                if ed1 - gap <= ed2 <= ed1 + gap: ltro.append(r2.originnode_drive)
                if ed1 - gap <= la2 <= ed1 + gap: ltro.append(r2.destinationnode_drive)
                if la1 - gap <= la2 <= la1 + gap: ltro.append(r2.destinationnode_drive)
                if la1 - gap <= ed2 <= la1 + gap: ltro.append(r2.originnode_drive)
        if problem == 'ODBRP':
            own_o = [int(i) for i in stops(r1.stops_orgn)]
            own_d = [int(i) for i in stops(r1.stops_dest)]
            ltro = [int(i) for i in dict.fromkeys(ltro) if int(i) not in own_o]
            ltrd = [int(i) for i in dict.fromkeys(ltrd) if int(i) not in own_d]
            sumnn += mean5([tt(s, x) for s in own_o for x in ltro]) + mean5([tt(s, y) for s in own_d for y in ltrd])
        else:
            sumnn += mean5([dist(int(r1.originnode_drive), int(x))/speed for x in ltro]) + 0
    return sumnn


class FakeNetwork:
    def __init__(self, nstations, rng):
        self.place_name = 'Synth'
        self.bus_stations = pd.DataFrame({'osmid_drive': [1000 + 3*i for i in range(nstations)]})
        self.xy = {1000 + 3*i: (rng.random()*5000, rng.random()*5000) for i in range(nstations)}

    def _return_estimated_travel_time_drive(self, a, b):
        (x1, y1), (x2, y2) = self.xy[a], self.xy[b]
        return int(math.hypot(x1 - x2, y1 - y2)/7.0)

    def _return_estimated_distance_drive(self, a, b):
        return float(abs(a*7919 - b*104729) % 9973) + 0.5


class DynamismTest(unittest.TestCase):

    def test_dynamism_leaves_the_callers_list_alone(self):
        ts = [30, 10, 20, 10]
        dyn.dynamism(ts, 0, 100)
        self.assertEqual(ts, [30, 10, 20, 10])

    def test_tracker_matches_full_recompute_after_each_replacement(self):
        rng = random.Random(5)
        for n in (2, 3, 7, 60, 400):
            ts = [rng.randint(0, 3600) for _ in range(n)]
            if n > 7:
                ts = [rng.choice(ts[:n//6]) + rng.randint(0, 20) for _ in range(n)]
            tracker = dyn.DynamismTracker(ts, 0, 3600)
            ref = sorted(ts)
            for _ in range(4*n):
                self.assertEqual(tracker.rho(), old_rho(list(ref), 0, 3600))
                self.assertEqual(tracker.ts, ref)
                i = rng.randrange(n)
                value = rng.choice([rng.randint(0, 3600), ref[rng.randrange(n)], ref[0] - 1, ref[-1] + 1])
                ref[i] = value
                ref.sort()
                tracker.replace(i, value)


class GeographicDispersionTest(unittest.TestCase):

    def run_case(self, problem, seed, n, nstations):
        rng = random.Random(seed)
        net = FakeNetwork(nstations, rng)
        rows = []
        for _ in range(n):
            ed, dtt = rng.randint(0, 7200), rng.randint(60, 1800)
            so = rng.sample(range(nstations), rng.randint(1, 4))
            sd = [s for s in rng.sample(range(nstations), rng.randint(1, 4)) if s not in so] or [max(so) + 1]
            rows.append(dict(earliest_departure=ed, latest_arrival=ed + dtt + rng.randint(0, 900),
                             direct_travel_time=dtt, originnode_drive=rng.randint(1, 40),
                             destinationnode_drive=rng.randint(1, 40), stops_orgn=str(so), stops_dest=str(sd)))
        df = pd.DataFrame(rows)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'Synth', 'csv_format'))
            df.to_csv(os.path.join(tmp, 'Synth', 'csv_format', 'i.csv'), index=False)
            os.chdir(tmp)
            try:
                got = gd.geographic_dispersion(types.SimpleNamespace(network=net), problem, 'i.csv')
            finally:
                os.chdir(cwd)

        def tt(s, x):
            a = int(net.bus_stations.loc[s, 'osmid_drive'])
            b = int(net.bus_stations.loc[x, 'osmid_drive'])
            return round(net._return_estimated_travel_time_drive(a, b), 1)

        if problem == 'ODBRP':
            ovr = 0
            for _, r in df.iterrows():
                o = [int(i) for i in r.stops_orgn.strip('][').split(', ')]
                d = [int(i) for i in r.stops_dest.strip('][').split(', ')]
                pairs = [tt(a, b) for a in o for b in d if a != b]
                summ = 0
                for v in pairs:
                    summ += v
                ovr += round(summ/len(pairs), 1)
            mu = round(ovr/n, 1)
        else:
            mu = sum(df.direct_travel_time.tolist())/n
        omega = old_omega_sum(df, problem, tt, net._return_estimated_distance_drive)/(n*2)
        self.assertEqual(got, mu + omega)

    def test_odbrp_matches_all_pairs(self):
        self.run_case('ODBRP', 1, 80, 25)

    def test_darp_matches_all_pairs(self):
        self.run_case('DARP', 2, 80, 25)


class ZoneStationsTest(unittest.TestCase):

    def test_parsed_once_per_zone_and_reset_for_a_new_frame(self):
        zones = pd.DataFrame({'stations': ['[1, 2]', '[3]']})
        first = pr._zone_stations(zones, 0)
        self.assertEqual(first, [1, 2])
        self.assertIs(pr._zone_stations(zones, 0), first)
        self.assertEqual(pr._zone_stations(zones, 1), [3])
        other = pd.DataFrame({'stations': ['[9]']})
        self.assertEqual(pr._zone_stations(other, 0), [9])


if __name__ == '__main__':
    unittest.main()
