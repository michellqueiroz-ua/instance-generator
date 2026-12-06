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

    def fit(self, n, target, seed=0, ed=25200, ld=28800):
        rng = random.Random(seed)
        draws = []

        def draw(size):
            draws.append(size)
            return [rng.uniform(ed, ld) for _ in range(size)]

        stamps, reached = dyn.fit_dynamism(n, ed, ld, target, draw)
        self.assertEqual(len(stamps), n)
        self.assertEqual(stamps, sorted(stamps))
        self.assertTrue(all(ed <= s < ld for s in stamps))
        self.assertTrue(all(isinstance(s, int) for s in stamps))
        if n > 1:
            self.assertEqual(reached, int(dyn.dynamism(stamps, ed, ld)*100))
        return stamps, reached, draws

    def test_fit_reaches_every_target_from_1_to_100(self):
        # The old sweep never ended for targets below the ~45% that uniform draws settle at.
        # With 1000 requests in an hour, whole-second stamps top out at 93%; targets above that
        # get the evenly spaced stamps.
        for n in (2, 3, 5, 20, 100, 1000):
            top = int(dyn.dynamism([int(25200 + i*3600/n) for i in range(n)], 25200, 28800)*100)
            for target in range(1, 101):
                _, reached, _ = self.fit(n, target, seed=n*1000 + target)
                expected = (top, top) if target > top else (target - 1, target)
                self.assertTrue(expected[0] <= reached <= expected[1], (n, target, reached))

    def test_fit_100_keeps_the_evenly_spaced_stamps_and_draws_nothing(self):
        stamps, reached, draws = self.fit(20, 100)
        self.assertEqual(stamps, [25200 + 180*i for i in range(20)])
        self.assertEqual(reached, 100)
        self.assertEqual(draws, [])

    def test_fit_returns_the_closest_level_when_the_target_is_out_of_reach(self):
        # 5000 whole-second stamps in one hour cannot be spread evenly: about 71% is the most.
        stamps, reached, _ = self.fit(5000, 90)
        self.assertLess(reached, 89)
        self.assertEqual(stamps, [int(x) for x in [25200 + i*0.72 for i in range(5000)]])

    def test_fit_single_request(self):
        stamps, reached, _ = self.fit(1, 40)
        self.assertEqual((stamps, reached), ([25200], 40))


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
