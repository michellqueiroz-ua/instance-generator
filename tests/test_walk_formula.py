"""walk_model 'formula' (decision D10): walking = great-circle distance x detour factor, no walk graph."""

import math
import tempfile
import unittest
from pathlib import Path

import osmnx as ox

from REQreate.input_json import walk_detour_factor_from_config
from REQreate.invariants import load_requests_from_json
from REQreate.nearest import nearest_edge_endpoints
from REQreate.network_class import walk_eta_formula

from test_end_to_end_reproducibility import _OfflineCityNetwork, _run_pipeline


class WalkEtaFormulaTests(unittest.TestCase):

    def test_great_circle_times_factor_over_speed_rounded_up(self):
        # 0.009 degrees of latitude is about 1000.8 m
        d = ox.distance.great_circle(55.0, 12.0, 55.009, 12.0)
        self.assertAlmostEqual(d, 1000.75, delta=0.1)
        self.assertEqual(walk_eta_formula(55.0, 12.0, 55.009, 12.0, 1.25, 1.3), math.ceil(d * 1.3 / 1.25))
        self.assertEqual(walk_eta_formula(55.0, 12.0, 55.0, 12.0, 1.25, 1.3), 0)

    def test_a_larger_factor_never_gives_a_shorter_walk(self):
        times = [walk_eta_formula(55.0, 12.0, 55.004, 12.003, 1.38889, f) for f in (1.0, 1.2, 1.4, 1.6)]
        self.assertEqual(times, sorted(times))
        self.assertLess(times[0], times[-1])


class WalkModelConfigTests(unittest.TestCase):

    def test_graph_is_the_default(self):
        self.assertIsNone(walk_detour_factor_from_config({}, has_walk_graph=True))
        self.assertIsNone(walk_detour_factor_from_config({"walk_model": "graph"}, has_walk_graph=True))

    def test_formula_returns_the_factor(self):
        config = {"walk_model": "formula", "walk_detour_factor": 1.3}
        self.assertEqual(walk_detour_factor_from_config(config, has_walk_graph=True), 1.3)
        self.assertEqual(walk_detour_factor_from_config(config, has_walk_graph=False), 1.3)

    def test_invalid_settings_are_refused(self):
        bad = [
            ({"walk_model": "formula"}, True),                               # factor missing
            ({"walk_model": "formula", "walk_detour_factor": 0.9}, True),    # below 1
            ({"walk_model": "formula", "walk_detour_factor": True}, True),   # not a number
            ({"walk_detour_factor": 1.3}, True),                             # factor without formula
            ({"walk_model": "straight"}, True),                              # unknown model
            ({}, False),                                                     # graph on a formula-built network
        ]
        for config, has_graph in bad:
            with self.subTest(config=config, has_graph=has_graph), self.assertRaises(ValueError):
                walk_detour_factor_from_config(config, has_walk_graph=has_graph)

    def test_no_walk_graph_gives_minus_one_walk_nodes(self):
        self.assertEqual(nearest_edge_endpoints(None, [55.0, 55.1], [12.0, 12.1]), [-1, -1])


class _FormulaCityNetwork(_OfflineCityNetwork):
    """The offline city built with walk_model 'formula': no walk graph, so get_eta_walk must not be called."""

    FACTOR = 1.3

    def __init__(self):
        super().__init__()
        self.G_walk = None
        self.walk_detour_factor = self.FACTOR
        self.bus_stations["osmid_walk"] = -1

    def get_eta_walk(self, *args, **kwargs):
        raise AssertionError("walk graph used in formula mode")


class FormulaStopSetTests(unittest.TestCase):

    def test_stop_sets_are_exactly_the_stations_within_max_walking(self):
        net = _FormulaCityNetwork()
        with tempfile.TemporaryDirectory() as d:
            json_path, _, _ = _run_pipeline(Path(d), seed=17, n_requests=8, net=net)
            requests = load_requests_from_json(json_path)

        self.assertTrue(requests)
        self.assertTrue(any(r["stops_orgn"] for r in requests))  # the check below is not vacuous
        stations = net.bus_stations
        for r in requests:
            for end, stops_key in (("origin", "stops_orgn"), ("destination", "stops_dest")):
                lat, lon = r[end]
                expected = {}
                for i in stations.index:
                    eta = walk_eta_formula(lat, lon, stations.loc[i, "lat"], stations.loc[i, "lon"],
                                           r["walk_speed"], net.FACTOR)
                    if eta <= r["max_walking"]:
                        expected[i] = eta
                got = dict(zip(r[stops_key], r[stops_key + "_walking_distance"]))
                self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
