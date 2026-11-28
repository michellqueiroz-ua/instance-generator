"""Tests for deterministic RNG/seed isolation across coordinates, distributions, and requests."""

import random
import unittest
from types import SimpleNamespace

import networkx as nx
import numpy as np
from shapely.geometry import Polygon

from REQreate.network_class import Network
from REQreate.passenger_requests import _generate_single_data_impl
from REQreate.request_distribution_class import RequestDistributionTime
from REQreate.spatial_distribution_class import SpatialDistribution


class _MockCoordNetwork:
    """Minimal Network stub supporting Network._get_random_coord* offline."""

    def __init__(self):
        self.polygon = Polygon([(12.50, 55.65), (12.60, 55.65), (12.60, 55.72), (12.50, 55.72)])
        g = nx.MultiDiGraph(crs="EPSG:4326")
        # Grid of nodes inside the polygon so nearest_node is always within 500 m
        nid = 1
        for lon in np.linspace(12.50, 12.60, 40):
            for lat in np.linspace(55.65, 55.72, 40):
                g.add_node(nid, x=float(lon), y=float(lat))
                nid += 1
        self.G_drive = g
        self.G_walk = g
        self.vehicle_speed = 10.0

    _get_random_coord = Network._get_random_coord
    _get_random_coord_circle = Network._get_random_coord_circle
    _get_random_coord_radius = Network._get_random_coord_radius

    def _return_estimated_travel_time_drive(self, n1, n2):
        return 300 + abs(int(n1) - int(n2)) % 600


class RngDeterminismTests(unittest.TestCase):

    def test_random_coord_methods_ignore_global_rng_state(self):
        net = _MockCoordNetwork()

        random.seed(111)
        np.random.seed(222)
        p1 = net._get_random_coord(net.polygon, 42)
        c1 = net._get_random_coord_circle(400.0, 55.68, 12.55, 42)
        r1 = net._get_random_coord_radius(55.68, 12.55, np.array([300.0]), net.polygon, 42)

        # Scramble both global RNGs between calls
        random.seed(999999)
        np.random.seed(888888)
        _ = [random.random() for _ in range(17)]
        _ = np.random.uniform(size=23)

        p2 = net._get_random_coord(net.polygon, 42)
        c2 = net._get_random_coord_circle(400.0, 55.68, 12.55, 42)
        r2 = net._get_random_coord_radius(55.68, 12.55, np.array([300.0]), net.polygon, 42)

        self.assertEqual((p1.x, p1.y), (p2.x, p2.y))
        self.assertEqual((c1.x, c1.y), (c2.x, c2.y))
        self.assertEqual((r1.x, r1.y), (r2.x, r2.y))

        r_other = net._get_random_coord_radius(55.68, 12.55, np.array([300.0]), net.polygon, 43)
        self.assertNotEqual((r1.x, r1.y), (r_other.x, r_other.y))

    def test_generate_single_data_is_seed_deterministic_and_order_independent(self):
        net = _MockCoordNetwork()
        ga = nx.DiGraph()
        ga.add_node(
            "origin",
            type="location",
            subset_zones=False,
        )
        ga.add_node(
            "destination",
            type="location",
            subset_zones=False,
        )
        ga.add_node(
            "time_stamp",
            type="time",
            pdf=[{"type": "uniform", "loc": 0, "scale": 1000}],
        )
        ga.add_node(
            "pax",
            type="integer",
            pdf=[{"type": "uniform"}],
            all_values=[1, 2, 3],
            weights=[0.2, 0.5, 0.3],
        )
        ga.add_node(
            "reaction_time",
            type="time",
            pdf=[{"type": "normal", "loc": 120, "scale": 10}],
        )
        ga.add_node(
            "slack",
            type="float",
            pdf=[{"type": "normal", "loc": 300.0, "scale": 25.0}],
        )

        sorted_attrs = ["origin", "destination", "time_stamp", "pax", "reaction_time", "slack"]
        params = {"set_geographic_dispersion": {"value": False}}
        reaction_times = [120, 140, 160]

        # Run 1 in forward order (0, 1) with polluted global RNG
        random.seed(123)
        np.random.seed(456)
        r0_a = _generate_single_data_impl(
            ga, net, sorted_attrs, params, 0, False, 0, None, None, None, None, None, None,
            [], 0, reaction_times, 2, None, base_seed=7,
        )
        r1_a = _generate_single_data_impl(
            ga, net, sorted_attrs, params, 1, False, 0, None, None, None, None, None, None,
            [], 0, reaction_times, 2, None, base_seed=7,
        )

        # Run 2 in reverse order (1, 0) with completely different global RNG (simulates Ray workers)
        random.seed(77777)
        np.random.seed(88888)
        _ = np.random.normal(size=50)
        r1_b = _generate_single_data_impl(
            ga, net, sorted_attrs, params, 1, False, 0, None, None, None, None, None, None,
            [], 0, reaction_times, 2, None, base_seed=7,
        )
        r0_b = _generate_single_data_impl(
            ga, net, sorted_attrs, params, 0, False, 0, None, None, None, None, None, None,
            [], 0, reaction_times, 2, None, base_seed=7,
        )

        self.assertEqual(r0_a, r0_b)
        self.assertEqual(r1_a, r1_b)

        # Different base_seed produces different output
        r0_other = _generate_single_data_impl(
            ga, net, sorted_attrs, params, 0, False, 0, None, None, None, None, None, None,
            [], 0, reaction_times, 2, None, base_seed=8,
        )
        self.assertNotEqual(r0_a["origin"], r0_other["origin"])

    def test_distribution_classes_explicit_seed_ignores_global_state(self):
        np.random.seed(1)
        t1 = RequestDistributionTime(10.0, 2.0, 25, "normal", seed=42)
        t1.sample_times()
        s1 = SpatialDistribution(5, 4, None, seed=42)
        s1.randomly_sample_origin_zones(10)
        s1.randomly_sample_destination_zones(10)

        np.random.seed(99999)
        t2 = RequestDistributionTime(10.0, 2.0, 25, "normal", seed=42)
        t2.sample_times()
        s2 = SpatialDistribution(5, 4, None, seed=42)
        s2.randomly_sample_origin_zones(10)
        s2.randomly_sample_destination_zones(10)

        np.testing.assert_array_equal(t1.demand, t2.demand)
        np.testing.assert_array_equal(s1.origin_zones, s2.origin_zones)
        np.testing.assert_array_equal(s1.destination_zones, s2.destination_zones)


if __name__ == "__main__":
    unittest.main()
