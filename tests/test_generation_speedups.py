"""Speed-ups that must give the same answers as the code they replaced."""

import os
import random
import tempfile
import types
import unittest
import unittest.mock

import networkx as nx
import numpy as np
import pandas as pd

from REQreate import compute_distance_matrix as cdm
from REQreate.network_class import Network
from REQreate.retrieve_bus_stations import filter_bus_stations


def road_graph(n=80, seed=3, isolated=()):
    rng = random.Random(seed)
    graph = nx.MultiDiGraph(crs='epsg:4326')
    base = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=seed)
    graph.add_nodes_from(base.nodes())
    for u, v in base.edges():
        length = float(rng.randint(40, 700))
        for a, b in ((u, v), (v, u)):
            graph.add_edge(a, b, length=length, travel_time=length / 11.1)
    # A few zero-length links so that stops can share a drive time of 0.
    for u in range(0, n - 1, 9):
        graph.add_edge(u, u + 1, length=0.0, travel_time=0.0)
        graph.add_edge(u + 1, u, length=0.0, travel_time=0.0)
    graph.add_nodes_from(isolated)
    return graph


def old_filter_bus_stations(network, shortest_path_drive):
    """The nested-iterrows implementation, kept to check the rewrite against."""
    useless_bus_station = True
    while useless_bus_station:
        useless_bus_station = False
        for index1, stop1 in network.bus_stations.iterrows():
            unreachable_nodes = 0
            for index2, stop2 in network.bus_stations.iterrows():
                try:
                    value = shortest_path_drive.loc[stop1['osmid_drive'], str(stop2['osmid_drive'])]
                    if str(value) == 'nan':
                        unreachable_nodes += 1
                except KeyError:
                    unreachable_nodes += 1
            if unreachable_nodes == len(network.bus_stations) - 1:
                network.bus_stations = network.bus_stations.drop(index1)
                useless_bus_station = True
    indexes_to_drop = []
    for index1, stop1 in network.bus_stations.iterrows():
        for index2, stop2 in network.bus_stations.iterrows():
            if index1 != index2 and index2 > index1:
                try:
                    value = shortest_path_drive.loc[int(stop1['osmid_drive']), str(int(stop2['osmid_drive']))]
                    if int(value) == 0:
                        if int(stop1['type']) == 0:
                            if index1 not in indexes_to_drop:
                                indexes_to_drop.append(index1)
                        elif int(stop2['type']) == 0:
                            if index2 not in indexes_to_drop:
                                indexes_to_drop.append(index2)
                except KeyError:
                    pass
    for index in indexes_to_drop:
        network.bus_stations = network.bus_stations.drop(index)


class FilterBusStationsTests(unittest.TestCase):
    def test_matches_the_old_implementation(self):
        isolated = (1000, 1001)
        graph = road_graph(isolated=isolated)
        matrix = cdm.LazyDistanceMatrix(graph, 'travel_time', int)
        for seed in range(6):
            rng = random.Random(seed)
            nodes = rng.sample(range(80), 30) + list(isolated) + [rng.randrange(80)]
            stations = pd.DataFrame(
                {'osmid_drive': nodes, 'type': [rng.choice([0, 1]) for _ in nodes]},
                index=rng.sample(range(500), len(nodes)),
            )
            old = types.SimpleNamespace(bus_stations=stations.copy())
            new = types.SimpleNamespace(bus_stations=stations.copy())
            old_filter_bus_stations(old, matrix)
            with tempfile.TemporaryDirectory() as save_dir:
                os.makedirs(os.path.join(save_dir, 'csv'))
                removed = filter_bus_stations(new, matrix, save_dir, 'x')
            pd.testing.assert_frame_equal(new.bus_stations, old.bus_stations)
            self.assertEqual(removed, len(stations) - len(old.bus_stations))
            self.assertTrue(set(isolated).isdisjoint(new.bus_stations['osmid_drive']))

    def test_unreachable_pair_no_longer_crashes(self):
        graph = nx.MultiDiGraph()
        graph.add_edge(0, 1, travel_time=5.0)  # nothing reaches 0
        graph.add_edge(1, 2, travel_time=5.0)
        graph.add_edge(2, 1, travel_time=5.0)
        matrix = cdm.LazyDistanceMatrix(graph, 'travel_time', int)
        # Node 0 last, so the pass-2 pair (label 0 -> label 2) is the unreachable 1 -> 0.
        stations = pd.DataFrame({'osmid_drive': [1, 2, 0], 'type': [0, 0, 0]})
        with self.assertRaises(ValueError):
            old_filter_bus_stations(types.SimpleNamespace(bus_stations=stations.copy()), matrix)
        network = types.SimpleNamespace(bus_stations=stations.copy())
        with tempfile.TemporaryDirectory() as save_dir:
            os.makedirs(os.path.join(save_dir, 'csv'))
            self.assertEqual(filter_bus_stations(network, matrix, save_dir, 'x'), 0)


class BoundedLookupTests(unittest.TestCase):
    def test_get_within_matches_get_inside_the_limit(self):
        graph = road_graph(isolated=(1000,))
        for weight, value_type in (('length', float), ('travel_time', int)):
            matrix = cdm.LazyDistanceMatrix(graph, weight, value_type)
            bounded = cdm.LazyDistanceMatrix(graph, weight, value_type)
            limit = 900.0 if weight == 'length' else 80.0
            for origin in (0, 17, 1000):
                for destination in list(graph.nodes):
                    full = matrix.get(origin, destination)
                    near = bounded.get_within(origin, destination, limit)
                    if not np.isnan(full) and full <= limit:
                        self.assertEqual(near, full)
                    else:
                        self.assertTrue(np.isnan(near))
            # A cached full row gives the same answers.
            matrix.row(0)
            for destination in list(graph.nodes):
                self.assertEqual(
                    np.isnan(matrix.get_within(0, destination, limit)),
                    np.isnan(bounded.get_within(0, destination, limit)),
                )

    def test_get_within_raises_for_unknown_nodes(self):
        matrix = cdm.LazyDistanceMatrix(road_graph(), 'length')
        with self.assertRaises(KeyError):
            matrix.get_within(99999, 1, 500.0)

    def test_values_between_matches_get(self):
        graph = road_graph(isolated=(1000,))
        for weight, value_type in (('length', float), ('travel_time', int)):
            matrix = cdm.LazyDistanceMatrix(graph, weight, value_type)
            nodes = [3, 1000, 50, 77, 424242, 3]
            values = matrix.values_between(nodes, nodes, chunk=2)
            for i, a in enumerate(nodes):
                for j, b in enumerate(nodes):
                    if a not in matrix or b not in matrix:
                        self.assertTrue(np.isnan(values[i, j]))
                        continue
                    expected = matrix.get(a, b)
                    if np.isnan(expected):
                        self.assertTrue(np.isnan(values[i, j]))
                    else:
                        self.assertEqual(values[i, j], expected)

    def test_bounded_eta_walk_keeps_the_same_stops(self):
        graph = road_graph(n=120, seed=9)
        def network():
            net = Network.__new__(Network)
            net.G_walk = graph
            net.shortest_path_walk = cdm.LazyDistanceMatrix(graph, 'length')
            return net

        # Separate networks, so the bounded one never has a full row cached and
        # really runs the capped search.
        reference, capped = network(), network()
        walk_speed, max_walking = 1.4, 600
        rng = random.Random(4)
        for origin in rng.sample(range(120), 15):
            for stop in range(120):
                full = reference.get_eta_walk(origin, stop, walk_speed)
                bounded = capped.get_eta_walk(origin, stop, walk_speed, max_eta=max_walking)
                if 0 <= full <= max_walking:
                    self.assertEqual(bounded, full)
                else:
                    self.assertFalse(0 <= bounded <= max_walking)
        self.assertEqual(len(capped.shortest_path_walk._rows), 0)
        self.assertGreater(len(capped.shortest_path_walk._bounded_rows), 0)

    def test_bounded_cache_is_capped_in_bytes(self):
        graph = road_graph(n=120, seed=9)
        matrix = cdm.LazyDistanceMatrix(graph, 'length')
        reference = cdm.LazyDistanceMatrix(graph, 'length')
        one_row = 8 * len(graph)  # a limit this large reaches every node
        with unittest.mock.patch.object(cdm, 'MAX_BOUNDED_CACHE_BYTES', 3 * one_row):
            for origin in range(10):
                self.assertEqual(matrix.get_within(origin, 5, 1e9), reference.get(origin, 5))
                self.assertLessEqual(matrix._bounded_bytes, 3 * one_row)
            self.assertEqual(len(matrix._bounded_rows), 3)
            self.assertEqual(
                matrix._bounded_bytes,
                sum(f.nbytes + v.nbytes for f, v in matrix._bounded_rows.values()),
            )



class TravelTimeMatrixTests(unittest.TestCase):
    """_get_travel_time_matrix: one values_between call instead of a lookup per pair."""

    def test_matches_per_pair_lookups(self):
        graph = road_graph(isolated=(500, 501))
        graph.add_edge(0, 500, length=10.0, travel_time=1.0)  # 500 is reachable but a sink
        network = Network.__new__(Network)
        network.shortest_path_drive = cdm.LazyDistanceMatrix(graph, 'travel_time', int)
        network.shortest_dist_drive = cdm.LazyDistanceMatrix(graph, 'length')
        node_list = [3, 17, 17, 500, 501, 999, 42, '8']  # duplicate, sink, isolated, unknown, str
        expected = np.array([
            [network._return_estimated_travel_time_drive(int(u), int(v)) for v in node_list]
            for u in node_list
        ], dtype=float)
        result = network._get_travel_time_matrix('list', node_list=node_list)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, expected)
        self.assertIn(-1, result)


class ZoneLookupTests(unittest.TestCase):
    """Spatial-index zone lookups against the nested loops they replaced."""

    def setUp(self):
        from shapely.geometry import box
        rng = np.random.default_rng(5)
        self.zones = pd.DataFrame({
            'id': [7 + 3 * i for i in range(40)],
            'polygon': [box(x, y, x + w, y + w) for x, y, w in zip(
                rng.uniform(0, 1, 40), rng.uniform(0, 1, 40), rng.uniform(0.05, 0.4, 40))],
        }).set_index('id')  # overlapping squares
        self.points = pd.DataFrame(
            {'lon': rng.uniform(-0.1, 1.3, 600), 'lat': rng.uniform(-0.1, 1.3, 600)},
            index=rng.choice(10**6, 600, replace=False),
        )
        self.points.iloc[0] = [self.zones['polygon'].iloc[0].bounds[0], 0.5]  # on an edge

    def test_stations_in_zones(self):
        from shapely.geometry import Point
        from REQreate.network_class import _stations_in_zones
        expected = [
            [label for label, station in self.points.iterrows()
             if zone['polygon'].contains(Point(station['lon'], station['lat']))]
            for _, zone in self.zones.iterrows()
        ]
        self.assertEqual(_stations_in_zones(self.zones, self.points), expected)
        self.assertEqual(_stations_in_zones(pd.DataFrame(), self.points), [])
        self.assertEqual(_stations_in_zones(self.zones.iloc[:2], self.points.iloc[:0]), [[], []])

    def test_density_counts_first_containing_zone(self):
        from shapely.geometry import Point
        from REQreate.retrieve_POIs import attribute_density_zones
        expected = {label: 0 for label in self.zones.index}
        for _, poi in self.points.iterrows():
            for label, zone in self.zones.iterrows():
                if zone['polygon'].contains(Point(poi['lon'], poi['lat'])):
                    expected[label] += 1
                    break
        network = types.SimpleNamespace(zones=self.zones.copy())
        with unittest.mock.patch('builtins.print'):
            attribute_density_zones(network, self.points)
        self.assertEqual(network.zones['number_pois'].to_dict(), expected)
        self.assertAlmostEqual(network.zones['density_pois'].sum(), 100.0)


if __name__ == '__main__':
    unittest.main()
