"""Fixed line speed-ups must give the same answers as the code they replaced."""

import math
import random
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from REQreate import compute_distance_matrix as cdm
from REQreate import fixed_lines
from REQreate.network_class import Network


# --- The implementations before the speed-ups, kept to check the rewrites against. ---

def old_retrieve_new_bus_stations(network, node_walk, max_walking, request_walk_speed, to_node_walk):

    #return bus stops that within walking threshold from node_walk

    #to_node_walk (true) => walking times are calculated to the node_walk to the stops
    #to_node_walk (false) => walking times are calculated from the stops to the node_walk

    stops = []
    stops_walking_time = []

    for index in network.bus_stations_ids:

        osmid_possible_stop = int(network.bus_stations.loc[index, 'osmid_walk'])
        if to_node_walk:
            eta_walk = network.get_eta_walk(osmid_possible_stop, node_walk, request_walk_speed)
        else:
            eta_walk = network.get_eta_walk(osmid_possible_stop, node_walk, request_walk_speed)

        if eta_walk >= 0 and eta_walk <= max_walking:
            stops.append(index)
            stops_walking_time.append(eta_walk)

    return stops, stops_walking_time

def old_return_stations_within_radius(network, node_drive, radius):

    '''
    return stations covered by fixed lines that are within a given radius
    '''

    stations = []

    for u in network.nodes_covered_fixed_lines:

        u_drive = int(network.deconet_network_nodes.loc[int(u), 'osmid_drive'])

        try:
            dist_ou_drive = nx.dijkstra_path_length(network.G_drive, node_drive, u_drive, weight='length')

            if dist_ou_drive <= radius:
                stations.append(u)

        except nx.NetworkXNoPath:
            pass

    return stations

def old_check_subway_routes_serve_passenger(network, origin_node_walk, destination_node_walk, origin_node_drive, destination_node_drive, max_walking, request_walk_speed):

    '''
    check which subway lines can serve the passenger request
    '''
    subway_routes = []

    #distance between origin and destinations nodes
    dist_od = network.shortest_path_drive.loc[origin_node_drive, str(destination_node_drive)]

    #fl_stations_walk = []
    #fl_stations_drive = []

    #check KAPPA stations which are closer to origin and destination of the passenger
    #stations_origin, stations_destination = _return_kappa_nearest_stations(network, 3, origin_node_drive, destination_node_drive)

    #radius of 2km
    radius = 2000
    stations_origin = old_return_stations_within_radius(network, origin_node_drive, radius)
    stations_destination = old_return_stations_within_radius(network, destination_node_drive, radius)

    if (stations_origin) and (stations_destination):
        for lid in network.subway_lines:
            #u,v are part of the subset of stations
            d = {
                'u': np.nan,
                'v': np.nan,
                'line_id': lid,
                'eta': math.inf,
                'dist_ou_drive': math.inf,
                'dist_vd_drive': math.inf,
                'option': np.nan,
            }

            for u in stations_origin:
                for v in stations_destination:

                    if u != v:

                        try:

                            eta = nx.dijkstra_path_length(network.subway_lines[lid]['route_graph'], u, v, weight='duration_avg')

                            u_drive = int(network.deconet_network_nodes.loc[int(u), 'osmid_drive'])
                            v_drive = int(network.deconet_network_nodes.loc[int(v), 'osmid_drive'])

                            u_walk = int(network.deconet_network_nodes.loc[int(u), 'osmid_walk'])
                            v_walk = int(network.deconet_network_nodes.loc[int(v), 'osmid_walk'])

                            #distance from origin to node u and
                            dist_ou_drive = network.shortest_path_drive.loc[origin_node_drive, str(u_drive)]
                            #distance from v to destination
                            dist_vd_drive = network.shortest_path_drive.loc[v_drive, str(destination_node_drive)]

                            eta_ou_walk = network.get_eta_walk(origin_node_walk, u_walk, request_walk_speed)
                            eta_vd_walk = network.get_eta_walk(v_walk, destination_node_walk, request_walk_speed)


                            if not math.isnan(dist_vd_drive):

                                #check if (u,v) gets the passenger closer to the destination
                                if (dist_vd_drive >= 0) and (dist_vd_drive < d['dist_vd_drive']):

                                    d['u'] = u
                                    d['v'] = v
                                    d['eta'] = eta
                                    if not math.isnan(dist_ou_drive):
                                        d['dist_ou_drive'] = dist_ou_drive
                                    d['dist_vd_drive'] = dist_vd_drive

                                    #FIXED LINE ONLY
                                    if (eta_ou_walk <= max_walking) and (eta_vd_walk <= max_walking):
                                        d['option'] = 1
                                        d['walking_time_u'] = eta_ou_walk
                                        d['walking_time_v'] = eta_vd_walk

                                    # ON DEMAND + FIXED LINE
                                    if (eta_ou_walk > max_walking) and (eta_vd_walk <= max_walking):
                                        d['option'] = 2
                                        d['walking_time_v'] = eta_vd_walk

                                    # FIXED LINE + ON DEMAND
                                    if (eta_ou_walk <= max_walking) and (eta_vd_walk > max_walking):
                                        d['option'] = 3
                                        d['walking_time_u'] = eta_ou_walk

                                    # ON DEMAND + FIXED LINE + ON DEMAND
                                    if (eta_ou_walk > max_walking) and (eta_vd_walk > max_walking):
                                        d['option'] = 4


                                else:
                                    #otherwise, check if distance from origin point to station is smaller than before
                                    if not math.isnan(dist_ou_drive):
                                        if (dist_vd_drive == d['dist_vd_drive']) and (dist_ou_drive < d['dist_ou_drive']):

                                            d['u'] = u
                                            d['v'] = v
                                            d['eta'] = eta
                                            d['dist_ou_drive'] = dist_ou_drive
                                            d['dist_vd_drive'] = dist_vd_drive

                                            #FIXED LINE ONLY
                                            if (eta_ou_walk <= max_walking) and (eta_vd_walk <= max_walking):
                                                d['option'] = 1
                                                d['walking_time_u'] = eta_ou_walk
                                                d['walking_time_v'] = eta_vd_walk

                                            # ON DEMAND + FIXED LINE
                                            if (eta_ou_walk > max_walking) and (eta_vd_walk <= max_walking):
                                                d['option'] = 2
                                                d['walking_time_v'] = eta_vd_walk

                                            # FIXED LINE + ON DEMAND
                                            if (eta_ou_walk <= max_walking) and (eta_vd_walk > max_walking):
                                                d['option'] = 3
                                                d['walking_time_u'] = eta_ou_walk

                                            # ON DEMAND + FIXED LINE + ON DEMAND
                                            if (eta_ou_walk > max_walking) and (eta_vd_walk > max_walking):
                                                d['option'] = 4


                        except (nx.NetworkXNoPath, KeyError, nx.NodeNotFound):

                            pass

            if not math.isnan(d['u']):

                u_walk = int(network.deconet_network_nodes.loc[int(d['u']), 'osmid_walk'])
                v_walk = int(network.deconet_network_nodes.loc[int(d['v']), 'osmid_walk'])

                if d['option'] == 2:
                    #get new drop off stops (around node u)
                    stops_u, walking_time_u = old_retrieve_new_bus_stations(network, u_walk, max_walking, request_walk_speed, to_node_walk=True)
                    d['stops_u'] = stops_u
                    d['walking_time_u'] = walking_time_u

                if d['option'] == 3:
                    #get new pick up stops (around node v)
                    stops_v, walking_time_v = old_retrieve_new_bus_stations(network, v_walk, max_walking, request_walk_speed, to_node_walk=False)
                    d['stops_v'] = stops_v
                    d['walking_time_v'] = walking_time_v

                if d['option'] == 4:
                    #get new drop off stops (around node u)
                    stops_u, walking_time_u = old_retrieve_new_bus_stations(network, u_walk, max_walking, request_walk_speed, to_node_walk=True)
                    d['stops_u'] = stops_u
                    d['walking_time_u'] = walking_time_u

                    #get new pick up stations (around node v)
                    stops_v, walking_time_v = old_retrieve_new_bus_stations(network, v_walk, max_walking, request_walk_speed, to_node_walk=False)
                    d['stops_v'] = stops_v
                    d['walking_time_v'] = walking_time_v

                subway_routes.append(d)

    return subway_routes

def old_remove_duplicate_lines(network):

    exclude_line = []

    for id1 in network.subway_lines:
        for id2 in network.subway_lines:

            if (id1 != id2) and (id1 > id2):

                nodes_path1 = nx.dijkstra_path(network.subway_lines[id1]['route_graph'], network.subway_lines[id1]['begin_route'], network.subway_lines[id1]['end_route'], weight='duration_avg')
                nodes_path2 = nx.dijkstra_path(network.subway_lines[id2]['route_graph'], network.subway_lines[id2]['begin_route'], network.subway_lines[id2]['end_route'], weight='duration_avg')

                nodes_path2.reverse()

                if nodes_path1 == nodes_path2:
                    #lines are the same, its just the reverse. so one can be excluded
                    if id2 not in exclude_line:
                        exclude_line.append(id2)

                if (len(nodes_path2) < len(nodes_path1)):

                    if(set(nodes_path2).issubset(set(nodes_path1))):
                        if id2 not in exclude_line:
                            exclude_line.append(id2)

                elif (len(nodes_path1) < len(nodes_path2)):

                    if(set(nodes_path1).issubset(set(nodes_path2))):
                        if id1 not in exclude_line:
                            exclude_line.append(id1)

    for idex in exclude_line:
        #print(idex)
        network.subway_lines.pop(idex, None)


# --- Synthetic network ---

def road_graph(n=150, seed=5):
    rng = random.Random(seed)
    graph = nx.MultiDiGraph(crs='epsg:4326')
    base = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=seed)
    graph.add_nodes_from(base.nodes())
    for u, v in base.edges():
        length = float(rng.randint(40, 700))
        for a, b in ((u, v), (v, u)):
            graph.add_edge(a, b, length=length)
    # An island the stations cannot reach.
    graph.add_edge(n, n + 1, length=50.0)
    graph.add_edge(n + 1, n, length=50.0)
    return graph


def line_graph(stations, rng):
    g = nx.DiGraph()
    for a, b in zip(stations, stations[1:]):
        g.add_edge(a, b, duration_avg=float(rng.randint(60, 400)))
    return g


def synthetic_network(seed=5, n=150):
    rng = random.Random(seed)
    graph = road_graph(n, seed)
    net = Network.__new__(Network)
    net.G_drive = graph
    net.G_walk = graph
    net.shortest_path_drive = cdm.LazyDistanceMatrix(graph, 'length')
    net.shortest_path_walk = cdm.LazyDistanceMatrix(graph, 'length')

    # Stations (DECONET stop ids) mapped onto road nodes; two share a road node and
    # one sits on the unreachable island.
    stop_ids = list(range(1000, 1040))
    osm = rng.sample(range(n), len(stop_ids) - 2) + [n, None]
    osm[-1] = osm[0]
    nodes = pd.DataFrame({
        'stop_I': stop_ids,
        'osmid_walk': [float(x) for x in osm],
        'osmid_drive': [float(x) for x in osm],
    }).set_index('stop_I')
    net.deconet_network_nodes = nodes
    net.nodes_covered_fixed_lines = stop_ids

    lines = {}
    for lid in range(1, 8):
        lines[lid] = rng.sample(stop_ids, rng.randint(4, 9))
    lines[8] = list(reversed(lines[3]))          # reverse duplicate of line 3
    lines[9] = lines[5][1:-1]                    # strict piece of line 5
    net.subway_lines = {}
    for lid, stations in lines.items():
        net.subway_lines[lid] = {
            'route_graph': line_graph(stations, rng),
            'begin_route': stations[0],
            'end_route': stations[-1],
        }

    net.bus_stations = pd.DataFrame({'osmid_walk': [float(x) for x in rng.sample(range(n), 30)]})
    net.bus_stations_ids = list(net.bus_stations.index)
    return net


def normalise(value):
    if isinstance(value, float) and math.isnan(value):
        return 'nan'
    if isinstance(value, dict):
        return {k: normalise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalise(v) for v in value]
    return value


class SubwayRoutesTests(unittest.TestCase):
    def test_matches_the_old_implementation(self):
        rng = random.Random(11)
        seen_options = set()
        for seed in (5, 6, 7):
            old_net, new_net = synthetic_network(seed), synthetic_network(seed)
            for _ in range(25):
                origin, destination = rng.sample(range(150), 2)
                for max_walking in (300, 900):
                    args = (origin, destination, origin, destination, max_walking, 1.4)
                    expected = old_check_subway_routes_serve_passenger(old_net, *args)
                    got = fixed_lines._check_subway_routes_serve_passenger(new_net, *args)
                    self.assertEqual(normalise(got), normalise(expected))
                    seen_options.update(d['option'] for d in got)
        # The data must exercise more than one kind of trip.
        self.assertGreaterEqual(len(seen_options), 3)

    def test_stations_within_radius_matches(self):
        net = synthetic_network()
        for node in range(0, 150, 7):
            for radius in (0, 500, 2000, 5000):
                self.assertEqual(
                    fixed_lines._return_stations_within_radius(net, node, radius),
                    old_return_stations_within_radius(net, node, radius),
                )

    def test_line_etas_are_cached_per_network(self):
        net = synthetic_network()
        first = fixed_lines._subway_line_etas(net)
        self.assertIs(fixed_lines._subway_line_etas(net), first)
        net.subway_lines.pop(1)
        self.assertNotIn(1, fixed_lines._subway_line_etas(net))

    def test_new_bus_stations_match(self):
        old_net, new_net = synthetic_network(), synthetic_network()
        for node in range(0, 150, 5):
            for to_node in (True, False):
                self.assertEqual(
                    fixed_lines._retrieve_new_bus_stations(new_net, node, 600, 1.4, to_node),
                    old_retrieve_new_bus_stations(old_net, node, 600, 1.4, to_node),
                )


class RemoveDuplicateLinesTests(unittest.TestCase):
    def test_matches_the_old_implementation(self):
        for seed in (5, 6, 7, 8):
            old_net, new_net = synthetic_network(seed), synthetic_network(seed)
            old_remove_duplicate_lines(old_net)
            fixed_lines.remove_duplicate_lines(new_net)
            self.assertEqual(list(new_net.subway_lines), list(old_net.subway_lines))
            self.assertNotIn(9, new_net.subway_lines)


class OsmNodeSetTests(unittest.TestCase):
    def test_reloaded_csv_text_is_parsed_not_substring_matched(self):
        self.assertEqual(fixed_lines._osm_node_set('[123, 4567]'), {123, 4567})
        self.assertNotIn(12, fixed_lines._osm_node_set('[123, 4567]'))

    def test_list_and_numpy_text(self):
        self.assertEqual(fixed_lines._osm_node_set([5, np.int64(6)]), {5, 6})
        self.assertEqual(fixed_lines._osm_node_set('[np.int64(5), np.int64(6)]'), {5, 6})


if __name__ == '__main__':
    unittest.main()
