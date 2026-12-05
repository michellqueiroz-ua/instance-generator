import matplotlib.pyplot as plt
from multiprocessing import cpu_count
import os
import osmnx as ox
import numpy as np
import pandas as pd
from .nearest import centroid_coordinates, nearest_edge_endpoints
from .osm_features import features_in_area
from .map_attribution import add_osm_attribution, save_attributed_graph
import gc
import warnings


def _stop_matrix(shortest_path_drive, nodes):
    """Drive times between ``nodes`` (rows are origins), NaN where unreachable or unknown."""
    if hasattr(shortest_path_drive, 'values_between'):
        return shortest_path_drive.values_between(nodes, nodes)
    values = np.full((len(nodes), len(nodes)), np.nan)
    for i, origin in enumerate(nodes):
        for j, destination in enumerate(nodes):
            try:
                values[i, j] = float(shortest_path_drive.loc[origin, str(destination)])
            except (KeyError, TypeError, ValueError):
                pass
    return values


def filter_bus_stations(network, shortest_path_drive, save_dir, output_file_base):

    '''
    this function deletes useless bus stops, i.e., they are not reacheable from any node 

    Two passes, as before:
    1. Drop a stop when it can reach none of the other remaining stops, repeating until
       nothing changes. Stops are visited in table order and each drop shrinks the set
       the next stops are checked against.
    2. Of two stops whose drive time is 0, drop the first if its type is 0, else the
       second if its type is 0.

    The pairs used to be compared one by one with nested ``iterrows`` (23 s for 800
    stops on a 26k-node graph, and quadratic). All pair times now come from one batch
    of searches and the passes run on numpy arrays. One difference: an unreachable pair
    in pass 2 used to raise ValueError from ``int(nan)``; it is now simply not a pair
    at distance 0.
    '''

    save_dir_csv = os.path.join(save_dir, 'csv')
    path_bus_stations = os.path.join(save_dir_csv, output_file_base+'.stations.csv')
    before_removed = len(network.bus_stations)
    print('number of bus stops before cleaning: ', before_removed)

    stations = network.bus_stations
    nodes = list(stations['osmid_drive'])
    times = _stop_matrix(shortest_path_drive, nodes)
    reachable = ~np.isnan(times)

    # Pass 1. A stop counts itself as reachable (time 0) unless its node is unknown,
    # in which case it never has exactly n - 1 unreachable stops and is kept.
    alive = np.ones(len(nodes), dtype=bool)
    changed = True
    while changed:
        changed = False
        for i in range(len(nodes)):
            if not alive[i]:
                continue
            unreachable = int(np.count_nonzero(alive & ~reachable[i]))
            if unreachable == int(alive.sum()) - 1:
                alive[i] = False
                changed = True
    stations = stations[alive]
    times = times[np.ix_(alive, alive)]

    # Pass 2. Pairs are compared by index label (index2 > index1), as before.
    labels = stations.index.to_numpy()
    stop_types = np.array([int(t) for t in stations['type']]) if len(stations) else np.array([], dtype=int)
    with np.errstate(invalid='ignore'):
        zero = (np.trunc(times) == 0) & (labels[None, :] > labels[:, None])
    type0 = stop_types == 0
    drop = (type0 & zero.any(axis=1)) | (type0 & (zero & ~type0[:, None]).any(axis=0))
    network.bus_stations = stations[~drop]

    after_removed = len(network.bus_stations)
    print('number of bus stops after removal: ', after_removed)

    #stations_ids = range(0, len(network.bus_stations))
    #bus_stations.index = stations_ids

    network.bus_stations.to_csv(path_bus_stations)

    num_removed = before_removed - after_removed
    return num_removed

def bus_station_rows(G_walk, G_drive, poi_bus_stations):
    """One row per bus stop, with its nearest walk and drive nodes."""
    stops = poi_bus_stations[poi_bus_stations['highway'] == 'bus_stop']
    lats, lons = centroid_coordinates(stops)
    nodes_walk = nearest_edge_endpoints(G_walk, lats, lons)
    nodes_drive = nearest_edge_endpoints(G_drive, lats, lons)
    return [
        {
            'osmid_walk': walk,
            'osmid_drive': drive,
            'lat': lat,
            'lon': lon,
            'type': 0,
        }
        for walk, drive, lat, lon in zip(nodes_walk, nodes_drive, lats, lons)
    ]


def drop_repeated_stops(bus_stations):
    """Keep the first stop for each drive node (stops sharing a node are duplicates)."""
    if len(bus_stations) == 0:
        return bus_stations
    return bus_stations.drop_duplicates(subset='osmid_drive', keep='first')

def get_bus_stations_matrix_csv(G_walk, G_drive, place_name, save_dir, output_folder_base, polygon=None):

    warnings.filterwarnings(action="ignore")
    '''
    retrieve the bus stops from the location
    '''

    gc.collect()

    save_dir_csv = os.path.join(save_dir, 'csv')

    if not os.path.isdir(save_dir_csv):
        os.mkdir(save_dir_csv)

    path_bus_stations = os.path.join(save_dir_csv, output_folder_base+'.stations.csv')

    if os.path.isfile(path_bus_stations):
        print('is file bus stations')
        bus_stations = pd.read_csv(path_bus_stations)
        
    else:
        print('creating file bus stations')

        #retrieve bus stops
        tags = {
            'highway':'bus_stop',
        }
        poi_bus_stations = features_in_area(place_name, tags, polygon)

        print('number pois: ', len(poi_bus_stations))
        bus_stations = pd.DataFrame(bus_station_rows(G_walk, G_drive, poi_bus_stations))
        bus_stations = drop_repeated_stops(bus_stations)

        '''

        it = 0
        for index, stop in bus_stations.iterrows():
            bus_stations.loc[int(index), 'station_id'] = it
            it += 1

        if len(bus_stations) > 0:
            bus_stations.set_index(['station_id'], inplace=True)
        '''

    gc.collect()
    return bus_stations


def plot_bus_stations(network, save_dir_images):

    '''
    create figures with the bus stops present in the location
    '''

    stops_folder = os.path.join(save_dir_images, 'bus_stations')

    if not os.path.isdir(stops_folder):
        os.mkdir(stops_folder)

    bus_station_list_nodes = []
    for index, stop in network.bus_stations.iterrows():
        bus_station_list_nodes.append(stop['osmid_walk'])

    nc = ['#000000' if (node in bus_station_list_nodes) else '#000000' for node in network.G_walk.nodes()]
    ns = [20 if (node in bus_station_list_nodes) else 12 for node in network.G_walk.nodes()]
    save_attributed_graph(
        network.G_walk,
        stops_folder+'/pre_existing_stops_walk.png',
        node_size=ns,
        figsize=(8, 8),
        bgcolor="#ffffff",
        node_color=nc,
        node_zorder=2,
        edge_color="#999999",
        edge_alpha=None,
        dpi=1440,
    )

    bus_station_list_nodes = []
    for index, stop in network.bus_stations.iterrows():
        bus_station_list_nodes.append(stop['osmid_drive'])

    nc = ['#000000' if (node in bus_station_list_nodes) else '#000000' for node in network.G_drive.nodes()]
    ns = [20 if (node in bus_station_list_nodes) else 20 for node in network.G_drive.nodes()]
    fig, ax = ox.plot_graph(
        network.G_drive,
        node_size=ns,
        figsize=(8, 8),
        show=False,
        close=False,
        save=False,
        bgcolor="#ffffff",
        node_color=nc,
        node_zorder=2,
        edge_color="#999999",
        edge_alpha=None,
    )
    try:
        for bus_stop in bus_station_list_nodes:
            ax.scatter(network.G_drive.nodes[bus_stop]['x'], network.G_drive.nodes[bus_stop]['y'], c='black', s=60, marker=",")
        add_osm_attribution(fig, ax)
        fig.savefig(stops_folder+'/pre_existing_stops_drive.png', dpi=1440, bbox_inches='tight')
    finally:
        plt.close(fig)