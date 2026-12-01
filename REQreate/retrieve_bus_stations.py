import matplotlib.pyplot as plt
from multiprocessing import cpu_count
import os
import osmnx as ox
import pandas as pd
from .nearest import centroid_coordinates, nearest_edge_endpoints
from .osm_features import features_in_area
from .map_attribution import add_osm_attribution, save_attributed_graph
import gc
import warnings


def filter_bus_stations(network, shortest_path_drive, save_dir, output_file_base):

    '''
    this function deletes useless bus stops, i.e., they are not reacheable from any node 
    '''

    save_dir_csv = os.path.join(save_dir, 'csv')
    path_bus_stations = os.path.join(save_dir_csv, output_file_base+'.stations.csv')
    before_removed = len(network.bus_stations)
    print('number of bus stops before cleaning: ', before_removed)

    useless_bus_station = True
    while useless_bus_station:
        useless_bus_station = False
        for index1, stop1 in network.bus_stations.iterrows():
            unreachable_nodes = 0
            for index2, stop2 in network.bus_stations.iterrows():
                try:
                    osmid_origin_stop = stop1['osmid_drive']
                    osmid_destination_stop = stop2['osmid_drive']
                    sosmid_destination_stop = str(osmid_destination_stop)
                    if str(shortest_path_drive.loc[osmid_origin_stop, sosmid_destination_stop]) != 'nan':
                        path_length = int(shortest_path_drive.loc[osmid_origin_stop, sosmid_destination_stop])
                    else:
                        unreachable_nodes = unreachable_nodes + 1
                except KeyError:
                    unreachable_nodes = unreachable_nodes + 1
                
            if unreachable_nodes == len(network.bus_stations) - 1:
                network.bus_stations = network.bus_stations.drop(index1)
                useless_bus_station = True
            
    indexes_to_drop = []
    for index1, stop1 in network.bus_stations.iterrows():
        for index2, stop2 in network.bus_stations.iterrows():
            if ((index1 != index2) and (index2 > index1)):
                osmid_origin_stop = int(stop1['osmid_drive'])
                osmid_destination_stop = str(int(stop2['osmid_drive']))
                #if (stop1['type'] != stop2['type']):
                try:
                    if (int(shortest_path_drive.loc[osmid_origin_stop, osmid_destination_stop]) == 0):
                        if (int(stop1['type']) == 0):
                            if (index1 not in indexes_to_drop):
                                indexes_to_drop.append(index1)
                        elif (int(stop2['type']) == 0):
                            if (index2 not in indexes_to_drop):
                                indexes_to_drop.append(index2)
                except KeyError:
                    pass
                    

    for index_to_drop in indexes_to_drop:
        network.bus_stations = network.bus_stations.drop(index_to_drop)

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