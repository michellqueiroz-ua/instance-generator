import datetime
import gc
import codecs
import geopandas as gpd
import glob
import json
import math
from math import sqrt
import matplotlib.pyplot as plt
from multiprocessing import cpu_count
import numpy as np
import os
import osmnx as ox
from osmnx._errors import InsufficientResponseError
import pandas as pd
import pickle
import re
import requests
from random import randint
from random import seed
from random import choices
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    class DummyRay:
        @staticmethod
        def remote(func):
            return func
        @staticmethod
        def shutdown():
            pass
        @staticmethod
        def init(**kwargs):
            pass
    ray = DummyRay()
import sys
from shapely.geometry import Point
from shapely.geometry import MultiPoint
from shapely.geometry import LineString
from shapely.geometry import MultiLineString
from shapely.geometry import MultiPolygon
from shapely.geometry import Polygon
import warnings
import time

try:
    import tkinter as tk
    from tkinter import filedialog
except:
    pass

from .fixed_lines import get_fixed_lines_deconet
from .fixed_lines import get_fixed_lines_osm
from .fixed_lines import plot_fixed_lines
from .output_files import JsonConverter
from .output_files import output_fixed_route_network
from .retrieve_bus_stations import filter_bus_stations
from .retrieve_bus_stations import get_bus_stations_matrix_csv
from .retrieve_bus_stations import plot_bus_stations
from .retrieve_schools import retrieve_schools
from .retrieve_hospitals import retrieve_hospitals
from .compute_distance_matrix import _get_distance_matrix
from .compute_distance_matrix import _update_distance_matrix_walk
from .speed_info import _calc_mean_max_speed
from .speed_info import _get_max_speed_road
from .network_class import Network
from .instance_class import Instance
from .request_distribution_class import RequestDistributionTime
from .rank_model import build_zone_grid
from .logger_utils import get_logger
from .overpass_config import configure_overpass


def _validate_network_name(place_name):
    if (
        not isinstance(place_name, str)
        or not place_name.strip()
        or place_name in {".", ".."}
        or os.path.basename(place_name) != place_name
        or "\\" in place_name
        or "\0" in place_name
        or any(char in place_name for char in '<>:"|?*')
        or place_name.endswith((" ", "."))
    ):
        raise ValueError("Network name must be a non-empty folder name without path separators")
    return place_name


def _safe_network_path(place_name, *parts):
    base_dir = os.path.abspath(os.getcwd())
    candidate = os.path.abspath(os.path.normpath(os.path.join(base_dir, place_name, *parts)))
    if os.path.commonpath([base_dir, candidate]) != base_dir:
        raise ValueError("Resolved network path escapes the allowed base directory")
    return candidate


class PlaceNotFoundError(ValueError):
    """An area query matched no OSM boundary; the message lists suggestions."""


OSM_ID_PATTERN = re.compile(r"[NWR]\d+")


def suggest_places(query, limit=5):
    """Loose Nominatim search for query: (osm id, type, name) of the top matches, any geometry."""
    response = requests.get(
        ox.settings.nominatim_url.rstrip("/") + "/search",
        params={"q": query, "format": "json", "limit": limit, "accept-language": "en"},
        headers={"User-Agent": ox.settings.http_user_agent},
        timeout=ox.settings.requests_timeout,
    )
    response.raise_for_status()
    return [
        (f"{r['osm_type'][0].upper()}{r['osm_id']}", f"{r['class']}/{r['type']}", r["display_name"])
        for r in response.json()
    ]


def geocode_areas(areas):
    """Boundaries of areas (place names or OSM ids like R2192363), one row per area, in order."""
    gdfs = []
    for area in areas:
        area = area.strip()
        try:
            gdf = ox.geocoder.geocode_to_gdf(area, by_osmid=bool(OSM_ID_PATTERN.fullmatch(area)))
            if not gdf.geom_type.isin(["Polygon", "MultiPolygon"]).all():
                # A point (e.g. a city's centre node) has no area to download streets from.
                raise TypeError(f"it is a {gdf.geom_type.iloc[0]}, not an area")
        except (InsufficientResponseError, TypeError) as error:
            try:
                suggestions = suggest_places(area)
            except requests.RequestException:
                suggestions = []
            lines = [f"No OSM boundary found for {area!r} ({error})."]
            if suggestions:
                lines.append(f"Did you mean one of these? Pass the id as an area, e.g. --area {suggestions[0][0]}:")
                lines += [f"  {osm_id:<12} {kind:<28} {name}" for osm_id, kind, name in suggestions]
            else:
                lines.append("No similar places found. Try the local-language name, or list the municipalities it covers as separate areas.")
            raise PlaceNotFoundError("\n".join(lines)) from error
        gdf["query"] = area
        gdfs.append(gdf)
    return pd.concat(gdfs, ignore_index=True)


def exclude_from_polygon(polygon, exclude_places):
    """Cut the areas of exclude_places (OSM place names) out of polygon, e.g. an island of a region."""
    if not exclude_places:
        return polygon
    excluded = ox.geocoder.geocode_to_gdf(list(exclude_places))["geometry"].unary_union
    remaining = polygon.difference(excluded)
    if remaining.is_empty:
        raise ValueError(f"exclude_places {list(exclude_places)} cover the whole network area")
    return remaining


def network_build_options(
    *,
    point=None,
    dist=None,
    get_fixed_lines=None,
    max_speed_factor=0.5,
    vehicle_speed_data="max",
    vehicle_speed=None,
    exclude_places=None,
    areas=None,
    walk_model="graph",
):
    """The options that shape a built network, normalised so two runs with the same options compare equal.

    Stored on the pickled network as ``build_options``; input_json compares it with a configuration
    that reuses the pickle, because a cached network is never rebuilt from the configuration.
    """
    from_point = point is not None
    return {
        "point": [float(value) for value in point] if from_point else None,
        "dist": float(dist) if from_point and dist is not None else None,
        "get_fixed_lines": get_fixed_lines,
        "max_speed_factor": float(max_speed_factor),
        "vehicle_speed_data": vehicle_speed_data,
        "vehicle_speed": float(vehicle_speed) if vehicle_speed_data == "set" and vehicle_speed is not None else None,
        "exclude_places": sorted(exclude_places) if exclude_places else None,
        "areas": sorted(areas) if areas else None,
        "walk_model": walk_model,
    }


def build_network(
    place_name,
    *,
    point=None,
    dist=None,
    get_fixed_lines=None,
    max_speed_factor=0.5,
    vehicle_speed_data="max",
    vehicle_speed=None,
    exclude_places=None,
    areas=None,
    walk_model="graph",
):
    """Download, build, and save a network without generating an instance.

    areas: place names or OSM ids whose union is the network area; defaults to [place_name].
    walk_model: "graph" downloads the OSM walk network; "formula" skips it (instances then need
    "walk_model": "formula" in their configuration).
    """
    place_name = _validate_network_name(place_name)
    graph_from_point = point is not None
    lon, lat = point if graph_from_point else (-1, -1)
    network = download_network_information(
        place_name=place_name,
        vehicle_speed_data=vehicle_speed_data,
        vehicle_speed=vehicle_speed,
        max_speed_factor=max_speed_factor,
        get_fixed_lines=get_fixed_lines,
        graph_from_point=graph_from_point,
        lon=lon,
        lat=lat,
        dist=dist if graph_from_point else -1,
        exclude_places=exclude_places,
        areas=areas,
        build_options=network_build_options(
            point=point,
            dist=dist,
            get_fixed_lines=get_fixed_lines,
            max_speed_factor=max_speed_factor,
            vehicle_speed_data=vehicle_speed_data,
            vehicle_speed=vehicle_speed,
            exclude_places=exclude_places,
            areas=areas,
            walk_model=walk_model,
        ),
        walk_model=walk_model,
    )

    if get_fixed_lines is not None:
        save_dir_fr = _safe_network_path(place_name, "fr_network")
        os.makedirs(save_dir_fr, exist_ok=True)
        output_fixed_route_network(
            output_file_name=_safe_network_path(place_name, "fr_network", place_name + ".frn"),
            network=network,
        )
    return network
       
def download_network_information(
    place_name,
    vehicle_speed_data="max", 
    vehicle_speed=None, 
    max_speed_factor=0.5, 
    get_fixed_lines=None,
    BBx=1000,
    BBy=1000,
    rows=10,
    columns=10,
    graph_from_point=False,
    lon=None,
    lat=None,
    dist=0,
    exclude_places=None,
    areas=None,
    build_options=None,
    walk_model="graph",
):

    place_name = _validate_network_name(place_name)
    # Checked before any download: "max" and "set" are the only speed sources. (Values for the
    # removed Uber Movement speed data used to reach an undefined function after the download.)
    if vehicle_speed_data not in ("max", "set"):
        raise ValueError('attribute vehicle_speed_data must be either "set" or "max"')
    if walk_model not in ("graph", "formula"):
        raise ValueError('walk_model must be "graph" or "formula"')
    if walk_model == "formula" and get_fixed_lines is not None:
        raise ValueError('fixed lines need the walk graph; use walk_model "graph"')
    warnings.filterwarnings(action="ignore")
    '''
    download and compute several information from "place_name"
    '''
    output_folder_base = place_name
    #directory of instance's saved information
    save_dir = os.getcwd()+'/'+output_folder_base
    if not os.path.isdir(save_dir):
        os.mkdir(save_dir)

    # Make OpenStreetMap downloads survive a refused or rate-limited Overpass
    # mirror; the public instances regularly reject shared-IP callers.
    configure_overpass()

    # Initialize logger
    logger = get_logger()
    if logger:
        logger.section(f"GENERATING NETWORK: {place_name}")
    else:
        print(f"\n{'='*60}\nGENERATING NETWORK: {place_name}\n{'='*60}")

    save_dir_json = os.path.join(save_dir, 'json_format')
    if not os.path.isdir(save_dir_json):
        os.mkdir(save_dir_json)

    save_dir_images = os.path.join(save_dir, 'images')
    if not os.path.isdir(save_dir_images):
        os.mkdir(save_dir_images)

    pickle_dir = os.path.join(save_dir, 'pickle')
    if not os.path.isdir(pickle_dir):
        os.mkdir(pickle_dir)

    graphml_dir = os.path.join(save_dir, 'graphml_format')
    if not os.path.isdir(graphml_dir):
        os.mkdir(graphml_dir)

    ttm_dir = os.path.join(save_dir, 'travel_time_matrix')
    if not os.path.isdir(ttm_dir):
        os.mkdir(ttm_dir)

    '''
    ‘drive’ – get drivable public streets (but not service roads)
    ‘drive_service’ – get drivable public streets, including service roads
    ‘walk’ – get all streets and paths that pedestrians can use (this network type ignores one-way directionality)
    ‘bike’ – get all streets and paths that cyclists can use
    ‘all’ – download all (non-private) OSM streets and paths
    ‘all_private’ – download all OSM streets and paths, including private-access ones
    '''


    if graph_from_point:

        center_point = (lat, lon)
        north, south, east, west = ox.utils_geo.bbox_from_point(center_point, dist)

        '''
        G = ox.graph_from_bbox(
            north,
            south,
            east,
            west,
            network_type='drive',
            retain_all=True
        )
        '''
        polygon = ox.utils_geo.bbox_to_poly(north, south, east, west)
    else:
        gdf_place = geocode_areas(areas or [place_name])
        # Record exactly which OSM boundaries were used, so the network can be rebuilt.
        with open(os.path.join(save_dir, 'areas.json'), 'w', encoding='utf-8') as file:
            json.dump([
                {"query": row["query"], "osm_id": f"{row['osm_type'][0].upper()}{row['osm_id']}", "name": row["display_name"]}
                for _, row in gdf_place.iterrows()
            ], file, indent=2, ensure_ascii=False)

        polygon = gdf_place["geometry"].unary_union

    polygon = exclude_from_polygon(polygon, exclude_places)

    
    # walk_model "formula": no walk network (the largest download); walking = great-circle x detour factor
    G_walk = None
    if walk_model == "graph":
        G_walk = ox.graph_from_polygon(
            polygon,
            network_type='walk',
            retain_all=True
        )

    G_drive = ox.graph_from_polygon(
        polygon,
        network_type='drive',
        retain_all=True
    )

    walk_nodes = lambda: len(G_walk.nodes()) if G_walk is not None else 'none (walk_model formula)'
    if logger:
        logger.subsection('Network Graphs')
        logger.info(f"Walk network: {walk_nodes()} nodes")
        logger.info(f"Drive network: {len(G_drive.nodes())} nodes")

    if G_walk is not None:
        G_walk = ox.truncate.largest_component(G_walk, strongly=True)
    G_drive = ox.truncate.largest_component(G_drive, strongly=True)

    if logger:
        logger.info(f"After SCC: Walk={walk_nodes()} nodes, Drive={len(G_drive.nodes())} nodes")
    else:
        print(f"Walk: {walk_nodes()} nodes, Drive: {len(G_drive.nodes())} nodes (after SCC)")
    
    if logger:
        logger.subsection('Bus Stations')
    bus_stations = get_bus_stations_matrix_csv(G_walk, G_drive, place_name, save_dir, output_folder_base, polygon)
    if logger:
        logger.success(f"Retrieved {len(bus_stations)} bus stations")
    else:
        print(f"Bus stations: {len(bus_stations)}")

    max_speed_mean_overall = 0
    counter_max_speeds = 0
    if vehicle_speed_data == "max":
        for (u,v,k) in G_drive.edges(data=True):    
            dict_edge = {}
            dict_edge = G_drive.get_edge_data(u, v)
            dict_edge = dict_edge[0]
            
            max_speed_mean_overall,  counter_max_speeds = _calc_mean_max_speed(dict_edge, max_speed_mean_overall, counter_max_speeds)

        max_speed_mean_overall = max_speed_mean_overall/counter_max_speeds

        #value to replace the missing max speed values
        #the mean of all input maximum speed values in the network
        replace_vehicle_speed = float(max_speed_mean_overall)

    #add attribute travel_time to edges
    for (u,v,k) in G_drive.edges(data=True): 

        if vehicle_speed_data == "max":
            dict_edge = {}
            dict_edge = G_drive.get_edge_data(u, v)
            dict_edge = dict_edge[0]
            max_speed = _get_max_speed_road(dict_edge)

            if not math.isnan(max_speed):   
                G_drive[u][v][0]['travel_time'] = int(math.ceil(G_drive[u][v][0]['length']/(max_speed * max_speed_factor)))
            else:
                #fill in missing speed with replace_vehicle_speed
                G_drive[u][v][0]['travel_time'] = int(math.ceil(G_drive[u][v][0]['length']/(replace_vehicle_speed * max_speed_factor)))
        
        elif vehicle_speed_data == "set":
            if not math.isnan(vehicle_speed):
                #print(G_drive[u][v][0]['length'])   
                #print(vehicle_speed)
                G_drive[u][v][0]['travel_time'] = int(math.ceil(G_drive[u][v][0]['length']/(vehicle_speed)))
            else:
                raise ValueError('please set attribute vehicle_speed')

        else: raise ValueError('attribute vehicle_speed_data must be either "set" or "max"')

    
    network = Network(place_name, G_drive, G_walk, polygon, bus_stations)
    network.vehicle_speed = vehicle_speed
    network.build_options = build_options

    
    del G_drive
    del G_walk
    gc.collect()

    if logger:
        logger.subsection('Zones, Schools, and Hospitals')
    
    zones = network.divide_network_grid(rows, columns, save_dir, output_folder_base)           
    if logger:
        logger.success(f"Created {len(zones)} zones")

    schools = retrieve_schools(network.G_walk, network.G_drive, place_name, save_dir, output_folder_base, network.polygon)
    schools = schools.reset_index(drop=True)
              
    if logger:
        logger.success(f"Retrieved {len(schools)} schools")
    
    hospitals = retrieve_hospitals(network.G_walk, network.G_drive, place_name, save_dir, output_folder_base, network.polygon)
    hospitals = hospitals.reset_index(drop=True)
    
    if logger:
        logger.success(f"Retrieved {len(hospitals)} hospitals")
    else:
        print(f"Zones: {len(zones)}, Schools: {len(schools)}, Hospitals: {len(hospitals)}")

    network.zones = zones
    network.schools = schools
    network.hospitals = hospitals
    
    print(dir())
    del zones 
    del schools
    del hospitals
    gc.collect() 
    
    plot_bus_stations(network, save_dir_images)
    
    #computes distance matrix for drivig and walking network
    shortest_path_walk = []
    shortest_path_drive = []
    shortest_dist_drive = []
    unreachable_nodes = []
    
    shortest_path_walk, shortest_path_drive, shortest_dist_drive, unreachable_nodes = _get_distance_matrix(network.G_walk, network.G_drive, network.bus_stations, save_dir, output_folder_base)


    #getting fixed lines    
    if get_fixed_lines is not None:
        if get_fixed_lines == 'osm':
            pt_fixed_lines = get_fixed_lines_osm(network.G_walk, network.G_drive, polygon, save_dir, output_folder_base)
        elif get_fixed_lines == 'deconet':
                
                folder_path_deconet = output_folder_base+'/'+'deconet'

                if not os.path.isdir(folder_path_deconet):
                    os.mkdir(folder_path_deconet)

                print('getting fixed lines DECONET')
                get_fixed_lines_deconet(network, folder_path_deconet, save_dir, output_folder_base, place_name)
                extra_stops = network.deconet_network_nodes['osmid_walk'].tolist()
                print('extra stops')
                extra_stops_fr = []
                [extra_stops_fr.append(int(x)) for x in extra_stops if str(x) != 'nan'] 
                print(extra_stops_fr)
                shortest_path_walk = _update_distance_matrix_walk(network.G_walk, extra_stops_fr, save_dir, output_folder_base)
                        
        else: raise ValueError('get_fixed_lines method argument must be either "osm" or "deconet"')


        num_removed = filter_bus_stations(network, shortest_path_drive, save_dir, output_folder_base)

        network.bus_stations = network.bus_stations.reset_index(drop=True)

        for lp in range(len(network.linepieces)):
            for s in range(len(network.linepieces[lp])): 
                network.linepieces[lp][s] -= num_removed

        for s in range(len(network.connecting_nodes)):
            network.connecting_nodes[s] -= num_removed

        for s in range(len(network.transfer_nodes)):
            network.transfer_nodes[s] -= num_removed

        for lp in range(len(network.direct_lines)):
            for s in range(len(network.direct_lines[lp])): 
                network.direct_lines[lp][s] -= num_removed

        for node in network.nodes_covered_fixed_lines:

            network.deconet_network_nodes.loc[int(node), 'bindex'] -= num_removed

        #testing if all remain as one
        count = 0
        for node in network.nodes_covered_fixed_lines:

            bn = network.deconet_network_nodes.loc[int(node), 'bindex']

            osm_w1 = network.deconet_network_nodes.loc[int(node), 'osmid_walk']
            osm_d1 = network.deconet_network_nodes.loc[int(node), 'osmid_drive']

            osm_w2 = network.bus_stations.loc[int(bn), 'osmid_walk']
            osm_d2 = network.bus_stations.loc[int(bn), 'osmid_drive']

            if int(network.bus_stations.loc[int(bn), 'type']) == 1:
                if ((osm_w1 == osm_w2) and (osm_d1 == osm_d2)):
                    count += 1

        print(len(network.nodes_covered_fixed_lines))

    else:
        pass 
        
        num_removed = filter_bus_stations(network, shortest_path_drive, save_dir, output_folder_base)

        network.bus_stations = network.bus_stations.reset_index(drop=True)
    
    #remove these comments
    
    network.bus_stations_ids = network.bus_stations.index.unique().tolist()
            
    network.num_stations = len(network.bus_stations)

    network.shortest_path_walk = shortest_path_walk
    network.shortest_path_drive = shortest_path_drive
    network.shortest_dist_drive = shortest_dist_drive

    # Points of interest are downloaded only when a configuration needs them
    # (method_pois or zone_probabilities); see input_json.
    build_zone_grid(network, place_name)
    if logger:
        logger.subsection('Zones Grid')
        logger.info(f"Grid zones: {len(network.zones)}")
        logger.info("POIs not downloaded: they are fetched automatically when a "
                    "configuration uses method_pois or zone_probabilities.")
        logger.success('Network generation complete!')
    else:
        print('Network successfully retrieved')

    network_class_file = pickle_dir+'/'+output_folder_base+'.network.class.pkl'
    
    output_network_class = open(network_class_file, 'wb')
    pickle.dump(network, output_network_class, pickle.HIGHEST_PROTOCOL)
    
    output_network_class.close()
    #caching.clear_cache()

    return network
