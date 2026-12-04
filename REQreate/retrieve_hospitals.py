import matplotlib.pyplot as plt
import os
import osmnx as ox
import pandas as pd
from shapely.geometry import Polygon
from osmnx.distance import great_circle
from .nearest import centroid_coordinates, nearest_edge_endpoints
from .osm_features import features_in_area



def hospital_lookups(hospitals, names):
    """(name, row index) for each hospital asked for; no names means every hospital, by index,
    because many OSM hospitals have no name (NaN) and a lookup by name would fail."""
    if not names:
        return list(zip(hospitals['hospital_name'], hospitals.index))
    lookups = []
    for h in names:
        idxs = hospitals.index[hospitals['hospital_name'] == h].tolist()
        if not idxs:
            raise ValueError('no hospital named after '+str(h))
        lookups.append((h, idxs[0]))
    return lookups


def retrieve_hospitals(G_walk, G_drive, place_name, save_dir, output_folder_base, polygon=None):
    '''
    Retrieve information of hospitals from OpenStreetMap.
    Includes hospitals, clinics, and other healthcare facilities.
    '''
    hospitals = []
    
    save_dir_csv = os.path.join(save_dir, 'csv')
    if not os.path.isdir(save_dir_csv):
        os.mkdir(save_dir_csv)

    save_dir_images = os.path.join(save_dir, 'images')
    hospitals_folder = os.path.join(save_dir_images, 'hospitals')
    
    if not os.path.isdir(hospitals_folder):
        os.mkdir(hospitals_folder)

    path_hospitals_csv_file = os.path.join(save_dir_csv, output_folder_base+'.hospitals.csv')

    if os.path.isfile(path_hospitals_csv_file):
        print('Hospital data already exists, loading from file')
        hospitals = pd.read_csv(path_hospitals_csv_file)
    else:
        print('Retrieving hospital data from OpenStreetMap')

        # Tags for healthcare facilities
        tags = {
            'amenity': ['hospital', 'clinic', 'doctors'],
        }
        
        try:
            poi_hospitals = features_in_area(place_name, tags, polygon)
            print(f'Found {len(poi_hospitals)} healthcare facilities')
            
            if len(poi_hospitals) > 0:
                # Nearest nodes in walk and drive networks, one batched lookup per graph
                lats, lons = centroid_coordinates(poi_hospitals)
                nodes_walk = nearest_edge_endpoints(G_walk, lats, lons)
                nodes_drive = nearest_edge_endpoints(G_drive, lats, lons)

                for (index, poi), hospital_node_walk, hospital_node_drive, lat, lon in zip(
                        poi_hospitals.iterrows(), nodes_walk, nodes_drive, lats, lons):
                    # Get name, use amenity type as fallback
                    hospital_name = poi.get('name', f"{poi.get('amenity', 'hospital')}_{index}")
                    
                    d = {
                        'hospital_name': hospital_name,
                        'amenity_type': poi.get('amenity', 'hospital'),
                        'osmid_walk': hospital_node_walk,
                        'osmid_drive': hospital_node_drive,
                        'lat': lat,
                        'lon': lon,
                    }

                    hospitals.append(d)
                        
                hospitals = pd.DataFrame(hospitals)
                hospitals.to_csv(path_hospitals_csv_file, index=False)
                print(f'Saved {len(hospitals)} hospitals to {path_hospitals_csv_file}')
        
        except Exception as e:
            print(f'Error retrieving hospitals: {e}')
            hospitals = pd.DataFrame(columns=['hospital_name', 'amenity_type', 'osmid_walk', 'osmid_drive', 'lat', 'lon'])
    
    return hospitals
