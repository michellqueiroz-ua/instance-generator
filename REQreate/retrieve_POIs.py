import matplotlib.pyplot as plt
from multiprocessing import cpu_count
import os
import osmnx as ox
from .overpass_config import configure_overpass
from .nearest import centroid_coordinates, nearest_nodes
from .map_attribution import save_attributed_graph
import pandas as pd
import networkx as nx
import numpy as np
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    class DummyRay:
        @staticmethod
        def remote(func):
            class RemoteWrapper:
                def remote(*args, **kwargs):
                    return func(*args, **kwargs)
            return RemoteWrapper
        @staticmethod
        def shutdown():
            pass
        @staticmethod
        def init(*args, **kwargs):
            pass
        @staticmethod
        def put(obj):
            return obj
        @staticmethod
        def get(objs):
            return objs
    ray = DummyRay()
import warnings
import gc
from shapely.geometry import Point
from shapely import STRtree, points


def divide_chunks(l, n):
      
    # looping till length l
    for i in range(0, len(l), n): 
        yield l[i:i + n]

def get_POIs_matrix_csv(G_drive, place_name, save_dir, output_folder_base):

    warnings.filterwarnings(action="ignore")
    '''
    retrieve the pois from the location
    '''

    save_dir_csv = os.path.join(save_dir, 'csv')

    if not os.path.isdir(save_dir_csv):
        os.mkdir(save_dir_csv)

    pois = pd.DataFrame()
    path_pois = os.path.join(save_dir_csv, output_folder_base+'.pois.csv')

    if os.path.isfile(path_pois):
        print('is file POIs')
        pois = pd.read_csv(path_pois)
        
    else:
        print('creating file POIs')

        #retrieve pois
        tags_amenity = {
            'amenity':['bar','cafe','restaurant','pub','fast_food','college','driving_school','kindergarten','language_school','library','toy_library','school','university','bicycle_rental','baby_hatch','clinic','dentist','doctors','hospital','nursing_home','social_facility','veterinary','arts_centre','brothel','casino','cinema','community_centre','conference_centre','events_venue','gambling','love_hotel','night_club','planetarium','social_centre','stripclub','swingerclub','theatre','courthouse','embassy','police','ranger_station','townhall','internet_cafe','marketplace'],
            }

        tags_building = {
            'building':['apartments','detached','dormitory','hotel','house','residential','semidetached_house','commercial','industrial','office','retail','supermarket','warehouse','cathedral','chapel','church','monastery','mosque','government','train_station','stadium'],
            'historic':'castle',
            }

        tags_leisure = {
            'leisure':['fitness_centre','park','sports_centre','swimming_pool','stadium'],
            'man_made':['obelisk','observatory'],
        }

        tags_office = {
            'office':['accountant','advertising_agency','architect','charity','company','consulting','courier','coworking','educational_institution','employment_agency','engineer','estate_agent','financial','financial_advisor','forestry','foundation','government','graphic_design','insurance','it','lawyer','logistics','moving_company','newspaper','ngo','political_party','property_management','research','tax_advisor','telecommunication','visa','water_utility'],
        }

        tags_shop1 = {
            'shop':['alcohol','bakery','beverages','brewing_supplies','butcher','cheese','chocolate','coffee','confectionery','convenience','deli','dairy','farm','frozen_food','greengrocer','health_food','ice_cream','pasta','pastry','spices','tea','department_store','general','kiosk','mall','supermarket','baby_goods','bag','boutique','clothes','fabric'],
        }

        tags_shop2 = {
            'shop':['fashion_accessories','jewelry','leather','sewing','shoes','tailor','watches','wool','charity','second_hand','variety_store','beauty','chemist','cosmetics','erotic','hairdresser','hairdresser_supply','hearing_aids','herbalist','massage','medical_supply','nutrition_supplements','optician','perfumery','tattoo','agrarian','appliance','bathroom_furnishing','doityourself','electrical','energy','fireplace','florist'],
        }

        tags_shop3 = {
            'shop':['garden_centre','garden_furniture','gas','glaziery','groundskeeping','hardware','houseware','locksmith','paint','security','trade','antiques','bed','candles','carpet','curtain','doors','flooring','furniture','household_linen','interior_decoration','kitchen','lighting','tiles','window_blind','computer','electronics','hifi','mobile_phone','radiotechnics','vacuum_cleaner','atv','bicycle','boat','car','car_repair'],
        }

        tags_shop4 = {
            'shop':['car_parts','caravan','fuel','fishing','golf','hunting','jetski','military_surplus','motorcycle','outdoor','scuba_diving','ski','snowmobile','sports','swimming_pool','trailer','tyres','art','collector','craft','frame'],
        }

        tags_shop5 = {
            'shop':['games','model','music','musical_instrument','photo','camera','trophy','video','video_games','anime','books','gift','lottery','newsagent','stationery','ticket','bookmaker','cannabis','copyshop','dry_cleaning','e-cigarette','funeral_directors','laundry','money_lender','party','pawnbroker','pet','pet_grooming','pest_control','pyrotechnics','religion','storage_rental','tobacco','toys','travel_agency','weapons','outpost'],
        }

        tags_tourism = { 
            'tourism':['aquarium','artwork','attraction','gallery','hostel','motel','museum','theme_park','zoo'],
        }
        
        # These ten queries run back to back, which is what trips Overpass
        # rate limiting; configure_overpass sets the timeout under the name
        # osmnx actually reads and enables the rate limiter.
        configure_overpass(timeout=1800)

        pois_shop1 = ox.features_from_place(place_name, tags=tags_shop1)
        print(len(pois_shop1))
        pois_shop2 = ox.features_from_place(place_name, tags=tags_shop2)
        print(len(pois_shop2))
        pois_shop3 = ox.features_from_place(place_name, tags=tags_shop3)
        print(len(pois_shop3))
        pois_shop4 = ox.features_from_place(place_name, tags=tags_shop4)
        print(len(pois_shop4))
        pois_shop5 = ox.features_from_place(place_name, tags=tags_shop5)
        print(len(pois_shop5))

        pois_amenity = ox.features_from_place(place_name, tags=tags_amenity)
        print(len(pois_amenity))
        pois_building = ox.features_from_place(place_name, tags=tags_building)
        print(len(pois_building))
        pois_leisure = ox.features_from_place(place_name, tags=tags_leisure)
        print(len(pois_leisure))
        pois_office = ox.features_from_place(place_name, tags=tags_office)
        print(len(pois_office))
        
        pois_tourism = ox.features_from_place(place_name, tags=tags_tourism)
        print(len(pois_tourism))

        #sum_pois = len(pois_amenity) + len(pois_building) + len(pois_leisure) + len(pois_office) + len(pois_shop1) + len(pois_tourism)
        #print('number pois: ', sum_pois)

        # One batched nearest-node lookup per category (same order as before).
        for category in (pois_amenity, pois_building, pois_leisure, pois_office,
                         pois_shop1, pois_shop2, pois_shop3, pois_shop4, pois_shop5,
                         pois_tourism):
            lats, lons = centroid_coordinates(category)
            nodes_drive = nearest_nodes(G_drive, lats, lons)
            xt = pd.DataFrame({'osmid_drive': nodes_drive, 'lat': lats, 'lon': lons})
            pois = pd.concat([pois, xt], ignore_index=True)

        pois = pd.DataFrame(pois)

        pois.to_csv(path_pois)
        
    return pois

def plot_pois(network, save_dir_images):

    '''
    create figures with the POIs present in the location
    '''

    pois_folder = os.path.join(save_dir_images, 'pois')

    if not os.path.isdir(pois_folder):
        os.mkdir(pois_folder)

    pois_nodes = []
    for index, poi in network.pois.iterrows():
        pois_nodes.append(poi['osmid_walk'])

    nc = ['#FF0000' if (node in pois_nodes) else '#000000' for node in network.G_walk.nodes()]
    ns = [20 if (node in pois_nodes) else 12 for node in network.G_walk.nodes()]
    save_attributed_graph(
        network.G_walk,
        pois_folder+'/pois_walk.png',
        node_size=ns,
        figsize=(8, 8),
        bgcolor="#ffffff",
        node_color=nc,
        node_zorder=2,
        edge_color="#999999",
        edge_alpha=None,
        dpi=1440,
    )

    pois_nodes = []
    for index, poi in network.bus_stations.iterrows():
        pois_nodes.append(poi['osmid_drive'])

    nc = ['#FF0000' if (node in pois_nodes) else '#000000' for node in network.G_drive.nodes()]
    ns = [20 if (node in pois_nodes) else 20 for node in network.G_drive.nodes()]
    save_attributed_graph(
        network.G_drive,
        pois_folder+'/pois_drive.png',
        node_size=ns,
        figsize=(8, 8),
        bgcolor="#ffffff",
        node_color=nc,
        node_zorder=2,
        edge_color="#999999",
        edge_alpha=None,
        dpi=1440,
    )

def attribute_density_zones(network, pois):

    # Each POI counts once, for the first zone (in table order) whose polygon contains
    # it. One spatial-index query replaces the loop over every (POI, zone) pair.
    number_pois = np.zeros(len(network.zones), dtype=np.int64)
    if len(network.zones) > 0 and len(pois) > 0:
        tree = STRtree(list(network.zones['polygon']))
        poi_points = points(pois['lon'].to_numpy(dtype=float), pois['lat'].to_numpy(dtype=float))
        poi_positions, zone_positions = tree.query(poi_points, predicate='within')
        first_zone = np.full(len(pois), len(network.zones))
        np.minimum.at(first_zone, poi_positions, zone_positions)
        first_zone = first_zone[first_zone < len(network.zones)]
        number_pois = np.bincount(first_zone, minlength=len(network.zones))
    network.zones['number_pois'] = number_pois

    total_sum = network.zones['number_pois'].sum()
    print('total_sum: ', total_sum)

    network.zones['density_pois'] = (network.zones['number_pois']/total_sum)*100
    print(network.zones['density_pois'].head())
    #print(network.zones['density_pois'].sum())

def zone_rank_matrix(distances, number_pois):
    """rank[u, v] = POIs in zones w (w != u, v) closer to u than v is.

    ``distances[u, w]`` is the drive distance between zone centers; NaN
    (unreachable) never counts as closer, as in the original loop.
    """
    distances = np.asarray(distances, dtype=float)
    number_pois = np.asarray(number_pois)
    n = len(number_pois)
    ranks = np.zeros((n, n), dtype=number_pois.dtype)
    for u in range(n):
        pois = number_pois.copy()
        pois[u] = 0
        # closer[v, w]: w is strictly closer to u than v is (w == v is never closer)
        closer = distances[u][np.newaxis, :] < distances[u][:, np.newaxis]
        ranks[u] = closer @ pois
    return ranks


def zone_probability_matrix(ranks, alpha):
    """P[u, v] = rank[u, v]^-alpha / sum_w rank[w, v]^-alpha, zero ranks and u == v give 0."""
    ranks = np.asarray(ranks, dtype=float)
    weights = np.zeros_like(ranks)
    nonzero = ranks != 0
    weights[nonzero] = ranks[nonzero] ** (-alpha)
    column_sums = weights.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        probabilities = np.where(column_sums > 0, weights / column_sums, 0.0)
    np.fill_diagonal(probabilities, 0.0)
    return probabilities


def calc_rank_between_zones(network):

    print('Finding zone centers...')
    centers = ox.nearest_nodes(
        network.G_drive,
        network.zones['center_x'].to_numpy(),
        network.zones['center_y'].to_numpy(),
    )
    network.zones['center_osmid'] = [int(c) for c in centers]

    print('Calculating zone ranks...')
    centers = network.zones['center_osmid'].tolist()
    distances = np.full((len(centers), len(centers)), np.nan)
    for i, cu in enumerate(centers):
        for j, cv in enumerate(centers):
            value = network.shortest_dist_drive.loc[int(cu), str(int(cv))]
            if str(value) != 'nan':
                distances[i, j] = float(value)

    ranks = zone_rank_matrix(distances, network.zones['number_pois'].to_numpy())
    zone_ranks = pd.DataFrame(ranks, index=network.zones.index, columns=network.zones.index)
    zone_ranks.index.name = 'zone_id'

    return zone_ranks

def calc_probability_travel_between_zones(network, zone_ranks, alpha):

    probabilities = zone_probability_matrix(zone_ranks.to_numpy(), alpha)
    zone_probabilities = pd.DataFrame(probabilities, index=zone_ranks.index, columns=zone_ranks.columns)
    zone_probabilities.index.name = 'zone_id'

    return zone_probabilities
 
@ray.remote
def get_zone(zones, pt):   

    for idx, zone in zones.iterrows():

        zone_polygon = zone['polygon']
    
        if zone_polygon.contains(pt): 

            return idx

    return np.nan

def rank_of_displacements(network, zone_ranks, df):


    df['zone_origin'] = np.nan
    df['zone_destination'] = np.nan

    x, chunksize = 1, 100000
    for dfc in np.array_split(df, 100):

        ray.shutdown()
        ray.init(num_cpus=cpu_count())
        zones_id = ray.put(network.zones)
        zone_origins = ray.get([get_zone.remote(zones_id, Point(trip['Pickup_Centroid_Longitude'], trip['Pickup_Centroid_Latitude'])) for idx2, trip in dfc.iterrows()]) 

        del zones_id
        gc.collect()

        j = 0
        for idx2, trip in dfc.iterrows():
    
            df.loc[idx2, 'zone_origin'] = zone_origins[j]
            j += 1

        del zone_origins
        gc.collect()

    x, chunksize = 1, 100000
    for dfc in np.array_split(df, 100):

        ray.shutdown()
        ray.init(num_cpus=cpu_count())
        zones_id = ray.put(network.zones)
        zone_destinations = ray.get([get_zone.remote(zones_id, Point(trip['Dropoff_Centroid_Longitude'], trip['Dropoff_Centroid_Latitude'])) for idx2, trip in dfc.iterrows()]) 
        
        del zones_id
        gc.collect()

        j = 0
        for idx2, trip in dfc.iterrows():
    
            df.loc[idx2, 'zone_destination'] = zone_destinations[j]
            j += 1

        del zone_destinations
        gc.collect()

    #print(zone_origins)
    
    print(df['zone_origin'].head()) 
    print(df['zone_destination'].head()) 

    df.dropna(subset=['zone_origin'], inplace=True)
    df.dropna(subset=['zone_destination'], inplace=True)

    df['rank_trip'] = np.nan
    for idx, trip in df.iterrows():

        idu = int(trip['zone_origin'])
        idv = int(trip['zone_destination'])
        #print(zone_ranks.loc[idu, idv])
        df.loc[idx, 'rank_trip'] = float(zone_ranks.loc[idu, idv])

    print(df['rank_trip'].head())
    df.dropna(subset=['rank_trip'], inplace=True)

    gc.collect()
    ray.shutdown()

    return df
