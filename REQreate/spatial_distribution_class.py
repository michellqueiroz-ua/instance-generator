import math
import numpy as np
import random

class SpatialDistribution:

    def __init__(self, num_origins, num_destinations, prob, origin_zones=None, destination_zones=None, is_random_origin_zones=False, is_random_destination_zones=False, seed=None, rng=None):
        
        self.num_origins = int(num_origins)

        self.num_destinations = int(num_destinations)
        
        self.origin_zones = [] if origin_zones is None else origin_zones
        
        self.destination_zones = [] if destination_zones is None else destination_zones

        self.is_random_origin_zones = is_random_origin_zones

        self.is_random_destination_zones = is_random_destination_zones

        self.prob = prob
        self.seed = seed
        self.rng = rng if rng is not None else (np.random.default_rng(seed) if seed is not None else None)
        

    def set_number_origins(self, num_origins):

        self.num_origins = int(num_origins)

    def set_number_destinations(self, num_destinations):

        self.num_destinations = int(num_destinations)

    '''
    def add_origin_zone(self, zone_id):

        self.is_random_origin_zones = False
        self.origin_zones.append(int(zone_id))

    def add_destination_zone(self, zone_id):

        self.is_random_destination_zones = False
        self.destination_zones.append(int(zone_id))
    '''

    def randomly_sample_origin_zones(self, num_zones, rng=None):

        self.origin_zones = []
        active_rng = rng if rng is not None else self.rng

        if self.num_origins != -1:
            if active_rng is not None:
                self.origin_zones = active_rng.integers(0, num_zones, self.num_origins)
            else:
                self.origin_zones = np.random.randint(0, num_zones, self.num_origins)

    def randomly_sample_destination_zones(self, num_zones, rng=None):

        self.destination_zones = []
        active_rng = rng if rng is not None else self.rng

        if self.num_destinations != -1:
            if active_rng is not None:
                self.destination_zones = active_rng.integers(0, num_zones, self.num_destinations)
            else:
                self.destination_zones = np.random.randint(0, num_zones, self.num_destinations)
