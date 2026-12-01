import math
import osmnx as ox
import networkx as nx
import numpy as np
import random
from shapely.geometry import Point

class RequestDistributionTime:

    def __init__(self, x, y, num_requests, pdf, seed=None, rng=None):
        
        self.pdf = pdf

        if self.pdf == "normal":
            self.mean = x
            self.std = y

        if self.pdf == "uniform":
            self.min_time = x
            self.max_time = y
        
        self.num_requests = num_requests
        self.seed = seed
        self.rng = rng if rng is not None else (np.random.default_rng(seed) if seed is not None else None)
        
        self.demand = []

    def sample_times(self, rng=None):

        #sample time stamp according to normal or uniform distributions
        active_rng = rng if rng is not None else self.rng

        if self.pdf == "normal":
            if active_rng is not None:
                self.demand = active_rng.normal(self.mean, self.std, self.num_requests)
            else:
                self.demand = np.random.normal(self.mean, self.std, self.num_requests)

        if self.pdf == "uniform":
            if active_rng is not None:
                self.demand = active_rng.uniform(self.min_time, self.max_time, self.num_requests)
            else:
                self.demand = np.random.uniform(self.min_time, self.max_time, self.num_requests)