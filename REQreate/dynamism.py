import networkx as nx
import os
import osmnx as ox
import pandas as pd
import pickle

from pathlib import Path

import numpy as np


def _rho(sorted_ts, Te):
    """Degree of dynamism rho of a sorted list of time stamps over a horizon of length Te."""

    theta = Te/len(sorted_ts)

    DELTA = []
    for ts in range(len(sorted_ts)-1):
        DELTA.append(float(abs(sorted_ts[ts+1] - sorted_ts[ts])))

    SIGMA = []
    for k in range(len(DELTA)):

        if ((k == 0) and (DELTA[k] < theta)):

            SIGMA.append(theta - DELTA[k])

        else:

            if ((k > 0) and (DELTA[k] < theta)):

                SIGMA.append(theta - DELTA[k] + SIGMA[k-1]*((theta - DELTA[k])/theta))

            else:

                SIGMA.append(0)

    NEGSIGMA = []
    for k in range(len(DELTA)):

        if ((k > 0) and (DELTA[k] < theta)):

            NEGSIGMA.append(theta + SIGMA[k-1]*((theta - DELTA[k])/theta))

        else:

            NEGSIGMA.append(theta)

    rho = 1 - (sum(SIGMA)/sum(NEGSIGMA))

    return rho


def dynamism(inst1, ed, ld):
    """Degree of dynamism of the time stamps in inst1. The caller's list is left as it is."""

    Te = abs(ld - ed)

    return _rho(sorted(inst1), Te)


def dynamism2(inst1, ed, ld):

    time_stamp = 'time_stamp'
    Te = abs(ld - ed)

    sorted_ts = inst1.sort_values(time_stamp)[time_stamp].tolist()

    return _rho(sorted_ts, Te)


def fit_dynamism(num_requests, ed, ld, target, draw):
    """
    Time stamps in [ed, ld) whose degree of dynamism, in whole percent, lies in [target - 1, target].

    Returns (sorted list of whole-second stamps, reached level in whole percent). draw(size) gives
    `size` uniform stamps in [ed, ld).

    The stamps move along one path, with a parameter t from 0 to 2:
      t = 0      all stamps at ed (dynamism near 0, as with a target of 0)
      0 < t < 1  a uniform sample u pulled towards ed: ed + t*(u - ed)
      t = 1      the uniform sample u (dynamism around 45% for uniform draws)
      1 < t < 2  u blended with evenly spaced stamps
      t = 2      evenly spaced stamps (dynamism 100%)
    A bisection on t finds the target in at most 60 dynamism() calls of O(n log n) each, with
    no open-ended loop. The earlier search replaced one stamp at a time by a uniform draw until
    the level fell in the window. Uniform draws settle around 45%, so lower targets were never
    reached and the loop never ended.

    A level the path cannot reach (whole-second stamps cannot be spread evenly when there are
    more requests than seconds, for example) gives the closest stamps found. The caller checks
    the returned level.
    """
    n = int(num_requests)
    even = np.linspace(ed, ld, n, endpoint=False)
    if n < 2:
        # Dynamism needs at least one gap between stamps; one request is taken as on target.
        return [int(x) for x in even], target

    def inside(lvl):
        return target - 1 <= lvl <= target

    # Evenly spaced stamps need no draws, so a target of 100 uses no random numbers, as before.
    even_stamps = [int(x) for x in even]
    top = int(dynamism(even_stamps, ed, ld)*100)
    if inside(top) or target >= top:
        return even_stamps, top

    u = np.sort(np.asarray(draw(n), dtype=float))

    def stamps(t):
        s = ed + t*(u - ed) if t <= 1 else (2 - t)*u + (t - 1)*even
        return [int(x) for x in s]

    def level(t):
        return int(dynamism(stamps(t), ed, ld)*100)

    lo, hi = 0.0, 2.0
    bottom = level(lo)
    if inside(bottom) or target <= bottom:
        return stamps(lo), bottom

    best_t, best_lvl = hi, top
    for _ in range(60):
        mid = (lo + hi)/2
        lvl = level(mid)
        if abs(lvl - target) < abs(best_lvl - target):
            best_t, best_lvl = mid, lvl
        if inside(lvl):
            return stamps(mid), lvl
        if lvl > target:
            hi = mid
        else:
            lo = mid
    return stamps(best_t), best_lvl

'''
if __name__ == '__main__':

    place_name = "Rennes, France"
    save_dir = os.getcwd()+'/'+place_name
    pickle_dir = os.path.join(save_dir, 'pickle')
    network_class_file = pickle_dir+'/'+place_name+'.network.class.pkl'

    standard_filename = 'Rennes,France_DARP_500'
    param_class_file = pickle_dir+'/'+standard_filename+'.param.class.pkl'

    network_directory = os.getcwd()+'/'+place_name

    if Path(param_class_file).is_file():
        with open(param_class_file, 'rb') as param_class_file:
            param = pickle.load(param_class_file)

    csv_directory = network_directory+'/csv_format'
    directory = os.fsencode(csv_directory)
    for file_inst1 in os.listdir(directory):

        filename1 = os.fsdecode(file_inst1)

        if (filename1.endswith(".csv")):
        
            inst1 = pd.read_csv(csv_directory+'/'+filename1)

            inst1 = inst1.sort_values("time_stamp")

            sorted_ts = inst1['time_stamp'].tolist()
            sorted_ts = [i for i in sorted_ts if i != 0]
            #exclude time stamp 0

            DELTA = []
            for ts in range(len(sorted_ts)-1):
                DELTA.append(abs(sorted_ts[ts+1] - sorted_ts[ts]))

            number_reqs = len(inst1)
            Te = param.parameters['max_early_departure']['value'] - param.parameters['min_early_departure']['value']

            theta = int(Te/len(sorted_ts))

            SIGMA = []
            for k in range(len(DELTA)):

                if ((k == 0) and (DELTA[k] < theta)): 

                    SIGMA.append(theta - DELTA[k])

                else:

                    if ((k > 0) and (DELTA[k] < theta)): 

                         SIGMA.append(theta - DELTA[k] + SIGMA[k-1]*((theta - DELTA[k])/theta))

                    else:

                         SIGMA.append(0)

            lambdax = 0
            for sk in SIGMA:

                lambdax += sk

            NEGSIGMA = []
            for k in range(len(DELTA)):

                if ((k > 0) and (DELTA[k] < theta)): 

                    NEGSIGMA.append(theta + SIGMA[k-1]*((theta - DELTA[k])/theta))

                else:

                    NEGSIGMA.append(theta)

            eta = 0
            for nsk in NEGSIGMA:

                eta += nsk

            rho = 1 - (sum(SIGMA)/sum(NEGSIGMA)) 

            print(rho)
'''


            

                

                


