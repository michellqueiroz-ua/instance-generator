import networkx as nx
import os
import osmnx as ox
import pandas as pd
import pickle

from pathlib import Path

import bisect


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


class DynamismTracker:
    """
    Degree of dynamism of a sorted list of time stamps that changes one stamp at a time.

    Gives the same value as dynamism() bit for bit. replace(i, value) swaps the i-th smallest
    stamp for value and only recomputes the gaps next to the removed and the inserted stamp,
    then follows the SIGMA recurrence forward until it meets the stored values again, which
    happens at the latest at the next gap of at least theta, where SIGMA resets to 0. A full
    dynamism() call costs O(n) Python steps, which made the dynamism sweep in
    passenger_requests.py O(n^2) per pass.
    """

    def __init__(self, time_stamps, ed, ld):
        self.ts = sorted(time_stamps)
        self.Te = abs(ld - ed)
        self.theta = self.Te/len(self.ts)
        n = len(self.ts)
        self.DELTA = [float(abs(self.ts[k+1] - self.ts[k])) for k in range(n-1)]
        self.SIGMA = [float('nan')]*(n-1)
        self.NEGSIGMA = [float('nan')]*(n-1)
        if n > 1:
            self._sweep(0, set())

    def rho(self):
        return 1 - (sum(self.SIGMA)/sum(self.NEGSIGMA))

    def _gap(self, k):
        return float(abs(self.ts[k+1] - self.ts[k]))

    def _sweep(self, start, dirty):
        # Same recurrence as _rho. Stops once a value it computes, past the start and past
        # any changed gap, equals the stored one: everything after it is then unchanged.
        theta = self.theta
        DELTA, SIGMA, NEGSIGMA = self.DELTA, self.SIGMA, self.NEGSIGMA
        for k in range(start, len(DELTA)):
            d = DELTA[k]
            if k == 0:
                s = theta - d if d < theta else 0
                ns = theta
            elif d < theta:
                prev = SIGMA[k-1]
                s = theta - d + prev*((theta - d)/theta)
                ns = theta + prev*((theta - d)/theta)
            else:
                s = 0
                ns = theta
            if k != start and k not in dirty and s == SIGMA[k] and ns == NEGSIGMA[k] and type(s) is type(SIGMA[k]):
                return k
            SIGMA[k] = s
            NEGSIGMA[k] = ns
        return len(DELTA)

    def replace(self, i, value):
        """Replace the i-th smallest time stamp by value."""
        ts, DELTA, SIGMA, NEGSIGMA = self.ts, self.DELTA, self.SIGMA, self.NEGSIGMA
        n = len(ts)
        if n == 1:
            ts[0] = value
            return
        nan = float('nan')
        dirty = set()

        # remove ts[i]
        ts.pop(i)
        if i == 0:
            del DELTA[0], SIGMA[0], NEGSIGMA[0]
            dirty.add(0)
        elif i == n-1:
            del DELTA[-1], SIGMA[-1], NEGSIGMA[-1]
        else:
            del DELTA[i], SIGMA[i], NEGSIGMA[i]
            DELTA[i-1] = self._gap(i-1)
            dirty.add(i-1)

        # insert value, after equal stamps, as a stable sort of the edited list would
        j = bisect.bisect_right(ts, value)
        ts.insert(j, value)
        if n == 2:
            DELTA.insert(0, self._gap(0))
            SIGMA.insert(0, nan)
            NEGSIGMA.insert(0, nan)
            self._sweep(0, set())
            return
        dirty = {d+1 if d >= j else d for d in dirty}
        if j == 0:
            DELTA.insert(0, self._gap(0))
            SIGMA.insert(0, nan)
            NEGSIGMA.insert(0, nan)
            dirty.update((0, 1))
        elif j == n-1:
            DELTA.append(self._gap(j-1))
            SIGMA.append(nan)
            NEGSIGMA.append(nan)
            dirty.add(j-1)
        else:
            DELTA[j-1] = self._gap(j-1)
            DELTA.insert(j, self._gap(j))
            SIGMA.insert(j, nan)
            NEGSIGMA.insert(j, nan)
            dirty.update((j-1, j))

        reached = -1
        for d in sorted(dirty):
            if d >= len(DELTA) or d < reached:
                continue
            reached = self._sweep(d, dirty)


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


            

                

                


