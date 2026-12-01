"""Latest arrival that a request can actually meet, set at generation time.

latest_arrival is drawn from the direct (door to door) travel time, but the solver rides between stations:
from one of stops_orgn to one of stops_dest. When the fastest of those station pairs is slower than the drawn
window, no vehicle can serve the request. The generator then widens that request's window here, before the
json (and the csv made from it) is written, so the instance files never need a later edit.

The test and the new value are the ones of isa_set/fix_unservable.py (the post-generation script this replaces),
without walking:

    best = minimum station travel time (whole seconds) over stops_orgn x stops_dest
    unservable  if  earliest_departure + max(1, best) > latest_arrival
    new latest_arrival = earliest_departure + best + margin_s          (margin_s = 300 s in the ISA set)

Requests that pass the test are returned unchanged. A request without stops, without a reachable station pair,
or with earliest_departure > latest_departure is left as it is (the window cannot repair it).
"""

import os

import numpy as np

from .invariants import assert_instance_invariants, validate_request_invariants

DEFAULT_MARGIN_S = 300


def matrix_station_time(matrix):
    """best(stops_orgn, stops_dest) from a station-to-station matrix (rows and columns in bus_stations order).

    Returns None when a stop is not a row of the matrix (as fix_unservable.py does) or when no pair is reachable
    (negative entries are unreachable pairs; isa_set/station_matrix.py never writes any).
    """
    matrix = np.asarray(matrix) if not hasattr(matrix, 'shape') else matrix
    n = matrix.shape[0]

    def best(so, sd):
        if not so or not sd or min(so) < 0 or min(sd) < 0 or max(so) >= n or max(sd) >= n:
            return None
        block = np.asarray(matrix[np.ix_(so, sd)], dtype=np.int64)
        block = block[block >= 0]
        return int(block.min()) if block.size else None

    return best


def station_time_source(network, ttm_dir):
    """(best(stops_orgn, stops_dest) in whole seconds, description of the source) for a network.

    Uses the precomputed station matrix <ttm_dir>/station_travel_time_matrix.npy (isa_set/station_matrix.py writes
    it) when it matches the stations; otherwise the generator's own drive shortest paths
    (network.return_estimated_travel_time_bus), which give the same whole-second values but cost one search per
    origin station.
    """
    stations = network.bus_stations
    path = os.path.join(ttm_dir, 'station_travel_time_matrix.npy')
    if os.path.isfile(path):
        matrix = np.load(path, mmap_mode='r')
        n = len(stations)
        if matrix.shape == (n, n) and list(stations.index) == list(range(n)):
            return matrix_station_time(matrix), path

    def best(stops_orgn, stops_dest):
        _, fastest = network.return_estimated_travel_time_bus(stops_orgn, stops_dest)
        return fastest if 0 <= fastest < 1000000000 else None

    return best, 'shortest paths of the drive graph'


def widen_unservable_latest_arrival(requests, station_time, margin_s=DEFAULT_MARGIN_S):
    """Widen latest_arrival of the requests that no station pair can serve, in place.

    requests      iterable of request dicts (the generator's attributes per request)
    station_time  function (stops_orgn, stops_dest) -> best station travel time in whole seconds, or None
    Returns a list of dicts {reqid, old, new, best, earliest_departure}, one per changed request.
    """
    changes = []
    for request in requests:
        try:
            stops_orgn = [int(s) for s in request['stops_orgn']]
            stops_dest = [int(s) for s in request['stops_dest']]
            ed = int(request['earliest_departure'])
            ld = int(request['latest_departure'])
            la = int(request['latest_arrival'])
        except (KeyError, TypeError, ValueError):
            continue
        if not stops_orgn or not stops_dest or ed > ld:
            continue
        best = station_time(stops_orgn, stops_dest)
        if best is None:
            continue
        best = int(best)
        if ed + max(1, best) > la:
            new = ed + best + int(margin_s)
            request['latest_arrival'] = new
            changes.append({'reqid': request.get('reqid'), 'old': la, 'new': new, 'best': best,
                            'earliest_departure': ed})
    return changes
