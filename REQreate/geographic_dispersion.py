import heapq
import os

import numpy as np
import pandas as pd


# Requests whose times lie within this many seconds of each other count as simultaneous.
TIME_GAP = 600
# Number of nearest locations averaged per request end.
N_NEIG = 5


def _window(sorted_values, order, centre, gap):
    """Row positions whose value (sorted_values, sorted by order) lies in [centre-gap, centre+gap]."""
    if centre != centre:
        # NaN: no row compares as inside the window (searchsorted would return the NaN tail).
        return order[:0]
    lo = np.searchsorted(sorted_values, centre - gap, side='left')
    hi = np.searchsorted(sorted_values, centre + gap, side='right')
    return order[lo:hi]


def _sorted_by(values):
    order = np.argsort(values, kind='stable')
    return values[order], order


def _mean_of_smallest(values):
    """Mean of the N_NEIG smallest values, summed in increasing order (0 when there are none)."""
    smallest = heapq.nsmallest(N_NEIG, values)
    avg = 0
    for v in smallest:
        avg += v
    if len(smallest) > 0:
        avg = avg/len(smallest)
    return avg


def _parse_stops(cell):
    return cell.strip('][').split(', ')


def geographic_dispersion(inst, problem, filename1):
    """
    Geographic dispersion gd = mu + omega of an instance csv (Queiroz, Lucas & Sorensen 2024,
    section 5.4).

    The requests that are simultaneous with a request (time stamps within TIME_GAP) are found
    with a binary search on the sorted earliest departures / latest arrivals instead of a scan
    over all pairs of rows, and each travel time is looked up once. The result is the same as
    the earlier all-pairs version.
    """

    network_directory = os.getcwd()+'/'+inst.network.place_name
    csv_directory = network_directory+'/csv_format'

    inst1 = pd.read_csv(csv_directory+'/'+filename1)
    n = len(inst1)
    time_gap = TIME_GAP

    if problem == 'ODBRP':

        earliest_departure = 'earliest_departure'
        latest_arrival = 'latest_arrival'
        stops_orgn = 'stops_orgn'
        stops_dest = 'stops_dest'

        bus_stations = inst.network.bus_stations
        tt_cache = {}

        def travel_time(so, sd):
            key = (so, sd)
            tt = tt_cache.get(key)
            if tt is None:
                stopo = int(bus_stations.loc[so, 'osmid_drive'])
                stopd = int(bus_stations.loc[sd, 'osmid_drive'])
                tt = round(inst.network._return_estimated_travel_time_drive(int(stopo), int(stopd)), 1)
                tt_cache[key] = tt
            return tt

        orgn_str = [_parse_stops(c) for c in inst1[stops_orgn]]
        dest_str = [_parse_stops(c) for c in inst1[stops_dest]]
        orgn_int = [[int(i) for i in stps] for stps in orgn_str]
        dest_int = [[int(i) for i in stps] for stps in dest_str]

        #mu: mean travel time between the stations of the origin and of the destination
        ovrsumm = 0
        for orgn, dest in zip(orgn_int, dest_int):
            summ = 0
            count = 0
            for so in orgn:
                for sd in dest:
                    if so != sd:
                        summ += travel_time(so, sd)
                        count += 1
            ovrsumm += round(summ/count,1)

        muodbrp = round(ovrsumm/n,1)

        #omega: mean travel time to the 5 nearest stations of simultaneous requests
        ed = inst1[earliest_departure].to_numpy()
        la = inst1[latest_arrival].to_numpy()
        ed_sorted, ed_order = _sorted_by(ed)
        la_sorted, la_order = _sorted_by(la)

        sumnn = 0
        for i1 in range(n):
            ltro = set()
            ltrd = set()
            for i2 in _window(ed_sorted, ed_order, ed[i1], time_gap):
                if i2 != i1:
                    ltro.update(orgn_int[i2])
            for i2 in _window(la_sorted, la_order, ed[i1], time_gap):
                if i2 != i1:
                    ltro.update(dest_int[i2])
            for i2 in _window(la_sorted, la_order, la[i1], time_gap):
                if i2 != i1:
                    ltrd.update(dest_int[i2])
            for i2 in _window(ed_sorted, ed_order, la[i1], time_gap):
                if i2 != i1:
                    ltrd.update(orgn_int[i2])

            org_stps = orgn_int[i1]
            ltro.difference_update(org_stps)
            ltrot = [travel_time(s, x) for s in org_stps for x in ltro]

            dest_stps = dest_int[i1]
            ltrd.difference_update(dest_stps)
            ltrdt = [travel_time(s, y) for s in dest_stps for y in ltrd]

            sumnn += _mean_of_smallest(ltrot) + _mean_of_smallest(ltrdt)

        omegaodbrp = sumnn/(n*2)
        gd = muodbrp + omegaodbrp

    else:
        #mu: average travel time between origin and destination
        dtt = inst1['direct_travel_time'].tolist()
        mudarp = sum(dtt) / len(dtt)

        earliest_departure = 'earliest_departure'
        osmid_origin = 'originnode_drive'
        osmid_destination = 'destinationnode_drive'
        speed = 7.22 #26kmh

        ed = inst1[earliest_departure].to_numpy()
        la = ed + inst1['direct_travel_time'].to_numpy()
        node_o = inst1[osmid_origin].tolist()
        node_d = inst1[osmid_destination].tolist()
        ed_sorted, ed_order = _sorted_by(ed)
        la_sorted, la_order = _sorted_by(la)

        dist_cache = {}

        def travel_time(a, b):
            key = (a, b)
            tt = dist_cache.get(key)
            if tt is None:
                tt = inst.network._return_estimated_distance_drive(a, b)/speed
                dist_cache[key] = tt
            return tt

        # Every location near the origin of a simultaneous request counts, with repeats (a
        # node that several requests share counts once per request), as in the tool. All four
        # windows feed the origin list; the destination term has always been 0.
        sumnn = 0
        for i1 in range(n):
            ltro = []
            for i2 in _window(ed_sorted, ed_order, ed[i1], time_gap):
                if i2 != i1:
                    ltro.append(node_o[i2])
            for i2 in _window(la_sorted, la_order, ed[i1], time_gap):
                if i2 != i1:
                    ltro.append(node_d[i2])
            for i2 in _window(la_sorted, la_order, la[i1], time_gap):
                if i2 != i1:
                    ltro.append(node_d[i2])
            for i2 in _window(ed_sorted, ed_order, la[i1], time_gap):
                if i2 != i1:
                    ltro.append(node_o[i2])

            org_row1 = int(node_o[i1])
            ltrot = [travel_time(org_row1, int(x)) for x in ltro]

            sumnn += _mean_of_smallest(ltrot) + 0

        omegadarp = sumnn/(n*2)
        gd = mudarp + omegadarp

    return gd
'''
if __name__ == '__main__':

    place_name = "Rennes, France"
    problem = 'ODBRP'
    save_dir = os.getcwd()+'/'+place_name
    pickle_dir = os.path.join(save_dir, 'pickle')
    network_class_file = pickle_dir+'/'+place_name+'.network.class.pkl'

    
    if Path(network_class_file).is_file():
        inst = Instance(folder_to_network=place_name)

    network_directory = os.getcwd()+'/'+place_name
    csv_directory = network_directory+'/csv_format'
    ttm_directory = network_directory+'/travel_time_matrix'
    directory = os.fsencode(csv_directory)
    for file_inst1 in os.listdir(directory):

        filename1 = os.fsdecode(file_inst1)

        if (filename1.endswith(".csv")):
        
            inst1 = pd.read_csv(csv_directory+'/'+filename1)

            ttm_file_inst1 = 'travel_time_matrix_'+filename1
            ttmfilename1 = os.fsdecode(ttm_file_inst1)
            ttm1 = pd.read_csv(ttm_directory+'/'+ttmfilename1)
            ttm1.set_index(['osmid_origin'], inplace=True)

            if problem == 'ODBRP':

                stations = []
                ovrsumm = 0
                for idx, row in inst1.iterrows():
                    
                    orgn = row['stops_orgn'].strip('][').split(', ')
                    
                    dest = row['stops_dest'].strip('][').split(', ')

                    
                    orgn = [int(i) for i in orgn]
                    dest = [int(i) for i in dest]

                    summ = 0
                    count = 0
                    for so in orgn:
                        for sd in dest:

                            if so != sd:
                                summ += ttm1.loc[so, str(sd)]
                                count += 1

                    ovrsumm += summ/count

                
                muodbrp = ovrsumm/(len(inst1))

                sumnn = 0
                for idx1, row1 in inst1.iterrows():
                    ltro = []
                    ltrd = []
                    for idx2, row2 in inst1.iterrows():

                        if idx2 != idx1:

                            
                            if (row2['earliest_departure'] >= row1['earliest_departure'] - 600) and (row2['earliest_departure'] <= row1['earliest_departure'] + 600):
                                
                                stps = row2['stops_orgn'].strip('][').split(', ')
                                ltro.extend(stps)

                            if (row2['latest_arrival'] >= row1['earliest_departure'] - 600) and (row2['latest_arrival'] <= row1['earliest_departure'] + 600):
                                stps = row2['stops_dest'].strip('][').split(', ')
                                ltro.extend(stps)

                            if (row2['latest_arrival'] >= row1['latest_arrival'] - 600) and (row2['latest_arrival'] <= row1['latest_arrival'] + 600):
                                stps = row2['stops_dest'].strip('][').split(', ')
                                ltrd.extend(stps)

                            if (row2['earliest_departure'] >= row1['latest_arrival'] - 600) and (row2['earliest_departure'] <= row1['latest_arrival'] + 600):
                                stps = row2['stops_orgn'].strip('][').split(', ')
                                ltrd.extend(stps)

                    ltro = list(dict.fromkeys(ltro))
                    ltrd = list(dict.fromkeys(ltrd))

                    ltrot = []
                    ltrdt = []

                    org_stps = row1['stops_orgn'].strip('][').split(', ')
                    org_stps = [int(i) for i in org_stps]
                    ltro = [int(i) for i in ltro if int(i) not in org_stps]
                    for s in org_stps:
                        for x in ltro:

                            tuplx = (x, ttm1.loc[int(s), str(x)])
                            ltrot.append(tuplx)

                    
                    dest_stps = row1['stops_dest'].strip('][').split(', ')
                    dest_stps = [int(i) for i in dest_stps]
                    ltrd = [int(i) for i in ltrd if int(i) not in dest_stps]
                    for s in dest_stps:
                        for y in ltrd:

                            tuply = (y, ttm1.loc[int(s), str(y)])
                            ltrdt.append(tuply)


                    #sort tuples
                    ltrot.sort(key = lambda x: x[1]) 
                    ltrdt.sort(key = lambda x: x[1])
                    
                    #avg 5 first
                    n_neig = 5
                    avgo = 0
                    for i in range(min(n_neig, len(ltrot))):
                        avgo += ltrot[i][1]
                    
                    if len(ltrot) > 0:
                        avgo = avgo/min(n_neig, len(ltrot))

                    avgd = 0
                    for j in range(min(n_neig, len(ltrdt))):
                        avgd += ltrdt[j][1]
                    
                    if len(ltrdt) > 0:
                        avgd = avgd/min(n_neig, len(ltrdt))
                    
                    sumnn += avgo + avgd

                omegaodbrp = sumnn/(len(inst1)*2)
                gd = muodbrp + omegaodbrp
            
            else:

                #mu
                #average travel time between origin and destinations
                dtt = []
                for idx, req in inst1.iterrows():
                    dtt.append(req['direct_travel_time'])


                mudarp = sum(dtt) / len(dtt)
                mu2 = inst1['direct_travel_time'].mean()

                #average travel time between x nearest neighbors
                sumnn = 0
                for idx1, row1 in inst1.iterrows():

                    ltro = []
                    ltrd = []
                    for idx2, row2 in inst1.iterrows():

                        if idx2 != idx1:

                            if (row2['earliest_departure'] >= row1['earliest_departure'] - 600) and (row2['earliest_departure'] <= row1['earliest_departure'] + 600):
                                if (row2['originnode_drive'] != row1['originnode_drive']) and (row2['originnode_drive'] != row1['destinationnode_drive']):
                                    ltro.append(row2['originnode_drive'])

                            if (row2['latest_arrival'] >= row1['earliest_departure'] - 600) and (row2['latest_arrival'] <= row1['earliest_departure'] + 600):
                                if (row2['destinationnode_drive'] != row1['originnode_drive']) and (row2['destinationnode_drive'] != row1['destinationnode_drive']):
                                    ltro.append(row2['destinationnode_drive'])

                            if (row2['latest_arrival'] >= row1['latest_arrival'] - 600) and (row2['latest_arrival'] <= row1['latest_arrival'] + 600):
                                if (row2['destinationnode_drive'] != row1['originnode_drive']) and (row2['destinationnode_drive'] != row1['destinationnode_drive']):
                                    ltrd.append(row2['destinationnode_drive'])

                            if (row2['earliest_departure'] >= row1['latest_arrival'] - 600) and (row2['earliest_departure'] <= row1['latest_arrival'] + 600):
                                if (row2['originnode_drive'] != row1['originnode_drive']) and (row2['originnode_drive'] != row1['destinationnode_drive']):
                                    ltrd.append(row2['originnode_drive'])

                    ltrot = []
                    ltrdt = []
                    
                    org_row1 = int(row1['originnode_drive'])
                    for x in ltro:

                        tuplx = (x, inst.network._return_estimated_travel_time_drive(int(org_row1), int(x)))
                        ltrot.append(tuplx)

                    dest_row1 = int(row1['destinationnode_drive'])
                    for y in ltrd:

                        tuply = (y, inst.network._return_estimated_travel_time_drive(int(dest_row1), int(y)))
                        ltrdt.append(tuply)


                    #sort tuples
                    ltrot.sort(key = lambda x: x[1]) 
                    ltrdt.sort(key = lambda x: x[1])
                    
                    #average of the 5 first
                    n_neig = 5
                    avgo = 0
                    for i in range(min(n_neig, len(ltrot))):
                        avgo += ltrot[i][1]
                    
                    if len(ltrot) > 0:
                        avgo = avgo/min(n_neig, len(ltrot))

                    avgd = 0
                    for j in range(min(n_neig, len(ltrdt))):
                        avgd += ltrdt[j][1]
                    
                    if len(ltrdt) > 0:
                        avgd = avgd/min(n_neig, len(ltrdt))
                    
                    sumnn += avgo + avgd

                omegadarp = sumnn/(len(inst1)*2)
                
                gd = mudarp + omegadarp
'''
