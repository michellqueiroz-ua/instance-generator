"""The generator's own latest-arrival correction (REQreate/servable_window.py) against the post-generation script
fix_unservable.py: same requests changed, same new values, servable requests untouched, json and csv agree."""
import copy
import csv
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO = THIS_DIR.parent
for path in (THIS_DIR / "isa_set", REPO):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import fix_unservable
from REQreate.servable_window import matrix_station_time, station_time_source, widen_unservable_latest_arrival


def import_json_converter():
    """REQreate.output_files.JsonConverter; output_files imports networkx at the top but the converter does not use it."""
    try:
        return importlib.import_module("REQreate.output_files").JsonConverter
    except ImportError:
        sys.modules["networkx"] = types.ModuleType("networkx")
        try:
            return importlib.import_module("REQreate.output_files").JsonConverter
        finally:
            del sys.modules["networkx"]


JsonConverter = import_json_converter()
LIST_COLUMNS = ("origin", "destination", "stops_orgn", "stops_orgn_walking_distance", "stops_dest",
                "stops_dest_walking_distance")


def fixture_requests():
    """The 15 requests of fixtures/test_instance.csv as the generator holds them (lists, numbers)."""
    with open(THIS_DIR / "fixtures" / "test_instance.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    requests = []
    for row in rows:
        row.pop("")
        request = {}
        for key, value in row.items():
            if key in LIST_COLUMNS:
                request[key] = json.loads(value)
            else:
                number = float(value)
                request[key] = int(number) if number.is_integer() else number
        requests.append(request)
    return requests


def write_instance(requests, folder, name):
    """json as passenger_requests.py dumps it, then the csv as input_json.py makes it (JsonConverter, ODBRP)."""
    json_path = folder / f"{name}.json"
    with open(json_path, "w") as f:
        json.dump({"num_data:": len(requests), "requests": {i: r for i, r in enumerate(requests)}}, f, indent=4)
    csv_path = folder / f"{name}.csv"
    JsonConverter(file_name=str(json_path)).convert_normal(inst=None, problem_type="ODBRP",
                                                           path_instance_csv_file=str(csv_path))
    return json_path, csv_path


def old_script_changes(csv_path, matrix):
    """{reqid: new latest_arrival} that fix_unservable.py (default options, margin 300) would write into this csv."""
    _, changes, _, _ = fix_unservable.scan_file(csv_path, matrix, fix_unservable.MARGIN_S, False)
    return {c["reqid"]: c["new"] for c in changes}


class ServableWindowTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def check_against_old_script(self, requests, matrix, expect_changed=None):
        before = copy.deepcopy(requests)
        # old route: generate, write json + csv, then the script edits the csv
        _, old_csv = write_instance(copy.deepcopy(before), self.folder, "old")
        old_new = old_script_changes(old_csv, matrix)
        # new route: the generator corrects the requests before writing json + csv
        changes = widen_unservable_latest_arrival(requests, matrix_station_time(matrix), 300)
        json_path, csv_path = write_instance(requests, self.folder, "new")

        changed = {c["reqid"]: c["new"] for c in changes}
        self.assertEqual(changed, old_new)                                   # same requests, same values as the script
        if expect_changed is not None:
            self.assertEqual(sorted(changed), expect_changed)
        for old, new in zip(before, requests):
            if old["reqid"] in changed:
                best = int(np.asarray(matrix)[np.ix_(old["stops_orgn"], old["stops_dest"])].min())
                self.assertGreater(old["earliest_departure"] + max(1, best), old["latest_arrival"])
                self.assertEqual(new["latest_arrival"], old["earliest_departure"] + best + 300)
                self.assertEqual({k: v for k, v in new.items() if k != "latest_arrival"},
                                 {k: v for k, v in old.items() if k != "latest_arrival"})
            else:
                self.assertEqual(new, old)                                   # servable requests untouched
        # json and csv agree on every request
        with open(json_path) as f:
            json_la = {r["reqid"]: r["latest_arrival"] for r in json.load(f)["requests"].values()}
        with open(csv_path, encoding="utf-8", newline="") as f:
            csv_la = {int(r["reqid"]): int(float(r["latest_arrival"])) for r in csv.DictReader(f)}
        self.assertEqual(json_la, csv_la)
        # nothing left for the post-generation script
        self.assertEqual(old_script_changes(csv_path, matrix), {})
        return before, changes

    def test_fixture_with_one_unservable_and_one_borderline_request(self):
        idx = np.arange(1000)
        matrix = (100 + np.abs(idx[:, None] - idx[None, :])).astype(np.int32)
        requests = fixture_requests()
        bad, edge = requests[3], requests[5]
        bad["latest_arrival"] = bad["earliest_departure"] + 500                # best 835 s: unservable
        best_edge = int(matrix[np.ix_(edge["stops_orgn"], edge["stops_dest"])].min())
        edge["latest_arrival"] = edge["earliest_departure"] + best_edge        # exactly reachable: servable
        before, changes = self.check_against_old_script(requests, matrix, expect_changed=[3])
        self.assertEqual(changes[0]["best"], 835)
        self.assertEqual(requests[3]["latest_arrival"], before[3]["earliest_departure"] + 835 + 300)
        self.assertEqual(requests[5]["latest_arrival"], before[5]["latest_arrival"])

    def test_random_matrix_fixed_seed(self):
        rng = np.random.default_rng(1125)
        matrix = rng.integers(0, 4000, size=(1000, 1000)).astype(np.int32)   # includes 0 s pairs (max(1, best) rule)
        requests = fixture_requests()
        before, changes = self.check_against_old_script(requests, matrix)
        self.assertEqual(len(changes), 3)                                    # 3 of 15 unservable, 12 untouched

    def test_station_time_source_matrix_or_shortest_paths(self):
        class FakeNetwork:
            def __init__(self, n, index=None):
                import pandas as pd
                self.bus_stations = pd.DataFrame({"osmid_drive": range(n)}, index=index)
                self.calls = 0

            def return_estimated_travel_time_bus(self, so, sd):   # (max, min) like network_class; 1e9 = none reachable
                self.calls += 1
                times = [100 + abs(o - d) for o in so for d in sd]
                return max(times), min(times)

        idx = np.arange(50)
        matrix = (100 + np.abs(idx[:, None] - idx[None, :])).astype(np.int32)
        np.save(self.folder / "station_travel_time_matrix.npy", matrix)
        net = FakeNetwork(50)
        best, source = station_time_source(net, str(self.folder))
        self.assertTrue(source.endswith("station_travel_time_matrix.npy"))
        self.assertEqual(best([3, 10], [40, 12]), 102)
        self.assertEqual(net.calls, 0)
        for other in (FakeNetwork(49), FakeNetwork(50, index=range(1, 51))):   # matrix does not match the stations
            best, source = station_time_source(other, str(self.folder))
            self.assertEqual(source, "shortest paths of the drive graph")
            self.assertEqual(best([3, 10], [40, 12]), 102)
            self.assertEqual(other.calls, 1)
        best, source = station_time_source(FakeNetwork(50), str(self.folder / "missing"))
        self.assertEqual(source, "shortest paths of the drive graph")

    def test_requests_the_window_cannot_repair_are_left(self):
        requests = fixture_requests()[:2]
        requests[0]["latest_departure"] = requests[0]["earliest_departure"] - 1   # ed > ld
        requests[0]["latest_arrival"] = requests[0]["earliest_departure"]
        requests[1]["stops_dest"] = []
        before = copy.deepcopy(requests)
        matrix = np.full((1000, 1000), 900, dtype=np.int32)
        self.assertEqual(widen_unservable_latest_arrival(requests, matrix_station_time(matrix), 300), [])
        self.assertEqual(requests, before)


if __name__ == "__main__":
    unittest.main()
