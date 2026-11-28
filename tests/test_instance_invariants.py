"""Tests for REQreate.invariants on real fixtures, widened instances, and adversarial cases."""

import copy
import csv
import importlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from REQreate.invariants import (
    assert_instance_invariants,
    load_requests_from_csv,
    validate_instance_csv,
    validate_instance_json,
    validate_request_invariants,
)
from REQreate.servable_window import matrix_station_time, widen_unservable_latest_arrival

REPO = Path(__file__).resolve().parent.parent
FIXTURE_CSV = REPO / "isa-features-plan-implementation" / "fixtures" / "test_instance.csv"


def _import_json_converter():
    try:
        return importlib.import_module("REQreate.output_files").JsonConverter
    except ImportError:
        sys.modules["networkx"] = types.ModuleType("networkx")
        try:
            return importlib.import_module("REQreate.output_files").JsonConverter
        finally:
            del sys.modules["networkx"]


JsonConverter = _import_json_converter()


class InstanceInvariantsTests(unittest.TestCase):

    def test_real_fixture_passes_all_invariants(self):
        violations = validate_instance_csv(FIXTURE_CSV)
        self.assertEqual(violations, [])
        requests = load_requests_from_csv(FIXTURE_CSV)
        assert_instance_invariants(requests)

    def test_widened_json_and_csv_pass_with_station_matrix(self):
        requests = copy.deepcopy(load_requests_from_csv(FIXTURE_CSV))
        max_stop = max(
            max(r["stops_orgn"] + r["stops_dest"])
            for r in requests
        )
        # Synthetic station travel-time matrix slow enough on some pairs to trigger widening
        mat = np.full((max_stop + 1, max_stop + 1), 3000, dtype=np.int64)
        np.fill_diagonal(mat, 0)
        station_time = matrix_station_time(mat)

        before = validate_request_invariants(requests, station_time=station_time)
        self.assertTrue(any(v["invariant"] == "tw_station_servable" for v in before))

        changes = widen_unservable_latest_arrival(requests, station_time, margin_s=300)
        self.assertGreater(len(changes), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_path = tmp_dir / "inst.json"
            csv_path = tmp_dir / "inst.csv"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"num_data:": len(requests), "requests": {i: r for i, r in enumerate(requests)}}, f)
            JsonConverter(file_name=str(json_path)).convert_normal(
                inst=None, problem_type="ODBRP", path_instance_csv_file=str(csv_path)
            )

            self.assertEqual(validate_instance_json(json_path, station_time=station_time), [])
            self.assertEqual(validate_instance_csv(csv_path, station_time=station_time), [])

    def test_adversarial_violations_are_detected(self):
        base = {
            "reqid": 0,
            "earliest_departure": 1000,
            "latest_departure": 1120,
            "direct_travel_time": 400,
            "latest_arrival": 1600,
            "stops_orgn": [1, 2],
            "stops_orgn_walking_distance": [50, 90],
            "stops_dest": [3, 4],
            "stops_dest_walking_distance": [60, 80],
        }

        cases = [
            ({**base, "earliest_departure": 1200, "latest_departure": 1100}, "tw_departure_order"),
            ({**base, "latest_departure": 1700, "latest_arrival": 1600}, "tw_departure_arrival_order"),
            ({**base, "latest_arrival": 1300}, "tw_direct_travel_time"),
            ({**base, "stops_dest": [2, 5]}, "disjoint_stops"),
            ({**base, "stops_orgn": []}, "non_empty_stops"),
            ({**base, "stops_dest": []}, "non_empty_stops"),
            ({**base, "direct_travel_time": float("nan")}, "finite_values"),
            ({**base, "stops_orgn_walking_distance": [50, float("inf")]}, "finite_values"),
        ]

        for bad_req, expected_invariant in cases:
            with self.subTest(expected_invariant=expected_invariant):
                violations = validate_request_invariants([bad_req])
                invariants_hit = {v["invariant"] for v in violations}
                self.assertIn(expected_invariant, invariants_hit)
                with self.assertRaises(ValueError):
                    assert_instance_invariants([bad_req])

    def test_csv_nan_string_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bad.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["", "reqid", "earliest_departure", "latest_departure", "direct_travel_time",
                                 "latest_arrival", "stops_orgn", "stops_dest"])
                writer.writerow([0, 0, 100, 200, "nan", 500, "[1]", "[2]"])
            violations = validate_instance_csv(csv_path)
            self.assertEqual([v["invariant"] for v in violations], ["finite_values"])


if __name__ == "__main__":
    unittest.main()
