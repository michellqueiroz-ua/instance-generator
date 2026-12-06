"""Tests for the UI-independent app logic in REQreate.webapp.core."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from datetime import time
from pathlib import Path

import pandas as pd

from REQreate.webapp import core
from REQreate.webapp.attribute_library import (
    build_attributes_list,
    get_attributes_for_problem,
    get_required_attributes,
)


def settings(problem_type, **overrides):
    values = dict(
        problem_type=problem_type,
        network="Testville, Country",
        num_requests=23,
        start_time=time(9, 15),
        end_time=time(10, 45),
        selected_attributes=list(get_attributes_for_problem(problem_type)),
        replicate_num=4,
        vehicle_speed=35.0,
        walk_speed=4.5,
        max_walking_distance=900,
        dynamism=0.5,
        max_delay=900,
        reaction_time=180,
    )
    values.update(overrides)
    return core.InstanceSettings(**values)


class CoreImportTests(unittest.TestCase):
    def test_core_and_maps_do_not_need_tkinter(self):
        code = (
            "import sys; sys.modules['tkinter'] = None\n"
            "import REQreate.webapp.core, REQreate.webapp.map_utils, REQreate.webapp.theme"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class BuildConfigTests(unittest.TestCase):
    def test_common_fields(self):
        for problem in core.PROBLEM_TYPES:
            with self.subTest(problem=problem):
                config = core.build_instance_config(settings(problem))
                self.assertEqual(config["network"], "Testville, Country")
                self.assertEqual(config["problem"], "ODBRP" if problem == "ODBRP" else "DARP")
                self.assertEqual(config["seed"], 4)
                self.assertEqual(config["requests"], 23)
                self.assertEqual(config["replicas"], 1)
                self.assertEqual(config["set_fixed_speed"],
                                 {"vehicle_speed_data": 35.0, "vehicle_speed_data_unit": "kmh"})
                parameters = {p["name"]: p for p in config["parameters"]}
                self.assertEqual(parameters["min_early_departure"]["value"], 9.25)
                self.assertEqual(parameters["max_early_departure"]["value"], 10.75)
                self.assertEqual("hospitals" in parameters, problem == "Patient Transport")
                attributes = {a["name"]: a for a in config["attributes"]}
                self.assertEqual(attributes["time_stamp"]["pdf"],
                                 [{"type": "uniform", "loc": 33300, "scale": 5400}])
                self.assertEqual(attributes["time_stamp"]["dynamism"], 50)
                self.assertNotIn("zone_probabilities", config)
                json.dumps(config)

    def test_odbrp_overrides(self):
        config = core.build_instance_config(settings("ODBRP"))
        attributes = {a["name"]: a for a in config["attributes"]}
        self.assertEqual(attributes["reaction_time"]["pdf"], [{"type": "uniform", "loc": 180, "scale": 0}])
        self.assertEqual(attributes["latest_arrival"]["expression"],
                         "earliest_departure + direct_travel_time + 900")
        self.assertEqual(attributes["max_walking"]["pdf"][0]["loc"], 900 / 4.5)
        self.assertEqual(attributes["walk_speed"]["pdf"][0]["loc"], 4.5 / 3.6)
        self.assertEqual(config["travel_time_matrix"], ["bus_stations"])
        config = core.build_instance_config(settings("ODBRP", use_travel_time=False))
        self.assertEqual(config["travel_time_matrix"], [])

    def test_darp_and_patient_transport_overrides(self):
        for problem in ("DARP", "Patient Transport"):
            with self.subTest(problem=problem):
                config = core.build_instance_config(settings(problem))
                attributes = {a["name"]: a for a in config["attributes"]}
                self.assertEqual(attributes["pickup_to"]["expression"], "pickup_from + 180")
                self.assertEqual(attributes["dropoff_to"]["expression"], "dropoff_from + 900")
                self.assertNotIn("travel_time_matrix", config)
        attributes = {a["name"]: a for a in
                      core.build_instance_config(settings("Patient Transport"))["attributes"]}
        self.assertEqual(attributes["max_ride_time"]["expression"], "drivingDuration * 1.5")

    def test_custom_attributes_and_zone_probabilities(self):
        custom = core.custom_attribute_entry("prio", "integer", unit="time_unit", unit_value="s",
                                             loc=2.0, scale=3.0)
        config = core.build_instance_config(settings(
            "DARP", selected_attributes=get_required_attributes("DARP"),
            custom_attribute_templates=[custom["template"]], compute_zone_probabilities=True,
        ))
        self.assertEqual(config["attributes"][-1], {
            "name": "prio", "type": "integer", "time_unit": "s",
            "pdf": [{"type": "uniform", "loc": 2.0, "scale": 3.0}],
        })
        self.assertTrue(config["zone_probabilities"])

    def test_required_attributes_by_default(self):
        for problem in core.PROBLEM_TYPES:
            with self.subTest(problem=problem):
                config = core.build_instance_config(core.InstanceSettings(problem_type=problem, network="Test City"))
                names = [a["name"] for a in config["attributes"]]
                self.assertEqual(names, [a["name"] for a in build_attributes_list(
                    problem, get_required_attributes(problem))])
                self.assertTrue(names)

    def test_unknown_problem_is_rejected(self):
        with self.assertRaises(ValueError):
            core.build_instance_config(core.InstanceSettings(problem_type="TSP", network="Testville"))


class CustomAttributeTests(unittest.TestCase):
    def test_templates_per_type(self):
        self.assertEqual(
            core.custom_attribute_entry("a", "real", "desc", use_expression=True, expression="x * 2"),
            {"name": "a", "type": "real", "description": "desc",
             "template": {"name": "a", "type": "real", "expression": "x * 2"}},
        )
        self.assertEqual(
            core.custom_attribute_entry("a", "real", use_expression=True, expression="")["template"],
            {"name": "a", "type": "real"},
        )
        self.assertEqual(core.custom_attribute_entry("a", "location")["template"],
                         {"name": "a", "type": "location"})
        self.assertEqual(
            core.custom_attribute_entry("a", "array_primitives", expression="stops(origin)")["template"],
            {"name": "a", "type": "array_primitives", "expression": "stops(origin)"},
        )
        self.assertEqual(
            core.custom_attribute_entry("a", "array_locations", n_locations=3, method="clustered")["template"],
            {"name": "a", "type": "array_locations", "N": 3, "method": "clustered"},
        )


class ConfigFileTests(unittest.TestCase):
    def test_folder_name_is_cleaned(self):
        self.assertEqual(core.clean_folder_name("", "Den Haag, Netherlands"), "Den_Haag_Netherlands")
        self.assertEqual(core.clean_folder_name("../x", "ignored"), "x")
        self.assertEqual(core.clean_folder_name("...", "ignored"), "instance")
        self.assertEqual(core.config_filename(settings("ODBRP", output_name="run 1")), "run_1_ODBRP_23req.json")

    def test_save_config_stays_in_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            config_dir = os.path.join(directory, "configs")
            path = core.save_config({"a": 1}, "x.json", config_dir)
            with open(path) as f:
                self.assertEqual(json.load(f), {"a": 1})
            with self.assertRaises(ValueError):
                core.save_config({"a": 1}, "../escape.json", config_dir)
            self.assertFalse(os.path.exists(os.path.join(directory, "escape.json")))


class RequestDataTests(unittest.TestCase):
    def test_coordinates_are_parsed_from_strings(self):
        df = pd.DataFrame({"origin": ['"[50.1, 4.2]"'], "destination": ["[51.0, 5.5]"]})
        prepared = core.prepare_requests_for_map(df)
        self.assertTrue(core.has_request_columns(prepared))
        self.assertEqual(prepared.loc[0, ["origin_lat", "origin_lon", "dest_lat", "dest_lon"]].tolist(),
                         [50.1, 4.2, 51.0, 5.5])
        self.assertNotIn("origin_lat", df.columns)

    def test_separate_columns_are_kept(self):
        df = pd.DataFrame({c: [1.0] for c in core.REQUEST_COLUMNS})
        pd.testing.assert_frame_equal(core.prepare_requests_for_map(df), df)

    def test_request_statistics(self):
        df = pd.DataFrame({"pickup_from": [5, 3], "dropoff_to": [9, 12]})
        self.assertEqual(core.request_statistics(df),
                         [("Requests", 2), ("Earliest pickup", "3s"), ("Latest dropoff", "12s")])
        df = pd.DataFrame({"earliest_start": [7], "latest_end": [8]})
        self.assertEqual(core.request_statistics(df),
                         [("Requests", 1), ("Earliest request", "7s"), ("Latest request", "8s")])


class InstanceFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        csv_format = root / "City" / "csv_format"
        csv_format.mkdir(parents=True)
        (csv_format / "requests.csv").write_text("origin,destination\n\"[1, 2]\",\"[3, 4]\"\n")
        (csv_format / "notes.csv").write_text("a\n1\n")
        (csv_format / "sub.csv").mkdir()
        csv = root / "City" / "csv"
        csv.mkdir()
        (csv / "City_hospitals.csv").write_text("lat,lon\n1,2\n")
        (csv / "City_bus_stops.csv").write_text("lat,lon\n1,2\n3,4\n")
        (csv / "City_zones.csv").write_text("id\n1\n")
        (root / "City" / "pickle").mkdir()
        (root / "City" / "pickle" / "net.pkl").touch()
        (root / "City" / "images").mkdir()
        network_only = root / "Town" / "csv_format"
        network_only.mkdir(parents=True)
        (network_only / "stations.csv").write_text("lat\n1\n")
        (root / "examples" / "csv_format").mkdir(parents=True)
        (root / "no_instance").mkdir()

    def test_find_instance_folders(self):
        instances = {i["name"]: i for i in core.find_instance_folders(str(self.root))}
        self.assertEqual(set(instances), {"City", "Town"})
        self.assertEqual(instances["City"]["csv_count"], 2)
        self.assertTrue(instances["City"]["has_requests"])
        self.assertFalse(instances["Town"]["has_requests"])
        self.assertEqual(instances["City"]["path"], str(self.root / "City"))

    def test_find_instance_folders_in_working_directory(self):
        previous = os.getcwd()
        os.chdir(self.root)
        try:
            self.assertIn({"name": "City", "path": "City", "csv_count": 2, "has_requests": True},
                          core.find_instance_folders())
        finally:
            os.chdir(previous)

    def test_files_inside_an_instance(self):
        instance = self.root / "City"
        self.assertEqual(sorted(core.list_csv_files(instance / "csv_format")), ["notes.csv", "requests.csv"])
        self.assertEqual(core.list_csv_files(instance / "missing"), [])
        self.assertEqual(core.list_request_files(instance / "csv_format"), ["requests.csv"])
        self.assertEqual(set(core.find_network_files(str(instance / "csv"))),
                         {"Hospitals", "Bus stations", "Zones"})
        self.assertEqual(core.find_network_files(str(instance / "missing")), {})
        self.assertEqual(len(core.load_network_csv(str(instance), "stop")), 2)
        self.assertIsNone(core.load_network_csv(str(instance), "school"))
        self.assertIsNone(core.load_network_csv(str(self.root / "Town"), "station"))
        self.assertEqual(core.other_instance_folders(str(instance)), [("pickle", 1), ("csv", 3)])

    def test_zip_contains_the_folder(self):
        data = core.create_zip_bytes(self.root / "City")
        names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
        self.assertIn(os.path.join("City", "csv_format", "requests.csv"), names)
        self.assertIn(os.path.join("City", "pickle", "net.pkl"), names)

    def test_write_zip_to_a_file(self):
        target = self.root / "export.zip"
        core.write_zip(self.root / "City", target)
        with zipfile.ZipFile(target) as archive:
            self.assertIn(os.path.join("City", "csv_format", "requests.csv"), archive.namelist())


class FormHelperTests(unittest.TestCase):
    def test_parse_clock(self):
        self.assertEqual(core.parse_clock("07:30"), time(7, 30))
        self.assertEqual(core.parse_clock(" 7:05 "), time(7, 5))
        self.assertEqual(core.parse_clock("18"), time(18, 0))
        for text in ("", "7.30", "24:00", "12:60", "noon", None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                core.parse_clock(text)

    def test_format_size(self):
        self.assertEqual(core.format_size(4608), "4.5 KB")
        self.assertEqual(core.format_size(3 * 1024 ** 2), "3.0 MB")


class QueueFormatTests(unittest.TestCase):
    def test_format_duration(self):
        self.assertEqual(core.format_duration(42), "42s")
        self.assertEqual(core.format_duration(878), "14m 38s")
        self.assertEqual(core.format_duration(7500), "2h 05m")

    def test_queue_rows(self):
        from datetime import datetime, timedelta, timezone
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        jobs = [
            {"id": "abcdef123456", "type": "network", "parameters": {"place": "Maastricht"},
             "status": "done", "created": (now - timedelta(hours=1)).isoformat(),
             "started": (now - timedelta(hours=1)).isoformat(),
             "finished": (now - timedelta(minutes=50)).isoformat(), "exit_code": 0},
            {"id": "123456abcdef", "type": "generate",
             "parameters": {"network": "Maastricht", "config": "/w/queue/configs/x/M_DARP_10req.json"},
             "status": "running", "created": (now - timedelta(minutes=5)).isoformat(),
             "started": (now - timedelta(seconds=42)).isoformat(), "finished": None, "exit_code": None},
            {"id": "fedcba654321", "type": "generate",
             "parameters": {"network": "Maastricht", "config": "/w/q/M_ODBRP_5req.json"},
             "status": "queued", "created": now.isoformat(), "started": None, "finished": None,
             "exit_code": None},
        ]
        rows = core.queue_rows(jobs, now)
        self.assertEqual(len(rows[0]), len(core.QUEUE_COLUMNS))
        self.assertEqual(rows[0][:4], ["abcdef12", "network", "Maastricht", "done"])
        self.assertEqual((rows[0][5], rows[0][6]), ("10m 00s", 0))
        self.assertEqual(rows[1][2], "Maastricht / M_DARP_10req.json")
        self.assertEqual((rows[1][5], rows[1][6]), ("42s", ""))
        self.assertEqual(rows[2][5], "\u2014")


if __name__ == "__main__":
    unittest.main()
