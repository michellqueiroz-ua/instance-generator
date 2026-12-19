"""Fixes for problems found while mapping the repository (map/): early speed-mode check,
schema validation at generation time, and warnings when a cached network ignores options."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from REQreate.input_json import (
    _cached_network_warnings,
    _requested_network_options,
    input_json,
)
from REQreate.retrieve_network import download_network_information, network_build_options


def _built(**options):
    return SimpleNamespace(build_options=network_build_options(**options))


class SpeedModeTests(unittest.TestCase):
    def test_unknown_speed_mode_fails_before_any_download(self):
        with patch("REQreate.retrieve_network.configure_overpass") as overpass:
            with self.assertRaisesRegex(ValueError, '"set" or "max"'):
                download_network_information("Test City", vehicle_speed_data="uber")
        overpass.assert_not_called()


class SchemaAtGenerationTests(unittest.TestCase):
    def test_unknown_key_is_rejected_before_the_network_is_touched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bad.json")
            with open(path, "w", encoding="utf-8") as config:
                json.dump({"network": "Test City", "replicas": 1, "requets": 10}, config)
            with patch("REQreate.input_json.build_network") as build, \
                    patch("REQreate.input_json.Instance") as instance:
                with self.assertRaisesRegex(ValueError, "does not match the REQreate schema"):
                    input_json(directory + os.sep, "bad.json", "")
            build.assert_not_called()
            instance.assert_not_called()


class CachedNetworkWarningTests(unittest.TestCase):
    def test_matching_options_give_no_warning(self):
        data = {"network": "Test City", "max_speed_factor": 0.6}
        options = _requested_network_options(data)
        network = _built(max_speed_factor=0.6)
        self.assertEqual(_cached_network_warnings(network, data, options, "x.pkl"), [])

    def test_different_options_are_named(self):
        data = {"network": "Test City", "max_speed_factor": 0.8, "get_fixed_lines": "osm"}
        options = _requested_network_options(data)
        pickle_path = os.path.join("City", "pickle", "City.network.class.pkl")
        warnings = _cached_network_warnings(_built(max_speed_factor=0.6), data, options, pickle_path)
        self.assertEqual(len(warnings), 1)
        self.assertIn("max_speed_factor: built with 0.6", warnings[0])
        self.assertIn("get_fixed_lines", warnings[0])
        self.assertIn(os.path.join("City", "pickle") + " and " + os.path.join("City", "csv"), warnings[0])

    def test_fixed_speed_warning_explains_what_still_applies(self):
        data = {"network": "Test City",
                "set_fixed_speed": {"vehicle_speed_data": 36, "vehicle_speed_data_unit": "kmh"}}
        options = _requested_network_options(data)
        self.assertAlmostEqual(options["vehicle_speed"], 10.0)
        warnings = _cached_network_warnings(_built(), data, options, "x.pkl")
        self.assertIn("drive travel times keep the speeds", warnings[0])

    def test_old_pickle_warns_only_when_network_keys_are_given(self):
        old_network = SimpleNamespace()
        plain = {"network": "Test City"}
        self.assertEqual(
            _cached_network_warnings(old_network, plain, _requested_network_options(plain), "x.pkl"), [])
        with_areas = {"network": "Test City", "areas": ["A", "B"]}
        warnings = _cached_network_warnings(
            old_network, with_areas, _requested_network_options(with_areas), "x.pkl")
        self.assertIn("areas", warnings[0])

    def test_order_of_areas_does_not_matter(self):
        data = {"network": "Test City", "areas": ["B", "A"]}
        network = _built(areas=["A", "B"])
        self.assertEqual(
            _cached_network_warnings(network, data, _requested_network_options(data), "x.pkl"), [])

    def test_changed_walk_model_is_flagged(self):
        data = {"network": "Test City", "walk_model": "formula", "walk_detour_factor": 1.3}
        warnings = _cached_network_warnings(_built(), data, _requested_network_options(data), "x.pkl")
        self.assertIn("walk_model: built with 'graph', configuration asks for 'formula'", warnings[0])

    def test_pickle_without_recorded_walk_model_counts_as_graph(self):
        built = network_build_options()
        del built["walk_model"]
        data = {"network": "Test City"}
        self.assertEqual(_cached_network_warnings(
            SimpleNamespace(build_options=built), data, _requested_network_options(data), "x.pkl"), [])


if __name__ == "__main__":
    unittest.main()
