import unittest

import pandas as pd
from matplotlib.figure import Figure

from REQreate.webapp.attribute_library import (
    build_attributes_list,
    get_attributes_for_problem,
    get_required_attributes,
)
from REQreate.webapp.map_utils import (
    bounding_box,
    density_figure,
    heatmap_points,
    request_map_layers,
)


class MapUtilsTests(unittest.TestCase):
    def setUp(self):
        self.requests = pd.DataFrame([
            {"origin_lat": 50.0, "origin_lon": 5.0, "dest_lat": 51.0, "dest_lon": 6.0, "pickup_from": 100},
            {"origin_lat": 52.0, "origin_lon": 7.0, "dest_lat": 53.0, "dest_lon": 8.0, "pickup_from": 200},
        ])

    def test_request_map_layers_and_optional_markers(self):
        stations = pd.DataFrame([{"lat": 50.0, "lon": 5.0, "station_id": 1}])
        hospitals = pd.DataFrame([{"lat": 51.0, "lon": 6.0, "hospital_name": "Clinic"}])
        layers = request_map_layers(self.requests, bus_stations_df=stations, hospitals_df=hospitals)

        self.assertEqual([p[:2] for p in layers["origins"]], [(50.0, 5.0), (52.0, 7.0)])
        self.assertEqual([p[:2] for p in layers["destinations"]], [(51.0, 6.0), (53.0, 8.0)])
        self.assertEqual(layers["lines"], [((50.0, 5.0), (51.0, 6.0)), ((52.0, 7.0), (53.0, 8.0))])
        self.assertEqual(layers["stations"], [(50.0, 5.0, "Bus station 1")])
        self.assertEqual(layers["hospitals"], [(51.0, 6.0, "Clinic \u00b7 N/A")])
        self.assertIn("time 100", layers["origins"][0][2])
        self.assertEqual((layers["shown"], layers["total"]), (2, 2))

        no_lines = request_map_layers(self.requests, show_lines=False)
        self.assertEqual(no_lines["lines"], [])
        self.assertEqual((no_lines["stations"], no_lines["hospitals"]), ([], []))

    def test_large_instances_are_capped(self):
        layers = request_map_layers(self.requests, max_requests=1)
        self.assertEqual(len(layers["origins"]), 1)
        self.assertEqual((layers["shown"], layers["total"]), (1, 2))

    def test_bounding_box_contains_points_and_pads_a_single_point(self):
        (top, left), (bottom, right) = bounding_box([(50.0, 5.0, ""), (52.0, 7.0, "")])
        self.assertTrue(top > 52.0 and bottom < 50.0 and left < 5.0 and right > 7.0)
        (top, left), (bottom, right) = bounding_box([(50.0, 5.0)])
        self.assertTrue(top > bottom and right > left)

    def test_heatmap_points_use_expected_coordinates(self):
        for layer, expected in (
            ("origins", [(50.0, 5.0), (52.0, 7.0)]),
            ("destinations", [(51.0, 6.0), (53.0, 8.0)]),
            ("both", [(50.0, 5.0), (52.0, 7.0), (51.0, 6.0), (53.0, 8.0)]),
        ):
            with self.subTest(layer=layer):
                self.assertEqual(heatmap_points(self.requests, layer), expected)
        with self.assertRaises(ValueError):
            heatmap_points(self.requests, "everything")

    def test_density_figure_bins_every_point(self):
        figure = density_figure(heatmap_points(self.requests, "both"), title="Request both")
        self.assertIsInstance(figure, Figure)
        bins = figure.axes[0].collections[0]
        self.assertEqual(bins.get_array().sum(), 4)
        self.assertTrue(any("OpenStreetMap" in text.get_text() for text in figure.axes[0].texts))


class AttributeLibraryTests(unittest.TestCase):
    def test_required_attributes_and_unknown_problem(self):
        for problem in ("DARP", "ODBRP", "Patient Transport"):
            with self.subTest(problem=problem):
                available = get_attributes_for_problem(problem)
                self.assertTrue(available)
                self.assertEqual(
                    get_required_attributes(problem),
                    [name for name, info in available.items() if info["required"]],
                )
        self.assertEqual(get_attributes_for_problem("unknown"), {})
        self.assertEqual(get_required_attributes("unknown"), [])

    def test_build_attributes_list_selects_and_overrides_templates(self):
        default = get_attributes_for_problem("DARP")["time_stamp"]["template"]
        attrs = build_attributes_list(
            "DARP", ["time_stamp", "not_an_attribute"],
            {"time_stamp": {"dynamism": 40}},
        )
        self.assertEqual(len(attrs), 1)
        self.assertEqual(attrs[0]["name"], "time_stamp")
        self.assertEqual(attrs[0]["dynamism"], 40)
        self.assertEqual(default["dynamism"], 0)
        self.assertEqual(build_attributes_list("unknown", ["time_stamp"]), [])


if __name__ == "__main__":
    unittest.main()
