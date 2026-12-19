import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import MultiPolygon, box

from REQreate.osm_features import features_in_area
from REQreate.retrieve_network import (
    PlaceNotFoundError, build_network, exclude_from_polygon, geocode_areas,
)
from osmnx._errors import InsufficientResponseError
from shapely.geometry import Point
from REQreate.webapp.network_utils import list_networks


class NetworkListingTests(unittest.TestCase):
    def test_lists_only_networks_with_expected_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("zeta", "Alpha"):
                pickle_dir = root / name / "pickle"
                pickle_dir.mkdir(parents=True)
                network_file = pickle_dir / f"{name}.network.class.pkl"
                network_file.write_bytes(b"network")
            (root / "not-built" / "pickle").mkdir(parents=True)
            (root / "not-built" / "pickle" / "other.pkl").write_bytes(b"other")

            networks = list_networks(root)

        self.assertEqual([network["name"] for network in networks], ["Alpha", "zeta"])
        self.assertEqual(networks[0]["size_bytes"], len(b"network"))
        self.assertRegex(networks[0]["modified"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")

    def test_unreadable_folders_are_skipped(self):
        # Starting the app in a shared folder such as /tmp must not fail on other users' folders.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "City" / "pickle").mkdir(parents=True)
            (root / "City" / "pickle" / "City.network.class.pkl").write_bytes(b"network")
            (root / "private").mkdir()
            real_is_file = Path.is_file

            def is_file(path):
                if "private" in path.parts:
                    raise PermissionError(13, "Permission denied", str(path))
                return real_is_file(path)

            with patch.object(Path, "is_file", is_file):
                networks = list_networks(root)
        self.assertEqual([network["name"] for network in networks], ["City"])


class BuildNetworkTests(unittest.TestCase):
    def test_build_network_rejects_path_traversal(self):
        with patch("REQreate.retrieve_network.download_network_information") as download:
            with self.assertRaisesRegex(ValueError, "without path separators"):
                build_network("../outside")
        download.assert_not_called()

    def test_build_network_rejects_windows_invalid_folder_names(self):
        invalid_names = (
            "invalid<name",
            "invalid>name",
            "invalid:name",
            'invalid"name',
            "invalid|name",
            "invalid?name",
            "invalid*name",
            "trailing-space ",
            "trailing-dot.",
        )
        with patch("REQreate.retrieve_network.download_network_information") as download:
            for name in invalid_names:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "without path separators"):
                        build_network(name)
        download.assert_not_called()

    @patch("REQreate.retrieve_network.download_network_information")
    def test_build_network_forwards_network_settings_without_generating_instance(
        self, download
    ):
        network = object()
        download.return_value = network
        with tempfile.TemporaryDirectory() as directory:
            previous_dir = os.getcwd()
            try:
                os.chdir(directory)
                with patch("REQreate.retrieve_network.output_fixed_route_network"):
                    result = build_network(
                        "Test City",
                        point=(4.4, 51.2),
                        dist=1200,
                        get_fixed_lines="osm",
                        max_speed_factor=0.6,
                    )
            finally:
                os.chdir(previous_dir)

        self.assertIs(result, network)
        download.assert_called_once_with(
            place_name="Test City",
            vehicle_speed_data="max",
            vehicle_speed=None,
            max_speed_factor=0.6,
            get_fixed_lines="osm",
            graph_from_point=True,
            lon=4.4,
            lat=51.2,
            dist=1200,
            exclude_places=None,
            areas=None,
            build_options={
                "point": [4.4, 51.2],
                "dist": 1200.0,
                "get_fixed_lines": "osm",
                "max_speed_factor": 0.6,
                "vehicle_speed_data": "max",
                "vehicle_speed": None,
                "exclude_places": None,
                "areas": None,
                "walk_model": "graph",
            },
            walk_model="graph",
        )


class FeaturesInAreaTests(unittest.TestCase):
    def test_polygon_limits_the_query_to_the_network_area(self):
        area = box(0, 0, 10, 10)
        with patch("REQreate.osm_features.ox.features_from_polygon", return_value="in area") as by_polygon, \
                patch("REQreate.osm_features.ox.features_from_place") as by_place:
            result = features_in_area("Region", {"highway": "bus_stop"}, area)
        self.assertEqual(result, "in area")
        by_polygon.assert_called_once_with(area, tags={"highway": "bus_stop"})
        by_place.assert_not_called()

    def test_without_polygon_the_place_is_queried(self):
        with patch("REQreate.osm_features.ox.features_from_place", return_value="in place") as by_place:
            result = features_in_area("City", {"amenity": "school"})
        self.assertEqual(result, "in place")
        by_place.assert_called_once_with("City", tags={"amenity": "school"})


class ExcludeFromPolygonTests(unittest.TestCase):
    def test_no_exclusions_returns_the_polygon(self):
        polygon = box(0, 0, 10, 10)
        with patch("REQreate.retrieve_network.ox.geocoder.geocode_to_gdf") as geocode:
            self.assertIs(exclude_from_polygon(polygon, None), polygon)
            self.assertIs(exclude_from_polygon(polygon, []), polygon)
        geocode.assert_not_called()

    def test_excluded_place_is_cut_out(self):
        region = MultiPolygon([box(0, 0, 10, 10), box(50, 0, 52, 2)])  # mainland + island
        island = gpd.GeoDataFrame(geometry=[box(49, -1, 53, 3)])
        with patch("REQreate.retrieve_network.ox.geocoder.geocode_to_gdf", return_value=island) as geocode:
            result = exclude_from_polygon(region, ["Island"])
        geocode.assert_called_once_with(["Island"])
        self.assertAlmostEqual(result.area, 100)
        self.assertTrue(result.equals(box(0, 0, 10, 10)))

    def test_excluding_everything_is_an_error(self):
        everything = gpd.GeoDataFrame(geometry=[box(-1, -1, 11, 11)])
        with patch("REQreate.retrieve_network.ox.geocoder.geocode_to_gdf", return_value=everything):
            with self.assertRaisesRegex(ValueError, "whole network area"):
                exclude_from_polygon(box(0, 0, 10, 10), ["All"])


class GeocodeAreasTests(unittest.TestCase):
    def test_names_and_osm_ids_are_geocoded_in_order(self):
        def geocode(query, by_osmid):
            return gpd.GeoDataFrame({"by_osmid": [by_osmid]}, geometry=[box(0, 0, 1, 1)])

        with patch("REQreate.retrieve_network.ox.geocoder.geocode_to_gdf", side_effect=geocode):
            result = geocode_areas(["Town A, Country", " R123 ", "W45"])

        self.assertEqual(list(result["query"]), ["Town A, Country", "R123", "W45"])
        self.assertEqual(list(result["by_osmid"]), [False, True, True])

    def test_unknown_place_lists_suggestions(self):
        suggestions = [("R1", "boundary/administrative", "Capital Region, Country")]
        with patch(
            "REQreate.retrieve_network.ox.geocoder.geocode_to_gdf",
            side_effect=InsufficientResponseError("0 results"),
        ), patch("REQreate.retrieve_network.suggest_places", return_value=suggestions):
            with self.assertRaises(PlaceNotFoundError) as error:
                geocode_areas(["Greater City, Country"])

        message = str(error.exception)
        self.assertIn("'Greater City, Country'", message)
        self.assertIn("--area R1", message)
        self.assertIn("Capital Region, Country", message)

    def test_point_result_is_rejected(self):
        point = gpd.GeoDataFrame(geometry=[Point(1, 1)])
        with patch("REQreate.retrieve_network.ox.geocoder.geocode_to_gdf", return_value=point), \
                patch("REQreate.retrieve_network.suggest_places", return_value=[]):
            with self.assertRaisesRegex(PlaceNotFoundError, "Point, not an area"):
                geocode_areas(["City"])
