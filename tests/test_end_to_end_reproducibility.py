"""End-to-end deterministic seed reproducibility tests on generated JSON and CSV instances."""

import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from REQreate.invariants import validate_instance_csv, validate_instance_json
from REQreate.network_class import Network
from REQreate.output_files import JsonConverter
from REQreate.passenger_requests import _generate_requests, _generate_single_data_impl, centre_distance_m
from REQreate.servable_window import matrix_station_time


class _OfflineCityNetwork:
    """Self-contained synthetic Network stub supporting full _generate_requests offline."""

    def __init__(self):
        # ~3.1 km (lon) x ~5.5 km (lat) bounding box
        self.polygon = Polygon([(12.50, 55.65), (12.55, 55.65), (12.55, 55.70), (12.50, 55.70)])
        g = nx.MultiDiGraph(crs="EPSG:4326")
        nid = 100
        lons = np.linspace(12.50, 12.55, 11)
        lats = np.linspace(55.65, 55.70, 11)
        for lon in lons:
            for lat in lats:
                g.add_node(nid, x=float(lon), y=float(lat))
                nid += 1
        self.G_drive = g
        self.G_walk = g
        self.vehicle_speed = 10.0

        # 4 corner stations, well separated (~3+ km apart)
        corner_nodes = [
            (100, 55.65, 12.50),
            (110, 55.70, 12.50),
            (210, 55.65, 12.55),
            (220, 55.70, 12.55),
        ]
        # Snap station osmid to exact nearest node in the 11x11 grid
        station_rows = []
        for idx, (_, slat, slon) in enumerate(corner_nodes):
            best_n = min(
                g.nodes,
                key=lambda n: centre_distance_m(slon, slat, g.nodes[n]["x"], g.nodes[n]["y"]),
            )
            station_rows.append({
                "osmid_drive": best_n,
                "osmid_walk": best_n,
                "lat": float(g.nodes[best_n]["y"]),
                "lon": float(g.nodes[best_n]["x"]),
            })
        self.bus_stations = pd.DataFrame(station_rows)

        # 4 quadrant zones covering the city polygon, one station per quadrant
        self._zones_df = pd.DataFrame([
            {"id": 0, "polygon": Polygon([(12.50, 55.65), (12.525, 55.65), (12.525, 55.675), (12.50, 55.675)]).wkt, "stations": "[0]"},
            {"id": 1, "polygon": Polygon([(12.50, 55.675), (12.525, 55.675), (12.525, 55.70), (12.50, 55.70)]).wkt, "stations": "[1]"},
            {"id": 2, "polygon": Polygon([(12.525, 55.65), (12.55, 55.65), (12.55, 55.675), (12.525, 55.675)]).wkt, "stations": "[2]"},
            {"id": 3, "polygon": Polygon([(12.525, 55.675), (12.55, 55.675), (12.55, 55.70), (12.525, 55.70)]).wkt, "stations": "[3]"},
        ])
        self.zones = pd.DataFrame(index=[0, 1, 2, 3])

    _get_random_coord = Network._get_random_coord
    _get_random_coord_circle = Network._get_random_coord_circle
    _get_random_coord_radius = Network._get_random_coord_radius

    def _return_estimated_travel_time_drive(self, n1, n2):
        d_m = centre_distance_m(
            self.G_drive.nodes[n1]["x"],
            self.G_drive.nodes[n1]["y"],
            self.G_drive.nodes[n2]["x"],
            self.G_drive.nodes[n2]["y"],
        )
        return max(60, int(round(d_m / 8.0)))

    def get_eta_walk(self, n1, n2, walk_speed):
        d_m = centre_distance_m(
            self.G_walk.nodes[n1]["x"],
            self.G_walk.nodes[n1]["y"],
            self.G_walk.nodes[n2]["x"],
            self.G_walk.nodes[n2]["y"],
        )
        return int(round(d_m / float(walk_speed)))

    def return_estimated_travel_time_bus(self, stops_orgn, stops_dest):
        best = min(
            self._return_estimated_travel_time_drive(
                int(self.bus_stations.loc[so, "osmid_drive"]),
                int(self.bus_stations.loc[sd, "osmid_drive"]),
            )
            for so in stops_orgn
            for sd in stops_dest
        )
        return None, best


def _build_odbrp_graph():
    ga = nx.DiGraph()
    ga.add_node("time_stamp", type="time", pdf=[{"type": "uniform", "loc": 25200, "scale": 1800}])
    ga.add_node(
        "reaction_time",
        type="time",
        pdf=[{"type": "normal", "loc": 120, "scale": 15}],
        constraints=["reaction_time >= 60"],
    )
    ga.add_node("max_walking", type="integer", expression="2500")
    ga.add_node("walk_speed", type="float", expression="1.3888888888888888")
    ga.add_node("origin", type="location", subset_zones=False)
    ga.add_node("destination", type="location", subset_zones=False)
    ga.add_node("earliest_departure", type="time", expression="time_stamp")
    ga.add_node("latest_departure", type="time", expression="earliest_departure + 120")
    ga.add_node(
        "direct_travel_time",
        type="time",
        expression="dtt(origin,destination)",
        constraints=["direct_travel_time >= 200"],
    )
    ga.add_node("direct_distance", type="float", pdf=[{"type": "uniform", "loc": 1500.0, "scale": 2000.0}])
    ga.add_node("stops_orgn", type="array", expression="stops(origin)")
    ga.add_node("stops_dest", type="array", expression="stops(destination)")
    ga.add_node("latest_arrival", type="time", expression="earliest_departure + direct_travel_time + 120")
    sorted_attrs = [
        "time_stamp",
        "reaction_time",
        "max_walking",
        "walk_speed",
        "origin",
        "destination",
        "earliest_departure",
        "latest_departure",
        "direct_travel_time",
        "direct_distance",
        "stops_orgn",
        "stops_dest",
        "latest_arrival",
    ]
    return ga, sorted_attrs


def _run_pipeline(work_dir: Path, seed: int, n_requests: int = 8, use_ray: bool = False):
    net = _OfflineCityNetwork()
    ga, sorted_attrs = _build_odbrp_graph()

    csv_dir = work_dir / "csv"
    json_sub = work_dir / "json_format" / "sub"
    csv_fmt = work_dir / "csv_format"
    ttm_dir = work_dir / "travel_time_matrix"
    for d in (csv_dir, json_sub, csv_fmt, ttm_dir):
        d.mkdir(parents=True, exist_ok=True)

    net._zones_df.to_csv(csv_dir / "toy.zones.csv")
    # 4x4 station matrix slower on cross pairs to trigger servable_window widening on some requests
    mat = np.full((4, 4), 900, dtype=np.int64)
    np.fill_diagonal(mat, 0)
    np.save(ttm_dir / "station_travel_time_matrix.npy", mat)

    inst = SimpleNamespace(
        seed=seed,
        network=net,
        GA=ga,
        sorted_attributes=sorted_attrs,
        parameters={
            "requests": {"type": "integer", "value": n_requests},
            "set_geographic_dispersion": {"type": "boolean", "value": False},
        },
        instance_filename=["requests"],
        output_folder_base="toy",
        save_dir=str(work_dir),
        save_dir_json=str(work_dir / "json_format"),
        save_dir_ttm=str(ttm_dir),
        filename_json="toy.json",
        servable_latest_arrival_margin=300,
    )

    class _FakeRay:
        @staticmethod
        def shutdown():
            pass

        @staticmethod
        def init(**kwargs):
            pass

        @staticmethod
        def put(obj):
            return obj

        @staticmethod
        def get(tasks):
            # Execute in reverse order with scrambled global RNGs to expose any global-state leaks
            results = [None] * len(tasks)
            for idx in range(len(tasks) - 1, -1, -1):
                random.seed(9000 + idx)
                np.random.seed(8000 + idx)
                _ = np.random.uniform(size=13)
                results[idx] = tasks[idx]()
            return results

    class _FakeRemote:
        @staticmethod
        def remote(*args, **kwargs):
            return lambda: _generate_single_data_impl(*args, **kwargs)

    with patch("REQreate.passenger_requests.plot_requests"):
        if use_ray:
            with (
                patch("REQreate.passenger_requests.RAY_AVAILABLE", True),
                patch("REQreate.passenger_requests.ray", _FakeRay, create=True),
                patch("REQreate.passenger_requests._generate_single_data", _FakeRemote, create=True),
            ):
                _generate_requests(inst, replicate_num=0, base_save_folder_name="sub", inst_directory="")
        else:
            with patch("REQreate.passenger_requests.RAY_AVAILABLE", False):
                _generate_requests(inst, replicate_num=0, base_save_folder_name="sub", inst_directory="")

    json_path = Path(inst.output_file_json)
    csv_path = csv_fmt / f"{json_path.stem}.csv"
    JsonConverter(file_name=str(json_path)).convert_normal(
        inst=None, problem_type="ODBRP", path_instance_csv_file=str(csv_path)
    )
    return json_path, csv_path, matrix_station_time(mat)


class EndToEndReproducibilityTests(unittest.TestCase):

    def test_same_seed_produces_byte_identical_json_and_csv_and_passes_invariants(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            random.seed(111)
            np.random.seed(222)
            j1, c1, st1 = _run_pipeline(Path(d1), seed=17, n_requests=8, use_ray=False)

            random.seed(99999)
            np.random.seed(88888)
            _ = np.random.normal(size=37)
            j2, c2, st2 = _run_pipeline(Path(d2), seed=17, n_requests=8, use_ray=False)

            self.assertEqual(j1.read_bytes(), j2.read_bytes())
            self.assertEqual(c1.read_bytes(), c2.read_bytes())
            self.assertEqual(validate_instance_json(j1, station_time=st1), [])
            self.assertEqual(validate_instance_csv(c1, station_time=st2), [])

    def test_different_seed_produces_different_outputs(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            j1, c1, _ = _run_pipeline(Path(d1), seed=17, n_requests=8, use_ray=False)
            j2, c2, _ = _run_pipeline(Path(d2), seed=18, n_requests=8, use_ray=False)

            self.assertNotEqual(j1.read_bytes(), j2.read_bytes())
            self.assertNotEqual(c1.read_bytes(), c2.read_bytes())

    def test_ray_parallel_dispatch_matches_sequential_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            j_seq, c_seq, st_seq = _run_pipeline(Path(d1), seed=17, n_requests=8, use_ray=False)
            j_ray, c_ray, st_ray = _run_pipeline(Path(d2), seed=17, n_requests=8, use_ray=True)

            self.assertEqual(j_seq.read_bytes(), j_ray.read_bytes())
            self.assertEqual(c_seq.read_bytes(), c_ray.read_bytes())
            self.assertEqual(validate_instance_json(j_ray, station_time=st_seq), [])
            self.assertEqual(validate_instance_csv(c_ray, station_time=st_ray), [])


if __name__ == "__main__":
    unittest.main()
