"""The fast time-window overlap and nearest-neighbour code must match brute force."""

import math
import random
import sys
import unittest
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from compute_features_scaffold import (
    _compute_tw_overlap_ratio,
    _haversine_km,
    _nearest_neighbor_distances_km,
)


def _brute_force_overlap_ratio(windows):
    n = len(windows)
    overlap = sum(
        1
        for i in range(n)
        for j in range(i + 1, n)
        if max(windows[i][0], windows[j][0]) <= min(windows[i][1], windows[j][1])
    )
    return overlap / (n * (n - 1) / 2)


def _brute_force_nearest_km(points):
    return [
        min(_haversine_km(*p, *q) for j, q in enumerate(points) if j != i)
        for i, p in enumerate(points)
    ]


class TestFastOverlapRatio(unittest.TestCase):
    def test_fewer_than_two_windows_is_nan(self) -> None:
        self.assertTrue(math.isnan(_compute_tw_overlap_ratio([])))
        self.assertTrue(math.isnan(_compute_tw_overlap_ratio([(0.0, 1.0)])))

    def test_touching_windows_count_as_overlapping(self) -> None:
        self.assertEqual(_compute_tw_overlap_ratio([(0.0, 10.0), (10.0, 20.0)]), 1.0)
        self.assertEqual(_compute_tw_overlap_ratio([(0.0, 10.0), (10.5, 20.0)]), 0.0)

    def test_matches_brute_force_on_random_windows(self) -> None:
        rng = random.Random(7)
        for trial in range(200):
            n = rng.randint(2, 120)
            windows = []
            for _ in range(n):
                if trial % 2:
                    # Integer starts and widths give many ties and touching ends.
                    start = float(rng.randint(0, 15))
                    width = float(rng.randint(0, 4))
                else:
                    start = rng.uniform(0.0, 600.0)
                    width = rng.uniform(0.0, 60.0)
                windows.append((start, start + width))
            self.assertEqual(
                _compute_tw_overlap_ratio(windows), _brute_force_overlap_ratio(windows)
            )


class TestFastNearestNeighbour(unittest.TestCase):
    def test_duplicate_points_have_zero_distance(self) -> None:
        self.assertEqual(_nearest_neighbor_distances_km([(5.0, 5.0), (5.0, 5.0)]), [0.0, 0.0])

    def test_antimeridian_neighbours_are_found(self) -> None:
        points = [(179.999, 10.0), (-179.999, 10.0), (0.0, 10.0)]
        self.assertEqual(_nearest_neighbor_distances_km(points), _brute_force_nearest_km(points))

    def test_matches_brute_force_on_random_points(self) -> None:
        rng = random.Random(11)
        for trial in range(100):
            n = rng.randint(2, 150)
            spread = rng.choice([1e-4, 0.01, 1.0, 20.0])
            lon0, lat0 = rng.uniform(-180.0, 180.0), rng.uniform(-80.0, 80.0)
            points = [
                (lon0 + rng.gauss(0.0, spread), lat0 + rng.gauss(0.0, spread))
                for _ in range(n)
            ]
            if trial % 3 == 0:
                points += points[:2]
            self.assertEqual(
                _nearest_neighbor_distances_km(points), _brute_force_nearest_km(points)
            )


if __name__ == "__main__":
    unittest.main()
