"""Per-request seeds must not collide across replicates, requests or streams."""

import unittest
from itertools import product

from REQreate.passenger_requests import (
    _STREAM_ATTRIBUTE,
    _STREAM_LOCATION,
    _STREAM_REQUEST,
    _stream_seed,
)


class SeedStreamTests(unittest.TestCase):

    def test_old_collision_case_now_differs(self):
        # Old formula: request 1 / replicate 0 == request 0 / replicate 1.
        a = _stream_seed(1, 0, 1, _STREAM_REQUEST, 1, 100)
        b = _stream_seed(1, 1, 0, _STREAM_REQUEST, 1, 100)
        self.assertNotEqual(a, b)

    def test_no_collisions_over_a_realistic_grid(self):
        seeds = set()
        keys = list(product(range(1, 4), range(12), range(300),
                            (_STREAM_REQUEST, _STREAM_ATTRIBUTE, _STREAM_LOCATION), range(1, 4)))
        for base, rep, req, stream, attempt in keys:
            seeds.add(_stream_seed(base, rep, req, stream, attempt, 300))
        self.assertEqual(len(seeds), len(keys))

    def test_deterministic(self):
        self.assertEqual(_stream_seed(7, 3, 5, _STREAM_LOCATION, 2, 50),
                         _stream_seed(7, 3, 5, _STREAM_LOCATION, 2, 50))

    def test_base_seed_changes_every_seed(self):
        for rep, req in product(range(3), range(20)):
            self.assertNotEqual(_stream_seed(1, rep, req, _STREAM_REQUEST, 1, 20),
                                _stream_seed(2, rep, req, _STREAM_REQUEST, 1, 20))


if __name__ == "__main__":
    unittest.main()
