"""Replicate numbers come from the file name, for any number of replicates."""

import random
import unittest

from REQreate.replicate_names import split_replicate_filename


class ReplicateNameTests(unittest.TestCase):

    def test_twelve_replicates_in_any_order(self):
        names = [f"Leuven_request_config_{n}.json" for n in range(1, 13)]
        random.Random(3).shuffle(names)  # listdir order is not sorted on Linux
        parsed = {split_replicate_filename(n) for n in names}
        self.assertEqual(parsed, {("Leuven_request_config.json", n) for n in range(1, 13)})

    def test_old_bug_cases(self):
        # _11 used to be skipped; _10 must not read as _1.
        self.assertEqual(split_replicate_filename("x_11.json"), ("x.json", 11))
        self.assertEqual(split_replicate_filename("x_10.json"), ("x.json", 10))
        self.assertEqual(split_replicate_filename("a_1_10.json"), ("a_1.json", 10))

    def test_other_files_are_ignored(self):
        for name in (".DS_Store", "x.json", "x_1.csv", "x_a.json"):
            self.assertIsNone(split_replicate_filename(name))

    def test_full_path(self):
        self.assertEqual(split_replicate_filename("/tmp/out/x_3.json"), ("x.json", 3))


if __name__ == "__main__":
    unittest.main()
