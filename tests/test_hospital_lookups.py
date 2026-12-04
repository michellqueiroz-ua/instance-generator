import unittest

import numpy as np
import pandas as pd

from REQreate.retrieve_hospitals import hospital_lookups


class HospitalLookupTests(unittest.TestCase):
    def setUp(self):
        # OSM hospitals without a name come back as NaN
        self.hospitals = pd.DataFrame({"hospital_name": ["Rigshospitalet", np.nan, np.nan]}, index=[4, 7, 9])

    def test_no_names_gives_every_hospital_by_index(self):
        self.assertEqual([i for _, i in hospital_lookups(self.hospitals, [])], [4, 7, 9])

    def test_named_hospital_is_found(self):
        self.assertEqual(hospital_lookups(self.hospitals, ["Rigshospitalet"]), [("Rigshospitalet", 4)])

    def test_unknown_name_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no hospital named after Nowhere"):
            hospital_lookups(self.hospitals, ["Nowhere"])


if __name__ == "__main__":
    unittest.main()
