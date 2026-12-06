import unittest

from REQreate.webapp import theme


class ThemeTests(unittest.TestCase):
    def test_pick_family_takes_first_installed_preference(self):
        installed = ["DejaVu Sans", "segoe ui", "Arial"]
        self.assertEqual(theme.pick_family(installed, theme.SANS_FAMILIES), "segoe ui")
        self.assertEqual(theme.pick_family(["Comic"], theme.SANS_FAMILIES), "TkDefaultFont")
        self.assertEqual(theme.pick_family([], theme.MONO_FAMILIES, fallback="TkFixedFont"), "TkFixedFont")

    def test_one_accent(self):
        self.assertEqual(theme.ACCENT, "#0f766e")
        self.assertIn(theme.ACCENT, theme.HEATMAP_RAMP)


if __name__ == "__main__":
    unittest.main()
