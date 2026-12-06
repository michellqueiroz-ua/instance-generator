import tomllib
import unittest
from pathlib import Path

from REQreate.webapp.theme import THEME, theme_flags


class ThemeTests(unittest.TestCase):
    def test_checkout_config_matches_packaged_theme(self):
        config = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
        with config.open("rb") as file:
            self.assertEqual(tomllib.load(file)["theme"], THEME)

    def test_flags_cover_every_option(self):
        flags = theme_flags()
        self.assertEqual(flags[0::2], [f"--theme.{key}" for key in THEME])
        self.assertIn("true", flags)


if __name__ == "__main__":
    unittest.main()
