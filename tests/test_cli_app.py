"""`reqreate app` opens the Tkinter desktop app."""

import io
import sys
import tkinter
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from REQreate import cli


class CliAppTests(unittest.TestCase):
    def test_app_runs_the_desktop_app(self):
        with patch("REQreate.webapp.app.main", return_value=0) as run:
            self.assertEqual(cli.main(["app"]), 0)
        run.assert_called_once_with()

    def test_window_flag_from_old_shortcuts_still_works(self):
        with patch("REQreate.webapp.app.main", return_value=0) as run:
            self.assertEqual(cli.main(["app", "--window"]), 0)
        run.assert_called_once_with()

    def test_missing_tkinter_explains_how_to_install_it(self):
        stderr = io.StringIO()
        with patch.dict(sys.modules, {"tkinter": None}), redirect_stderr(stderr):
            self.assertEqual(cli.main(["app"]), 1)
        self.assertIn("python3-tk", stderr.getvalue())

    def test_no_display_is_reported_not_raised(self):
        stderr = io.StringIO()
        with patch("REQreate.webapp.app.main", side_effect=tkinter.TclError("no display name")), \
                redirect_stderr(stderr):
            self.assertEqual(cli.main(["app"]), 1)
        self.assertIn("Could not open the REQreate window: no display name", stderr.getvalue())

    def test_streamlit_options_are_gone(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["app", "--port", "8501"])


if __name__ == "__main__":
    unittest.main()
