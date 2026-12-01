"""Tests for solver_utils path resolution and absence of hardcoded user paths."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from REQreate.webapp.solver_utils import SolverConfig, _resolve_solver_source_dir


class SolverUtilsPathTests(unittest.TestCase):

    def test_resolve_solver_source_dir_uses_env_var(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"REQREATE_SOLVER_DIR": tmp}, clear=False):
                resolved = _resolve_solver_source_dir()
                self.assertEqual(resolved, os.path.abspath(tmp))

        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if k != "REQREATE_SOLVER_DIR"}
            env["ODBRP_SOLVER_DIR"] = tmp
            with patch.dict(os.environ, env, clear=True):
                resolved = _resolve_solver_source_dir()
                self.assertEqual(resolved, os.path.abspath(tmp))

    def test_resolve_solver_source_dir_returns_none_when_missing(self):
        with patch.dict(os.environ, {"REQREATE_SOLVER_DIR": "/nonexistent/solver_dir"}, clear=False):
            with patch("REQreate.webapp.solver_utils.os.path.exists", return_value=False):
                self.assertIsNone(_resolve_solver_source_dir())

    def test_detect_solver_path_respects_env_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "a.out"
            fake_bin.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {"REQREATE_SOLVER_BIN": str(fake_bin)}, clear=False):
                cfg = SolverConfig()
                self.assertEqual(cfg.solver_path, str(fake_bin))

    def test_no_hardcoded_personal_paths_in_solver_utils(self):
        path = Path(__file__).resolve().parent.parent / "REQreate" / "webapp" / "solver_utils.py"
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("C:/Users/", text)
        self.assertNotIn("micqu", text.lower())


if __name__ == "__main__":
    unittest.main()
