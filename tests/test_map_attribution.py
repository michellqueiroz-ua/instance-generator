"""Tests for centralized OpenStreetMap ODbL attribution across static map outputs."""

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from REQreate.map_attribution import OSM_ATTRIBUTION, add_osm_attribution, save_attributed_graph

REPO = Path(__file__).resolve().parent.parent


def _load_plot_requests():
    path = REPO / "isa-features-plan-implementation" / "isa_set" / "plot_requests.py"
    spec = importlib.util.spec_from_file_location("isa_set_plot_requests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_drive_graph():
    g = nx.MultiDiGraph(crs="EPSG:4326")
    g.add_node(1, x=12.55, y=55.67)
    g.add_node(2, x=12.56, y=55.68)
    g.add_edge(1, 2, length=1200.0)
    return g


class MapAttributionTests(unittest.TestCase):

    def test_add_osm_attribution_attaches_to_axes_and_figure(self):
        fig, ax = plt.subplots()
        try:
            artist = add_osm_attribution(fig, ax)
            self.assertEqual(artist.get_text(), OSM_ATTRIBUTION)
            self.assertIn(OSM_ATTRIBUTION, [t.get_text() for t in ax.texts])
        finally:
            plt.close(fig)

        fig2 = plt.figure()
        try:
            artist2 = add_osm_attribution(fig2)
            self.assertEqual(artist2.get_text(), OSM_ATTRIBUTION)
            self.assertIn(OSM_ATTRIBUTION, [t.get_text() for t in fig2.texts])
        finally:
            plt.close(fig2)

    def test_save_attributed_graph_writes_png_with_attribution_and_closes_fig(self):
        g = _tiny_drive_graph()
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "tiny_graph.png"
            with patch("REQreate.map_attribution.add_osm_attribution", wraps=add_osm_attribution) as spy:
                result = save_attributed_graph(g, str(out_png), dpi=72, node_size=10)
            self.assertEqual(result, str(out_png))
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 0)
            spy.assert_called_once()
        self.assertEqual(plt.get_fignums(), [])

    def test_isa_set_plot_requests_attaches_attribution(self):
        mod = _load_plot_requests()
        origins = np.array([[55.66, 12.52], [55.67, 12.53], [55.68, 12.54], [55.69, 12.55], [55.70, 12.56]])
        dests = origins + 0.01
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "smoke.png"
            with patch("REQreate.map_attribution.add_osm_attribution", wraps=add_osm_attribution) as spy:
                mod.plot("ISA_test", origins, dests, out_png, sample=3, seed=1)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 0)
            spy.assert_called_once()

    def test_no_unattributed_ox_plot_graph_save_true_in_reqreate(self):
        pattern = re.compile(r"ox\.plot_graph\([^\n]*save\s*=\s*True")
        offenders = []
        for py_file in (REPO / "REQreate").rglob("*.py"):
            for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if pattern.search(line):
                    offenders.append(f"{py_file.relative_to(REPO)}:{lineno}")
        self.assertEqual(offenders, [], f"Found unattributed ox.plot_graph(..., save=True): {offenders}")


if __name__ == "__main__":
    unittest.main()
