"""The Tkinter desktop app, driven without a person.

Needs a display: CI runs the tests under xvfb-run. Without one (or without
Tkinter) they are skipped.
"""

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import tkinter as tk
    _root = tk.Tk()
    _root.destroy()
    DISPLAY_ERROR = None
except Exception as error:  # ImportError without Tkinter, TclError without a display
    DISPLAY_ERROR = str(error)

from REQreate.webapp.attribute_library import get_required_attributes


def make_network(directory, name):
    pickle_dir = Path(directory) / name / "pickle"
    pickle_dir.mkdir(parents=True)
    (pickle_dir / f"{name}.network.class.pkl").write_bytes(b"network")


def make_instance(directory, name):
    instance = Path(directory) / name
    (instance / "csv_format").mkdir(parents=True, exist_ok=True)
    (instance / "csv").mkdir(exist_ok=True)
    (instance / "csv_format" / "requests.csv").write_text(
        "origin,destination,pickup_from,dropoff_to\n"
        '"[50.85, 5.69]","[50.84, 5.70]",25200,26000\n'
        '"[50.86, 5.68]","[50.83, 5.71]",25300,26100\n'
    )
    (instance / "csv" / "City.stations.csv").write_text("station_id,lat,lon\n1,50.85,5.69\n2,50.84,5.70\n")
    (instance / "csv" / "City.hospitals.csv").write_text("hospital_name,amenity_type,lat,lon\nMUMC,hospital,50.83,5.71\n")
    return instance


def fake_queue(jobs=()):
    queue = MagicMock()
    queue.paused = False
    queue.jobs.return_value = list(jobs)
    queue.tail.return_value = "line one\nline two\n"
    queue.submit_generate.return_value = ({"id": "job"}, 1)
    queue.submit_network.return_value = ({"id": "net"}, 2)
    return queue


@unittest.skipIf(DISPLAY_ERROR is not None, f"no Tk display: {DISPLAY_ERROR}")
class DesktopAppTests(unittest.TestCase):
    def setUp(self):
        from REQreate.webapp.app import ReqreateApp
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name).resolve()
        previous = os.getcwd()
        os.chdir(self.directory)
        self.addCleanup(os.chdir, previous)
        self.queue = fake_queue()
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.make_app = lambda: ReqreateApp(self.root, self.directory, job_queue=self.queue)
        # No map tiles in tests: the tile threads would reach for the internet.
        for method in ("pre_cache", "load_images_background"):
            patcher = patch(f"tkintermapview.TkinterMapView.{method}", lambda self: None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def pump(self):
        self.root.update()

    def test_without_networks_new_instance_points_to_networks(self):
        app = self.make_app()
        page = app.pages["New instance"]
        self.assertTrue(page.no_networks.winfo_manager())
        self.assertFalse(page.form.winfo_manager())

    def test_generate_saves_config_and_queues_it(self):
        make_network(self.directory, "Antwerp, Belgium")
        app = self.make_app()
        page = app.pages["New instance"]
        self.assertEqual(page.network.get(), "Antwerp, Belgium")
        page.num_requests.set("25")
        page.start_time.set("9:15")
        page.end_time.set("10:45")
        page.submit()

        config_path = self.directory / "examples/webapp_instances/Antwerp_Belgium_DARP_25req.json"
        config = json.loads(config_path.read_text())
        self.queue.submit_generate.assert_called_once_with(str(config_path), configuration=config)
        self.assertEqual(config["network"], "Antwerp, Belgium")
        self.assertEqual(config["requests"], 25)
        parameters = {p["name"]: p["value"] for p in config["parameters"] if "value" in p}
        self.assertEqual(parameters["min_early_departure"], 9.25)
        self.assertEqual(page.result.kind, "success")
        self.assertIn("position 1", page.result.text)
        self.assertEqual(page.last_config, config)

    def test_invalid_input_is_reported_and_not_queued(self):
        make_network(self.directory, "Test City")
        app = self.make_app()
        page = app.pages["New instance"]
        for field, value, message in (
            (page.end_time, "06:00", "End time must be after start time."),
            (page.num_requests, "lots", "Number of requests must be a whole number."),
            (page.num_requests, "0", "Number of requests must be at least 1."),
        ):
            with self.subTest(message=message):
                page.end_time.set("08:00")
                page.num_requests.set("10")
                field.set(value)
                page.submit()
                self.assertEqual(page.result.kind, "error")
                self.assertEqual(page.result.text, message)
        self.queue.submit_generate.assert_not_called()

    def test_output_folder_name_cannot_leave_the_config_folder(self):
        make_network(self.directory, "Test City")
        app = self.make_app()
        page = app.pages["New instance"]
        page.output_name.set("../../escaped")
        page.submit()
        configs = list((self.directory / "examples" / "webapp_instances").glob("*.json"))
        self.assertEqual([c.name for c in configs], ["escaped_DARP_10req.json"])
        self.assertFalse((self.directory.parent / "escaped_DARP_10req.json").exists())

    def test_problem_types_attributes_and_patient_info(self):
        make_network(self.directory, "Test City")
        app = self.make_app()
        page = app.pages["New instance"]
        for problem in ("DARP", "ODBRP", "Patient Transport"):
            with self.subTest(problem=problem):
                page.problem_type.set(problem)
                page.on_problem_change()
                self.pump()
                self.assertEqual(sorted(page.selected_attributes()), sorted(get_required_attributes(problem)))
                self.assertEqual(bool(page.patient_info.winfo_manager()), problem == "Patient Transport")
                self.assertIn(problem, page.attributes_section._title)
        # Required attributes stay in even if their box is cleared.
        for var in page.attribute_vars["ODBRP"].values():
            var.set(False)
        page.problem_type.set("ODBRP")
        page.on_problem_change()
        self.assertEqual(sorted(page.selected_attributes()), sorted(get_required_attributes("ODBRP")))

    def test_custom_attribute_goes_into_the_config(self):
        make_network(self.directory, "Test City")
        app = self.make_app()
        page = app.pages["New instance"]
        page.add_custom()
        self.assertEqual(page.custom_message.text, "Enter an attribute name.")
        page.custom_name.set("priority")
        page.custom_type.set("integer")
        page.render_custom_fields()
        page.custom_loc.set("1")
        page.custom_scale.set("4")
        page.add_custom()
        self.assertEqual(page.custom_section._title, "Custom attributes (1 added)")
        page.submit()
        config = self.queue.submit_generate.call_args.kwargs["configuration"]
        custom = next(a for a in config["attributes"] if a["name"] == "priority")
        self.assertEqual(custom["pdf"], [{"type": "uniform", "loc": 1.0, "scale": 4.0}])
        page.remove_custom(0)
        self.assertEqual(page.custom_attrs, [])

    def test_networks_page_lists_and_queues_downloads(self):
        make_network(self.directory, "Maastricht")
        app = self.make_app()
        app.show_page("Networks")
        page = app.pages["Networks"]
        self.assertEqual(page.table.rows()[0][0], "Maastricht")
        page.submit()
        self.assertEqual(page.message.text, "Enter a place or network name.")
        page.place_name.set("Leuven")
        page.source.set("Point and radius")
        page.areas.insert("1.0", "R123\n\nLeuven\n")
        page.submit()
        self.queue.submit_network.assert_called_once_with(
            "Leuven", point=(4.4777, 50.9307), dist=1000, fixed_lines=None, areas=["R123", "Leuven"])
        self.assertIn("position 2", page.message.text)

    def test_find_place_shows_matches(self):
        app = self.make_app()
        app.show_page("Networks")
        page = app.pages["Networks"]
        page.show_matches([("Leuven", [("R1", "boundary/administrative", "Leuven, Belgium")], None),
                           ("Nowhere", [], None), ("Broken", None, RuntimeError("offline"))])
        texts = [child for child in page.matches.winfo_children()]
        self.assertEqual(len(texts), 6)

    def test_queue_page_shows_jobs_and_live_log(self):
        now = datetime.now(timezone.utc)
        self.queue.jobs.return_value = [{
            "id": "abcdef123456", "type": "generate",
            "parameters": {"network": "City", "config": "/x/City_DARP_10req.json"},
            "status": "running", "created": now.isoformat(), "started": (now - timedelta(seconds=5)).isoformat(),
            "finished": None, "exit_code": None,
        }]
        app = self.make_app()
        app.show_page("Queue")
        page = app.pages["Queue"]
        self.assertEqual(page.table.rows()[0][:4], ("abcdef12", "generate", "City / City_DARP_10req.json", "running"))
        self.assertEqual(page.log.get("1.0", "end-1c"), "line one\nline two\n")
        self.assertIn("Live log", page.log_title.cget("text"))
        with patch("REQreate.webapp.app.messagebox.askyesno", return_value=True):
            page.cancel()
        self.queue.cancel.assert_called_once_with("abcdef123456")
        page.resume()
        self.queue.resume.assert_called_once_with()
        page.clear_finished()
        self.queue.clear_finished.assert_called_once_with()

    def test_instances_page_tabs(self):
        make_instance(self.directory, "City")
        app = self.make_app()
        app.show_page("Instances")
        page = app.pages["Instances"]
        self.assertEqual(page.picker.get(), "City · 1 file · with requests")
        self.assertEqual(page.rows_metric.value.cget("text"), "2")
        self.assertEqual(len(page.network_tiles.winfo_children()), 2)

        page.show_stations.set(True)
        page.show_hospitals.set(True)
        page.tabs.select(1)
        self.pump()
        widget = page._map_widget
        self.assertIsNotNone(widget)
        # 2 origins, 2 destinations, 2 stations, 1 hospital; 2 lines.
        self.assertEqual(len(widget.canvas_marker_list), 7)
        self.assertEqual(len(widget.canvas_path_list), 2)
        self.assertIn("Requests 2", page.map_stats.cget("text"))

        page.tabs.select(2)
        self.pump()
        self.assertIsNotNone(page._heatmap_figure)
        page.heatmap_layer.set("both")
        page.render_heatmap()
        self.assertEqual(page._heatmap_figure.axes[0].collections[0].get_array().sum(), 4)

        page.tabs.select(3)
        self.pump()
        self.assertEqual(page.files_table.rows()[0][0], "requests.csv")
        target = self.directory / "out.zip"
        with patch("REQreate.webapp.app.filedialog.asksaveasfilename", return_value=str(target)):
            page.export_zip()
        self.assertTrue(target.is_file())

    def test_documentation_and_navigation(self):
        app = self.make_app()
        for name in ("Networks", "Queue", "Instances", "Documentation", "New instance"):
            app.show_page(name)
            self.assertEqual(app.current, name)
            self.assertEqual(str(app.nav[name].cget("style")), "NavCurrent.TButton")
        text = app.pages["Documentation"].text.get("1.0", "end")
        self.assertIn("Quick start", text)
        self.assertNotIn("streamlit", text.lower())

    def test_close_asks_while_a_job_runs(self):
        self.queue.jobs.return_value = [{"status": "running"}]
        app = self.make_app()
        with patch("REQreate.webapp.app.messagebox.askokcancel", return_value=False) as ask:
            app.on_close()
        ask.assert_called_once()
        self.assertTrue(self.root.winfo_exists())

    def test_unexpected_errors_are_logged(self):
        app = self.make_app()
        try:
            raise RuntimeError("boom")
        except RuntimeError as error:
            with patch("REQreate.webapp.app.messagebox.showerror") as show:
                app.report_error(type(error), error, error.__traceback__)
        self.assertIn("boom", show.call_args.args[1])
        self.assertIn("RuntimeError: boom", (self.directory / "reqreate-app.log").read_text())


if __name__ == "__main__":
    unittest.main()
