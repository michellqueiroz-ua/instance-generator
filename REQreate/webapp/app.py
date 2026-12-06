"""REQreate desktop app (Tkinter), launched by ``reqreate app``.

Five pages, chosen in the sidebar: New instance, Networks, Queue, Instances
and Documentation. Everything runs on this machine, in the folder the app was
started from: networks and instances are folders there, and downloads and
generations run one at a time through the job queue (queue/ in that folder).
"""

import json
import os
import queue as thread_queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from REQreate import __version__
from REQreate.webapp import theme
from REQreate.webapp.attribute_library import get_attributes_for_problem, get_required_attributes
from REQreate.webapp.core import (
    CONFIG_DIR,
    PROBLEM_TYPES,
    QUEUE_COLUMNS,
    REQUEST_COLUMNS,
    InstanceSettings,
    build_instance_config,
    config_filename,
    custom_attribute_entry,
    find_instance_folders,
    find_network_files,
    format_size,
    has_request_columns,
    list_csv_files,
    list_request_files,
    load_network_csv,
    other_instance_folders,
    parse_clock,
    prepare_requests_for_map,
    queue_rows,
    request_statistics,
    save_config,
    write_zip,
)
from REQreate.webapp.map_utils import (
    HEATMAP_LAYERS,
    bounding_box,
    density_figure,
    heatmap_points,
    request_map_layers,
)
from REQreate.webapp.network_utils import list_networks
from REQreate.webapp.widgets import (
    Collapsible,
    DataTable,
    Metric,
    Notice,
    ScrollableFrame,
    apply_style,
    draw_route_mark,
    labelled,
)

PAGES = ["New instance", "Networks", "Queue", "Instances", "Documentation"]
REFRESH_MS = 3000
TILE_SERVER = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = f"REQreate/{__version__} (+https://github.com/michellqueiroz-ua/instance-generator)"

PATIENT_TRANSPORT_INFO = (
    "Patient transport generates non-urgent medical trips. Origins are random locations, standing "
    "for patient homes; destinations are hospitals and clinics from OpenStreetMap. Pickup windows "
    "are flexible with appointment deadlines, rides take at most 150% of the direct time, and "
    "service takes 3 to 5 minutes for patient assistance. The network needs hospital data: add it "
    'with python add_hospitals_to_existing_network.py "Location".'
)


def open_path(path):
    """Open a file or folder with the system's default application."""
    path = str(path)
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606 - opens the user's own folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def read_number(var, label, kind=int, minimum=None, maximum=None):
    """The value of a Tk variable as kind, or ValueError naming the field."""
    try:
        value = kind(var.get())
    except (tk.TclError, ValueError, TypeError):
        raise ValueError(f"{label} must be a {'whole ' if kind is int else ''}number.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")
    return value


class Page(ttk.Frame):
    """A page in the content area. on_show runs when it is opened, tick every
    few seconds while it is open."""

    title = ""
    caption = ""

    def __init__(self, master, app, scroll=False):
        super().__init__(master)
        self.app = app
        if scroll:
            self.scroller = ScrollableFrame(self)
            self.scroller.pack(fill="both", expand=True)
            self.body = ttk.Frame(self.scroller.body, padding=(32, 24, 32, 32))
            self.body.pack(fill="both", expand=True)
        else:
            self.scroller = None
            self.body = ttk.Frame(self, padding=(32, 24, 32, 24))
            self.body.pack(fill="both", expand=True)
        ttk.Label(self.body, text=self.title, style="Title.TLabel").pack(anchor="w")
        if self.caption:
            ttk.Label(self.body, text=self.caption, style="Caption.TLabel").pack(anchor="w", pady=(2, 16))

    def on_show(self):
        pass

    def tick(self):
        pass

    def section(self, text, top=16):
        ttk.Label(self.body, text=text, style="Heading.TLabel").pack(anchor="w", pady=(top, 6))


# --------------------------------------------------------------------------
# New instance


class NewInstancePage(Page):
    title = "New instance"
    caption = "Synthetic passenger requests on a network you have downloaded"

    def __init__(self, master, app):
        super().__init__(master, app, scroll=True)
        body = self.body
        self.problem_type = tk.StringVar(value=PROBLEM_TYPES[0])
        self.network = tk.StringVar()
        self.num_requests = tk.StringVar(value="10")
        self.start_time = tk.StringVar(value="07:00")
        self.end_time = tk.StringVar(value="08:00")
        self.output_name = tk.StringVar()
        self.replicate_num = tk.StringVar(value="1")
        self.vehicle_speed = tk.StringVar(value="20.0")
        self.walk_speed = tk.StringVar(value="5.0")
        self.max_walking_distance = tk.StringVar(value="1000")
        self.dynamism = tk.DoubleVar(value=0.0)
        self.max_delay = tk.StringVar(value="600")
        self.reaction_time = tk.StringVar(value="120")
        self.use_travel_time = tk.BooleanVar(value=True)
        self.compute_zone_probabilities = tk.BooleanVar(value=False)
        self.attribute_vars = {}  # problem type -> {attribute: BooleanVar}
        self.custom_attrs = []
        self.last_config = None

        self.no_networks = ttk.Frame(body)
        notice = Notice(self.no_networks)
        notice.show("No networks yet: download one on the Networks page.", "info")
        notice.pack(fill="x")
        ttk.Button(self.no_networks, text="Open Networks",
                   command=lambda: app.show_page("Networks")).pack(anchor="w", pady=(8, 0))

        self.form = ttk.Frame(body)
        form = self.form
        problem = labelled(form, "Problem type", lambda f: ttk.Combobox(
            f, textvariable=self.problem_type, values=PROBLEM_TYPES, state="readonly", width=28),
            "DARP: origin and destination coordinates (general ride-sharing). ODBRP: bus stops as "
            "origin and destination. Patient transport: non-urgent medical trips to hospitals.")
        problem.pack(anchor="w")
        problem.widget.bind("<<ComboboxSelected>>", lambda e: self.on_problem_change())
        self.patient_info = Notice(form)
        self.patient_info.show(PATIENT_TRANSPORT_INFO, "info")

        self.instance_heading = ttk.Label(form, text="Instance", style="Heading.TLabel")
        self.instance_heading.pack(anchor="w", pady=(18, 6))
        grid = ttk.Frame(form)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="col")
        self.network_box = labelled(grid, "Network", lambda f: ttk.Combobox(
            f, textvariable=self.network, state="readonly"), "Choose a network built on the Networks page")
        self.network_box.grid(row=0, column=0, sticky="ew", padx=(0, 12), pady=4)
        labelled(grid, "Number of requests", lambda f: ttk.Spinbox(
            f, textvariable=self.num_requests, from_=1, to=1_000_000, increment=1),
            "Total passenger requests to generate").grid(row=1, column=0, sticky="ew", padx=(0, 12), pady=4)
        labelled(grid, "Start time", lambda f: ttk.Entry(f, textvariable=self.start_time),
                 "Earliest request arrival time, HH:MM").grid(row=0, column=1, sticky="ew", pady=4)
        labelled(grid, "End time", lambda f: ttk.Entry(f, textvariable=self.end_time),
                 "Latest request arrival time, HH:MM").grid(row=1, column=1, sticky="ew", pady=4)

        self.generate_button = ttk.Button(form, text="Generate instance", style="Accent.TButton", command=self.submit)
        self.generate_button.pack(fill="x", pady=(14, 4))
        ttk.Label(form, text="Everything else uses default values. Open the sections below to change them.",
                  style="Caption.TLabel").pack(anchor="w")
        self.result = Notice(form)
        self.result_actions = ttk.Frame(form)
        ttk.Button(self.result_actions, text="Configuration JSON", command=self.show_config).pack(side="left")
        ttk.Button(self.result_actions, text="Open Queue",
                   command=lambda: app.show_page("Queue")).pack(side="left", padx=(8, 0))
        self.sections_anchor = ttk.Frame(form, height=8)
        self.sections_anchor.pack(fill="x")

        output = Collapsible(form, "Output and replicates")
        output.pack(fill="x", pady=(8, 0))
        g = self._grid(output.body)
        labelled(g, "Output folder name", lambda f: ttk.Entry(f, textvariable=self.output_name),
                 "Defaults to the network name").grid(row=0, column=0, sticky="ew", padx=(0, 12))
        labelled(g, "Replicate number", lambda f: ttk.Spinbox(
            f, textvariable=self.replicate_num, from_=0, to=1_000_000),
            "Also the random seed: the same settings and number give the same instance").grid(
            row=0, column=1, sticky="ew")

        vehicle = Collapsible(form, "Vehicle and walking")
        vehicle.pack(fill="x")
        g = self._grid(vehicle.body)
        labelled(g, "Vehicle speed (km/h)", lambda f: ttk.Spinbox(
            f, textvariable=self.vehicle_speed, from_=5, to=200, increment=5),
            "Average vehicle speed for travel times").grid(row=0, column=0, sticky="ew", padx=(0, 12), pady=4)
        labelled(g, "Walking speed (km/h)", lambda f: ttk.Spinbox(
            f, textvariable=self.walk_speed, from_=1, to=10, increment=0.5),
            "Average walking speed for passengers").grid(row=0, column=1, sticky="ew", pady=4)
        labelled(g, "Max walking distance (m)", lambda f: ttk.Spinbox(
            f, textvariable=self.max_walking_distance, from_=100, to=10000, increment=100),
            "Furthest passengers walk to or from a bus stop").grid(row=1, column=0, sticky="ew", padx=(0, 12),
                                                                   pady=4)
        ttk.Label(vehicle.body, text="Bus stations, schools and hospitals come from OpenStreetMap automatically",
                  style="Caption.TLabel").pack(anchor="w", pady=(6, 0))

        advanced = Collapsible(form, "Advanced settings")
        advanced.pack(fill="x")
        g = self._grid(advanced.body)
        dyn = ttk.Frame(g)
        ttk.Label(dyn, text="Dynamism").pack(anchor="w")
        row = ttk.Frame(dyn)
        row.pack(fill="x", pady=(2, 0))
        self.dynamism_label = ttk.Label(row, text="0.0", width=4)
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.dynamism, command=self._snap_dynamism).pack(
            side="left", fill="x", expand=True)
        self.dynamism_label.pack(side="left", padx=(8, 0))
        ttk.Label(dyn, text="Share of requests that arrive during operation: 0 all known in advance, "
                            "1 all arrive in real time", style="Muted.TLabel", wraplength=340,
                  justify="left").pack(anchor="w")
        dyn.grid(row=0, column=0, sticky="ew", padx=(0, 12), pady=4)
        labelled(g, "Reaction time (seconds)", lambda f: ttk.Spinbox(
            f, textvariable=self.reaction_time, from_=0, to=86400, increment=30),
            "Time between request arrival and desired pickup; lower is more urgent").grid(
            row=0, column=1, sticky="ew", pady=4)
        labelled(g, "Max delay (seconds)", lambda f: ttk.Spinbox(
            f, textvariable=self.max_delay, from_=0, to=86400, increment=60),
            "Extra ride time allowed over the direct trip").grid(row=1, column=0, sticky="ew", padx=(0, 12),
                                                                 pady=4)
        checks = ttk.Frame(advanced.body)
        checks.pack(fill="x", pady=(6, 0))
        ttk.Checkbutton(checks, text="Use travel time matrix (recommended for accuracy)",
                        variable=self.use_travel_time).pack(anchor="w")
        ttk.Checkbutton(checks, text="Compute zone travel probabilities",
                        variable=self.compute_zone_probabilities).pack(anchor="w")
        ttk.Label(checks, text="Downloads points of interest from OpenStreetMap (can add tens of minutes for a "
                               "large city) and writes zone ranks and travel probabilities to the csv folder. "
                               "Not needed for uniform request generation.", style="Muted.TLabel",
                  wraplength=700, justify="left").pack(anchor="w", padx=(24, 0))

        self.attributes_section = Collapsible(form, "Request attributes")
        self.attributes_section.pack(fill="x")
        self.show_descriptions = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.attributes_section.body, text="Show attribute descriptions",
                        variable=self.show_descriptions, command=self.render_attributes).pack(anchor="w")
        ttk.Label(self.attributes_section.body, text="Required attributes are always included.",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.attributes_frame = ttk.Frame(self.attributes_section.body)
        self.attributes_frame.pack(fill="x")

        self.custom_section = Collapsible(form, "Custom attributes")
        self.custom_section.pack(fill="x")
        self._build_custom_builder(self.custom_section.body)

        self.on_problem_change()

    @staticmethod
    def _grid(master):
        grid = ttk.Frame(master)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="col")
        return grid

    def _snap_dynamism(self, _value):
        value = round(float(self.dynamism.get()) * 10) / 10
        self.dynamism.set(value)
        self.dynamism_label.configure(text=f"{value:.1f}")

    # Problem type and attributes ------------------------------------------

    def on_problem_change(self):
        problem = self.problem_type.get()
        if problem == "Patient Transport":
            self.patient_info.pack(fill="x", pady=(10, 0), before=self.instance_heading)
        else:
            self.patient_info.pack_forget()
        self.attributes_section.set_title(f"Request attributes ({problem})")
        if problem not in self.attribute_vars:
            required = set(get_required_attributes(problem))
            self.attribute_vars[problem] = {
                name: tk.BooleanVar(value=name in required) for name in get_attributes_for_problem(problem)
            }
        self.render_attributes()

    def render_attributes(self):
        for child in self.attributes_frame.winfo_children():
            child.destroy()
        problem = self.problem_type.get()
        available = get_attributes_for_problem(problem)
        required = set(get_required_attributes(problem))
        for name, info in available.items():
            row = ttk.Frame(self.attributes_frame)
            row.pack(fill="x", anchor="w")
            check = ttk.Checkbutton(row, text=name, variable=self.attribute_vars[problem][name])
            check.pack(side="left")
            if name in required:
                check.state(["disabled"])
                ttk.Label(row, text="required", style="Muted.TLabel").pack(side="left", padx=(8, 0))
            if self.show_descriptions.get():
                ttk.Label(self.attributes_frame, text=info["description"], style="Muted.TLabel",
                          wraplength=700, justify="left").pack(anchor="w", padx=(24, 0), pady=(0, 4))

    def selected_attributes(self):
        problem = self.problem_type.get()
        required = set(get_required_attributes(problem))
        return [name for name, var in self.attribute_vars[problem].items() if var.get() or name in required]

    # Custom attributes ----------------------------------------------------

    def _build_custom_builder(self, master):
        self.custom_list = ttk.Frame(master)
        self.custom_list.pack(fill="x")
        ttk.Label(master, text="Add a custom attribute", style="Strong.TLabel").pack(anchor="w", pady=(4, 4))
        self.custom_name = tk.StringVar()
        self.custom_type = tk.StringVar(value="integer")
        self.use_expression = tk.BooleanVar(value=False)
        self.custom_unit = tk.StringVar()
        self.custom_unit_value = tk.StringVar()
        self.custom_expression = tk.StringVar()
        self.custom_distribution = tk.StringVar(value="uniform")
        self.custom_loc = tk.StringVar(value="0.0")
        self.custom_scale = tk.StringVar(value="1.0")
        self.custom_n_locations = tk.StringVar(value="2")
        self.custom_method = tk.StringVar(value="random")
        g = self._grid(master)
        labelled(g, "Attribute name", lambda f: ttk.Entry(f, textvariable=self.custom_name),
                 "For example patient_priority").grid(row=0, column=0, sticky="ew", padx=(0, 12), pady=4)
        type_box = labelled(g, "Type", lambda f: ttk.Combobox(
            f, textvariable=self.custom_type, state="readonly",
            values=["integer", "real", "location", "array_primitives", "array_locations"]))
        type_box.grid(row=0, column=1, sticky="ew", pady=4)
        type_box.widget.bind("<<ComboboxSelected>>", lambda e: self.render_custom_fields())
        description = ttk.Frame(master)
        description.pack(fill="x", pady=4)
        ttk.Label(description, text="Description").pack(anchor="w")
        self.custom_description = tk.Text(description, height=3, wrap="word", relief="flat", borderwidth=0, padx=6, pady=4,
                                          highlightthickness=1, highlightbackground=theme.BORDER,
                                          highlightcolor=theme.ACCENT, font=self.app.fonts.body,
                                          background=theme.SURFACE, foreground=theme.INK)
        self.custom_description.pack(fill="x", pady=(2, 0))
        self.custom_fields = ttk.Frame(master)
        self.custom_fields.pack(fill="x")
        ttk.Button(master, text="Add attribute", command=self.add_custom).pack(anchor="w", pady=(8, 0))
        self.custom_message = Notice(master)
        self.render_custom_fields()

    def render_custom_fields(self):
        for child in self.custom_fields.winfo_children():
            child.destroy()
        attr_type = self.custom_type.get()
        frame = self.custom_fields
        if attr_type in ("integer", "real"):
            units = ["", "time_unit", "length_unit"] if attr_type == "integer" else ["", "speed_unit"]
            values = ["s", "m", "km"] if attr_type == "integer" else ["mps", "kmh"]
            if self.custom_unit.get() not in units:
                self.custom_unit.set("")
            if self.custom_unit_value.get() not in values:
                self.custom_unit_value.set(values[0])
            g = self._grid(frame)
            labelled(g, "Unit", lambda f: ttk.Combobox(f, textvariable=self.custom_unit, values=units,
                                                       state="readonly")).grid(row=0, column=0, sticky="ew",
                                                                               padx=(0, 12), pady=4)
            labelled(g, "Unit value", lambda f: ttk.Combobox(f, textvariable=self.custom_unit_value,
                                                             values=values, state="readonly")).grid(
                row=0, column=1, sticky="ew", pady=4)
            ttk.Checkbutton(frame, text="Use an expression instead of a distribution",
                            variable=self.use_expression, command=self.render_custom_fields).pack(anchor="w")
            if self.use_expression.get():
                labelled(frame, "Expression", lambda f: ttk.Entry(f, textvariable=self.custom_expression),
                         "For example drivingDuration * 2").pack(fill="x", pady=4)
            else:
                g = self._grid(frame)
                g.columnconfigure(2, weight=1, uniform="col")
                labelled(g, "Distribution", lambda f: ttk.Combobox(
                    f, textvariable=self.custom_distribution, values=["uniform", "normal"], state="readonly")).grid(
                    row=0, column=0, sticky="ew", padx=(0, 12), pady=4)
                labelled(g, "Location (loc)", lambda f: ttk.Entry(f, textvariable=self.custom_loc)).grid(
                    row=0, column=1, sticky="ew", padx=(0, 12), pady=4)
                labelled(g, "Scale", lambda f: ttk.Entry(f, textvariable=self.custom_scale)).grid(
                    row=0, column=2, sticky="ew", pady=4)
        elif attr_type == "location":
            ttk.Label(frame, text="Location attributes are generated from the network.",
                      style="Caption.TLabel").pack(anchor="w", pady=4)
        elif attr_type == "array_primitives":
            labelled(frame, "Expression", lambda f: ttk.Entry(f, textvariable=self.custom_expression),
                     "For example stops(origin)").pack(fill="x", pady=4)
        elif attr_type == "array_locations":
            g = self._grid(frame)
            labelled(g, "Number of locations (N)", lambda f: ttk.Spinbox(
                f, textvariable=self.custom_n_locations, from_=1, to=1000)).grid(row=0, column=0, sticky="ew",
                                                                                 padx=(0, 12), pady=4)
            labelled(g, "Generation method", lambda f: ttk.Combobox(
                f, textvariable=self.custom_method, values=["random", "clustered"], state="readonly")).grid(
                row=0, column=1, sticky="ew", pady=4)

    def add_custom(self):
        name = self.custom_name.get().strip()
        try:
            if not name:
                raise ValueError("Enter an attribute name.")
            attr_type = self.custom_type.get()
            fields = {}
            if attr_type in ("integer", "real"):
                fields["use_expression"] = self.use_expression.get()
                if self.custom_unit.get():
                    fields["unit"] = self.custom_unit.get()
                    fields["unit_value"] = self.custom_unit_value.get()
                if fields["use_expression"]:
                    fields["expression"] = self.custom_expression.get().strip()
                else:
                    fields["distribution"] = self.custom_distribution.get()
                    fields["loc"] = read_number(self.custom_loc, "Location (loc)", float)
                    fields["scale"] = read_number(self.custom_scale, "Scale", float)
            elif attr_type == "array_primitives":
                fields["expression"] = self.custom_expression.get().strip()
            elif attr_type == "array_locations":
                fields["n_locations"] = read_number(self.custom_n_locations, "Number of locations", int, 1)
                fields["method"] = self.custom_method.get()
        except ValueError as error:
            self.custom_message.show(str(error), "error")
            self.custom_message.pack(fill="x", pady=(8, 0))
            return
        description = self.custom_description.get("1.0", "end").strip()
        self.custom_attrs.append(custom_attribute_entry(name, attr_type, description, **fields))
        self.custom_name.set("")
        self.custom_description.delete("1.0", "end")
        self.custom_message.show(f"Added {name}", "success")
        self.custom_message.pack(fill="x", pady=(8, 0))
        self.render_custom_list()

    def remove_custom(self, index):
        self.custom_attrs.pop(index)
        self.render_custom_list()

    def render_custom_list(self):
        for child in self.custom_list.winfo_children():
            child.destroy()
        count = len(self.custom_attrs)
        self.custom_section.set_title("Custom attributes" + (f" ({count} added)" if count else ""))
        if not count:
            return
        ttk.Label(self.custom_list, text="Added", style="Strong.TLabel").pack(anchor="w")
        for index, attr in enumerate(self.custom_attrs):
            row = ttk.Frame(self.custom_list)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=f"{attr['name']} ({attr['type']})", font=self.app.fonts.code).pack(side="left")
            ttk.Button(row, text="Remove", command=lambda i=index: self.remove_custom(i)).pack(side="right")
        ttk.Separator(self.custom_list).pack(fill="x", pady=(6, 6))

    # Submit -----------------------------------------------------------------

    def collect_settings(self):
        """InstanceSettings from the form, or ValueError with a message for the user."""
        network = self.network.get()
        if not network:
            raise ValueError("Choose a network.")
        start = parse_clock(self.start_time.get())
        end = parse_clock(self.end_time.get())
        if end <= start:
            raise ValueError("End time must be after start time.")
        selected = self.selected_attributes()
        missing = [a for a in get_required_attributes(self.problem_type.get()) if a not in selected]
        if missing:
            raise ValueError(f"Missing required attributes: {', '.join(missing)}")
        return InstanceSettings(
            problem_type=self.problem_type.get(),
            network=network,
            num_requests=read_number(self.num_requests, "Number of requests", int, 1),
            start_time=start,
            end_time=end,
            selected_attributes=selected,
            custom_attribute_templates=[attr["template"] for attr in self.custom_attrs],
            output_name=self.output_name.get().strip(),
            replicate_num=read_number(self.replicate_num, "Replicate number", int, 0),
            vehicle_speed=read_number(self.vehicle_speed, "Vehicle speed", float, 5.0),
            walk_speed=read_number(self.walk_speed, "Walking speed", float, 1.0),
            max_walking_distance=read_number(self.max_walking_distance, "Max walking distance", int, 100),
            dynamism=round(float(self.dynamism.get()), 1),
            max_delay=read_number(self.max_delay, "Max delay", int, 0),
            reaction_time=read_number(self.reaction_time, "Reaction time", int, 0),
            use_travel_time=self.use_travel_time.get(),
            compute_zone_probabilities=self.compute_zone_probabilities.get(),
        )

    def _show_result(self, text, kind):
        self.result.show(text, kind)
        self.result.pack(fill="x", pady=(10, 0), before=self.sections_anchor)
        if kind == "success":
            self.result_actions.pack(anchor="w", pady=(6, 0), before=self.sections_anchor)
        else:
            self.result_actions.pack_forget()

    def submit(self):
        try:
            settings = self.collect_settings()
            config = build_instance_config(settings)
            config_path = save_config(config, config_filename(settings),
                                      os.path.join(self.app.working_directory, CONFIG_DIR))
        except ValueError as error:
            self._show_result(str(error), "error")
            return
        self.last_config = config
        try:
            _job, position = self.app.job_queue.submit_generate(config_path, configuration=config)
        except Exception as error:
            self._show_result(f"Configuration saved as {Path(config_path).name}, but it could not be added "
                              f"to the queue: {error}", "error")
            return
        self._show_result(f"Configuration saved as {Path(config_path).name} and added to the queue "
                          f"(position {position}). Follow progress on Queue and open the results in Instances.",
                          "success")

    def show_config(self):
        if self.last_config is None:
            return
        self.app.text_window("Configuration JSON", json.dumps(self.last_config, indent=2))

    def on_show(self):
        networks = [network["name"] for network in list_networks(self.app.working_directory)]
        self.network_box.widget.configure(values=networks)
        if self.network.get() not in networks:
            self.network.set(networks[0] if networks else "")
        if networks:
            self.no_networks.pack_forget()
            self.form.pack(fill="x")
        else:
            self.form.pack_forget()
            self.no_networks.pack(fill="x")


# --------------------------------------------------------------------------
# Networks


class NetworksPage(Page):
    title = "Networks"
    caption = "Road networks downloaded from OpenStreetMap, ready to generate instances on"

    def __init__(self, master, app):
        super().__init__(master, app, scroll=True)
        body = self.body
        self.empty = Notice(body)
        self.empty.show("No networks have been built yet.", "info")
        self.table = DataTable(body, height=4)
        self.table_anchor = ttk.Frame(body)
        self.table_anchor.pack(fill="x")

        self.section("Download network", top=20)
        self.place_name = tk.StringVar()
        self.source = tk.StringVar(value="Place name")
        self.lon = tk.StringVar(value="4.4777")
        self.lat = tk.StringVar(value="50.9307")
        self.dist = tk.StringVar(value="1000")
        self.fixed_lines = tk.StringVar(value="None")
        labelled(body, "Place or network name", lambda f: ttk.Entry(f, textvariable=self.place_name),
                 "For example Maastricht, Netherlands").pack(fill="x", pady=4)
        source = ttk.Frame(body)
        source.pack(fill="x", pady=4)
        ttk.Label(source, text="Build from").pack(anchor="w")
        for option in ("Place name", "Point and radius"):
            ttk.Radiobutton(source, text=option, value=option, variable=self.source,
                            command=self._render_source).pack(side="left", padx=(0, 16))
        self.point_frame = ttk.Frame(body)
        g = ttk.Frame(self.point_frame)
        g.pack(fill="x")
        g.columnconfigure((0, 1, 2), weight=1, uniform="col")
        labelled(g, "Longitude", lambda f: ttk.Entry(f, textvariable=self.lon)).grid(row=0, column=0, sticky="ew",
                                                                                    padx=(0, 12))
        labelled(g, "Latitude", lambda f: ttk.Entry(f, textvariable=self.lat)).grid(row=0, column=1, sticky="ew",
                                                                                   padx=(0, 12))
        labelled(g, "Radius (meters)", lambda f: ttk.Entry(f, textvariable=self.dist)).grid(row=0, column=2,
                                                                                           sticky="ew")
        self.areas_frame = ttk.Frame(body)
        self.areas_frame.pack(fill="x", pady=4)
        ttk.Label(self.areas_frame, text="Areas (optional, one per line)").pack(anchor="w")
        self.areas = tk.Text(self.areas_frame, height=4, wrap="none", relief="flat", borderwidth=0, padx=6, pady=4,
                             highlightthickness=1, highlightbackground=theme.BORDER, highlightcolor=theme.ACCENT, font=app.fonts.body, background=theme.SURFACE,
                             foreground=theme.INK)
        self.areas.pack(fill="x", pady=(2, 0))
        ttk.Label(self.areas_frame, text="Place names or OSM ids such as R12345 that together make the network "
                                         "area. Leave empty to use the name above. Use Find place to look up ids.",
                  style="Muted.TLabel", wraplength=700, justify="left").pack(anchor="w")
        labelled(body, "Public transport fixed lines", lambda f: ttk.Combobox(
            f, textvariable=self.fixed_lines, values=["None", "osm"], state="readonly", width=12)).pack(
            anchor="w", pady=4)
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Download network", style="Accent.TButton", command=self.submit).pack(side="left")
        self.find_button = ttk.Button(buttons, text="Find place", command=self.find_place)
        self.find_button.pack(side="left", padx=(8, 0))
        self.message = Notice(body)
        self.matches = ttk.Frame(body)
        self.matches.pack(fill="x", pady=(10, 0))
        self._results = thread_queue.Queue()

    def _render_source(self):
        if self.source.get() == "Point and radius":
            self.point_frame.pack(fill="x", pady=4, before=self.areas_frame)
        else:
            self.point_frame.pack_forget()

    def area_list(self):
        return [line.strip() for line in self.areas.get("1.0", "end").splitlines() if line.strip()]

    def _say(self, text, kind):
        self.message.show(text, kind)
        self.message.pack(fill="x", pady=(10, 0), before=self.matches)

    def submit(self):
        place = self.place_name.get().strip()
        if not place:
            self._say("Enter a place or network name.", "error")
            return
        point = dist = None
        try:
            if self.source.get() == "Point and radius":
                point = (read_number(self.lon, "Longitude", float, -180, 180),
                         read_number(self.lat, "Latitude", float, -90, 90))
                dist = read_number(self.dist, "Radius", int, 1)
            _job, position = self.app.job_queue.submit_network(
                place, point=point, dist=dist,
                fixed_lines=None if self.fixed_lines.get() == "None" else self.fixed_lines.get(),
                areas=self.area_list() or None,
            )
        except ValueError as error:
            self._say(str(error), "error")
            return
        except Exception as error:
            self._say(f"Could not add the network to the queue: {error}", "error")
            return
        self._say(f"Added to the queue (position {position}). Follow progress on Queue.", "success")

    def find_place(self):
        queries = self.area_list() or [self.place_name.get().strip()]
        if not any(queries):
            self._say("Enter a place name or an area to search for.", "error")
            return
        self.message.pack_forget()
        for child in self.matches.winfo_children():
            child.destroy()
        ttk.Label(self.matches, text="Searching OpenStreetMap…", style="Caption.TLabel").pack(anchor="w")
        self.find_button.state(["disabled"])

        def search():
            from REQreate.retrieve_network import suggest_places
            results = []
            for query in queries:
                try:
                    results.append((query, suggest_places(query), None))
                except Exception as error:
                    results.append((query, None, error))
            self._results.put(results)

        threading.Thread(target=search, daemon=True).start()
        self.after(200, self._poll_results)

    def _poll_results(self):
        try:
            results = self._results.get_nowait()
        except thread_queue.Empty:
            self.after(200, self._poll_results)
            return
        self.show_matches(results)

    def show_matches(self, results):
        self.find_button.state(["!disabled"])
        for child in self.matches.winfo_children():
            child.destroy()
        for query, matches, error in results:
            ttk.Label(self.matches, text=f"Matches for {query}", style="Strong.TLabel").pack(anchor="w",
                                                                                           pady=(8, 4))
            if error is not None:
                notice = Notice(self.matches)
                notice.show(f"Search for '{query}' failed: {error}", "error")
                notice.pack(fill="x")
            elif matches:
                table = DataTable(self.matches, height=min(len(matches), 6))
                table.set_rows(["OSM id", "Type", "Name"], matches)
                table.pack(fill="x")
            else:
                notice = Notice(self.matches)
                notice.show("No matches. Try the local-language name, or list the municipalities it covers.",
                            "warning")
                notice.pack(fill="x")

    def on_show(self):
        networks = list_networks(self.app.working_directory)
        if networks:
            self.empty.pack_forget()
            self.table.set_rows(["Network", "Last modified", "Folder size"],
                                [[n["name"], n["modified"], format_size(n["size_bytes"])] for n in networks])
            self.table.pack(fill="x", before=self.table_anchor)
        else:
            self.table.pack_forget()
            self.empty.pack(fill="x", before=self.table_anchor)


# --------------------------------------------------------------------------
# Queue


class QueuePage(Page):
    title = "Queue"
    caption = "Network downloads and instance generations run one at a time, in order"

    def __init__(self, master, app):
        super().__init__(master, app)
        body = self.body
        self.paused_notice = Notice(body)
        self.paused_notice.show("Saved jobs are paused after restart. Press Resume to run them.", "info")
        self.buttons = ttk.Frame(body)
        self.buttons.pack(fill="x", pady=(0, 10))
        ttk.Button(self.buttons, text="Resume", command=self.resume).pack(side="left")
        ttk.Button(self.buttons, text="Clear finished", command=self.clear_finished).pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(self.buttons, text="Cancel job", command=self.cancel)
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.empty = Notice(body)
        self.empty.show("No jobs yet. Download a network or generate an instance to add one.", "info")
        self.panes = ttk.PanedWindow(body, orient="vertical")
        self.table = DataTable(self.panes, height=8)
        self.table.tree.bind("<<TreeviewSelect>>", lambda e: self.refresh_log())
        log_frame = ttk.Frame(self.panes)
        self.log_title = ttk.Label(log_frame, text="Log", style="Strong.TLabel")
        self.log_title.pack(anchor="w", pady=(10, 4))
        self.log = tk.Text(log_frame, height=14, wrap="none", relief="flat", borderwidth=0, padx=8, pady=6,
                           highlightthickness=1, highlightbackground=theme.BORDER, highlightcolor=theme.BORDER,
                           font=app.fonts.code, background=theme.SURFACE, foreground=theme.INK, state="disabled")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.panes.add(self.table, weight=1)
        self.panes.add(log_frame, weight=2)
        self._jobs = []

    def selected_job(self):
        selection = self.table.tree.selection()
        if selection:
            for job in self._jobs:
                if job["id"] == selection[0]:
                    return job
        return next((job for job in self._jobs if job["status"] == "running"), None)

    def resume(self):
        self.app.job_queue.resume()
        self.tick()

    def clear_finished(self):
        self.app.job_queue.clear_finished()
        self.tick()

    def cancel(self):
        job = self.selected_job()
        if job is None or job["status"] not in {"queued", "running"}:
            return
        if job["status"] == "running" and not messagebox.askyesno(
                "Cancel job", f"Stop the running {job['type']} job {job['id'][:8]}? "
                              "Partial output files are left in place.", parent=self):
            return
        self.app.job_queue.cancel(job["id"])
        self.tick()

    def tick(self):
        job_queue = self.app.job_queue
        if job_queue.paused:
            self.paused_notice.pack(fill="x", pady=(0, 10), before=self.buttons)
        else:
            self.paused_notice.pack_forget()
        self._jobs = job_queue.jobs()
        if not self._jobs:
            self.panes.pack_forget()
            self.empty.pack(fill="x")
            self.cancel_button.state(["disabled"])
            return
        self.empty.pack_forget()
        self.panes.pack(fill="both", expand=True)
        rows = queue_rows(self._jobs, datetime.now(timezone.utc))
        self.table.set_rows(QUEUE_COLUMNS, rows, ids=[job["id"] for job in self._jobs])
        self.refresh_log()

    def refresh_log(self):
        job = self.selected_job()
        if job is None or job["status"] in {"queued"}:
            self.cancel_button.state(["!disabled"] if job else ["disabled"])
            self.log_title.configure(text="Log")
            text = "Select a job to see its log." if job is None else "Waiting to start…"
        else:
            self.cancel_button.state(["!disabled"] if job["status"] == "running" else ["disabled"])
            label = "Live log" if job["status"] == "running" else "Log"
            self.log_title.configure(text=f"{label} · {job['type']} {job['id'][:8]} · {job['status']}")
            text = self.app.job_queue.tail(job["id"]) or (
                "Waiting for output…" if job["status"] == "running" else "No output.")
        at_end = self.log.yview()[1] >= 0.999
        if self.log.get("1.0", "end-1c") != text:
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.insert("1.0", text)
            self.log.configure(state="disabled")
            if at_end:
                self.log.see("end")

    def on_show(self):
        self.tick()


# --------------------------------------------------------------------------
# Instances


class InstancesPage(Page):
    title = "Instances"
    caption = "Generated instances in this folder"

    def __init__(self, master, app):
        super().__init__(master, app)
        body = self.body
        self.instances = []
        self.instance = None
        self._map_widget = None
        self._map_icons = None
        self._heatmap_canvas = None
        self._heatmap_figure = None
        self._dirty = set()

        self.empty = Notice(body)
        self.empty.show("No instances yet. Generate one on the New instance page.", "info")
        self.content = ttk.Frame(body)
        top = ttk.Frame(self.content)
        top.pack(fill="x")
        self.choice = tk.StringVar()
        self.picker = ttk.Combobox(top, textvariable=self.choice, state="readonly", width=60)
        self.picker.pack(side="left")
        self.picker.bind("<<ComboboxSelected>>", lambda e: self.select_instance())
        ttk.Button(top, text="Refresh", command=self.on_show).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="Open folder", command=self.open_folder).pack(side="left", padx=(8, 0))

        self.tabs = ttk.Notebook(self.content)
        self.tabs.pack(fill="both", expand=True, pady=(12, 0))
        self.data_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        self.map_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        self.heatmap_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        self.files_tab = ttk.Frame(self.tabs, padding=(0, 12, 0, 0))
        for tab, label in ((self.data_tab, "Data"), (self.map_tab, "Map"), (self.heatmap_tab, "Heatmap"),
                           (self.files_tab, "Files")):
            self.tabs.add(tab, text=label)
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self.render_current_tab())
        self._build_data_tab()
        self._build_map_tab()
        self._build_heatmap_tab()
        self._build_files_tab()

    @staticmethod
    def describe(instance):
        status = "with requests" if instance["has_requests"] else "network only"
        files = f"{instance['csv_count']} file{'s' if instance['csv_count'] != 1 else ''}"
        return f"{instance['name']} · {files} · {status}"

    @property
    def csv_format_folder(self):
        return os.path.join(self.instance["path"], "csv_format")

    def on_show(self):
        self.instances = sorted(find_instance_folders(str(self.app.working_directory)),
                                key=lambda item: item["name"].casefold())
        if not self.instances:
            self.content.pack_forget()
            self.empty.pack(fill="x")
            return
        self.empty.pack_forget()
        self.content.pack(fill="both", expand=True)
        labels = [self.describe(instance) for instance in self.instances]
        self.picker.configure(values=labels)
        current = self.instance["name"] if self.instance else None
        index = next((i for i, item in enumerate(self.instances) if item["name"] == current), 0)
        self.picker.current(index)
        self.select_instance()

    def select_instance(self):
        self.instance = self.instances[self.picker.current()]
        self._dirty = {"data", "map", "heatmap", "files"}
        for box, var in ((self.map_file_box, self.map_file), (self.heatmap_file_box, self.heatmap_file)):
            files = list_request_files(self.csv_format_folder)
            box.configure(values=files)
            var.set(files[0] if files else "")
        self.render_current_tab()

    def render_current_tab(self):
        if self.instance is None:
            return
        name = ["data", "map", "heatmap", "files"][self.tabs.index(self.tabs.select())]
        if name in self._dirty:
            self._dirty.discard(name)
            getattr(self, f"render_{name}")()

    def open_folder(self):
        if self.instance:
            open_path(os.path.abspath(self.instance["path"]))

    # Data -------------------------------------------------------------------

    def _build_data_tab(self):
        tab = self.data_tab
        self.network_heading = ttk.Label(tab, text="Network data", style="Strong.TLabel")
        self.network_tiles = ttk.Frame(tab)
        self.data_anchor = ttk.Frame(tab)
        self.data_anchor.pack(fill="x")
        row = ttk.Frame(tab)
        row.pack(fill="x", pady=(0, 8))
        ttk.Label(row, text="File").pack(side="left")
        self.data_file = tk.StringVar()
        self.data_file_box = ttk.Combobox(row, textvariable=self.data_file, state="readonly", width=50)
        self.data_file_box.pack(side="left", padx=(8, 0))
        self.data_file_box.bind("<<ComboboxSelected>>", lambda e: self.show_csv(
            os.path.join(self.csv_format_folder, self.data_file.get())))
        self.save_csv_button = ttk.Button(row, text="Save CSV as…", command=self.save_csv)
        self.save_csv_button.pack(side="left", padx=(8, 0))
        self.data_message = Notice(tab)
        self.data_table = DataTable(tab, height=12)
        self.data_table.pack(fill="both", expand=True)
        self.data_caption = ttk.Label(tab, style="Caption.TLabel")
        self.data_caption.pack(anchor="w", pady=(4, 0))
        metrics = ttk.Frame(tab)
        metrics.pack(fill="x", pady=(10, 0))
        self.rows_metric = Metric(metrics, "Rows")
        self.columns_metric = Metric(metrics, "Columns")
        self.size_metric = Metric(metrics, "Size")
        for metric in (self.rows_metric, self.columns_metric, self.size_metric):
            metric.pack(side="left", padx=(0, 10))
        self._shown_csv = None

    def render_data(self):
        for child in self.network_tiles.winfo_children():
            child.destroy()
        network_files = find_network_files(os.path.join(self.instance["path"], "csv"))
        if network_files:
            self.network_heading.pack(anchor="w", before=self.data_anchor)
            self.network_tiles.pack(fill="x", pady=(4, 14), before=self.data_anchor)
            for label, path in network_files.items():
                try:
                    count = len(pd.read_csv(path))
                except Exception:
                    count = "Error"
                tile = Metric(self.network_tiles, label, count)
                tile.pack(side="left", padx=(0, 10))
                for widget in (tile, tile.caption, tile.value):
                    widget.bind("<Button-1>", lambda e, p=path: self.show_csv(p))
                    widget.configure(cursor="hand2")
        else:
            self.network_heading.pack_forget()
            self.network_tiles.pack_forget()
        files = sorted(list_csv_files(self.csv_format_folder))
        self.data_file_box.configure(values=files)
        if files:
            self.data_file.set(files[0])
            self.show_csv(os.path.join(self.csv_format_folder, files[0]))
        else:
            self.data_file.set("")
            self.show_csv(None)

    def show_csv(self, path):
        self._shown_csv = path
        if path is None:
            self.data_table.set_rows([], [])
            self.data_caption.configure(text="No CSV files in csv_format.")
            for metric in (self.rows_metric, self.columns_metric, self.size_metric):
                metric.set("—")
            self.save_csv_button.state(["disabled"])
            return
        try:
            df = pd.read_csv(path)
        except Exception as error:
            self.data_table.set_rows([], [])
            self.data_caption.configure(text=f"Could not load {os.path.basename(path)}: {error}")
            self.save_csv_button.state(["disabled"])
            return
        self.save_csv_button.state(["!disabled"])
        self.data_table.set_dataframe(df.head(200))
        shown = min(len(df), 200)
        self.data_caption.configure(
            text=f"{os.path.basename(path)} · first {shown} of {len(df)} rows" if len(df) > shown
            else os.path.basename(path))
        self.rows_metric.set(len(df))
        self.columns_metric.set(len(df.columns))
        self.size_metric.set(format_size(os.path.getsize(path)))

    def save_csv(self):
        if not self._shown_csv:
            return
        target = filedialog.asksaveasfilename(parent=self, title="Save CSV", defaultextension=".csv",
                                              initialfile=os.path.basename(self._shown_csv),
                                              filetypes=[("CSV files", "*.csv")])
        if target:
            shutil.copyfile(self._shown_csv, target)

    # Map --------------------------------------------------------------------

    def _build_map_tab(self):
        tab = self.map_tab
        self.map_file = tk.StringVar()
        self.show_lines = tk.BooleanVar(value=True)
        self.show_stations = tk.BooleanVar(value=False)
        self.show_hospitals = tk.BooleanVar(value=False)
        controls = ttk.Frame(tab)
        controls.pack(fill="x")
        self.map_file_box = ttk.Combobox(controls, textvariable=self.map_file, state="readonly", width=44)
        self.map_file_box.pack(side="left", padx=(0, 16))
        self.map_file_box.bind("<<ComboboxSelected>>", lambda e: self.render_map())
        for text, var in (("Origin to destination lines", self.show_lines), ("Bus stations", self.show_stations),
                          ("Hospitals", self.show_hospitals)):
            ttk.Checkbutton(controls, text=text, variable=var, command=self.render_map).pack(side="left",
                                                                                           padx=(0, 16))
        self.map_message = Notice(tab)
        self.map_area = ttk.Frame(tab)
        self.map_area.pack(fill="both", expand=True, pady=(10, 0))
        footer = ttk.Frame(tab)
        footer.pack(fill="x", pady=(4, 0))
        self.map_stats = ttk.Label(footer, style="Caption.TLabel")
        self.map_stats.pack(side="left", padx=(0, 16))
        self.map_status = ttk.Label(footer, text="Click a marker for details", style="Caption.TLabel")
        self.map_status.pack(side="left")
        legend = tk.Canvas(footer, width=260, height=16, background=theme.BACKGROUND, highlightthickness=0)
        legend.create_oval(2, 3, 12, 13, fill=theme.ACCENT, outline=theme.ACCENT)
        legend.create_text(18, 8, text="Origin", anchor="w", fill=theme.INK_SECONDARY, font=self.app.fonts.small)
        legend.create_oval(72, 3, 82, 13, fill=theme.SURFACE, outline=theme.INK, width=1.5)
        legend.create_text(88, 8, text="Destination", anchor="w", fill=theme.INK_SECONDARY,
                           font=self.app.fonts.small)
        legend.create_rectangle(166, 4, 174, 12, fill=theme.INK_SECONDARY, outline=theme.INK_SECONDARY)
        legend.create_text(180, 8, text="Bus station", anchor="w", fill=theme.INK_SECONDARY,
                           font=self.app.fonts.small)
        legend.pack(side="right")
        ttk.Label(tab, text="Map tiles © OpenStreetMap contributors", style="Muted.TLabel").pack(anchor="e")


    def _map(self):
        if self._map_widget is None:
            import tkintermapview
            self._map_widget = tkintermapview.TkinterMapView(self.map_area, width=800, height=500, corner_radius=0,
                                                             bg_color=theme.BACKGROUND, user_agent=USER_AGENT)
            self._map_widget.set_tile_server(TILE_SERVER, max_zoom=19)
            self._map_widget.pack(fill="both", expand=True)
            self._map_icons = make_marker_icons(self)
        return self._map_widget

    def _map_problem(self, text, kind="warning"):
        self.map_message.show(text, kind)
        self.map_message.pack(fill="x", pady=(10, 0), before=self.map_area)

    def load_requests(self, filename):
        df = pd.read_csv(os.path.join(self.csv_format_folder, filename))
        return prepare_requests_for_map(df)

    def render_map(self):
        self.map_message.pack_forget()
        self.map_stats.configure(text="")
        self.map_status.configure(text="Click a marker for details")
        if self._map_widget is not None:
            self._map_widget.delete_all_marker()
            self._map_widget.delete_all_path()
        if not self.map_file.get():
            files = sorted(f for f in list_csv_files(self.csv_format_folder))
            self._map_problem(
                "No requests file in this instance. It holds network data (roads, bus stations, POIs) but no "
                f"passenger requests yet. To add requests, open New instance, choose {self.instance['name']} "
                "and generate." + ("\n\nFiles in csv_format: " + ", ".join(files) if files else ""))
            return
        try:
            requests_df = self.load_requests(self.map_file.get())
            if not has_request_columns(requests_df):
                self._map_problem(f"The requests file is missing columns {REQUEST_COLUMNS}. Available columns: "
                                  f"{list(requests_df.columns)}", "error")
                return
            stations = hospitals = None
            problems = []
            if self.show_stations.get():
                try:
                    stations = load_network_csv(self.instance["path"], "station")
                except Exception as error:
                    problems.append(f"Could not load bus stations: {error}")
            if self.show_hospitals.get():
                try:
                    hospitals = load_network_csv(self.instance["path"], "hospital")
                except Exception as error:
                    problems.append(f"Could not load hospitals: {error}")
            layers = request_map_layers(requests_df, stations, hospitals, show_lines=self.show_lines.get())
        except Exception as error:
            self._map_problem(f"Could not load the map: {error}", "error")
            return
        if layers["shown"] < layers["total"]:
            problems.append(f"Showing the first {layers['shown']} of {layers['total']} requests.")
        if problems:
            self._map_problem(" ".join(problems), "info")
        self.draw_layers(layers)
        self.map_stats.configure(text=" \u00b7 ".join(
            f"{label} {value}" for label, value in request_statistics(requests_df)))

    def draw_layers(self, layers):
        widget = self._map()
        icons = self._map_icons
        for origin, destination in layers["lines"]:
            widget.set_path([origin, destination], color="#a3a3a3", width=1)
        for kind in ("stations", "hospitals", "destinations", "origins"):
            for lat, lon, label in layers[kind]:
                widget.set_marker(lat, lon, icon=icons[kind], data=label, command=self._marker_clicked)
        points = layers["origins"] + layers["destinations"]
        if points:
            widget.fit_bounding_box(*bounding_box(points))

    def _marker_clicked(self, marker):
        self.map_status.configure(text=marker.data)

    # Heatmap ----------------------------------------------------------------

    def _build_heatmap_tab(self):
        tab = self.heatmap_tab
        self.heatmap_file = tk.StringVar()
        self.heatmap_layer = tk.StringVar(value="origins")
        controls = ttk.Frame(tab)
        controls.pack(fill="x")
        self.heatmap_file_box = ttk.Combobox(controls, textvariable=self.heatmap_file, state="readonly", width=44)
        self.heatmap_file_box.pack(side="left", padx=(0, 16))
        self.heatmap_file_box.bind("<<ComboboxSelected>>", lambda e: self.render_heatmap())
        ttk.Label(controls, text="Density of").pack(side="left", padx=(0, 8))
        for layer in HEATMAP_LAYERS:
            ttk.Radiobutton(controls, text=layer, value=layer, variable=self.heatmap_layer,
                            command=self.render_heatmap).pack(side="left", padx=(0, 12))
        self.save_heatmap_button = ttk.Button(controls, text="Save image…", command=self.save_heatmap)
        self.save_heatmap_button.pack(side="right")
        self.heatmap_message = Notice(tab)
        self.heatmap_area = ttk.Frame(tab)
        self.heatmap_area.pack(fill="both", expand=True, pady=(10, 0))

    def render_heatmap(self):
        self.heatmap_message.pack_forget()
        if self._heatmap_canvas is not None:
            self._heatmap_canvas.get_tk_widget().destroy()
            self._heatmap_canvas = None
            self._heatmap_figure = None
        self.save_heatmap_button.state(["disabled"])

        def problem(text, kind="warning"):
            self.heatmap_message.show(text, kind)
            self.heatmap_message.pack(fill="x", pady=(10, 0), before=self.heatmap_area)

        if not self.heatmap_file.get():
            problem("No requests file in this instance. A heatmap needs passenger requests: generate an "
                    "instance with requests on the New instance page.")
            return
        try:
            requests_df = self.load_requests(self.heatmap_file.get())
            if not has_request_columns(requests_df):
                problem(f"The requests file is missing columns {REQUEST_COLUMNS}. Available columns: "
                        f"{list(requests_df.columns)}", "error")
                return
            layer = self.heatmap_layer.get()
            figure = density_figure(heatmap_points(requests_df, layer),
                                    title=f"Request {layer} · {self.heatmap_file.get()}")
        except Exception as error:
            problem(f"Could not build the heatmap: {error}", "error")
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self._heatmap_figure = figure
        self._heatmap_canvas = FigureCanvasTkAgg(figure, master=self.heatmap_area)
        self._heatmap_canvas.draw()
        self._heatmap_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.save_heatmap_button.state(["!disabled"])

    def save_heatmap(self):
        if self._heatmap_figure is None:
            return
        target = filedialog.asksaveasfilename(
            parent=self, title="Save heatmap", defaultextension=".png",
            initialfile=f"{self.instance['name']}_{self.heatmap_layer.get()}_heatmap.png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if target:
            self._heatmap_figure.savefig(target, dpi=200)

    # Files ------------------------------------------------------------------

    def _build_files_tab(self):
        tab = self.files_tab
        columns = ttk.Frame(tab)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure((0, 1), weight=1, uniform="col")
        columns.rowconfigure(2, weight=1)
        ttk.Label(columns, text="Instance files", style="Strong.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(columns, text="csv_format", style="Caption.TLabel").grid(row=1, column=0, sticky="w")
        ttk.Label(columns, text="Other folders", style="Strong.TLabel").grid(row=0, column=1, sticky="w",
                                                                            padx=(16, 0))
        ttk.Label(columns, text="Network data and other formats", style="Caption.TLabel").grid(
            row=1, column=1, sticky="w", padx=(16, 0))
        self.files_table = DataTable(columns, height=10)
        self.files_table.grid(row=2, column=0, sticky="nsew", pady=(4, 0))
        self.folders_table = DataTable(columns, height=10)
        self.folders_table.grid(row=2, column=1, sticky="nsew", padx=(16, 0), pady=(4, 0))
        ttk.Separator(tab).pack(fill="x", pady=12)
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Button(row, text="Export all files (ZIP)…", style="Accent.TButton",
                   command=self.export_zip).pack(side="left")
        ttk.Button(row, text="Open folder", command=self.open_folder).pack(side="left", padx=(8, 0))
        ttk.Label(tab, text="Every format in one archive: CSV, JSON, GraphML, pickles and images",
                  style="Caption.TLabel").pack(anchor="w", pady=(6, 0))
        self.files_message = Notice(tab)

    def render_files(self):
        folder = self.csv_format_folder
        self.files_table.set_rows(["File", "Size"], [
            [name, format_size(os.path.getsize(os.path.join(folder, name)))]
            for name in sorted(list_csv_files(folder))
        ])
        self.folders_table.set_rows(["Folder", "Files"], [
            [f"{name}/", count] for name, count in other_instance_folders(self.instance["path"])
        ])
        self.files_message.pack_forget()

    def export_zip(self):
        target = filedialog.asksaveasfilename(parent=self, title="Export instance", defaultextension=".zip",
                                              initialfile=f"{self.instance['name']}_instance.zip",
                                              filetypes=[("ZIP archive", "*.zip")])
        if not target:
            return
        self.app.root.configure(cursor="watch")
        self.update_idletasks()
        try:
            write_zip(self.instance["path"], target)
        except Exception as error:
            self.files_message.show(f"Could not write the archive: {error}", "error")
        else:
            self.files_message.show(f"Saved {target}", "success")
        finally:
            self.app.root.configure(cursor="")
        self.files_message.pack(fill="x", pady=(8, 0))


def make_marker_icons(master):
    """Small antialiased marker images: origin dot, destination ring, bus
    station square and hospital cross. Drawn at 4x and scaled down."""
    from PIL import Image, ImageDraw, ImageTk

    def icon(size, draw):
        big = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
        draw(ImageDraw.Draw(big), size * 4)
        return ImageTk.PhotoImage(big.resize((size, size), Image.LANCZOS), master=master)

    def origin(d, s):
        d.ellipse((2, 2, s - 3, s - 3), fill="white")
        d.ellipse((7, 7, s - 8, s - 8), fill=theme.ACCENT)

    def destination(d, s):
        d.ellipse((2, 2, s - 3, s - 3), fill=theme.INK)
        d.ellipse((10, 10, s - 11, s - 11), fill="white")

    def station(d, s):
        d.rectangle((2, 2, s - 3, s - 3), fill="white")
        d.rectangle((8, 8, s - 9, s - 9), fill=theme.INK_SECONDARY)

    def hospital(d, s):
        third = s // 3
        d.rectangle((third - 4, 0, 2 * third + 4, s), fill="white")
        d.rectangle((0, third - 4, s, 2 * third + 4), fill="white")
        d.rectangle((third + 2, 6, 2 * third - 2, s - 6), fill=theme.NEGATIVE)
        d.rectangle((6, third + 2, s - 6, 2 * third - 2), fill=theme.NEGATIVE)

    return {"origins": icon(13, origin), "destinations": icon(13, destination), "stations": icon(11, station),
            "hospitals": icon(16, hospital)}


# --------------------------------------------------------------------------
# Documentation

DOCUMENTATION = """\
REQreate generates on-demand transport instances from real road networks downloaded from OpenStreetMap. Everything runs on this computer, in the folder the app was started from.

## Quick start

- Open Networks and download a network by place name, or by point and radius.
- Open New instance and choose one of the downloaded networks.
- Change the instance settings, or keep the defaults.
- Press Generate instance to add a job, then follow it on Queue.
- Open Instances to look at the requests on a map and export the files.

## Queue

Network downloads and instance generations join one queue. One job runs at a time in a separate process, so you can keep using the app and line up more work. Each submission confirms its position in the queue.

The Queue page refreshes every three seconds with status, duration and the log of the selected or running job. Cancel removes a queued job or stops the running process and its children; partial output files are left in place. Clear finished removes completed, failed, cancelled and interrupted jobs and their logs, not generated outputs.

Jobs and logs are kept in queue/ in the working folder. Closing the app stops a running job, which then shows as interrupted. After a restart, queued work stays paused until you press Resume.

## Key settings

- Network: a network already downloaded on the Networks page.
- Vehicle speed: set for each instance; it does not change the saved network.
- Number of requests: how many passenger requests to generate.
- Start and end time: when requests arrive, as HH:MM.
- Dynamism: 0 means all requests are known in advance, 1 that all arrive during operation.
- Replicate number: also the random seed, so the same settings give the same instance.

## Generated files

- CSV files: bus stations, zones, requests and the travel time matrix
- GraphML: the road network
- Pickle files: Python objects for further processing
- Images: network pictures

## What gets downloaded

- Road network (walk and drive)
- Bus stations (transit stops)
- Schools and hospitals
- Points of interest: shops, restaurants, offices and so on

## Troubleshooting

- Generation takes too long: use fewer requests or a smaller area.
- Out of memory: use a smaller area or fewer zones.
- No networks listed: download a network on the Networks page first.
- The map stays grey: map tiles come from tile.openstreetmap.org, so the computer needs internet access.

## Running the app

```
pip install "reqreate[app]"
reqreate app
```

Start it from the folder where your networks and instances should live. On Linux, Tkinter may need the system package python3-tk.

## Citation

If you use REQreate in research, please cite the REQreate framework.
"""


class DocumentationPage(Page):
    title = "Documentation"

    def __init__(self, master, app):
        super().__init__(master, app)
        text = tk.Text(self.body, wrap="word", relief="flat", borderwidth=0, highlightthickness=0,
                       background=theme.BACKGROUND, foreground=theme.INK, font=app.fonts.body, padx=0, pady=8,
                       spacing1=2, spacing3=4, cursor="arrow")
        scroll = ttk.Scrollbar(self.body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        text.tag_configure("h2", font=app.fonts.h2, spacing1=14, spacing3=6)
        text.tag_configure("bullet", lmargin1=8, lmargin2=22)
        text.tag_configure("code", font=app.fonts.code, background=theme.RAISED, lmargin1=8, lmargin2=8)
        in_code = False
        for line in DOCUMENTATION.splitlines():
            if line.startswith("```"):
                in_code = not in_code
            elif in_code:
                text.insert("end", line + "\n", "code")
            elif line.startswith("## "):
                text.insert("end", line[3:] + "\n", "h2")
            elif line.startswith("- "):
                text.insert("end", "•  " + line[2:] + "\n", "bullet")
            elif line:
                text.insert("end", line + "\n")
        text.configure(state="disabled")
        self.text = text


# --------------------------------------------------------------------------
# The window


class ReqreateApp:
    PAGE_CLASSES = {
        "New instance": NewInstancePage,
        "Networks": NetworksPage,
        "Queue": QueuePage,
        "Instances": InstancesPage,
        "Documentation": DocumentationPage,
    }

    def __init__(self, root, working_directory=None, job_queue=None):
        self.root = root
        self.working_directory = Path(working_directory or Path.cwd()).resolve()
        if job_queue is None:
            from REQreate.webapp.job_queue import get_job_queue
            job_queue = get_job_queue(str(self.working_directory))
        self.job_queue = job_queue
        self.fonts = apply_style(root)
        root.title("REQreate")
        root.geometry("1280x860")
        root.minsize(980, 640)
        self._set_icon()

        sidebar = ttk.Frame(root, style="Sidebar.TFrame", padding=(14, 18, 14, 14), width=230)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(root, width=1, background=theme.HAIRLINE).pack(side="left", fill="y")
        brand = ttk.Frame(sidebar, style="Sidebar.TFrame")
        brand.pack(fill="x")
        mark = tk.Canvas(brand, width=32, height=16, background=theme.RAISED, highlightthickness=0)
        draw_route_mark(mark, 2, 8)
        mark.pack(side="left")
        ttk.Label(brand, text="REQreate", style="Brand.TLabel").pack(side="left", padx=(6, 0))
        ttk.Label(sidebar, text="On-demand transport instances from real OpenStreetMap road networks",
                  style="SidebarCaption.TLabel", wraplength=196, justify="left").pack(anchor="w", pady=(8, 18))
        self.nav = {}
        for name in PAGES:
            button = ttk.Button(sidebar, text=name, style="Nav.TButton", command=lambda n=name: self.show_page(n))
            button.pack(fill="x", pady=1)
            self.nav[name] = button
        ttk.Label(sidebar, text=f"reqreate {__version__}", style="SidebarCaption.TLabel").pack(side="bottom",
                                                                                            anchor="w")
        folder = ttk.Label(sidebar, text=f"Folder: {self.working_directory}", style="SidebarCaption.TLabel",
                           wraplength=196, justify="left")
        folder.pack(side="bottom", anchor="w", pady=(0, 6))

        self.content = ttk.Frame(root)
        self.content.pack(side="left", fill="both", expand=True)
        self.pages = {}
        self.current = None
        self.show_page(PAGES[0])
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.report_callback_exception = self.report_error
        self._tick_id = root.after(REFRESH_MS, self._tick)

    def report_error(self, exc_type, exc_value, exc_traceback):
        """Show an unexpected error and append its traceback to reqreate-app.log.

        The Windows shortcut runs without a console, where a traceback printed
        to stderr would be lost."""
        import traceback
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        log_path = self.working_directory / "reqreate-app.log"
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"{datetime.now().isoformat(timespec='seconds')}\n{details}\n")
        except OSError:
            log_path = None
        if sys.stderr is not None:
            sys.stderr.write(details)
        messagebox.showerror("REQreate", f"Something went wrong: {exc_value}" + (
            f"\n\nDetails are in {log_path}" if log_path else ""), parent=self.root)

    def _set_icon(self):
        try:
            from PIL import Image, ImageDraw, ImageTk
        except ImportError:
            return
        size = 64
        image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(image)
        d.line((14, 32, 50, 32), fill=theme.INK, width=4)
        d.ellipse((2, 20, 26, 44), fill=theme.ACCENT)
        d.ellipse((38, 20, 62, 44), fill=theme.INK)
        d.ellipse((43, 25, 57, 39), fill="white")
        self._icon = ImageTk.PhotoImage(image, master=self.root)
        self.root.iconphoto(True, self._icon)

    def page(self, name):
        if name not in self.pages:
            self.pages[name] = self.PAGE_CLASSES[name](self.content, self)
        return self.pages[name]

    def show_page(self, name):
        if self.current is not None:
            self.pages[self.current].pack_forget()
            self.nav[self.current].configure(style="Nav.TButton")
        page = self.page(name)
        page.pack(fill="both", expand=True)
        self.nav[name].configure(style="NavCurrent.TButton")
        self.current = name
        page.on_show()

    def _tick(self):
        try:
            if self.current is not None:
                self.pages[self.current].tick()
        finally:
            self._tick_id = self.root.after(REFRESH_MS, self._tick)

    def text_window(self, title, text):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("720x560")
        window.configure(background=theme.BACKGROUND)
        box = tk.Text(window, wrap="none", font=self.fonts.code, background=theme.SURFACE, foreground=theme.INK,
                      relief="flat", padx=12, pady=12)
        scroll = ttk.Scrollbar(window, orient="vertical", command=box.yview)
        box.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        box.pack(fill="both", expand=True)
        box.insert("1.0", text)
        box.configure(state="disabled")
        return window

    def on_close(self):
        running = [job for job in self.job_queue.jobs() if job["status"] == "running"]
        if running and not messagebox.askokcancel(
                "Quit REQreate",
                "A job is running. Closing REQreate stops it, and it shows as interrupted next time.",
                parent=self.root):
            return
        self.root.after_cancel(self._tick_id)
        self.root.destroy()


def _enable_dpi_awareness():
    """Sharp text on high-resolution Windows screens."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def main(working_directory=None):
    """Open the desktop app and run until its window is closed."""
    _enable_dpi_awareness()
    root = tk.Tk(className="REQreate")
    ReqreateApp(root, working_directory)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
