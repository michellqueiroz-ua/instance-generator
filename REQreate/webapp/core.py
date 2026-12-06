"""App logic with no user interface dependency.

The desktop app (app.py) only collects input and shows results; building
instance configurations, finding generated instances, preparing request data
for maps and formatting the queue all happen here, so they can be tested
without a window.
"""

import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, time
from io import BytesIO
from pathlib import Path

import pandas as pd

from REQreate.webapp.attribute_library import build_attributes_list, get_required_attributes


PROBLEM_TYPES = ["DARP", "ODBRP", "Patient Transport"]
CONFIG_DIR = os.path.join("examples", "webapp_instances")
REQUEST_COLUMNS = ["origin_lat", "origin_lon", "dest_lat", "dest_lon"]

# Top-level folders that are never generated instances.
_NOT_INSTANCES = {"REQreate", "cache", "environment", "examples", ".git", "__pycache__", "output"}

# Network data files in an instance's csv folder, by label and file name keywords.
_NETWORK_FILE_KINDS = [
    ("Hospitals", ("hospital",)),
    ("Schools", ("school",)),
    ("Bus stations", ("station", "stops")),
    ("Zones", ("zone",)),
    ("POIs", ("poi",)),
]

# Subfolders of an instance listed besides csv_format.
OTHER_INSTANCE_FOLDERS = ["pickle", "json_format", "graphml_format", "images", "csv"]


@dataclass
class InstanceSettings:
    """Everything the New instance form asks for."""

    problem_type: str
    network: str
    num_requests: int = 10
    start_time: time = time(7, 0)
    end_time: time = time(8, 0)
    # None means the problem type's required attributes, as the form preselects.
    selected_attributes: list = None
    custom_attribute_templates: list = field(default_factory=list)
    output_name: str = ""
    replicate_num: int = 1
    vehicle_speed: float = 20.0
    walk_speed: float = 5.0
    max_walking_distance: int = 1000
    dynamism: float = 0.0
    max_delay: int = 600
    reaction_time: int = 120
    use_travel_time: bool = True
    compute_zone_probabilities: bool = False


def _seconds(value):
    return value.hour * 3600 + value.minute * 60


def _hours(value):
    return value.hour + value.minute / 60.0


def clean_folder_name(output_name, network):
    """Folder name for the output, safe to use in a file name.

    Only letters, digits, '_', '.' and '-' are kept, so a typed name such as
    "../x" cannot point the config outside the config folder."""
    folder_name = output_name if output_name else network.replace(", ", "_").replace(" ", "_")
    return re.sub(r"[^\w.-]+", "_", folder_name).strip("._") or "instance"


def _override_attributes(attributes, settings):
    start = _seconds(settings.start_time)
    end = _seconds(settings.end_time)
    for attr in attributes:
        name = attr["name"]
        if name == "time_stamp":
            attr["pdf"] = [{"type": "uniform", "loc": start, "scale": end - start}]
            attr["dynamism"] = int(settings.dynamism * 100)
        elif settings.problem_type == "ODBRP":
            if name == "reaction_time":
                attr["pdf"] = [{"type": "uniform", "loc": settings.reaction_time, "scale": 0}]
            elif name == "latest_arrival":
                attr["expression"] = f"earliest_departure + direct_travel_time + {settings.max_delay}"
            elif name == "max_walking":
                attr["pdf"] = [{"type": "uniform", "loc": settings.max_walking_distance / settings.walk_speed, "scale": 0}]
            elif name == "walk_speed":
                attr["pdf"] = [{"type": "uniform", "loc": settings.walk_speed / 3.6, "scale": 0}]
        else:  # DARP and Patient Transport
            if name == "pickup_to":
                attr["expression"] = f"pickup_from + {settings.reaction_time}"
            elif name == "dropoff_to":
                attr["expression"] = f"dropoff_from + {settings.max_delay}"
            elif name == "max_ride_time" and settings.problem_type == "Patient Transport":
                # 150% of the direct driving time.
                attr["expression"] = "drivingDuration * 1.5"
    return attributes


def build_instance_config(settings):
    """The generator configuration (a JSON-ready dict) for the form's settings."""
    if settings.problem_type not in PROBLEM_TYPES:
        raise ValueError(f"Unknown problem type: {settings.problem_type}")

    selected = settings.selected_attributes
    if selected is None:
        selected = get_required_attributes(settings.problem_type)
    attributes = build_attributes_list(settings.problem_type, selected)
    attributes.extend(settings.custom_attribute_templates)
    _override_attributes(attributes, settings)

    parameters = [
        {"name": "min_early_departure", "type": "float", "value": _hours(settings.start_time), "time_unit": "h"},
        {"name": "max_early_departure", "type": "float", "value": _hours(settings.end_time), "time_unit": "h"},
        {"name": "graphml", "type": "graphml", "value": True},
    ]
    if settings.problem_type == "Patient Transport":
        parameters.append({"name": "hospitals", "type": "array_locations", "locs": "hospitals"})

    config = {
        "seed": settings.replicate_num,
        "network": settings.network,
        # Patient Transport is a DARP variant with hospital destinations.
        "problem": "ODBRP" if settings.problem_type == "ODBRP" else "DARP",
        "set_fixed_speed": {
            "vehicle_speed_data": settings.vehicle_speed,
            "vehicle_speed_data_unit": "kmh",
        },
        "replicas": 1,
        "requests": settings.num_requests,
        "instance_filename": ["network", "problem", "requests", "min_early_departure", "max_early_departure"],
        "parameters": parameters,
        "attributes": attributes,
    }
    if settings.problem_type == "ODBRP":
        config["travel_time_matrix"] = ["bus_stations"] if settings.use_travel_time else []
    if settings.compute_zone_probabilities:
        config["zone_probabilities"] = True
    return config


def parse_clock(text):
    """A time of day from "7:00", "07:00" or "7"; raises ValueError otherwise."""
    match = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*", text or "")
    if not match:
        raise ValueError(f"'{text}' is not a time. Use HH:MM, such as 07:30.")
    hour, minute = int(match.group(1)), int(match.group(2) or 0)
    if hour > 23 or minute > 59:
        raise ValueError(f"'{text}' is not a time. Use HH:MM, such as 07:30.")
    return time(hour, minute)


def config_filename(settings):
    """File name for the saved configuration (no spaces or commas)."""
    folder = clean_folder_name(settings.output_name, settings.network)
    return f"{folder}_{settings.problem_type}_{settings.num_requests}req.json"


def save_config(config, filename, config_dir=CONFIG_DIR):
    """Write the configuration into config_dir and return its path.

    Raises ValueError if the file would land outside config_dir."""
    os.makedirs(config_dir, exist_ok=True)
    config_path = os.path.join(config_dir, filename)
    # Write through the resolved path, and only once it is known to be inside config_dir.
    safe_config_path = os.path.realpath(config_path)
    if not safe_config_path.startswith(os.path.realpath(config_dir) + os.sep):
        raise ValueError("The output folder name can only use letters, digits, '_', '.' and '-'.")
    with open(safe_config_path, "w") as f:
        json.dump(config, f, indent=2)
    return config_path


def custom_attribute_entry(name, attr_type, description="", unit=None, unit_value=None,
                           use_expression=False, expression="", distribution="uniform",
                           loc=0.0, scale=1.0, n_locations=2, method="random"):
    """The stored form of a custom attribute: its name, type, description and template.

    Arguments that do not apply to attr_type are ignored. Integer and real
    attributes take their value from expression when use_expression is set,
    otherwise from the distribution, loc and scale."""
    template = {"name": name, "type": attr_type}
    if attr_type in ("integer", "real"):
        if unit and unit_value:
            template[unit] = unit_value
        if use_expression:
            if expression:
                template["expression"] = expression
        else:
            template["pdf"] = [{"type": distribution, "loc": loc, "scale": scale}]
    elif attr_type == "array_primitives":
        if expression:
            template["expression"] = expression
    elif attr_type == "array_locations":
        template["N"] = n_locations
        template["method"] = method
    return {"name": name, "type": attr_type, "description": description, "template": template}


def prepare_requests_for_map(df):
    """Requests with origin_lat/origin_lon/dest_lat/dest_lon columns.

    Coordinates stored as "[lat, lon]" strings in origin/destination columns
    are split into separate columns."""
    df = df.copy()
    if all(col in df.columns for col in REQUEST_COLUMNS):
        return df

    def parse_coord(coord_str):
        if isinstance(coord_str, str):
            parts = [float(x.strip()) for x in coord_str.strip('"[]').split(",")]
            return parts[0], parts[1]
        return None, None

    if "origin" in df.columns:
        df[["origin_lat", "origin_lon"]] = df["origin"].apply(lambda x: pd.Series(parse_coord(x)))
    if "destination" in df.columns:
        df[["dest_lat", "dest_lon"]] = df["destination"].apply(lambda x: pd.Series(parse_coord(x)))
    return df


def has_request_columns(df):
    return all(col in df.columns for col in REQUEST_COLUMNS)


def write_zip(folder_path, target):
    """Write a ZIP of the folder to target (a path or a binary file object).

    Paths inside start with the folder's name. Files are streamed, so large
    pickles and matrices are not held in memory."""
    folder_path = Path(folder_path)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in sorted(folder_path.rglob("*")):
            if file_path.is_file():
                zip_file.write(file_path, file_path.relative_to(folder_path.parent))


def create_zip_bytes(folder_path):
    """A ZIP of the folder (paths inside start with the folder's name), as bytes."""
    zip_buffer = BytesIO()
    write_zip(folder_path, zip_buffer)
    return zip_buffer.getvalue()


def list_csv_files(folder):
    """CSV file names directly inside folder (no subfolders); empty if it does not exist."""
    if not os.path.isdir(folder):
        return []
    return [f for f in os.listdir(folder) if f.endswith(".csv") and os.path.isfile(os.path.join(folder, f))]


def is_requests_csv(path):
    """Whether the CSV holds requests (has origin columns)."""
    try:
        sample = pd.read_csv(path, nrows=1)
    except Exception:
        return False
    return "origin" in sample.columns or "origin_lat" in sample.columns


def list_request_files(csv_format_folder):
    """Names of the request CSVs in an instance's csv_format folder."""
    return [f for f in list_csv_files(csv_format_folder)
            if is_requests_csv(os.path.join(csv_format_folder, f))]


def find_instance_folders(root="."):
    """Generated instances under root: folders that have a csv_format subfolder.

    Each entry has name, path, csv_count and has_requests."""
    instances = []
    for item in os.listdir(root):
        path = os.path.join(root, item) if root != "." else item
        if not os.path.isdir(path) or item in _NOT_INSTANCES:
            continue
        csv_format_folder = os.path.join(path, "csv_format")
        if not os.path.exists(csv_format_folder):
            continue
        csv_files = list_csv_files(csv_format_folder)
        has_requests = any(is_requests_csv(os.path.join(csv_format_folder, f)) for f in csv_files)
        instances.append({
            "name": item,
            "path": path,
            "csv_count": len(csv_files),
            "has_requests": has_requests,
        })
    return instances


def find_network_files(csv_folder):
    """Network data CSVs (hospitals, schools, stations, zones, POIs) by display label."""
    network_files = {}
    for filename in list_csv_files(csv_folder):
        lower = filename.lower()
        for label, keywords in _NETWORK_FILE_KINDS:
            if any(keyword in lower for keyword in keywords):
                network_files[label] = os.path.join(csv_folder, filename)
                break
    return network_files


def load_network_csv(instance_path, keyword):
    """The first CSV in the instance's csv folder whose name contains keyword, or None."""
    csv_folder = os.path.join(instance_path, "csv")
    matches = [f for f in (os.listdir(csv_folder) if os.path.isdir(csv_folder) else [])
               if keyword in f.lower() and f.endswith(".csv")]
    if not matches:
        return None
    return pd.read_csv(os.path.join(csv_folder, matches[0]))


def request_statistics(requests_df):
    """Summary figures for a requests table, as (label, value) pairs."""
    stats = [("Requests", len(requests_df))]
    if "earliest_start" in requests_df.columns:
        stats.append(("Earliest request", f"{requests_df['earliest_start'].min()}s"))
    elif "pickup_from" in requests_df.columns:
        stats.append(("Earliest pickup", f"{requests_df['pickup_from'].min()}s"))
    if "latest_end" in requests_df.columns:
        stats.append(("Latest request", f"{requests_df['latest_end'].max()}s"))
    elif "dropoff_to" in requests_df.columns:
        stats.append(("Latest dropoff", f"{requests_df['dropoff_to'].max()}s"))
    return stats


def other_instance_folders(instance_path):
    """Non-empty subfolders besides csv_format, as (name, file count) pairs."""
    folders = []
    for subfolder in OTHER_INSTANCE_FOLDERS:
        folder_path = os.path.join(instance_path, subfolder)
        if os.path.exists(folder_path):
            count = len([f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))])
            if count > 0:
                folders.append((subfolder, count))
    return folders


def format_timestamp(value):
    """An ISO timestamp from the queue as YYYY-MM-DD HH:MM in local time."""
    if not value:
        return "\u2014"
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")


def format_duration(seconds):
    """Seconds as 42s, 14m 38s or 2h 05m."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


QUEUE_COLUMNS = ["Job", "Type", "Network/config", "Status", "Created", "Duration", "Exit code"]


def queue_rows(jobs, now):
    """One row per job for the queue table, in QUEUE_COLUMNS order."""
    rows = []
    for job in jobs:
        parameters = job["parameters"]
        started = job["started"]
        end = datetime.fromisoformat(job["finished"]) if job["finished"] else now
        duration = format_duration((end - datetime.fromisoformat(started)).total_seconds()) if started else "\u2014"
        target = parameters.get("place") or (
            f'{parameters.get("network", "")} / {Path(parameters["config"]).name}'
        )
        rows.append([
            job["id"][:8], job["type"], target, job["status"], format_timestamp(job["created"]), duration,
            "" if job["exit_code"] is None else job["exit_code"],
        ])
    return rows


def format_size(size_bytes):
    """Bytes as KB below a megabyte, else MB."""
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / 1024 ** 2:.1f} MB"
