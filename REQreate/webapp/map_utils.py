"""Map data for the desktop app, with no Tkinter dependency.

The app draws requests on an OpenStreetMap tile map (tkintermapview) and the
request density as a hexagonal-bin chart (matplotlib). Everything that can be
worked out without a window lives here: which markers and lines to draw, the
area to show and the density figure itself.
"""

import math

import pandas as pd

from REQreate.webapp.theme import HEATMAP_RAMP, INK, INK_SECONDARY

# Rows are read as dicts rather than with iterrows, which turns every value
# of a mixed row into a float (station 1 would read "1.0").

# Drawing thousands of markers on a Tk canvas makes panning slow; past this
# many requests the map shows the first ones and says so.
MAX_MAP_REQUESTS = 2000

HEATMAP_LAYERS = ("origins", "destinations", "both")


def _value(row, *names, default="N/A"):
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def request_map_layers(requests_df, bus_stations_df=None, hospitals_df=None, show_lines=True,
                       max_requests=MAX_MAP_REQUESTS):
    """What the request map draws, as plain lists.

    Returns a dict with origins, destinations, stations and hospitals (lists of
    (lat, lon, label)), lines (pairs of (lat, lon) points) and shown/total
    request counts."""
    shown = requests_df.head(max_requests)
    origins, destinations, lines = [], [], []
    for idx, row in zip(shown.index, shown.to_dict("records")):
        origin = (float(row["origin_lat"]), float(row["origin_lon"]))
        destination = (float(row["dest_lat"]), float(row["dest_lon"]))
        origins.append((*origin, f"Request {idx} origin · time {_value(row, 'earliest_start', 'pickup_from')}"))
        destinations.append((*destination,
                             f"Request {idx} destination · latest arrival {_value(row, 'latest_end', 'dropoff_to')}"))
        if show_lines:
            lines.append((origin, destination))

    stations = []
    if bus_stations_df is not None:
        for idx, station in zip(bus_stations_df.index, bus_stations_df.to_dict("records")):
            stations.append((float(station["lat"]), float(station["lon"]),
                             f"Bus station {_value(station, 'station_id', default=idx)}"))
    hospitals = []
    if hospitals_df is not None:
        for hospital in hospitals_df.to_dict("records"):
            hospitals.append((float(hospital["lat"]), float(hospital["lon"]),
                              f"{_value(hospital, 'hospital_name', default='Hospital')}"
                              f" · {_value(hospital, 'amenity_type')}"))
    return {
        "origins": origins,
        "destinations": destinations,
        "lines": lines,
        "stations": stations,
        "hospitals": hospitals,
        "shown": len(shown),
        "total": len(requests_df),
    }


def bounding_box(points, margin=0.05):
    """((top, left), (bottom, right)) around (lat, lon, ...) points, with a margin.

    A single point or a flat line still gets a small box, so a map can zoom to it."""
    lats = [point[0] for point in points]
    lons = [point[1] for point in points]
    top, bottom = max(lats), min(lats)
    left, right = min(lons), max(lons)
    pad_lat = max((top - bottom) * margin, 0.002)
    pad_lon = max((right - left) * margin, 0.002)
    return (top + pad_lat, left - pad_lon), (bottom - pad_lat, right + pad_lon)


def heatmap_points(requests_df, layer_type="origins"):
    """(lat, lon) points for the density chart: origins, destinations or both."""
    if layer_type not in HEATMAP_LAYERS:
        raise ValueError(f"Unknown heatmap layer: {layer_type}")
    points = []
    if layer_type in ("origins", "both"):
        points += list(zip(requests_df["origin_lat"], requests_df["origin_lon"]))
    if layer_type in ("destinations", "both"):
        points += list(zip(requests_df["dest_lat"], requests_df["dest_lon"]))
    return [(float(lat), float(lon)) for lat, lon in points]


def density_figure(points, title=None, gridsize=30):
    """A matplotlib Figure of request density as hexagonal bins.

    Built without pyplot, so it works in any backend and in tests. One hue,
    light to deep, so density reads as more of the same colour."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    from REQreate.map_attribution import add_osm_attribution

    figure = Figure(figsize=(8, 6), dpi=100, facecolor="white")
    ax = figure.add_subplot(1, 1, 1)
    lats = [point[0] for point in points]
    lons = [point[1] for point in points]
    cmap = LinearSegmentedColormap.from_list("reqreate", HEATMAP_RAMP)
    bins = ax.hexbin(lons, lats, gridsize=gridsize, cmap=cmap, mincnt=1, linewidths=0.2, edgecolors="white")
    from matplotlib.ticker import MaxNLocator
    colorbar = figure.colorbar(bins, ax=ax, shrink=0.8)
    colorbar.locator = MaxNLocator(integer=True)
    colorbar.update_ticks()
    colorbar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    colorbar.set_label("Requests per cell", color=INK_SECONDARY)
    colorbar.outline.set_visible(False)
    # Degrees of longitude shrink with latitude; this keeps distances true.
    ax.set_aspect(1 / max(math.cos(math.radians(sum(lats) / len(lats))), 0.01))
    ax.set_xlabel("Longitude", color=INK_SECONDARY)
    ax.set_ylabel("Latitude", color=INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d4d4d4")
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    add_osm_attribution(figure, ax)
    figure.tight_layout()
    return figure

