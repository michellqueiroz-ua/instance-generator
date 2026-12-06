"""The desktop app's look, in one place.

Neutral graphite surfaces with one accent: a transit-line teal used for the
primary action, the selection and the request origins on the map. The values
are plain data so the map and chart code can use them without Tkinter.
"""

ACCENT = "#0f766e"
ACCENT_HOVER = "#115e59"
ACCENT_SOFT = "#ccfbf1"  # selected rows
INK = "#171717"
INK_SECONDARY = "#525252"
INK_MUTED = "#737373"
HAIRLINE = "#e5e5e5"
BORDER = "#d4d4d4"
RAISED = "#f4f4f5"  # sidebar and table headings
BACKGROUND = "#fafafa"
SURFACE = "#ffffff"
NEGATIVE = "#dc2626"
WARNING = "#b45309"

# Light to deep teal for request density.
HEATMAP_RAMP = ["#f0fdfa", "#99f6e4", "#14b8a6", ACCENT, "#134e4a"]

# First installed family wins. IBM Plex is the app's typeface where present;
# the rest are the platforms' own interface fonts.
SANS_FAMILIES = ("IBM Plex Sans", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Cantarell",
                 "Ubuntu", "DejaVu Sans", "Helvetica", "Arial")
MONO_FAMILIES = ("IBM Plex Mono", "Cascadia Mono", "Consolas", "SF Mono", "Menlo",
                 "DejaVu Sans Mono", "Courier New", "Courier")

# Point sizes.
SIZE_BODY = 10
SIZE_SMALL = 9
SIZE_H1 = 18
SIZE_H2 = 13
SIZE_METRIC = 18


def pick_family(installed, preferences, fallback="TkDefaultFont"):
    """The first of preferences found in installed (case-insensitive), else fallback."""
    available = {name.casefold(): name for name in installed}
    for name in preferences:
        if name.casefold() in available:
            return available[name.casefold()]
    return fallback
