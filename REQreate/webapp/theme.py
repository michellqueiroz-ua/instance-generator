"""The web app's Streamlit theme, in one place.

`reqreate app` passes these as --theme.* flags, so an installed package looks
the same as a checkout, where .streamlit/config.toml carries the same values
(tests/test_webapp_theme.py keeps the two in step).

Neutral graphite surfaces with one accent: a transit-line teal used for the
primary action, the selection and the request origins on the map.
"""

ACCENT = "#0f766e"
INK = "#171717"
INK_SECONDARY = "#525252"
INK_MUTED = "#737373"
HAIRLINE = "#e5e5e5"
RAISED = "#f4f4f5"

_SANS = "'IBM Plex Sans':https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap, sans-serif"
_MONO = "'IBM Plex Mono':https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap, monospace"

THEME = {
    "base": "light",
    "primaryColor": ACCENT,
    "backgroundColor": "#fafafa",
    "secondaryBackgroundColor": RAISED,
    "textColor": INK,
    "linkColor": ACCENT,
    "borderColor": HAIRLINE,
    "showWidgetBorder": True,
    "showSidebarBorder": True,
    "baseRadius": "8px",
    "buttonRadius": "8px",
    "baseFontSize": 15,
    "headingFontWeights": "500",
    "font": _SANS,
    "codeFont": _MONO,
}


def theme_flags():
    """THEME as Streamlit command line flags."""
    flags = []
    for key, value in THEME.items():
        if isinstance(value, bool):
            value = str(value).lower()
        flags += [f"--theme.{key}", str(value)]
    return flags
