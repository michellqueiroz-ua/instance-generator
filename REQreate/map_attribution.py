"""Shared OpenStreetMap ODbL attribution helpers for static Matplotlib/OSMnx maps."""

import matplotlib.pyplot as plt
import osmnx as ox

OSM_ATTRIBUTION = "Map data \u00a9 OpenStreetMap contributors (ODbL)"


def add_osm_attribution(fig, ax=None, text=OSM_ATTRIBUTION):
    """Attach an OpenStreetMap ODbL attribution badge to ``ax`` (or ``fig``) before saving."""
    bbox = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)
    if ax is not None:
        return ax.text(
            0.99,
            0.01,
            text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#333333",
            bbox=bbox,
            zorder=100,
        )
    return fig.text(
        0.99,
        0.01,
        text,
        ha="right",
        va="bottom",
        fontsize=7,
        color="#333333",
        bbox=bbox,
        zorder=100,
    )


def save_attributed_graph(G, filepath, **plot_kwargs):
    """Plot an OSMnx graph with ODbL attribution attached, save to ``filepath``, and close the figure."""
    kwargs = dict(plot_kwargs)
    dpi = kwargs.pop("dpi", 300)
    bbox_inches = kwargs.pop("bbox_inches", "tight")
    for reserved in ("show", "close", "save", "filepath"):
        kwargs.pop(reserved, None)

    fig, ax = ox.plot_graph(G, show=False, close=False, save=False, **kwargs)
    try:
        add_osm_attribution(fig, ax)
        fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    finally:
        plt.close(fig)
    return filepath
