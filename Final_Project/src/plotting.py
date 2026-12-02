"""Matplotlib helpers shared by the report figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

FIGURE_SCALE = 0.68  # figure sizes target the 5.9 in text width, so fonts stay readable in the report


def subplots(*args, figsize=None, **kwargs):
    """plt.subplots with every figure size scaled down for the A4 report."""
    if figsize is not None:
        figsize = (figsize[0] * FIGURE_SCALE, figsize[1] * FIGURE_SCALE)
    return plt.subplots(*args, figsize=figsize, **kwargs)
