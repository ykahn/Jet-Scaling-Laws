"""UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at (by Amir); this code has not been
reviewed. Author: Claude (Anthropic), for Amir.

The figure style of sem_plots.py: a copy of the efp project's plotstyle.py (MotherFolder's efp/code/efp/), without
its Dalitz-map part, so that the plots here look like the drafts Amir saw.
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Cells run in VS Code or JupyterLab show their figures inline. A plain script draws to files only,
# so it needs no screen (here or on the cluster).
INTERACTIVE = "ipykernel" in sys.modules
if not INTERACTIVE:
    plt.switch_backend("Agg")

FULL = 6.5  # printed width of a full-width figure, in inches
HALF = 3.2  # two of these fit side by side

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

# Categorical slots, always used in this order: blue, orange, aqua, yellow, magenta, green, violet,
# red. Scatter plots and small multiples use at most the first three; past eight series, group or
# facet instead of inventing colours.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")

# Magnitudes (positive values, e.g. a heatmap of |correlation|): one hue, light to dark.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq-blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

# Signed values (e.g. correlations, with vmin=-1, vmax=1): red below zero, blue above, grey at zero.
# The red steps match the blue steps in lightness, so neither sign looks stronger. For any heatmap,
# turn the grid off: ax.grid(False).
DIVERGING = LinearSegmentedColormap.from_list(
    "div-red-blue", ["#892b2a", "#e34948", "#ea9a93", "#f0efec", "#86b6ef", "#3987e5", "#184f95"]
)
for _cmap in (SEQUENTIAL, DIVERGING):
    matplotlib.colormaps.register(_cmap, force=True)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.constrained_layout.use": True,  # labels fit inside the figure, which keeps its size
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "errorbar.capsize": 0,
        "image.cmap": "seq-blue",
        "savefig.dpi": 200,
        "pdf.fonttype": 42,  # embed TrueType fonts, so the PDF's text stays text
    }
)


def figure(width=FULL, aspect=0.62, **subplots):
    """A new figure, `width` inches wide and `aspect` * `width` tall; `subplots` go to subplots."""
    return plt.subplots(figsize=(width, aspect * width), **subplots)


def save(fig, path):
    """Save `fig` as <path>.pdf (for reports) and <path>.png (for chat).

    `path` is given without a suffix ("figures/curve"); a .pdf or .png suffix is dropped.
    Returns the two files written, for the run record. A script closes the figure here, to free
    its memory; in a notebook it stays open, so the cell shows it.
    """
    path = Path(path)
    if path.suffix in (".pdf", ".png"):
        path = path.with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    written = [path.parent / (path.name + suffix) for suffix in (".pdf", ".png")]
    for file in written:
        # No creation date in the PDF, so that the same figure gives the same file on every run.
        fig.savefig(file, metadata={"CreationDate": None} if file.suffix == ".pdf" else None)
    if not INTERACTIVE:
        plt.close(fig)
    return written
