"""The look of the figures in plots/: matplotlib's defaults at the printed size of a paper figure (one panel 5.3 in
wide, labels 9 pt, ticks and legends 8 pt, lines 1.2 pt, no grid), the colours, and one legend handle for a line with
its band. Import it before drawing: it sets matplotlib's rcParams."""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

PLOTS = Path(__file__).resolve().parent  # the plots folder: pdf/ and png/ hold the same folder tree; by-plot-type/ the PNGs by type
BY_TYPE = "by-plot-type"

WIDTH, ASPECT = 5.3, 0.62  # a one-panel figure: 0.75 of a 7.06 in text block, and its height over its width
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
FIT = "red"  # fit lines
FIT_LW = 2.6  # a fit line is drawn wide and dashed, under the data
BAND_ALPHA = 0.25
PNG_DPI = 300
LEGEND = dict(handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})  # ax.legend(..., **LEGEND): a (band, line) handle drawn as one

plt.rcdefaults()
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "figure.titlesize": 10,
    "legend.fontsize": 8, "legend.title_fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.2, "lines.markersize": 4, "errorbar.capsize": 2,
    "figure.constrained_layout.use": True,  # labels fit inside the figure, which keeps its size
    "savefig.dpi": PNG_DPI, "pdf.fonttype": 42,  # the PDF's text stays text
})


def figure(width=WIDTH, aspect=ASPECT, **subplots):
    """A new figure `width` inches wide and `aspect` * `width` tall: (fig, ax), or (fig, axes) with `subplots`."""
    return plt.subplots(figsize=(width, aspect * width), **subplots)


def save(fig, name, by_type=None):
    """Writes a figure as PLOTS/pdf/<name>.pdf and PLOTS/png/<name>.png (name a path relative to the plots folder,
    without a suffix, e.g. "NTK-r-KRR/<event name>/<key>/NTK/spectrum"), and closes it. With by_type = (plot type,
    stem), a copy of the PNG also goes to PLOTS/by-plot-type/<plot type>/<stem>.png, where the figures of one type
    (one plotting function) of every key sit together. Returns the paths written."""
    paths = [PLOTS / kind / Path(name).with_suffix("." + kind) for kind in ("pdf", "png")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    plt.close(fig)
    if by_type is not None:
        plot_type, stem = by_type
        copy = PLOTS / BY_TYPE / plot_type / f"{stem}.png"
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths[1], copy)
        paths.append(copy)
    return paths


def save_in(fig, folder, name, close=True):
    """Writes a figure as <folder>/<name>.pdf and <folder>/<name>.png side by side (a narrative's own folder, outside
    pdf/ and png/), and closes it unless close is False (a figure that save then writes again). Returns the paths
    written."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.{kind}" for kind in ("pdf", "png")]
    for path in paths:
        fig.savefig(path)
    if close:
        plt.close(fig)
    return paths


def banded(line, band):
    """One legend handle for a line and its uncertainty band (the line drawn over the band): pass the tuple to
    ax.legend's handles, with **LEGEND."""
    return (band, line)
