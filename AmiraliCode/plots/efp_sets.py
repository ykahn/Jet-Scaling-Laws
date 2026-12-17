"""The EFPsets narrative: d_eff of the fixed KRR fit against the EFP set's D (at V = 3) and against its V (at D = 10),
for Z -> q qbar and uniform events at M = 3, 4, 5 and the showers, at the default setting (91.188 GeV, alpha_s 0.1365
running, massless quarks, depth 4, standardized features, sigma_b^2 = 0.1, the K-random target).

One figure, deffFit_vsD-V, two panels sharing y: left d_eff against D for G(3, D), D = 5, 10, 15, 20, 25; right against
V for G(V, 10), V = 2, ..., 6 (the panel's fixed V or D under its x label); one line per M (colour), Z -> q qbar solid with filled markers, uniform dashed with
open markers; bars: max(u_samples, u_fit) carried through 1 / gamma (post_processing.deff_fit); Weyl's d = 3M - 7
dotted where it lies in the y range. A key whose KRR files are not there yet is left out, so the figure can be drawn
while the runs come in.

Run from AmiraliCode:  python plots/efp_sets.py   (writes plots/EFPsets/deffFit_vsD-V.pdf and .png)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plots import style  # noqa: E402  (sets matplotlib's look)
from post_processing import deff_fit  # noqa: E402

PLOTS = Path(__file__).resolve().parent / "EFPsets"  # where save writes: the narrative's own folder
D_SCAN, V_SCAN = (5, 10, 15, 20, 25), (2, 3, 4, 5, 6)  # G(3, D) and G(V, 10)
MS = (3, 4, 5, "shower")
PROCESSES = ("Zqq", "uniform")
COLOUR = {3: style.BLUE, 4: style.ORANGE, 5: style.GREEN, "shower": "#8e44ad"}
PROCESS_NAME = {"Zqq": r"$Z \to q\bar q$", "uniform": "uniform"}
LINE = {"Zqq": dict(ls="-", mfc=None), "uniform": dict(ls="--", mfc="white")}  # filled markers for Z, open for uniform
MARKER = {3: "o", 4: "o", 5: "o", "shower": "o"}  # M is told by colour alone (Amir, 2026-12-15); the process by the line style and the marker fill


def key(process, M, V, D):
    """The key of the default setting with the process, M (a number or "shower") and the feature set efpV<V>D<D>."""
    return dict(process=process, ecm=91.188, alpha_s=0.1365, alpha_s_running=True, massless=True, M=M,
                features=f"efpV{V}D{D}", target="none" if M == "shower" else "thrust", depth=4, normalize="none",
                sb2=0.1, gauss=None)


def deff_table(scan, fixed):
    """d_eff of every (process, M, x) with x in scan: {(process, M, x): (d_eff, u)} (deff_fit), leaving out the keys
    whose KRR files are missing.

    Inputs:
    scan: the values of D (fixed = ("V", 3)) or of V (fixed = ("D", 10)).
    fixed: ("V", 3) for the D scan, ("D", 10) for the V scan.
    """
    out = {}
    for process in PROCESSES:
        for M in MS:
            for x in scan:
                V, D = (fixed[1], x) if fixed[0] == "V" else (x, fixed[1])
                try:
                    out[process, M, x] = deff_fit(key(process, M, V, D))
                except FileNotFoundError:
                    continue
    return out


def _panel(ax, table, scan, xlabel):
    """One panel: d_eff against x for every (process, M) in the table, the series shifted a little in x so that
    their bars stay apart."""
    series = sorted({(p, M) for p, M, _ in table}, key=lambda s: (PROCESSES.index(s[0]), MS.index(s[1])))
    shift = 0.012 * (scan[-1] - scan[0])
    for i, (process, M) in enumerate(series):
        xs = [x for x in scan if (process, M, x) in table]
        d = np.array([table[process, M, x][0] for x in xs])
        u = np.array([table[process, M, x][1] for x in xs])
        ax.errorbar(np.array(xs, float) + shift * (i - (len(series) - 1) / 2), d, u, color=COLOUR[M],
                    marker=MARKER[M], mec=COLOUR[M], **LINE[process])
    ax.set_xticks(scan)
    ax.set_xlabel(xlabel)


def plot_deff_vs_D_V():
    """The figure: d_eff against D (left, V = 3) and against V (right, D = 10), one y range for both panels; the Weyl
    values d = 3M - 7 of the fixed M inside that range, dotted and labelled. Output: the figure, and the two tables
    (deff_table's) behind it."""
    table_D, table_V = deff_table(D_SCAN, ("V", 3)), deff_table(V_SCAN, ("D", 10))
    fig, (ax_D, ax_V) = style.figure(width=2 * style.WIDTH, aspect=style.ASPECT / 2, ncols=2, sharey=True)
    _panel(ax_D, table_D, D_SCAN, "$D$\n$V = 3$")
    _panel(ax_V, table_V, V_SCAN, "$V$\n$D = 10$")
    ax_D.set_ylabel(r"$d_{\rm eff} = 1/\gamma$,  $\gamma$ fitted over $10^4 \leq P \leq 10^5$")
    lo, hi = ax_D.get_ylim()
    for M in (3, 4, 5):
        d_weyl = 3 * M - 7
        if lo < d_weyl < hi:
            for ax in (ax_D, ax_V):
                ax.axhline(d_weyl, color=COLOUR[M], ls=":", lw=1)
            ax_D.annotate(f"$d = {d_weyl}$ ($M = {M}$)", (0, d_weyl), xycoords=("axes fraction", "data"), xytext=(3, 3),
                          textcoords="offset points", ha="left", color=COLOUR[M], fontsize=8)
    handles = [plt_line(COLOUR[M], "-", MARKER[M], f"$M = {M}$" if M != "shower" else "shower") for M in MS]
    handles += [plt_line("k", LINE[p]["ls"], "o", PROCESS_NAME[p], mfc=LINE[p]["mfc"]) for p in PROCESSES]
    setting = r"$\sqrt{s} = 91.2$ GeV, $\alpha_s = 0.1365$ running, massless quarks; NTK $L = 4$, $\sigma_b^2 = 0.1$, standardized EFPs"
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False, title=setting, title_fontsize=9)
    return fig, (table_D, table_V)


def plt_line(colour, ls, marker, label, mfc=None):
    """A legend handle: a line of the colour and style with the marker."""
    from matplotlib.lines import Line2D

    return Line2D([], [], color=colour, ls=ls, marker=marker, mec=colour, mfc=mfc or colour, label=label)


def save():
    """Writes deffFit_vsD-V.pdf and .png into PLOTS (style.save_in); says which keys were left out. Returns the paths."""
    fig, (table_D, table_V) = plot_deff_vs_D_V()
    have = len(table_D) + len(table_V)
    print(f"{have} of {len(PROCESSES) * len(MS) * (len(D_SCAN) + len(V_SCAN))} keys drawn")
    return style.save_in(fig, PLOTS, "deffFit_vsD-V")


if __name__ == "__main__":
    for path in save():
        print(path)
