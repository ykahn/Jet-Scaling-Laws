"""The slides of the dimension argument: one figure built up in stages for the two event sets (event_sets.py), ZQQ on
the left and UNIFORM on the right, with pages of definitions before the stage that needs them: the local sphere
count and what the black and the faint lines are (before stage 3), the tent rule (before stage 5), the distance
between the momenta of two events (before stage 6): dimensionArgument/slides_N<N>.pdf (one page per stage) and, in plots/dimensionArgument/,
ntk_spectrum_N<N>.png (stage 4), ntk_spectrum_tent_N<N>.png (stage 5) and ntk_spectrum_tent_sij_N<N>.png (stage 6).

    1  the measured NTK spectrum: the Richardson estimate of lambda_k / lambda_1 at N_BIG, the mean over the samples
       with its SEM band, every mode drawn, a dashed line at the trusted range (post_processing.trusted_range);
    2  under it, the local slope as a dimension: d_eff(k) = 1 / (alpha(k) - 1), the d for which the local exponent
       alpha(k) (post_processing.local_alpha) is 1 + 1/d; the band is alpha(k)'s uncertainty (the larger of the two
       of post_processing) carried through, u / (alpha(k) - 1)^2;
    3  the reconstruction of the draft's local sphere count (reconstruct.py) from one sample of N events (black) and
       from N_FAINT events (grey): on top lambda = C t at k = N_sp(t), below 1 / (alpha(k) - 1) of that curve (slope);
    4  between the two rows, the reconstructed lambda over the measured one (interpolated in ln k);
    5  the tent rule (reconstruct_tent.py) from the same events and the same distances, in blue (N_FAINT: light blue);
    6  the tent rule on the distances between the events' momenta, as sorted pair invariants s_ij
       (reconstruct_tent.py, sij), in green (N_FAINT: light green).

The last pages are the tests on other event sets (test_pages; <name>_ratio_N<N>.png in plots/dimensionArgument/), each
a grid of panels with the ratio of stage 4 for the local sphere count and the tent rule from N rows, no faint lines,
every panel on the same axes, a grey band from 1/1.1 to 1.1: the Gaussians of ZQQ (reconstruct_gauss.py), the showers
at 151 GeV and the events with more partons (event_sets.py's groups). A page is drawn once its files exist.
Then the section "KRR dimension": its title page, the page of the ridgeless KRR relations (KRR), the KRR loss of
the two event sets, the same with its local slope as a dimension below (draw_krr), and the page of the two
definitions of a reconstruction's dimension (DIMENSIONS), and the dimension from KRR with the reconstructions'
dimensions on the same axis (draw_krr_dimensions; krr_dimensions_N<N>.png).

A reconstruction does not fix the height of the spectrum: each rule has one constant C, which puts its N curve on the
measured one at k = K_MATCH; its N_FAINT curve uses the same C.

python plot_slides.py [N] [N_FAINT]: the sample sizes of the reconstructions (30,000 and N/2 unless given; N_FAINT
is a sample size reconstruct.py has stored, the half of a sample or a sample of its own).
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

import eq12  # noqa: E402
from dimensionArgument import krr_theory  # noqa: E402
from dimensionArgument.event_sets import EVENT_SETS  # noqa: E402
from dimensionArgument.reconstruct import folder  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from keys import NTK_SAMPLES, paths  # noqa: E402
from plots import style  # noqa: E402
from plots.ntk_r_krr import _band, _vline  # noqa: E402
from dimensionArgument.event_sets import PARTONS, QMORE, QVECTORS, SHOWERS, ZQQ  # noqa: E402
from dimensionArgument.reconstruct_gauss import GAUSSIANS  # noqa: E402
import post_processing  # noqa: E402
from post_processing import (N_BIG, N_SMALL, WINDOW_FACTOR, KRR_final_loss_fn, krr_table, load_krr_draws,  # noqa: E402
                             local_alpha, local_gamma, richardson_samples, sem_over_rows, spectrum_departure,
                             trusted_range, window_centres)

PLOTS = style.PLOTS / "dimensionArgument"  # the figures of the dimension argument, PNGs only
SLIDES = Path(__file__).resolve().parent  # slides_N<N>.pdf goes here
SLIDE = (13.33, 7.5)  # a 16:9 slide, in inches
K_MATCH = 100  # the mode where each rule's N curve is put on the measured spectrum
PANEL = {"Zqq": r"$Z \to q\bar q$", "uniform": "uniform in phase space"}
PURPLE = "#8e44ad"
COLOURS = {"local": ("k", "0.6"), "tent": (style.BLUE, "#a9c9ef"), "tent_sij": (style.GREEN, "#a3dfc8"),
           "tent_semd": (PURPLE, "#d3bfe8"), "tent_semd1": (PURPLE, "#d3bfe8"),
           "local_without_A": ("k", "0.6"), "tent_b0": (style.BLUE, "#a9c9ef")}  # each rule's N curve and N_FAINT curve
LS = {"tent_semd1": "--", "local_without_A": "--", "tent_b0": "--"}  # the rules not drawn solid
PLAY_RULES = ("local", "local_without_A", "tent", "tent_b0")  # the section "Playing with ...": each rule, then its variant
PURPLES = ("tent_semd", "tent_semd1")  # the SEMD with power 2 and its deviation with power 1


def have(rule, keys, ns):
    """Whether the rule's file exists for every key and sample size."""
    return all((folder(key) / f"{rule}_N{n}_s{S}.npz").exists() for key in keys for n in ns)
NAMES = {"local": "local sphere count", "tent": "tent rule", "tent_sij": r"tent rule from momenta ($s_{ij}$)",
         "tent_semd": "tent rule on SEMD (power 2)", "tent_semd1": "tent rule on SEMD, power 1",
         "local_without_A": r"local sphere count, $n_A$ not counting $A$", "tent_b0": r"tent rule without the factor $1 + b\,\omega^2$"}  # the legend's entries
TITLES = {1: "The NTK spectrum of the two event sets",
          2: "Its local slope, written as a dimension",
          3: "The spectrum reconstructed from the distances between events: the local sphere count",
          4: "The reconstruction over the measured spectrum",
          5: "The tent rule on the same events and the same distances",
          6: "The tent rule from the momenta: distances between sorted pair invariants $s_{ij}$",
          7: "The tent rule on the spectral energy mover's distance (SEMD)"}


LOCAL_COUNT = ("The local sphere count",
               [r"$d_{AB}^2 \equiv \|x_A - x_B\|^2\,/\,n_0$",
                r"$n_A(\omega) \equiv \dfrac{1}{M}\sum_{B}\,\Theta(\omega - d_{AB})$",
                r"$t \equiv \omega_A\,n_A(\omega_A)$",
                r"$N^{\,l}_\mathrm{sp}(t) \equiv \dfrac{1}{M}\sum_{A}\,\dfrac{1}{n_A(\omega_A(t))}$",
                r"$\lambda = t\,,\qquad k = N^{\,l}_\mathrm{sp}(t)$"])
TENT = ("The tent rule",
        [r"$n_A(\omega) \equiv \dfrac{1}{M}\sum_{B \neq A}\,\Theta(\omega - d_{AB})$",
         r"$t \equiv \left(1 + b\,\omega_A^2\right)\int_0^{\omega_A} n_A(\omega)\,d\omega\,,\qquad b = 1$",
         r"$\int_0^{\omega_A} n_A(\omega)\,d\omega = \dfrac{1}{M}\sum_{B \neq A}\,(\omega_A - d_{AB})\,\Theta(\omega_A - d_{AB})$",
         r"$N^\mathrm{tent}_\mathrm{sp}(t) \equiv \dfrac{1}{M}\sum_{A}\,\dfrac{1}{n_A(\omega_A(t))}$",
         r"$\lambda = t\,,\qquad k = N^\mathrm{tent}_\mathrm{sp}(t)$"])


SIJ = ("The tent rule from the momenta",
       [r"for $M = 3$:   $s_{ij} = (p_i + p_j)^2$,$\qquad \sigma_A = \left(s^{(1)}_A,\ s^{(2)}_A,\ s^{(3)}_A\right),\quad s^{(1)}_A \geq s^{(2)}_A \geq s^{(3)}_A$",
        r"$d_{AB} = \dfrac{\|\sigma_A - \sigma_B\|}{\frac{1}{2}\,\max_{C,D}\,\|\sigma_C - \sigma_D\|}$",
        r"for $M > 3$:   $d_{AB} = \dfrac{1}{c}\,\min_{\pi}\ \left[\sum_{i<j}\left(s^A_{ij} - s^B_{\pi(i)\pi(j)}\right)^2\right]^{1/2}$",
        r"$\pi$: the $M!$ relabellings of the partons of $B$,$\qquad c = \frac{1}{2}\,\max_{C,D}$ of the same"])
SEMD = ("The tent rule on the spectral energy mover's distance",
        [r"For a mixed-$M$ event set (e.g. a shower), the $s_{ij}$ will not work.",
         r"We use  $\mathrm{SEMD}(A, B)$  between events $A$, $B$:   $d_{AB} = \mathrm{SEMD}(A, B)\,/\,c$",
         r"$s_A(\omega) = \sum_{i,j} z_i z_j\ \delta(\omega - \theta_{ij})$,$\qquad z_i = E_i / \sum_l E_l$,$\quad S_A(\omega) = \int_0^{\omega} s_A$",
         r"$\mathrm{SEMD}(A, B)^2 = \int_0^1 \left(S_A^{-1}(u) - S_B^{-1}(u)\right)^2 du$",
         r"dashed purple, power 1:   $\mathrm{SEMD}_1(A, B) = \int_0^1 \left|S_A^{-1}(u) - S_B^{-1}(u)\right| du$"])
PLAY = ("Playing with local spheres and tent rule",
        [r"black dashed: local sphere count, but with $n_A$ not counting $A$:",
         r"$n_A(\omega) \equiv \dfrac{1}{M}\sum_{B \neq A}\,\Theta(\omega - d_{AB})\,,\qquad t \equiv \omega_A\, n_A(\omega_A)$",
         r"blue dashed: tent rule, but without the factor $1 + b\,\omega_A^2$:",
         r"$t \equiv \int_0^{\omega_A} n_A(\omega)\,d\omega$",
         r"(each line: its own match to the measured spectrum at $k = 100$)"])
KRR = ("Ridgeless KRR",
       [r"target $f^*(x)$:  Gaussian process with  $\langle f^*(x)\rangle = 0$",
        r"$\langle f^*(x)\,f^*(x')\rangle = K(x, x')$     ($\langle\cdot\rangle$ over target draws)",
        r"for this target:   $r = \dfrac{\alpha - 1}{2\alpha}$",
        r"$\alpha = 1 + \dfrac{1}{d_\mathrm{eff}}$,$\qquad 2\alpha r = \gamma$",
        r"$d_\mathrm{eff}(\gamma(P)) = \dfrac{1}{\gamma(P)}$"])


DIMENSIONS = ("The dimension of a reconstruction, two definitions",
              [r"geometrical:   $d_\mathrm{local} := -\,\dfrac{\partial \ln N^{\,l}_\mathrm{sp}}{\partial \ln \bar\omega}$,$\qquad"
               r"d^\mathrm{\,geom}_\mathrm{tent} := -\,\dfrac{\partial \ln N^\mathrm{\,tent}_\mathrm{sp}}{\partial \ln \bar\omega}$",
               r"$\bar\omega(t) \equiv \dfrac{1}{M}\sum_A\,\omega_A(t)$   (the mean radius of the rule's balls at $t$)",
               r"NTK-motivated:   $d := \dfrac{1}{\alpha(k) - 1}$,$\qquad \alpha(k) := -\,\dfrac{\partial \ln \lambda}{\partial \ln k}$",
               r"with   $\lambda = t\,,\quad k = N_\mathrm{sp}(t)$   of the rule",
               r"For the local sphere count these are the same:   $\bar\omega = t\,N^{\,l}_\mathrm{sp}$"])


def draw_krr(with_d):
    """The KRR pages: the test loss of ridgeless KRR on the K-random target (a Gaussian process with covariance K)
    against the training size P for EVENT_SETS, with its SEM over the draws; with_d adds the row
    d_eff(P) = 1 / gamma(P), gamma(P) the local exponent of the loss (post_processing.local_gamma), with the larger of
    gamma's two uncertainties carried through. The Figure."""
    fig, axes = style.plt.subplots(2 if with_d else 1, 2, figsize=SLIDE, sharex=True, sharey="row", squeeze=False)
    key = EVENT_SETS[0]
    sets = load_krr_draws(key, "K-random")
    fig.suptitle(("Its local slope, written as a dimension" if with_d else "Ridgeless KRR on the two event sets") + "\n"
                 + ", ".join(f"{int(d['n_draws']):,} draws to $P = {int(d['p_max']):,}$" for d in sets))
    for column, key in enumerate(EVENT_SETS):
        P, L, sem, _ = KRR_final_loss_fn(key, "K-random")
        _band(axes[0, column], P, L, sem, style.ORANGE)
        axes[0, column].set_title(PANEL[key["process"]])
        if with_d:
            P, table = krr_table(key, "K-random")
            centres = np.geomspace(P[0] * WINDOW_FACTOR * 1.01, P[-1] / WINDOW_FACTOR / 1.01, 60)
            g, u_samples, u_fit = local_gamma(P, table, centres)
            _band(axes[1, column], centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, style.ORANGE)
            d = 3 * key["M"] - 7
            axes[1, column].axhline(d, color="k", ls=":", lw=1)
            axes[1, column].text(0.02, d, rf"$d = 3M - 7 = {d}$", fontsize=8, ha="left", va="bottom", transform=axes[1, column].get_yaxis_transform())
        axes[-1, column].set_xlabel("training size $P$")
    axes[0, 0].set(xscale="log", yscale="log", ylabel="test loss $L(P)$")
    if with_d:
        axes[1, 0].set(ylim=(0, 4), ylabel=r"$d_\mathrm{eff}(P) = 1/\gamma(P)$")
    return fig


def add_efp_krr(axes, key, centres):
    """On a Q-vector KRR page (loss, d_eff(P)): the same events with EFP features (key), from the pipeline's draws, in
    purple; then the legend. No EFP line if the key has no K-random KRR."""
    handles, labels = [axes[0].lines[0]], ["Q-vectors"]
    try:
        P, table = krr_table(key, "K-random")
        n = (~np.isnan(table)).sum(axis=0)
        handles.append(_band(axes[0], P, np.nanmean(table, axis=0), np.nanstd(table, axis=0, ddof=1) / np.sqrt(n), PURPLE))
        g, u_samples, u_fit = local_gamma(P, table, centres)
        _band(axes[1], centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, PURPLE)
        labels.append(f"EFPs ({key['features']} standardized), the pipeline's draws")
    except FileNotFoundError:
        pass
    axes[0].legend(handles, labels, loc="lower left", **style.LEGEND)


LEVELS = ((8192, "raw_nq8192", 2.4), (32768, "raw_nq32768", 3.6))  # more quantile levels: (n_Q, folder, line width)


def draw_krr_q(levels=False):
    """The Q-vector KRR page: draw_krr(True)'s two rows for the one key QVECTORS[0]: the test loss of ridgeless KRR on
    the K-random target against P, and d_eff(P) = 1 / gamma(P). The Figure.
    levels: also the Q-vectors with more quantile levels (LEVELS), in thicker orange lines: the fast runs in
    folder / <name> / krr, on Q-vectors that are not standardized. Preliminary, not fully checked."""
    key = QVECTORS[0]
    fig, axes = style.plt.subplots(2, 1, figsize=SLIDE, sharex=True)
    sets = load_krr_draws(key, "K-random")
    fig.suptitle(Q_KRR + (r": more quantile levels $n_Q$  (preliminary, not fully checked)" if levels else "") + "\n"
                 + rf"{key['features']} standardized: " + ", ".join(f"{int(d['n_draws']):,} draws to $P = {int(d['p_max']):,}$" for d in sets)
                 + (rf";  $n_Q = 8{{,}}192$ and $32{{,}}768$: not standardized, 10 draws to $P = 100{{,}}000$" if levels else ""))
    P, L, sem, _ = KRR_final_loss_fn(key, "K-random")
    _band(axes[0], P, L, sem, style.ORANGE)
    P, table = krr_table(key, "K-random")
    centres = np.geomspace(P[0] * WINDOW_FACTOR * 1.01, P[-1] / WINDOW_FACTOR / 1.01, 60)
    g, u_samples, u_fit = local_gamma(P, table, centres)
    _band(axes[1], centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, style.ORANGE)
    axes[1].axhline(3, color="k", ls="--", lw=1)
    axes[1].text(0.02, 3, "$d = 3$", fontsize=8, ha="left", va="bottom", transform=axes[1].get_yaxis_transform())
    add_efp_krr(axes, ZQQ, centres)
    if levels:
        handles, labels = [axes[0].lines[0]], [r"Q-vectors, $n_Q = 2{,}048$"]
        efp = axes[0].lines[1:2]  # the EFP line, if add_efp_krr drew one
        for nq, sub, lw in LEVELS:
            t = np.stack([np.load(f)["L"][P] for f in sorted((folder(key) / sub / "krr").glob("krr_fast_s*.npz"))])
            handles += axes[0].plot(P, t.mean(axis=0), color=style.ORANGE, lw=lw)
            labels.append("Q-vectors, $n_Q = " + f"{nq:,}".replace(",", "{,}") + "$ (not standardized)")
            g = local_gamma(P, t, centres)[0]
            axes[1].plot(centres, 1 / g, color=style.ORANGE, lw=lw)
        old = axes[0].get_legend()
        axes[0].legend(handles + efp, labels + [x.get_text() for x in old.get_texts()[1:]], loc="lower left", **style.LEGEND)
    axes[0].set(xscale="log", yscale="log", ylabel="test loss $L(P)$")
    axes[1].set(ylim=(0, 5), ylabel=r"$d_\mathrm{eff}(P) = 1/\gamma(P)$", xlabel="training size $P$")
    return fig


def draw_krr_q_shower():
    """The Q-vector shower's KRR page, from the fast runs (qspectra's krr_fast.py: one file per draw with the loss at
    every P, in folder(QMORE[0]) / krr_fast): draw_krr_q's two rows, at the pipeline's checkpoints P, the mean and the
    SEM over the draws. The Figure, or None without files. Preliminary, not fully checked."""
    key = QMORE[0]
    files = sorted((folder(key) / "krr_fast").glob("krr_fast_s*.npz"))
    if not files:
        return None
    P = krr_table(QVECTORS[0], "K-random")[0]  # the pipeline's checkpoints
    table = np.stack([np.load(f)["L"][P] for f in files])
    fig, axes = style.plt.subplots(2, 1, figsize=SLIDE, sharex=True)
    fig.suptitle(Q_KRR + "  (preliminary, not fully checked)\n"
                 rf"shower, $E_\mathrm{{CM}} = {key['ecm']:g}$ GeV, $\alpha_s = {key['alpha_s']}$, {key['features']} standardized;  "
                 rf"{len(files)} draws to $P = {P[-1]:,}$")
    _band(axes[0], P, table.mean(axis=0), table.std(axis=0, ddof=1) / np.sqrt(len(table)), style.ORANGE)
    centres = np.geomspace(P[0] * WINDOW_FACTOR * 1.01, P[-1] / WINDOW_FACTOR / 1.01, 60)
    g, u_samples, u_fit = local_gamma(P, table, centres)
    _band(axes[1], centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, style.ORANGE)
    add_efp_krr(axes, {**key, "features": "efpV3D20"}, centres)
    axes[0].set(xscale="log", yscale="log", ylabel="test loss $L(P)$")
    axes[1].set(ylim=(0, 10), ylabel=r"$d_\mathrm{eff}(P) = 1/\gamma(P)$", xlabel="training size $P$")
    return fig


RAW = "raw"  # in folder(QVECTORS[0]): spectra/ and krr/ of the not standardized Q-vectors (qspectra's raw_q.py)


def measured_raw():
    """measured(QVECTORS[0]) with the spectra of the not standardized Q-vectors (folder(QVECTORS[0]) / RAW / spectra),
    from the first samples stored at every size; "samples" counts them. None with fewer than 3."""
    spectra = folder(QVECTORS[0]) / RAW / "spectra"
    first = 0
    while all((spectra / f"L{QVECTORS[0]['depth']}_N{n}_s{first}.npy").exists() for n in (N_BIG, N_BIG // 2, N_SMALL, N_SMALL // 2)):
        first += 1
    if first < 3:
        return None
    paths_of = post_processing.paths
    kept = dict(post_processing._trusted)  # trusted_range keeps its results by key: the raw ones must not mix with them
    post_processing._trusted.clear()
    post_processing.paths, post_processing.NTK_SAMPLES = (lambda key: {**paths_of(key), "spectra": spectra}), first
    try:
        return {**measured(QVECTORS[0]), "samples": first}
    finally:
        post_processing.paths, post_processing.NTK_SAMPLES = paths_of, NTK_SAMPLES
        post_processing._trusted.clear()
        post_processing._trusted.update(kept)


def draw_raw_ntk():
    """Standardized against not standardized Q-vectors (QVECTORS[0]), the NTK: the measured spectrum and its
    d_eff(k), each with its trusted range; one colour, the not standardized one dashed. The Figure, or None without the
    raw spectra. The raw side is preliminary, not fully checked."""
    key, raw = QVECTORS[0], measured_raw()
    if raw is None:
        return None
    std = measured(key)
    fig, axes = style.plt.subplots(2, 1, figsize=SLIDE, sharex=True)
    fig.suptitle(Q_NTK + ": standardized vs not standardized  (not standardized: preliminary, not fully checked)\n"
                 rf"{key['features']}", fontsize=13)
    handles, labels = [], []
    for m, ls, name, colour, top in ((std, "-", f"standardized ({NTK_SAMPLES} samples)", "k", True), (raw, "--", f"not standardized ({raw['samples']} samples)", "0.45", False)):
        handles.append(_band(axes[0], m["k"], m["lam"], m["lam_sem"], style.ORANGE, ls=ls))
        labels.append(name)
        _band(axes[1], m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE, ls=ls)
        _vline(axes[0], m["trusted"]["spectrum"], rf"trusted, {name.split(' (')[0]}: $k \leq {m['trusted']['spectrum']:,}$", colour, bottom=not top)
        _vline(axes[1], m["trusted"]["alpha"], rf"trusted, {name.split(' (')[0]}: $k \leq {m['trusted']['alpha']:,}$", colour, bottom=not top)
    for d in (2, 3):
        axes[1].axhline(d, color="k", ls=":", lw=1)
    axes[0].legend(handles, labels, loc="lower left", **style.LEGEND)
    axes[0].set(xscale="log", yscale="log", ylabel=r"$\lambda_k / \lambda_1$")
    axes[1].set(ylim=(0, 5), ylabel=r"$d_\mathrm{eff}(k)$", xlabel="mode $k$")
    return fig


def draw_raw_krr():
    """Standardized against not standardized Q-vectors (QVECTORS[0]), ridgeless KRR on the K-random target: the loss
    and d_eff(P) = 1 / gamma(P); one colour, the not standardized one dashed. Standardized: the pipeline's draws; not
    standardized: the fast runs' draws (folder(QVECTORS[0]) / RAW / krr). The Figure, or None without them."""
    key = QVECTORS[0]
    files = sorted((folder(key) / RAW / "krr").glob("krr_fast_s*.npz"))
    if not files:
        return None
    P, table = krr_table(key, "K-random")
    sets = load_krr_draws(key, "K-random")
    raw = np.stack([np.load(f)["L"][P] for f in files])
    fig, axes = style.plt.subplots(2, 1, figsize=SLIDE, sharex=True)
    fig.suptitle(Q_KRR + ": standardized vs not standardized  (not standardized: preliminary, not fully checked)\n"
                 rf"{key['features']};  standardized: " + ", ".join(f"{int(d['n_draws']):,} draws to $P = {int(d['p_max']):,}$" for d in sets)
                 + rf";  not standardized: {len(files)} draws to $P = {P[-1]:,}$", fontsize=13)
    centres = np.geomspace(P[0] * WINDOW_FACTOR * 1.01, P[-1] / WINDOW_FACTOR / 1.01, 60)
    handles = []
    for t, ls in ((table, "-"), (raw, "--")):
        n = (~np.isnan(t)).sum(axis=0)
        handles.append(_band(axes[0], P, np.nanmean(t, axis=0), np.nanstd(t, axis=0, ddof=1) / np.sqrt(n), style.ORANGE, ls=ls))
        g, u_samples, u_fit = local_gamma(P, t, centres)
        _band(axes[1], centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, style.ORANGE, ls=ls)
    for d in (2, 3):
        axes[1].axhline(d, color="k", ls=":", lw=1)
    axes[0].legend(handles, ["standardized", "not standardized"], loc="lower left", **style.LEGEND)
    axes[0].set(xscale="log", yscale="log", ylabel="test loss $L(P)$")
    axes[1].set(ylim=(0, 5), ylabel=r"$d_\mathrm{eff}(P) = 1/\gamma(P)$", xlabel="training size $P$")
    return fig


def draw_krr_dimensions(N, N_faint, axes=None, krr_colour=style.ORANGE):
    """The dimension from KRR and from the reconstructions, on one axis for each of EVENT_SETS: d_eff(P) = 1 / gamma(P)
    of draw_krr against P, and at k = P the reconstructions' dimensions from N events (N_faint: faint): the local
    sphere count's 1 / (alpha(k) - 1) (equal to its geometrical one), the tent rule's 1 / (alpha(k) - 1) (solid) and
    its geometrical -d ln N_sp / d ln omega_bar (dashed; tent_radius.py's omega_bar, drawn where its file exists).
    The Figure; or, given a row of two axes, drawn into them (draw_krr_loss's third row), KRR in krr_colour."""
    own = axes is None
    fig, axes = style.plt.subplots(1, 2, figsize=SLIDE, sharex=True, sharey=True, squeeze=False) if own else (None, np.array([axes]))
    key = EVENT_SETS[0]
    if own:
        fig.suptitle("The dimension from KRR and from the reconstructions\n"
                     rf"reconstructions at $k = P$, from {N:,} events")
    for ax, key in zip(axes[0], EVENT_SETS):
        P, table = krr_table(key, "K-random")
        centres = np.geomspace(P[0] * WINDOW_FACTOR * 1.01, P[-1] / WINDOW_FACTOR / 1.01, 60)
        g, u_samples, u_fit = local_gamma(P, table, centres)
        handles = [_band(ax, centres, 1 / g, np.maximum(u_samples, u_fit) / g**2, krr_colour)]
        labels = [r"KRR: $1/\gamma(P)$"]
        geom = None
        for n, faint in ((N, False),):
            f = np.load(folder(key) / f"reconstruction_N{n}_s{S}.npz")
            local, = ax.plot(f["N_sp"], 1 / (slope(f["N_sp"], f["t"]) - 1), color=COLOURS["local"][faint])
            f = np.load(folder(key) / f"tent_N{n}_s{S}.npz")
            tent, = ax.plot(f["k"], 1 / (slope(f["k"], f["lam"]) - 1), color=COLOURS["tent"][faint])
            radius = folder(key) / f"tent_radius_N{n}_s{S}.npz"
            if radius.exists():
                geom, = ax.plot(f["k"], 1 / slope(f["k"], np.load(radius)["omega_bar"]), "--", color=COLOURS["tent"][faint])
        handles += [local, tent] + ([geom] if geom is not None else [])
        labels += [r"local sphere count: $1/(\alpha(k) - 1) = -\partial\ln N_\mathrm{sp}/\partial\ln\bar\omega$",
                   r"tent rule, NTK-motivated: $1/(\alpha(k) - 1)$"] + ([r"tent rule, geometrical: $-\partial\ln N_\mathrm{sp}/\partial\ln\bar\omega$"] if geom is not None else [])
        for rule in [rule for rule in PURPLES if have(rule, EVENT_SETS, (N, N_faint))]:
            for n, faint in ((N, False),):
                f = np.load(folder(key) / f"{rule}_N{n}_s{S}.npz")
                line, = ax.plot(f["k"], 1 / (slope(f["k"], f["lam"]) - 1), color=COLOURS[rule][faint], ls=LS.get(rule, "-"))
            handles.append(line)
            labels.append(NAMES[rule] + r": $1/(\alpha(k) - 1)$")
        d = 3 * key["M"] - 7
        ax.axhline(d, color="k", ls=":", lw=1)
        ax.text(0.02, d, rf"$d = 3M - 7 = {d}$", fontsize=8, ha="left", va="bottom", transform=ax.get_yaxis_transform())
        if own:
            ax.set_title(PANEL[key["process"]])
        ax.set_xlabel("training size $P$  (reconstructions: mode $k$)")
    axes[0, 0].legend(handles, labels, loc="lower right", **({**style.LEGEND, "fontsize": 6, "ncols": 2} if not own else style.LEGEND))
    axes[0, 0].set(xscale="log", ylim=(0, 4), ylabel=r"$d_\mathrm{eff}$")
    return fig


LOSS = ("The KRR loss from a spectrum\nEq. (12) of the draft (eq12.py), ridge 0, no noise",
        [r"$\kappa(P)$ solves   $\sum_k \dfrac{\lambda_k}{\lambda_k + \kappa} = P$",
         r"$\gamma = \dfrac{1}{P} \sum_k \dfrac{\lambda_k^2}{(\lambda_k + \kappa)^2}$",
         r"$E(P) = \dfrac{\kappa^2}{1 - \gamma} \sum_k \dfrac{p_k}{(\lambda_k + \kappa)^2}$,   $p_k$: the target's power in mode $k$",
         r"target = Gaussian process with covariance $K$:   $p_k = \lambda_k$",
         r"reconstruction:  its $\lambda(k)$ for $\lambda_k$ and for $p_k$"])
K_KRR_PAGES = 300_000  # the same on the KRR test pages (krr_panel), whose training sizes stop at a tenth of it
K_EQ12 = 1_000_000  # the explicit modes of Eq. (12)'s sums; the modes beyond are added in closed form (eq12.error)


def eq12_measured(key):
    """Eq. (12) as AmiraliCode computes it for the K-random target (eq12.richardson_extrapolated_mode: the Richardson
    spectrum and the stored tail of the target, each to its trusted end, then power laws), the mean over the NTK
    samples: (Ps, E), kept in the key's folder since it takes minutes."""
    file = folder(key) / f"eq12_measured_K{K_EQ12}.npz"
    if not file.exists():
        P = KRR_final_loss_fn(key, "K-random")[0]
        Ps = P[np.unique(np.searchsorted(P, np.geomspace(P[0], P[-1], 40)))].astype(float)
        E = []
        for s in range(NTK_SAMPLES):
            lam, tail, beyond = eq12.richardson_extrapolated_mode(key, N_BIG, "K-random", s, K=K_EQ12)
            E.append(eq12.error(lam, tail, Ps, beyond))
        np.savez(file, Ps=Ps, E=np.mean(E, axis=0))
    f = np.load(file)
    return f["Ps"], f["E"]


def eq12_reconstruction(k, lam, k_cut, Ps, K=K_EQ12):
    """Eq. (12) on a reconstructed spectrum, for the Gaussian-process target (p_k = lambda_k): lam(k) on the modes
    1..k_cut, continued by a power law with its slope there (krr_theory.extend) to K_EQ12 explicit modes, the rest in
    closed form. E at each of Ps."""
    full, a = krr_theory.extend(k, lam, k_cut, K)
    rest = full[-1] * len(full) / (a - 1)  # sum of lambda_k beyond the explicit modes
    return eq12.error(full, full[::-1].cumsum()[::-1] + rest, Ps, (a, rest))


def draw_krr_loss(N, data, N_faint):
    """The KRR loss and Eq. (12)'s predictions for EVENT_SETS. Top row: the measured loss on the K-random target with
    its SEM, Eq. (12) from the measured spectrum (eq12_measured), and Eq. (12) from each reconstruction from N events
    (eq12_reconstruction, cut at k = N / 10; in the measured spectrum's units through the matching at K_MATCH).
    Middle row: each prediction over the measured loss. Bottom row: draw_krr_dimensions, the dimensions from the slopes
    (N_faint: its faint curves). The Figure."""
    fig, axes = style.plt.subplots(3, 2, figsize=SLIDE, sharex=True, sharey="row", height_ratios=[3, 2, 3])
    key = EVENT_SETS[0]
    fig.suptitle("The KRR loss, and Eq. (12) on the measured and the reconstructed spectra\n"
                 rf"reconstructions from {N:,} events, used up to $k = {N // 10:,}$, then a power law with the slope there")
    rules = ["local", "tent"] + [rule for rule in PURPLES if have(rule, EVENT_SETS, (N,))]
    for column, key in enumerate(EVENT_SETS):
        top, bottom = axes[:2, column]
        m = data[key["process"]]
        lam_1 = richardson_samples(key, N_BIG)[:, 0].mean()  # the curves are lambda_k / lambda_1
        P, L, sem, _ = KRR_final_loss_fn(key, "K-random")
        handles, labels = [_band(top, P, L, sem, "0.35")], ["measured KRR loss"]
        Ps, E = eq12_measured(key)
        measured_L = np.interp(Ps, P, L)
        curves = [("Eq. (12) on the measured NTK spectrum", style.ORANGE, "-", E)]
        for rule in rules:
            k, lam_rule, _ = rule_curves(key, rule, N, N, m)[N]
            curves.append(("Eq. (12) on the " + NAMES[rule], COLOURS[rule][0], LS.get(rule, "-"), eq12_reconstruction(k[::-1], lam_1 * lam_rule[::-1], N // 10, Ps)))
        for label, colour, ls, E in curves:
            handles += top.plot(Ps, E, color=colour, ls=ls)
            labels.append(label)
            bottom.plot(Ps, E / measured_L, color=colour, ls=ls)
        bottom.axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
        bottom.axhline(1, color="k", ls=":", lw=1)
        top.set_title(PANEL[key["process"]])
    draw_krr_dimensions(N, N_faint, axes[2], "0.35")
    axes[0, 0].legend(handles, labels, loc="lower left", fontsize=7)
    axes[0, 0].set(xscale="log", yscale="log", ylabel="test loss $L(P)$")
    axes[1, 0].set(ylim=(0, 2), ylabel="Eq. (12) / KRR loss")
    return fig


Q_NTK = r"$\mathbf{Q}$-$\mathbf{vectors}$ - $\mathbf{NTKs}$"  # the bold first title line of the Q-vector pages
Q_KRR = r"$\mathbf{Q}$-$\mathbf{vectors}$ - $\mathbf{KRR}$"


def events_tag(n):
    """The legend's note on a reconstruction from 10,000 events, " (10k)"; empty at the other sizes."""
    return " (10k)" if n == 10_000 else ""


def draw_qvectors(N, N_faint):
    """The Q-vector page: draw's three rows for the one key QVECTORS[0] (ZQQ's events with Q-vector features): its
    measured NTK spectrum, and the four reconstructions from N events (N_faint: faint): the local sphere count and the
    tent rule on the distances between the Q-vector rows, and the tent rule on the s_ij distance and on the SEMD of the
    same events (ZQQ's files). The Figure."""
    key = QVECTORS[0]
    m = measured(key)
    fig, axes = style.plt.subplots(3, 1, figsize=SLIDE, sharex=True, height_ratios=[3, 2, 3])
    fig.suptitle(Q_NTK + "\n"
                 rf"$M = {key['M']}$, {key['features']} standardized")
    handles = [_band(axes[0], m["k"], m["lam"], m["lam_sem"], style.ORANGE)]
    labels = ["measured NTK spectrum"]
    _band(axes[2], m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE)
    _vline(axes[0], m["trusted"]["spectrum"], rf"trusted: $k \leq {m['trusted']['spectrum']:,}$")
    _vline(axes[1], m["trusted"]["spectrum"], "")
    _vline(axes[2], m["trusted"]["alpha"], rf"trusted: $k \leq {m['trusted']['alpha']:,}$")
    for rule in ["local", "tent", "tent_semd"] + [r for r in PURPLES[1:] if have(r, (ZQQ,), (N, N_faint))]:
        curves = rule_curves(key, rule, N, N_faint, m, momenta_key=ZQQ)
        for n, colour in ((N, COLOURS[rule][0]),):
            k, lam, d_eff = curves[n]
            line, = axes[0].plot(k, lam, color=colour, ls=LS.get(rule, "-"))
            axes[1].plot(k, lam / np.exp(np.interp(np.log(k), np.log(m["k"]), np.log(m["lam"]))), color=colour, ls=LS.get(rule, "-"))
            axes[2].plot(k, d_eff, color=colour, ls=LS.get(rule, "-"))
        handles.append(line)
        labels.append(NAMES[rule] + (" (Q-vector distances)" if rule in ("local", "tent") else "") + events_tag(N))
    d = 3  # Amir, 2026-12-15: the line at d = 3 for the Q-vectors of M = 3, dashed, with this label only
    axes[1].axhline(1, color="k", ls=":", lw=1)
    axes[2].axhline(d, color="k", ls="--", lw=1)
    axes[2].text(0.02, d, rf"$d = {d}$", fontsize=8, ha="left", va="bottom", transform=axes[2].get_yaxis_transform())
    axes[0].legend(handles, labels, loc="lower left", **style.LEGEND)
    axes[0].set(xscale="log", yscale="log", ylabel=r"$\lambda_k / \lambda_1$")
    axes[1].set(ylim=(0, 1.3), ylabel="reconstructed / measured")
    axes[2].set(ylim=(0, 4), ylabel=r"$d_\mathrm{eff}(k)$", xlabel="mode $k$")
    return fig


def title_only(fig, lines=None):
    """The page that goes before an experiment's page: the page's title alone, where the page has it, without the
    plots: the Figure. lines: the number of the title's first lines to keep (None: all)."""
    title = fig._suptitle
    page = style.plt.figure(figsize=SLIDE)
    page.suptitle("\n".join(title.get_text().split("\n")[:lines]), fontsize=title.get_fontsize())
    return page


def settings_page():
    """The first slide: what holds on every page unless the page says otherwise. The Figure."""
    key = EVENT_SETS[0]
    rows = (("events", rf"$Z \to q\bar q$ (and, next to it, events uniform in phase space),  $M = {key['M']}$ particles"),
            ("", rf"$\sqrt{{s}} = m_Z = {key['ecm']}$ GeV,  $\alpha_s = {key['alpha_s']}$ running,  massless quarks"),
            ("features", rf"EFPs ({key['features']}), standardized"),
            ("kernel", rf"NTK,  $L = {key['depth']}$,  $\sigma_b^2 = {key['sb2']:g}$"),
            ("measured spectrum", rf"$N = {N_BIG:,}$ events, the Richardson estimate $2\lambda_k(N) - \lambda_k(N/2)$, {NTK_SAMPLES} samples".replace(",0", "{,}0")),
            ("KRR", r"ridgeless;  target: Gaussian process with covariance $K$;  10,000 test events per draw"))
    fig = style.plt.figure(figsize=SLIDE)
    fig.text(0.5, 0.86, "Settings", fontsize=24, ha="center", va="center")
    fig.text(0.5, 0.76, "unless a page says otherwise", fontsize=15, ha="center", va="center", color="0.35")
    for i, (name, text) in enumerate(rows):
        y = 0.62 - 0.085 * i
        fig.text(0.23, y, name, fontsize=16, ha="right", va="center", weight="bold")
        fig.text(0.26, y, text, fontsize=16, ha="left", va="center")
    return fig


def section(title):
    """A slide with a section's title only: the Figure."""
    fig = style.plt.figure(figsize=SLIDE)
    fig.text(0.5, 0.5, title, fontsize=40, ha="center", va="center")
    return fig


def line_styles(N, N_faint):
    """A slide that says what the black and the faint lines are, and where the reconstructions are matched: the Figure."""
    with style.plt.rc_context({"figure.constrained_layout.use": False}):
        fig = style.plt.figure(figsize=SLIDE)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        for y, n, colour in ((0.68, N, COLOURS["local"][0]), (0.52, N_faint, COLOURS["local"][1])):
            ax.plot([0.27, 0.40], [y, y], color=colour, lw=4)
            ax.text(0.44, y, f"{n:,} events used", fontsize=28, va="center")
        ax.text(0.5, 0.33, rf"All reconstructed spectra are matched to the measured one at $k = {K_MATCH}$", fontsize=24, ha="center", va="center")
        ax.text(0.5, 0.17, r"The reconstructed $d_\mathrm{eff}$'s are (for uniformity and ease) calculated numerically from their $\lambda_k$," + "\n"
                r"by calculating their $\alpha(k)$ and setting $\alpha(k) = 1 + 1/d_\mathrm{eff}(k)$, similar to the measured NTK.",
                fontsize=20, ha="center", va="center", linespacing=1.6)
    return fig


def equations(title, lines, colour=None):
    """A slide with a title and equations only, one under the other: the Figure. colour: a solid line of this colour
    is drawn at the top, under the title (the line the page defines)."""
    with style.plt.rc_context({"mathtext.fontset": "cm", "figure.constrained_layout.use": False}):
        fig = style.plt.figure(figsize=SLIDE)
        fig.text(0.5, 0.9, title, fontsize=26, ha="center", va="center")
        if colour is not None:
            fig.add_artist(style.plt.Line2D([0.42, 0.58], [0.83, 0.83], color=colour, lw=3))
        for i, line in enumerate(lines):
            fig.text(0.5, 0.74 - min(0.15, 0.66 / max(len(lines) - 1, 1)) * i, line, fontsize=28 if len(lines) <= 5 else 24, ha="center", va="center")
        fig.canvas.draw()  # the text is laid out with the fonts of this context
    return fig


def tent_page():
    """The slide that defines the tent rule: the Figure. Each row is a left side, ending at the shared column of the
    relation signs, and a right side starting there; "B != A" under the sum of n_A is red (n_A does not count A here,
    unlike in the local sphere count), set as its own text under a bare sum sign, since mathtext has no colours."""
    X0, SIZE, RED = 0.30, 24, "#d62728"
    factor = r"\left(1 + b\,\omega_A^2\right)"
    rows = [(0.76, r"$n_A(\omega)$", [r"$\equiv\ \dfrac{1}{M}$", "SUM", r"$\Theta(\omega - d_{AB})$"]),
            (0.62, r"$t$", [rf"$\equiv\ {factor}\int_0^{{\omega_A}} n_A(\omega)\,d\omega\,,\qquad b = 1$"]),
            (0.50, "", [rf"$=\ {factor}\ n_A(\omega_A)\,\left(\omega_A - \langle d\rangle_A\right)$"]),
            (0.27, r"$t$", [r"$\approx\ n_A(\omega_A)\,\left(\omega_A - \langle d\rangle_A\right)\qquad$for small $\omega_A$"]),
            (0.15, r"$N^\mathrm{tent}_\mathrm{sp}(t)$", [r"$\equiv\ \dfrac{1}{M}\sum_{A}\,\dfrac{1}{n_A(\omega_A(t))}\,,\qquad \lambda = t\,,\quad k = N^\mathrm{tent}_\mathrm{sp}(t)$"])]
    with style.plt.rc_context({"mathtext.fontset": "cm", "figure.constrained_layout.use": False}):
        fig = style.plt.figure(figsize=SLIDE)
        fig.text(0.5, 0.9, TENT[0], fontsize=26, ha="center", va="center")
        renderer = fig.canvas.get_renderer()
        to_fig = fig.transFigure.inverted()
        for y, left, right in rows:
            fig.text(X0 - 0.008, y, left, fontsize=SIZE, ha="right", va="center")
            x = X0
            for piece in right:
                text = fig.text(x, y, r"$\sum$" if piece == "SUM" else piece, fontsize=SIZE, ha="left", va="center")
                box = text.get_window_extent(renderer).transformed(to_fig)
                if piece == "SUM":
                    fig.text((box.x0 + box.x1) / 2, box.y0 - 0.004, r"$B \neq A$", fontsize=SIZE * 0.62, color=RED, ha="center", va="top")
                x = box.x1 + 0.006
        fig.text(X0, 0.39, r"where $\langle d\rangle_A$ is the average distance $d_{AB}$ of the points $B \neq A$ within $\omega_A$ of $A$",
                 fontsize=SIZE * 0.66, ha="left", va="center")
        fig.canvas.draw()  # the text is laid out with the fonts of this context
    return fig


def slope(k, lam):
    """The local exponent -d ln lam / d ln k of a curve at each of its points: the least-squares line through the
    points with k / WINDOW_FACTOR <= k' <= WINDOW_FACTOR k (NaN with fewer than 3)."""
    x, y, out = np.log(k), np.log(lam), np.full(len(k), np.nan)
    for i in range(len(k)):
        w = np.abs(x - x[i]) <= np.log(WINDOW_FACTOR)
        if w.sum() >= 3:
            out[i] = -np.polyfit(x[w], y[w], 1)[0]
    return out


def measured(key):
    """What the figure needs of the key's stored spectra: a dict with k, lam and lam_sem (the Richardson
    lambda_k / lambda_1, mean and SEM), ks, d_eff and d_eff_u (stage 2), and trusted (post_processing.trusted_range)."""
    lam_s = richardson_samples(key, N_BIG)
    rel = lam_s / lam_s[:, :1]  # each sample over its own lambda_1
    ks = window_centres(rel.shape[1])
    a, u_samples, u_fit = local_alpha(lam_s, ks)
    return dict(k=np.arange(1, rel.shape[1] + 1), lam=rel.mean(axis=0), lam_sem=sem_over_rows(rel), ks=ks,
                d_eff=1 / (a - 1), d_eff_u=np.maximum(u_samples, u_fit) / (a - 1) ** 2, trusted=trusted_range(key))


def rule_curves(key, rule, N, N_faint, m, momenta_key=None):
    """A rule's curves from N and N_faint events: {n: (k, lam, d_eff)}, k decreasing along each curve, lam with the
    constant C of the module docstring, d_eff = 1 / (alpha(k) - 1) with alpha(k) the curve's local exponent (slope).
    momenta_key: the key whose folder holds the rules from momenta (tent_sij, tent_semd), when it is not the key's own
    (the same events with other features)."""
    out = {}
    for n in (N, N_faint):
        if rule == "local":
            f = np.load(folder(key) / f"reconstruction_N{n}_s{S}.npz")
            k, lam = f["N_sp"], f["t"]
        elif rule in PLAY_RULES[1::2]:  # variants.py's two variants
            f = np.load(folder(key) / f"variants_N{n}_s{S}.npz")
            k, lam = (f["N_sp"], f["t"]) if rule == "local_without_A" else (f["k"], f["lam"])
        else:
            source = momenta_key if momenta_key is not None and rule in ("tent_sij",) + PURPLES else key
            f = np.load(folder(source) / f"{rule}_N{n}_s{S}.npz")
            k, lam = f["k"], f["lam"]
        out[n] = [k, lam, 1 / (slope(k, lam) - 1)]
    k, lam, _ = out[N]
    C = np.interp(np.log(K_MATCH), np.log(m["k"]), np.log(m["lam"])) - np.interp(np.log(K_MATCH), np.log(k[::-1]), np.log(lam[::-1]))
    for n in out:
        out[n][1] = np.exp(C) * out[n][1]
    return out


def draw(stage, data, N, N_faint):
    """The figure at a stage (the module docstring), on a slide: the Figure."""
    rows = ["spectrum"] + (["ratio"] if stage >= 4 else []) + (["d_eff"] if stage >= 2 else [])
    ratios = {"spectrum": 3, "ratio": 2, "d_eff": 3}
    fig, axes = style.plt.subplots(len(rows), 2, figsize=SLIDE, sharex=True, sharey="row", squeeze=False,
                                   height_ratios=[ratios[r] for r in rows])
    key = EVENT_SETS[0]
    fig.suptitle(TITLES[stage])
    rules = (["local"] if stage >= 3 else []) + (["tent"] if stage >= 5 else []) + ([rule for rule in PURPLES if have(rule, EVENT_SETS, (N, N_faint))] if stage >= 7 else [])
    for column, key in enumerate(EVENT_SETS):
        ax = dict(zip(rows, axes[:, column]))
        m = data[key["process"]]
        handles = [_band(ax["spectrum"], m["k"], m["lam"], m["lam_sem"], style.ORANGE)]
        labels = ["measured NTK spectrum"]
        _vline(ax["spectrum"], m["trusted"]["spectrum"], rf"trusted: $k \leq {m['trusted']['spectrum']:,}$")
        ax["spectrum"].set_title(PANEL[key["process"]])
        if "d_eff" in ax:
            _band(ax["d_eff"], m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE)
            _vline(ax["d_eff"], m["trusted"]["alpha"], rf"trusted: $k \leq {m['trusted']['alpha']:,}$")
            d = 3 * key["M"] - 7
            ax["d_eff"].axhline(d, color="k", ls=":", lw=1)
            ax["d_eff"].text(0.02, d, rf"$d = 3M - 7 = {d}$", fontsize=8, ha="left", va="bottom", transform=ax["d_eff"].get_yaxis_transform())
        if "ratio" in ax:
            ax["ratio"].axhline(1, color="k", ls=":", lw=1)
            _vline(ax["ratio"], m["trusted"]["spectrum"], "")
        for rule in rules:
            curves = rule_curves(key, rule, N, N_faint, m)
            for n, colour in list(zip((N_faint, N), COLOURS[rule][::-1]))[0 if stage <= 5 else 1:]:  # faint curves up to stage 5 only
                k, lam, d_eff = curves[n]
                line, = ax["spectrum"].plot(k, lam, color=colour, ls=LS.get(rule, "-"))
                ax["d_eff"].plot(k, d_eff, color=colour, ls=LS.get(rule, "-"))
                if "ratio" in ax:
                    ax["ratio"].plot(k, lam / np.exp(np.interp(np.log(k), np.log(m["k"]), np.log(m["lam"]))), color=colour, ls=LS.get(rule, "-"))
            handles.append(line)  # the N curve; the faint ones have no entry
            labels.append(NAMES[rule])
        if column == 0:
            ax["spectrum"].legend(handles, labels, loc="lower left", **style.LEGEND)
        axes[-1, column].set_xlabel("mode $k$")
    axes[0, 0].set(xscale="log", yscale="log", ylabel=r"$\lambda_k / \lambda_1$")
    if stage >= 2:
        axes[-1, 0].set(ylim=(0, 4), ylabel=r"$d_\mathrm{eff}(k)$")
    if stage >= 4:
        axes[1, 0].set(ylim=(0, 1.3), ylabel="reconstructed / measured")
    return fig


def draw_play(N, data):
    """The first page of the section "Playing with ...": draw's three rows for EVENT_SETS with PLAY_RULES from N events
    (the variants dashed), no faint curves. The Figure."""
    fig, axes = style.plt.subplots(3, 2, figsize=SLIDE, sharex=True, sharey="row", height_ratios=[3, 2, 3])
    key = EVENT_SETS[0]
    fig.suptitle("Playing with local spheres and tent rule\n"
                 rf"reconstructions from {N:,} events")
    for column, key in enumerate(EVENT_SETS):
        m = data[key["process"]]
        handles, labels = [_band(axes[0, column], m["k"], m["lam"], m["lam_sem"], style.ORANGE)], ["measured NTK spectrum"]
        _band(axes[2, column], m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE)
        for rule in PLAY_RULES:
            k, lam, d_eff = rule_curves(key, rule, N, N, m)[N]
            handles += axes[0, column].plot(k, lam, color=COLOURS[rule][0], ls=LS.get(rule, "-"))
            labels.append(NAMES[rule])
            axes[1, column].plot(k, lam / np.exp(np.interp(np.log(k), np.log(m["k"]), np.log(m["lam"]))), color=COLOURS[rule][0], ls=LS.get(rule, "-"))
            axes[2, column].plot(k, d_eff, color=COLOURS[rule][0], ls=LS.get(rule, "-"))
        _vline(axes[0, column], m["trusted"]["spectrum"], rf"trusted: $k \leq {m['trusted']['spectrum']:,}$")
        _vline(axes[1, column], m["trusted"]["spectrum"], "")
        _vline(axes[2, column], m["trusted"]["alpha"], rf"trusted: $k \leq {m['trusted']['alpha']:,}$")
        axes[1, column].axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
        axes[1, column].axhline(1, color="k", ls=":", lw=1)
        d = 3 * key["M"] - 7
        axes[2, column].axhline(d, color="k", ls=":", lw=1)
        axes[2, column].text(0.02, d, rf"$d = 3M - 7 = {d}$", fontsize=8, ha="left", va="bottom", transform=axes[2, column].get_yaxis_transform())
        axes[0, column].set_title(PANEL[key["process"]])
        axes[2, column].set_xlabel("mode $k$")
    axes[0, 0].legend(handles, labels, loc="lower left", **style.LEGEND)
    axes[0, 0].set(xscale="log", yscale="log", ylabel=r"$\lambda_k / \lambda_1$")
    axes[1, 0].set(ylim=(0, 2), ylabel="reconstructed / measured")
    axes[2, 0].set(ylim=(0, 4), ylabel=r"$d_\mathrm{eff}(k)$")
    return fig


def stored_samples(key):
    """The NTK samples whose spectrum at N_BIG and at its half are stored: a list of sample numbers."""
    spectra = paths(key)["spectra"]
    return [i for i in range(NTK_SAMPLES) if all((spectra / f"L{key['depth']}_N{n}_s{i}.npy").exists() for n in (N_BIG, N_BIG // 2))]


def measured_stored(key):
    """measured(key) when all NTK samples are stored. With fewer: the same dict from the stored samples
    (stored_samples), the SEM NaN with one sample, d_eff from the slope of the mean spectrum as for the reconstructions
    (`slope`), without a band, and no trusted range (None); "samples" counts the samples used. With 3 or more of the
    first samples stored at every size, measured(key) of those samples alone, trusted range included."""
    samples = stored_samples(key)
    if len(samples) == NTK_SAMPLES:
        return {**measured(key), "samples": NTK_SAMPLES}
    spectra = paths(key)["spectra"]
    first = 0  # the first samples that have every size the trusted range needs: N_BIG and N_SMALL, with their halves
    while all((spectra / f"L{key['depth']}_N{n}_s{first}.npy").exists() for n in (N_BIG, N_BIG // 2, N_SMALL, N_SMALL // 2)):
        first += 1
    if first >= 3:  # measured(key) and its trusted range from these samples alone: post_processing reads samples 0, ..., NTK_SAMPLES - 1
        post_processing.NTK_SAMPLES = first
        post_processing._trusted.pop(tuple(sorted(key.items())), None)
        try:
            return {**measured(key), "samples": first}
        finally:
            post_processing.NTK_SAMPLES = NTK_SAMPLES
            post_processing._trusted.clear()  # a range from fewer samples is not kept
    lam_s = np.stack([2 * np.load(spectra / f"L{key['depth']}_N{N_BIG}_s{i}.npy")[: N_BIG // 2] - np.load(spectra / f"L{key['depth']}_N{N_BIG // 2}_s{i}.npy") for i in samples])
    rel = lam_s / lam_s[:, :1]
    lam, ks = rel.mean(axis=0), window_centres(rel.shape[1])
    k = np.arange(1, len(lam) + 1)
    grid = np.unique(np.round(np.geomspace(1, len(lam), 400)).astype(int))  # the slope on a grid like the reconstructions'
    d = 1 / (slope(grid[::-1].astype(float), lam[grid[::-1] - 1]) - 1)[::-1]
    return dict(k=k, lam=lam, lam_sem=sem_over_rows(rel) if len(samples) > 1 else np.full(len(lam), np.nan), ks=grid, d_eff=d,
                d_eff_u=np.zeros(len(grid)), trusted=None, samples=len(samples))


def draw_v(N, N_faint):
    """The page "V = 2 versus V = 3": for EVENT_SETS (columns) and the two EFP sets efpV2D10 and efpV3D20 (two rows
    each: reconstructed / measured, and d_eff(k)), the local sphere count and the tent rule on the EFP distances and the
    tent rule on the s_ij distance (the same for both EFP sets: it does not use the features), from N events
    (N_faint: faint). The Figure."""
    fig, axes = style.plt.subplots(4, 2, figsize=SLIDE, sharex=True, sharey="row", height_ratios=[2, 3, 2, 3])
    fig.suptitle(r"$V = 2$ versus $V = 3$:  efpV2D10 and efpV3D20")
    for block, features in enumerate(("efpV2D10", "efpV3D20")):
        for column, base in enumerate(EVENT_SETS):
            key = {**base, "features": features}
            ratio, dim = axes[2 * block, column], axes[2 * block + 1, column]
            m = measured_stored(key)
            handles, labels = [_band(dim, m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE)], ["measured NTK spectrum"]
            for rule in ("local", "tent"):
                curves = rule_curves(key, rule, N, N_faint, m, momenta_key=base)
                for n, colour in ((N, COLOURS[rule][0]),):
                    k, lam, d_eff = curves[n]
                    ratio.plot(k, lam / np.exp(np.interp(np.log(k), np.log(m["k"]), np.log(m["lam"]))), color=colour)
                    line, = dim.plot(k, d_eff, color=colour)
                handles.append(line)
                labels.append(NAMES[rule] + events_tag(N))
            ratio.axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
            ratio.axhline(1, color="k", ls=":", lw=1)
            dim.axhline(2, color="k", ls=":", lw=1)
            if m["trusted"] is not None:
                _vline(ratio, m["trusted"]["spectrum"], "")
                _vline(dim, m["trusted"]["alpha"], rf"trusted: $k \leq {m['trusted']['alpha']:,}$")
            else:
                ratio.text(0.98, 0.08, f"measured: {m['samples']} of {NTK_SAMPLES} samples", fontsize=7, ha="right", transform=ratio.transAxes)
            if block == 0:
                ratio.set_title(PANEL[base["process"]])
            if column == 0:
                ratio.set_ylabel(rf"$V = {features[4]}$ ({features})" + "\nrecon. / measured", fontsize=8)
                dim.set_ylabel(r"$d_\mathrm{eff}(k)$")
            ratio.set_ylim(0, 2)
            dim.set_ylim(0, 4)
    axes[1, 0].legend(handles, labels, loc="upper left", fontsize=7, ncols=2, **style.LEGEND)
    axes[0, 0].set_xscale("log")
    for ax in axes[-1]:
        ax.set_xlabel("mode $k$")
    return fig


def draw_q_showers(keys, names, N, rules):
    """The Q-vector showers page: a column per key, draw's three rows: the measured spectrum and the reconstructions,
    the reconstructions over the measured spectrum, and d_eff(k), for the rules, from N events. The Figure."""
    fig, axes = style.plt.subplots(3, len(keys), figsize=SLIDE, sharex=True, sharey="row", squeeze=False, height_ratios=[3, 2, 3])
    fig.suptitle(Q_NTK + "\n" + rf"showers: $E_\mathrm{{CM}} = {keys[0]['ecm']:g}$ GeV, $\alpha_s = {keys[0]['alpha_s']}$, "
                 rf"{keys[0]['features']} standardized", fontsize=13)
    for column, (key, name) in enumerate(zip(keys, names)):
        top, ratio, dim = axes[:, column]
        m = measured_stored(key)
        handles = [_band(top, m["k"], m["lam"], m["lam_sem"], style.ORANGE)]
        labels = ["measured NTK spectrum" + ("" if m["samples"] == NTK_SAMPLES else f" ({m['samples']} of {NTK_SAMPLES} samples)")]
        _band(dim, m["ks"], m["d_eff"], m["d_eff_u"], style.ORANGE)
        for rule in rules:
            k, lam, d_eff = rule_curves(key, rule, N, N, m, momenta_key={**key, "features": "efpV3D20"})[N]
            handles.append(top.plot(k, lam, color=COLOURS[rule][0], ls=LS.get(rule, "-"))[0])
            ratio.plot(k, lam / np.exp(np.interp(np.log(k), np.log(m["k"]), np.log(m["lam"]))), color=COLOURS[rule][0], ls=LS.get(rule, "-"))
            dim.plot(k, d_eff, color=COLOURS[rule][0], ls=LS.get(rule, "-"))
            labels.append(NAMES[rule] + events_tag(N))
        ratio.axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
        ratio.axhline(1, color="k", ls=":", lw=1)
        if m["trusted"] is not None:
            _vline(top, m["trusted"]["spectrum"], rf"trusted: $k \leq {m['trusted']['spectrum']:,}$")
            _vline(ratio, m["trusted"]["spectrum"], "")
            _vline(dim, m["trusted"]["alpha"], rf"trusted: $k \leq {m['trusted']['alpha']:,}$")
        top.set_title(name, fontsize=10)
        dim.set_xlabel("mode $k$")
        if column == 0:
            top.legend(handles, labels, loc="lower left", **style.LEGEND)
    axes[0, 0].set(xscale="log", yscale="log", ylabel=r"$\lambda_k / \lambda_1$")
    axes[1, 0].set(ylim=(0, 2), ylabel="reconstructed / measured")
    axes[2, 0].set(ylim=(0, 6), ylabel=r"$d_\mathrm{eff}(k)$")
    return fig


def q_pages(N):
    """The test pages with Q-vector features (event_sets.QMORE), for the keys whose spectra and reconstructions exist:
    a list of (file name, Figure). The local sphere count and the tent rule on the distances between the Q-vector
    rows, and the tent rule on the SEMD of the same events (both powers); a key without spectra leaves its place empty."""
    def ready(key):
        return key if stored_samples(key) and have("tent", (key,), (N,)) else None

    def rules(keys):
        return ("local", "tent") + tuple(r for r in PURPLES if have(r, [{**k, "features": "efpV3D20"} for k in keys], (N,)))

    process = {"Zqq": r"$Z \to q\bar q$", "uniform": "uniform"}
    pages = []
    showers = [[ready(QMORE[0]), ready(QMORE[1])]]
    if showers[0][0] is not None:
        present = [k for k in showers[0] if k is not None]
        showers = [present]  # a shower without spectra takes no place
        pages.append(("q_showers", draw_q_showers(present, [process[k["process"]] + " shower" for k in present], N, rules(present))))
    zqq4, zqq5, zqq6, unif4 = (ready(k) for k in QMORE[2:])
    partons = [[zqq4, unif4], [zqq5, None], [zqq6, None]]
    present = [k for row in partons for k in row if k is not None]
    if zqq4 is not None:
        partons = [row for row in partons if row[0] is not None]
        titles = [[None if k is None else rf"{process[k['process']]}, $M = {k['M']}$" for k in row] for row in partons]
        pages.append(("q_partons", ratio_page(r"Q-vectors: $Z \to q\bar q$ with $M = 4, 5, 6$ and uniform with $M = 4$" + "\n"
                                              rf"{QMORE[2]['features']} standardized",
                                              partons, titles, N, rules=rules(present))))
    return pages


def ratio_panel(ax, key, N, rules=("local", "tent")):
    """One panel of a test page: the reconstructed spectrum over the measured one for the local sphere count and the
    tent rule from N rows of the key, the grey band from 1/1.1 to 1.1, the dashed line at the spectrum's trusted range.
    Output: the two lines."""
    samples = stored_samples(key)
    ax.axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
    ax.axhline(1, color="k", ls=":", lw=1)
    if len(samples) == NTK_SAMPLES:
        lam_s = richardson_samples(key, N_BIG)
        k_star = spectrum_departure(key)["k_star"]
        _vline(ax, int(N_BIG / N_SMALL * k_star) if k_star is not None else N_BIG // 2, "trusted", bottom=True)
    else:  # fewer samples than the trusted range needs: the stored ones, no trusted line
        spectra = paths(key)["spectra"]
        lam_s = np.stack([2 * np.load(spectra / f"L{key['depth']}_N{N_BIG}_s{i}.npy")[: N_BIG // 2] - np.load(spectra / f"L{key['depth']}_N{N_BIG // 2}_s{i}.npy") for i in samples])
        ax.text(0.98, 0.04, f"measured: {len(samples)} of {NTK_SAMPLES} samples", fontsize=7, ha="right", transform=ax.transAxes)
    lam = (lam_s / lam_s[:, :1]).mean(axis=0)
    data = dict(k=np.arange(1, len(lam) + 1), lam=lam)
    lines = []
    for rule in rules:
        k, lam_rule, _ = rule_curves(key, rule, N, N, data, momenta_key={**key, "features": "efpV3D20"})[N]
        lines.append(ax.plot(k, lam_rule / np.exp(np.interp(np.log(k), np.log(data["k"]), np.log(lam))), color=COLOURS[rule][0], ls=LS.get(rule, "-"))[0])
    return lines


def krr_panel(ax, key, N, rules=("local", "tent")):
    """One panel of a KRR test page: Eq. (12)'s loss over the measured KRR loss on the K-random target, against P, from
    the measured spectrum (p_k = lambda_k, to its trusted mode, then a power law) and from each rule's reconstruction
    from N rows (eq12_reconstruction, used up to k = N / 10, where the dashed line stands). The grey band is 1/1.1 to
    1.1. The curves take minutes, so they are kept in the key's folder. Output: the lines, the measured spectrum's first."""
    P, L, _, _ = KRR_final_loss_fn(key, "K-random")
    Ps = np.unique(np.round(np.geomspace(1, K_KRR_PAGES // 10, 16))).astype(float)
    lam = richardson_samples(key, N_BIG).mean(axis=0)
    data = dict(k=np.arange(1, len(lam) + 1), lam=lam / lam[0])
    file = folder(key) / f"krr_eq12_N{N}_s{S}.npz"
    kept = dict(np.load(file)) if file.exists() else {}
    if "measured" not in kept:
        kept["measured"] = eq12_reconstruction(data["k"], lam, trusted_range(key)["spectrum"], Ps, K_KRR_PAGES)
    for rule in rules:
        if rule not in kept:
            k, lam_rule, _ = rule_curves(key, rule, N, N, data)[N]
            kept[rule] = eq12_reconstruction(k[::-1], lam[0] * lam_rule[::-1], N // 10, Ps, K_KRR_PAGES)
    np.savez(file, **kept)
    measured_L = np.interp(Ps, P, L)
    ax.axhspan(1 / 1.1, 1.1, color="0.85", lw=0)
    ax.axhline(1, color="k", ls=":", lw=1)
    _vline(ax, N // 10, r"$P = k$ used", bottom=True)
    lines = ax.plot(Ps, kept["measured"] / measured_L, color=style.ORANGE)
    for rule in rules:
        lines += ax.plot(Ps, kept[rule] / measured_L, color=COLOURS[rule][0], ls=LS.get(rule, "-"))
    return lines


def ratio_page(title, keys, panel_titles, N, row_labels=None, rules=("local", "tent"), panel=ratio_panel):
    """A test page: a grid of ratio_panel, every panel on the same axes: the Figure.

    Inputs:
    title: the page's title (its lines).
    keys: the grid, a list of rows of keys; None leaves a place empty.
    panel_titles: the text above each panel, a grid like keys.
    row_labels: a label per row, written at its left, or None.
    """
    fig, axes = style.plt.subplots(len(keys), len(keys[0]), figsize=SLIDE, sharex=True, sharey=True, squeeze=False)
    fig.suptitle(title, fontsize=13)
    lines, first = None, None
    krr = panel is krr_panel
    for i, row in enumerate(keys):
        for j, key in enumerate(row):
            ax = axes[i, j]
            if key is None:
                ax.axis("off")
                continue
            lines = panel(ax, key, N, rules)
            first = ax if first is None else first
            ax.set_title(panel_titles[i][j])
            ax.tick_params(labelbottom=True)
            if i == len(keys) - 1 or keys[i + 1][j] is None:
                ax.set_xlabel("training size $P$" if krr else "mode $k$")
        left = next(axes[i, j] for j, key in enumerate(row) if key is not None)  # the row's first panel
        left.tick_params(labelleft=True)
        left.set_ylabel(("" if row_labels is None else row_labels[i] + "\n") + ("Eq. (12) / KRR loss" if krr else "reconstructed / measured"))
    first.legend(lines, (["measured NTK spectrum"] if krr else []) + [NAMES[rule] + events_tag(N) for rule in rules], loc="lower center", fontsize=7 if krr else None)
    axes[0, 0].set(xscale="log", ylim=(0, 2))
    return fig


def test_pages(N, play=False, krr=False):
    """The test pages whose files exist, in order: a list of (file name, Figure).
    Gaussians: the Gaussians of ZQQ, one panel each. Showers: the full showers at 151 GeV, a row per alpha_s, Zqq on
    the left and uniform on the right. Partons: Zqq with M = 4, 5, 6 on the left, uniform with M = 4 on the right.
    play: the pages of the section "Playing with ...": PLAY_RULES on every page, and no other rule.
    krr: the KRR pages: krr_panel in place of ratio_panel, for the keys with a measured KRR loss on the K-random target."""
    def with_krr(key):
        if key is None or not krr:
            return key is not None
        try:
            KRR_final_loss_fn(key, "K-random")
            return True
        except FileNotFoundError:
            return False

    def done(keys):
        return all((folder(key) / f"{'variants' if play else 'tent'}_N{N}_s{S}.npz").exists() for row in keys for key in row if key is not None)

    def extra(keys):  # the rules from momenta whose files every key has: the green and the purple line
        return () if play else tuple(rule for rule in PURPLES if all((folder(key) / f"{rule}_N{N}_s{S}.npz").exists() for key in keys))

    process = {"Zqq": r"$Z \to q\bar q$", "uniform": "uniform"}
    base = PLAY_RULES if play else ("local", "tent")
    pages = []
    gauss = [[{**ZQQ, "gauss": m} for m in GAUSSIANS[i : i + 4]] for i in range(0, len(GAUSSIANS), 4)]
    gauss = [[key if with_krr(key) else None for key in row] for row in gauss]
    panel = dict(panel=krr_panel) if krr else {}
    lead = "KRR: Eq. (12) on the reconstructions over the measured loss\n" if krr else ""
    if done(gauss):
        titles = [[None if key is None else "the whole covariance" if key["gauss"] == "full" else rf"$m = {key['gauss']}$" for key in row] for row in gauss]
        pages.append(("gaussians", ratio_page(lead + rf"Testing this for Gaussians ~ $Z \to q\bar q$ data, "
                                              r"keeping the top $m$ eigenvalues", gauss, titles, N, rules=base, **panel)))
    showers = [list(SHOWERS[i : i + 2]) for i in range(0, len(SHOWERS), 2)]
    if done(showers):
        titles = [[process[key["process"]] + " shower" if i == 0 else "" for key in row] for i, row in enumerate(showers)]
        pages.append(("showers", ratio_page(lead + "Different $\\alpha_s$ showers\n" + rf"$E_\mathrm{{CM}} = {SHOWERS[0]['ecm']:g}$ GeV",
                                            showers, titles, N, [rf"$\alpha_s = {row[0]['alpha_s']}$" for row in showers],
                                            rules=base + tuple(r for r in extra(SHOWERS) if r in PURPLES), **panel)))
    partons = [[PARTONS[0], PARTONS[3]], [PARTONS[1], None], [PARTONS[2], None]]
    if done(partons):
        titles = [[None if key is None else rf"{process[key['process']]}, $M = {key['M']}$" for key in row] for row in partons]
        pages.append(("partons", ratio_page(lead + r"More partons: $Z \to q\bar q$ with $M = 4, 5, 6$ and uniform with $M = 4$", partons, titles, N,
                                            rules=base + extra(PARTONS), **panel)))
    return pages


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
    N_faint = int(sys.argv[2]) if len(sys.argv) > 2 else N // 2
    data = {key["process"]: measured(key) for key in EVENT_SETS}
    PLOTS.mkdir(exist_ok=True)
    before = {3: [equations(*LOCAL_COUNT), line_styles(N, N_faint)], 5: [tent_page()],
              7: []}  # the SEMD definition page (equations(*SEMD, colour=PURPLE)) is left out: Amir, 2026-12-15
    semd_ready = all((folder(key) / f"tent_semd_N{n}_s{S}.npz").exists() for key in EVENT_SETS for n in (N, N_faint))
    with PdfPages(SLIDES / f"slides_N{N}.pdf") as pdf:
        pdf.savefig(settings_page())
        for stage in [t for t in TITLES if t < 6 or (t == 7 and semd_ready)]:  # stage 6, the green line from momenta, is left out (Amir, 2026-12-15)
            for fig in before.get(stage, []) + [draw(stage, data, N, N_faint)]:
                pdf.savefig(fig)
            if stage >= 4:
                fig.savefig(PLOTS / {4: f"ntk_spectrum_N{N}.png", 5: f"ntk_spectrum_tent_N{N}.png", 6: f"ntk_spectrum_tent_sij_N{N}.png", 7: f"ntk_spectrum_tent_semd_N{N}.png"}[stage])
            style.plt.close("all")
        n_test = next(n for n in (N, N_faint, 10000) if test_pages(n))  # the test pages exist at 10,000 rows only so far
        for name, fig in test_pages(n_test):
            pdf.savefig(title_only(fig, 1 if name == "partons" else None))
            pdf.savefig(fig)
            fig.savefig(PLOTS / f"{name}_ratio_N{n_test}.png")
        if all(stored_samples({**key, "features": "efpV2D10"}) and have("tent", ({**key, "features": "efpV2D10"},), (10000, 5000)) for key in EVENT_SETS):
            fig = draw_v(10000, 5000)
            pdf.savefig(title_only(fig, 1))
            pdf.savefig(fig)
            fig.savefig(PLOTS / "v2_vs_v3_N10000.png")
        n_q = next((n for n in (N, N_faint, 10000) if (folder(QVECTORS[0]) / f"tent_N{n}_s{S}.npz").exists()), None)
        if n_q is not None and all((folder(ZQQ) / f"{rule}_N{n}_s{S}.npz").exists() for rule in ("tent_sij", "tent_semd") for n in (n_q, n_q // 2)):
            fig = draw_qvectors(n_q, n_q // 2)
            pdf.savefig(title_only(fig, 1))
            pdf.savefig(fig)
            fig.savefig(PLOTS / f"qvectors_N{n_q}.png")
        for name, fig in q_pages(10000):
            pdf.savefig(fig)
            fig.savefig(PLOTS / f"{name}_ratio_N10000.png")
        fig = draw_krr_q()
        pdf.savefig(title_only(fig, 1))
        pdf.savefig(fig)
        fig.savefig(PLOTS / "krr_qvectors.png")
        if all(any((folder(QVECTORS[0]) / sub / "krr").glob("krr_fast_s*.npz")) for _, sub, _ in LEVELS):
            fig = draw_krr_q(levels=True)
            pdf.savefig(fig)
            fig.savefig(PLOTS / "krr_qvectors_levels.png")
        fig = draw_krr_q_shower()
        if fig is not None:
            pdf.savefig(fig)
            fig.savefig(PLOTS / "krr_qvectors_shower.png")
        pdf.savefig(section("Q-vector standardized vs not standardized"))
        for name, fig, what in (("qvectors_raw_ntk", draw_raw_ntk(), Q_NTK), ("qvectors_raw_krr", draw_raw_krr(), Q_KRR)):
            if fig is None:  # the page's place, until its data is there
                fig = style.plt.figure(figsize=SLIDE)
                fig.suptitle(f"{what}: standardized vs not standardized", fontsize=13)
                fig.text(0.5, 0.5, "(running)", fontsize=20, ha="center", va="center", color="0.5")
            else:
                fig.savefig(PLOTS / f"{name}.png")
            pdf.savefig(fig)
        n_play = next((n for n in (N, N_faint, 10000) if have("variants", EVENT_SETS, (n,))), None)
        if n_play is not None:
            pdf.savefig(equations(*PLAY))
            fig = draw_play(n_play, data)
            pdf.savefig(fig)
            fig.savefig(PLOTS / f"play_N{n_play}.png")
            for name, fig in test_pages(10000, play=True):
                pdf.savefig(fig)
                fig.savefig(PLOTS / f"play_{name}_ratio_N10000.png")
        for fig in (section("KRR dimension"), equations(*KRR), draw_krr(False), draw_krr(True), equations(*DIMENSIONS)):
            pdf.savefig(fig)
        pdf.savefig(equations(*LOSS))
        fig = draw_krr_loss(N, data, N_faint)
        pdf.savefig(fig)
        fig.savefig(PLOTS / f"krr_loss_from_spectrum_N{N}.png")
        for name, fig in test_pages(10000, krr=True):
            pdf.savefig(fig)
            fig.savefig(PLOTS / f"krr_{name}_ratio_N10000.png")
