"""The figures of one event type, from its saved files: the NTK spectrum, its local exponent and where they are
trusted, the r plots, the KRR learning curve, their local exponents, the exponent tables, and the local exponents of
the three laws on one axis.

Each figure is one panel at printed size (plots/style.py), with the setting as the legend's title, unless said
otherwise. The curves are the means over the samples (spectra, tails) or the draws (KRR) with their SEM bands.
Two estimates of the spectrum and the tails are drawn at the largest sample size N: lambda_k(N) and the Richardson
extrapolation 2 lambda_k(N) - lambda_k(N/2) (post_processing.richardson_samples), the one nearer the N -> infinity
spectrum; the fits are made on the Richardson one. Each is drawn up to its trusted range (post_processing.trusted_range:
the mode where the Richardson estimate at N departs from the N -> infinity curve, measured from the departure of the
estimate at the next size N_SMALL from the one at N, k*, scaled by N / N_SMALL; one range for the spectrum, one for
the local exponents).
    departure:    two rows, two columns: lambda_k (left) and its local exponent a(k) (right) over all the modes each
                  estimate has, for lambda_k(N), the Richardson estimate at N and the one at N_SMALL; under each, the
                  deviation of the N_SMALL Richardson estimate from the one at N, with its moving average and the
                  +-SEM_FACTOR SEM lines, k* dashed, and k* and (N / N_SMALL) k* dashed on the panel above;
    spectrum:     lambda_k of both estimates at N up to the trusted range, with (spectrum_fit) or without the fit
                  lambda_k = A k^(-alpha) on the default window (post_processing.fit_alpha);
    local alpha:  a(k) (post_processing.local_alpha) up to its trusted range;
    spectrum and local alpha: the two side by side;
    r plot:       sqrt(T(k)) against lambda_k for one target up to the spectrum's trusted range, and the fit
                  sqrt(T(k)) = B lambda_k^r (post_processing.fit_r);
    local r:      r(k) up to the local exponents' trusted range (post_processing.local_r);
    KRR:          the test loss L(P') against the training size P' for each target, with gamma of L = C P'^(-gamma)
                  (post_processing.fit_gamma), and, faint dash-dotted, Cengiz's Eq. (12) prediction of the loss
                  ("Cengiz Eqn"; eq12.py, from the Richardson spectrum and tail extrapolated past their trusted
                  ranges: plots.eq12_vs_krr.eq12_curve in its richardson_extrapolated_mode);
    local gamma:  gamma(P') under it, fitted on P'/sqrt(2) <= P'' <= sqrt(2) P' (post_processing.local_gamma);
    exponents:    the local exponents of the three laws on one axis, k and P' identified (k = P'): gamma(P') and
                  2 a(k) r(k) for each target, and for K-random also 2 a(k) r_a(k) = a(k) - 1 with
                  r_a(k) = (a(k) - 1) / 2 a(k), the r of a pure power law of exponent a(k) beyond k; the Richardson
                  estimates up to the local exponents' trusted range.

An exponent is written with two decimals, and its uncertainty, rounded to two decimals, in parentheses on the last
digit when it does not round to zero: 0.23 for 0.234 +- 0.004, 0.23(1) for 0.234 +- 0.007 or +- 0.012, 0.23(10) for
0.234 +- 0.10 (exponent). The uncertainty is the larger of the two of post_processing (over the samples, and of the
fit); the bands of the local exponents are the larger one too. The tables give the value and both.

On the figures the local exponent a(k) is written alpha(k), the symbol of the fitted law.
    overview:     three laws and their local exponents on one figure (plot_overview): on top the Richardson spectrum
                  with its fit (alpha), sqrt(T(k)) against lambda_k per target with its fit (r), the KRR loss per
                  target with its fit (gamma), each up to its own trusted range (the tail's from
                  post_processing.tail_departure, as the spectrum's), the KRR panel with the Cengiz Eqn curve; below,
                  on one wide axis, 2 alpha(k) r(k) against k (dashed), gamma(P) against P (solid) and the Cengiz
                  Eqn's local exponent (faint dash-dotted), one colour per target. Its title is the setting's two
                  lines (Amir, 2026-12-15).

save_all(key) writes every figure (the tables among them) into plots/pdf/ and plots/png/, under
NTK-r-KRR/<event name>/<M, features, kernel, depth>/{NTK, r/<target>, KRR, exponents, misc}/; a copy of each PNG goes to plots/by-plot-type/<plot type>/
<event name>__<key folder>.png (PLOT_TYPES), so that one type of figure can be compared across keys; the notebook notebooks/NTK-r-KRR.ipynb shows the same figures for a list of keys with
windows of its choice. The named folder plots/NTK-r-KRR/ (NAMED; .pdf and .png side by side, files named as in
by-plot-type) keeps copies of the departure figures, NTK-4-panel/ and r-4-panel/<target>/, and the overview figures,
NTK-r-KRR-and-LocalSlopes/<target>/ for each target, and <the targets joined by -and-, as thrust-and-K-random>/
for all of them.
"""

import sys
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from keys import KRR_DRAWS, KRR_TARGETS, NTK_SAMPLES, event_name, kernel_name, krr_file, old_krr_files, paths  # noqa: E402
from plots import style  # noqa: E402
from post_processing import (MA_FACTOR, N_BIG, N_SMALL, SEM_FACTOR, KRR_final_loss_fn, alpha_departure,  # noqa: E402
                             alpha_with_uncertainties, fit_alpha, fit_gamma, fit_r, gamma_with_uncertainties, krr_table,
                             load_krr_draws, load_spectra, load_tails, local_alpha, local_alpha_samples, local_gamma,
                             local_r, local_r_samples, r_departure, r_with_uncertainties, richardson_samples,
                             richardson_tails, sem_over_rows, spectrum_departure, tail_departure, trusted_at, trusted_range, trusted_tail, trusted_tail_at,
                             window_centres)

PLOTS = Path("NTK-r-KRR")  # where save_all writes, inside plots/pdf, plots/png and plots/tables
NAMED = style.PLOTS / "NTK-r-KRR"  # the named folder of the departure and overview figures (module docstring)
OVERVIEW = "NTK-r-KRR-and-LocalSlopes"  # its subfolder of the overview figures
N_DEFAULT = N_BIG  # the sample size the figures show (the largest, NTK_SIZES[0]); the departure figure also shows N_SMALL
K_FIT = (50, 1000)  # the fit window of alpha and r: ranks k_min <= k <= k_max
PLOT_TYPES = {  # save_all's figure names -> the folder of that plot type in plots/by-plot-type
    "NTK/departure": "ntk-departure-4-panels", "NTK/spectrum": "ntk-spectrum", "NTK/local_alpha": "ntk-local-exponent",
    "NTK/spectrum_and_local_alpha": "ntk-spectrum-and-local-exponent-2-panels", "NTK/spectrum_fit": "ntk-spectrum-with-fit",
    "NTK/alpha_r_table": "alpha-r-table", "KRR/krr": "krr-learning-curve", "KRR/local_gamma": "krr-local-exponent",
    "exponents/local_exponents": "local-exponents-of-the-three-laws", "exponents/summary_table": "exponents-summary-table",
    "misc/uncertainties": "local-exponent-uncertainties"}  # r/<target>/{departure, r_plot, r_local}: r-departure-4-panels-<target>, r-plot-<target>, r-local-exponent-<target>
P_FIT = (50, 1000)  # the fit window of gamma: checkpoints P_min <= P' <= P_max
PROCESS = {"Zqq": r"$Z \to q\bar q$", "Zuu": r"$Z \to u\bar u$", "uniform": "uniform"}  # the process field of a key, in words
COLOURS = {"N": style.BLUE, "richardson": style.ORANGE, "richardson_small": style.GREEN}  # the estimates at N, and at N_SMALL
DEVIATION = "#444444"  # the departure figure's deviation curves
# the colour of each target in the KRR curves, the exponents plot and the overview
TARGET_COLOURS = {"thrust": style.BLUE, "C-parameter": "#8e44ad", "sphericity": "#8c564b", "K-random": style.GREEN}
EQ12_ALPHA = 0.5  # Eq. (12)'s curves in the overview are drawn this faint (plot_overview's eq12)
ESTIMATE = {"N": r"$\lambda_k(N)$, $T(k)(N)$", "richardson": r"Richardson: $2x(N) - x(N/2)$"}  # legend entries
TAIL = r"\sqrt{T(k)}"


# Text


def exponent(x, *uncertainties):
    """An exponent with two decimals, and the largest of its uncertainties, rounded to two decimals, in parentheses on
    the last digit unless it rounds to zero: exponent(0.234, 0.004) = '0.23', exponent(0.234, 0.007) = '0.23(1)',
    exponent(0.234, 0.012, 0.003) = '0.23(1)', exponent(0.234, 0.1) = '0.23(10)'."""
    u = round(100 * max(uncertainties)) if uncertainties else 0
    return f"{x:.2f}" + (f"({u})" if u else "")


def setting(key, N=None):
    """The key in words, for a legend's title: process, energy, alpha_s, quark masses; M, features and their
    normalization, depth, sigma_b^2; and, if given, N with the number of samples."""
    process = PROCESS.get(key["process"], key["process"])
    running = "running" if key["alpha_s_running"] else "fixed"
    masses = "massless" if key["massless"] else "massive"
    norm = {"none": "standardized", "1": "normalized to 1", "sqrt_n0": r"normalized to $\sqrt{n_0}$"}[key["normalize"]]
    lines = [rf"{process} at $\sqrt{{s}} = {key['ecm']}$ GeV, $\alpha_s = {key['alpha_s']}$ {running}, {masses} quarks",
             rf"$M = {key['M']}$, {key['features']} {norm}, NTK $L = {key['depth']}$, $\sigma_b^2 = {key['sb2']:g}$"]
    if N is not None:
        lines.append(rf"$N = {N:,}$ ({NTK_SAMPLES} samples)")
    return "\n".join(lines)


def _band(ax, x, y, err, colour, alpha=1.0, ls="-"):
    """A line with its SEM band; the legend handle (band, line) is one entry (style.banded)."""
    line, = ax.plot(x, y, color=colour, ls=ls, alpha=alpha)
    band = ax.fill_between(x, y - err, y + err, color=colour, alpha=style.BAND_ALPHA * alpha, lw=0)
    return style.banded(line, band)


def _vline(ax, x, label, colour="k", bottom=False):
    """A dashed vertical line at x, labelled on the plot next to it, at the top (or the bottom)."""
    ax.axvline(x, color=colour, ls="--", lw=1)
    y, va = (0.03, "bottom") if bottom else (0.97, "top")
    ax.text(x * 1.05, y, label, color=colour, fontsize=8, ha="left", va=va, rotation=90, transform=ax.get_xaxis_transform())


def _hline(ax, y, label):
    """A dotted horizontal line at y, labelled on the plot under its left end, if y is inside the axis."""
    lo, hi = ax.get_ylim()
    if not lo < y < hi:
        return
    ax.axhline(y, color="k", ls=":", lw=1)
    ax.text(0.02, y, label, color="k", fontsize=8, ha="left", va="top", transform=ax.get_yaxis_transform())


def _legend(ax, handles, labels, title, loc):
    """The legend at loc, with the axis stretched (up to 60%, away from the data) until no curve runs under it."""
    legend = ax.legend(handles, labels, title=title, loc=loc, **style.LEGEND)
    for _ in range(12):
        ax.figure.canvas.draw()
        box = legend.get_window_extent()
        points = np.concatenate([ax.transData.transform(np.column_stack(line.get_data())) for line in ax.lines])
        if not np.any((box.x0 <= points[:, 0]) & (points[:, 0] <= box.x1) & (box.y0 <= points[:, 1]) & (points[:, 1] <= box.y1)):
            break
        lo, hi = ax.get_ylim()  # stretched in the axis' own scale: by a factor on a log axis
        if ax.get_yscale() == "log":
            lo, hi = np.log10(lo), np.log10(hi)
        step = 0.05 * (hi - lo)
        lo, hi = (lo, hi + step) if "upper" in loc or loc == "best" else (lo - step, hi)
        ax.set_ylim(*(10**lo, 10**hi) if ax.get_yscale() == "log" else (lo, hi))
    return legend


# Spectrum: the trusted range, the spectrum, the local exponent


def spectrum_estimates(key, N):
    """The two estimates of the spectrum at N: a dict name -> array lambda_{s,k}, (samples, N) for "N", lambda_k(N)
    (post_processing.load_spectra), and (samples, N/2) for "richardson", its Richardson extrapolation."""
    return {"N": load_spectra(key, N), "richardson": richardson_samples(key, N)}


def _deviation_panel(ax, dep, ylabel):
    """A bottom panel of the departure figure: the deviation (thin), its moving average (thick), the departure's
    threshold +-SEM_FACTOR SEM (red), and k* dashed.

    Inputs:
    dep: post_processing.deviation's dict (spectrum_departure or alpha_departure).
    ylabel: the panel's y label.
    """
    k = dep["k"]
    ax.plot(k, dep["dev"], color=DEVIATION, lw=0.5, alpha=0.45, label="deviation")
    ax.plot(k, dep["ma"], color=DEVIATION, lw=1.6, label=rf"moving average, $\pm{100 * (MA_FACTOR - 1):.0f}\%$ in $k$")
    ax.plot(k, SEM_FACTOR * dep["sem_ma"], color=style.FIT, lw=1, label=rf"$\pm{SEM_FACTOR}$ SEM")
    ax.plot(k, -SEM_FACTOR * dep["sem_ma"], color=style.FIT, lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(ylabel)
    # the panel shows the deviation near zero; past k* it leaves the panel, upward or downward (the sign of its moving
    # average at the end), and the legend sits on the other side, in room made for it
    lim, up = 8 * np.median(dep["sem_ma"]), dep["ma"][-1] > 0
    ax.set_ylim(-2.2 * lim if up else -lim, lim if up else 2.2 * lim)
    if dep["k_star"] is not None:
        _vline(ax, dep["k_star"], rf"$k^* = {dep['k_star']:,.0f}$", bottom=not up)
    small, big = f"{N_SMALL // 1000}k", f"{N_BIG // 1000}k"
    ax.legend(loc="lower left" if up else "upper left", **style.LEGEND,
              title=f"{small} minus {big} Richardson; deviation per sample pair, averaged over {NTK_SAMPLES} samples")


def _departure_figure(key, curves, deps, title):
    """The 2 x 2 departure figure (plot_departure, plot_r_departure): on top, a quantity (left) and its local exponent
    (right) for the three estimates, over all the modes each has, as (band, line) pairs, the legend on the left panel
    only; under each, the deviation of the N_SMALL Richardson estimate from the N_BIG one (_deviation_panel) with k*;
    k* (faint) and (N_BIG / N_SMALL) k* dashed on the panel above.

    Inputs:
    curves: per column (a list of two dicts, left then right): ylabel; log, True for a log y axis; legend, the
    legend's loc, or None for no legend; series, {estimate name (COLOURS): (x, y, err)} in the legend's order; labels,
    their legend entries.
    deps: per column: dep, post_processing.deviation's dict; ylabel; trusted, the mode (N_BIG / N_SMALL) k* to draw
    above, or None.
    title: the figure's title.

    Output: the figure, and its axes (2, 2).
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    scale = Fraction(N_BIG, N_SMALL)  # the ratio of the sizes, reduced: 10/3 for 100,000 and 30,000
    for ax_top, ax_bottom, c, d in zip(axes[0], axes[1], curves, deps):
        handles = [_band(ax_top, x, y, err, COLOURS[name]) for name, (x, y, err) in c["series"].items()]
        ax_top.set_xscale("log")
        if c["log"]:
            ax_top.set_yscale("log")
        ax_top.set_ylabel(c["ylabel"])
        if c["legend"] is not None:
            ax_top.legend(handles, c["labels"], loc=c["legend"], **style.LEGEND)
        _deviation_panel(ax_bottom, d["dep"], d["ylabel"])
        if d["dep"]["k_star"] is not None:
            _vline(ax_top, d["dep"]["k_star"], rf"$k^* = {d['dep']['k_star']:,.0f}$", colour="#999999")
            _vline(ax_top, d["trusted"], rf"$({scale})\,k^* = {d['trusted']:,}$")
    fig.suptitle(title, fontsize=9)
    return fig, axes


def plot_departure(key):
    """The departure figure of the spectrum: lambda_k (left) and a(k) (right) of lambda_k(N_BIG), the Richardson
    estimate at N_BIG and the one at N_SMALL over all the modes each has, bands as in plot_spectrum and
    plot_local_alpha; under each, the deviation of the N_SMALL Richardson estimate from the N_BIG one
    (post_processing.spectrum_departure, alpha_departure), its moving average, +-SEM_FACTOR SEM, and k*; k* (faint) and
    (N_BIG / N_SMALL) k*, the trusted range, dashed on the panel above. It takes no N: the sizes are N_BIG and
    N_SMALL. Output: the figure."""
    small, big = f"{N_SMALL // 1000}k", f"{N_BIG // 1000}k"
    est = dict(spectrum_estimates(key, N_BIG), richardson_small=richardson_samples(key, N_SMALL))
    labels = [rf"$\lambda_k(N)$, $N = {N_BIG:,}$", rf"$\lambda^\infty_k(N) := 2\lambda_k(N) - \lambda_k(N/2)$, $N = {N_BIG:,}$",
              rf"$\lambda^\infty_k(N)$, $N = {N_SMALL:,}$"]
    spectra, alphas = {}, {}
    for name, lam_s in est.items():
        k, mean = np.arange(1, lam_s.shape[1] + 1), lam_s.mean(axis=0)
        ok = mean > 0
        spectra[name] = (k[ok], mean[ok], sem_over_rows(lam_s)[ok])
        ks = window_centres(lam_s.shape[1])
        a_s, u_fit = local_alpha_samples(lam_s, ks)
        alphas[name] = (ks, a_s.mean(axis=0), np.maximum(sem_over_rows(a_s), u_fit))
    dep_l, dep_a = spectrum_departure(key), alpha_departure(key)
    trusted = trusted_range(key)
    curves = [dict(ylabel=r"$\lambda_k$", log=True, legend="lower left", series=spectra, labels=labels),
              dict(ylabel=r"$\alpha(k)$", log=False, legend=None, series=alphas, labels=labels)]
    deps = [dict(dep=dep_l, trusted=trusted["spectrum"],
                 ylabel=rf"$[\lambda^\infty_k({small}) - \lambda^\infty_k({big})]\;/\;\lambda^\infty_k({big})$"),
            dict(dep=dep_a, trusted=trusted["alpha"], ylabel=rf"$\alpha^\infty(k;\,{small}) - \alpha^\infty(k;\,{big})$")]
    fig, axes = _departure_figure(key, curves, deps, setting(key))
    d = 3 * key["M"] - 7
    _hline(axes[0, 1], 1 + 1 / d, rf"$\alpha = 1 + 1/d = {1 + 1 / d:.3g}$, $d = 3M - 7 = {d}$")
    return fig


def plot_spectrum(key, N=N_DEFAULT, k_range=K_FIT, fit=True, ax=None):
    """The spectrum figure: lambda_k / lambda_1 of both estimates at N up to the spectrum's trusted range (SEM
    bands), and, with fit, the fit line on the Richardson estimate.

    Inputs:
    N: the sample size (one of NTK_SIZES).
    k_range: the fit window (k_min, k_max) of alpha.
    fit: whether to draw the fit line, with alpha in the legend.
    ax: the Axes to draw on; made here if None.

    Output: the figure, and {"alpha": {"N": (alpha, over the samples, of the fit), "richardson": ...}}.
    """
    if ax is None:
        _, ax = style.figure()
    k_tr = trusted_at(key, N)["spectrum"]
    alphas, handles, labels = {}, [], []
    for name, lam_s in spectrum_estimates(key, N).items():
        rel = (lam_s / lam_s[:, :1])[:, :k_tr]  # each sample over its own lambda_1
        k = np.arange(1, rel.shape[1] + 1)
        handles.append(_band(ax, k, rel.mean(axis=0), sem_over_rows(rel), COLOURS[name]))
        labels.append(ESTIMATE[name].replace(r", $T(k)(N)$", ""))
        alphas[name] = alpha_with_uncertainties(lam_s, *k_range)
    if fit:
        assert k_range[1] <= k_tr, f"the fit window {k_range} reaches past the trusted range {k_tr}"
        rel = spectrum_estimates(key, N)["richardson"].mean(axis=0)
        rel = rel / rel[0]
        alpha, lnA = fit_alpha(rel, *k_range)
        kf = np.arange(k_range[0], k_range[1] + 1)
        handles.append(ax.plot(kf, np.exp(lnA) * kf**-alpha, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0])
        labels.append(rf"fit: $\alpha$ = {exponent(*alphas['richardson'])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"$\lambda_k / \lambda_1$")
    _legend(ax, handles, labels, setting(key, N) + rf", $k \leq {k_tr:,}$ (trusted)", "lower left")
    return ax.figure, {"alpha": alphas}


def plot_local_alpha(key, N=N_DEFAULT, ax=None):
    """The local exponent a(k) of both estimates up to the local exponents' trusted range, and the reference line
    a = 1 + 1/d: the decay lambda_k ~ k^(-(1 + 1/d)) of the ReLU NTK's eigenvalues on inputs that fill a d-dimensional
    manifold, with d = 3M - 7 the dimension of the M-parton phase space (3M momentum components, minus 4 for the
    total energy and momentum, minus 3 rotations). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    k_tr = trusted_at(key, N)["alpha"]
    ks = window_centres(k_tr)
    handles, labels = [], []
    for name, lam_s in spectrum_estimates(key, N).items():
        a, a_u, a_f = local_alpha(lam_s, ks)
        handles.append(_band(ax, ks, a, np.maximum(a_u, a_f), COLOURS[name]))
        labels.append(ESTIMATE[name].replace(r", $T(k)(N)$", ""))
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"$\alpha(k) := -\,d\ln\lambda_k\,/\,d\ln k$")
    _legend(ax, handles, labels, setting(key, N) + rf", $k \leq {k_tr:,}$ (trusted)", "best")
    d = 3 * key["M"] - 7
    _hline(ax, 1 + 1 / d, rf"$\alpha = 1 + 1/d = {1 + 1 / d:.3g}$, $d = 3M - 7 = {d}$")
    return ax.figure


def plot_spectrum_and_alpha(key, N=N_DEFAULT):
    """plot_spectrum (without the fit) and plot_local_alpha side by side, at the sample size N. Output: the figure."""
    fig, (ax_l, ax_a) = style.figure(width=2 * style.WIDTH, aspect=0.5 * style.ASPECT, ncols=2)
    plot_spectrum(key, N, fit=False, ax=ax_l)
    plot_local_alpha(key, N, ax=ax_a)
    return fig


# r plots


def tail_estimates(key, N, target):
    """The two estimates of (lambda_{s,k}, T_{s,k}(target)) at N: a dict name -> (lambda samples, T samples), names
    as in spectrum_estimates (tails: post_processing.load_tails, richardson_tails); arrays (samples, N) for "N" and
    (samples, N/2) for "richardson"."""
    lam = spectrum_estimates(key, N)
    return {"N": (lam["N"], load_tails(key, N, target)),
            "richardson": (lam["richardson"], richardson_tails(key, N, target))}


def target_name(key, target):
    return "K-random, $p_j = \\lambda_j$" if target == "K-random" else f"target: {target}"


def plot_r(key, target, N=N_DEFAULT, k_range=K_FIT, ax=None):
    """The r figure of one target: sqrt(T(k)) against lambda_k for both estimates at N up to the spectrum's trusted
    range (SEM bands), and the fit line on the Richardson estimate.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    N, k_range, ax: as in plot_spectrum.

    Output: the figure, and {"r": {target: {"N": (r, over the samples, of the fit), "richardson": ...}}}.
    """
    if ax is None:
        _, ax = style.figure()
    k_tr = trusted_at(key, N)["spectrum"]
    rs, handles, labels = {}, [], []
    for name, (lam_s, T_s) in tail_estimates(key, N, target).items():
        T = T_s.mean(axis=0)[:k_tr]
        err = sem_over_rows(T_s)[:k_tr] / (2 * np.sqrt(T))  # d sqrt(T) = dT / 2 sqrt(T)
        handles.append(_band(ax, lam_s.mean(axis=0)[:k_tr], np.sqrt(T), err, COLOURS[name]))
        labels.append(ESTIMATE[name])
        rs[name] = r_with_uncertainties(lam_s, T_s, *k_range)
    assert k_range[1] <= k_tr, f"the fit window {k_range} reaches past the trusted range {k_tr}"
    lam_s, T_s = tail_estimates(key, N, target)["richardson"]
    r, lnB = fit_r(lam_s.mean(axis=0), T_s.mean(axis=0), *k_range)
    lf = lam_s.mean(axis=0)[k_range[0] - 1 : k_range[1]]
    handles.append(ax.plot(lf, np.exp(lnB) * lf**r, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0])
    labels.append(rf"fit: $r$ = {exponent(*rs['richardson'])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda_k$")
    ax.set_ylabel(rf"${TAIL}$")
    _legend(ax, handles, labels, setting(key, N) + rf", $k \leq {k_tr:,}$ (trusted)" + "\n" + target_name(key, target)
            + rf", $T(k) := \sum_{{j \geq k}} p_j$", "lower right")
    return ax.figure, {"r": {target: rs}}


def plot_r_departure(key, target):
    """The departure figure of a target's tail, plot_departure with T(k) for lambda_k and r(k) for a(k): T(k) against
    k (left) and r(k) (right) of the estimate at N_BIG, the Richardson one at N_BIG and the one at N_SMALL over all
    the modes each has, bands the SEM (left) and the larger of the SEM and the fit error (right); under each, the
    deviation of the N_SMALL Richardson estimate from the N_BIG one (post_processing.tail_departure, r_departure),
    its moving average, +-SEM_FACTOR SEM, and k*; k* (faint) and (N_BIG / N_SMALL) k* dashed on the panel above. The modes
    (N_BIG / N_SMALL) k* are the tail's trusted ranges (post_processing.trusted_tail), which the overview figure uses; the r figures
    use the spectrum's. Output: the figure.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    small, big = f"{N_SMALL // 1000}k", f"{N_BIG // 1000}k"
    est = dict(tail_estimates(key, N_BIG, target),
               richardson_small=(richardson_samples(key, N_SMALL), richardson_tails(key, N_SMALL, target)))
    labels = [rf"$T(k)(N) := \sum_{{j \geq k}} p_j$, $N = {N_BIG:,}$", rf"$T^\infty(k)(N) := 2T(k)(N) - T(k)(N/2)$, $N = {N_BIG:,}$",
              rf"$T^\infty(k)(N)$, $N = {N_SMALL:,}$"]
    tails, rs = {}, {}
    for name, (lam_s, T_s) in est.items():
        k, mean = np.arange(1, T_s.shape[1] + 1), T_s.mean(axis=0)
        ok = mean > 0
        tails[name] = (k[ok], mean[ok], sem_over_rows(T_s)[ok])
        ks = window_centres(T_s.shape[1])
        r_s, u_fit = local_r_samples(lam_s, T_s, ks)
        rs[name] = (ks, r_s.mean(axis=0), np.maximum(sem_over_rows(r_s), u_fit))
    dep_T, dep_r = tail_departure(key, target), r_departure(key, target)
    trusted = trusted_tail(key, target)
    curves = [dict(ylabel="$T(k)$", log=True, legend="lower left", series=tails, labels=labels),
              dict(ylabel="$r(k)$", log=False, legend=None, series=rs, labels=labels)]
    deps = [dict(dep=dep_T, trusted=trusted["tail"] if dep_T["k_star"] is not None else None,
                 ylabel=rf"$[T^\infty(k)({small}) - T^\infty(k)({big})]\;/\;T^\infty(k)({big})$"),
            dict(dep=dep_r, trusted=trusted["r"] if dep_r["k_star"] is not None else None,
                 ylabel=rf"$r^\infty(k;\,{small}) - r^\infty(k;\,{big})$")]
    fig, axes = _departure_figure(key, curves, deps, setting(key) + "\n" + target_name(key, target))
    if target == "K-random":
        d = 3 * key["M"] - 7
        _hline(axes[0, 1], 1 / (2 * (d + 1)), rf"$r_\alpha$ of $\alpha = 1 + 1/d$, $d = {d}$")
    return fig


def plot_local_r(key, target, N=N_DEFAULT, ax=None):
    """The local exponent r(k) of one target for both estimates up to the local exponents' trusted range; for
    K-random also r_a(k) = (a(k) - 1) / 2 a(k) (dashed): the r(k) of a pure power law lambda_j = j^(-a) beyond k, where
    T(k) ~ k^(1 - a) / (a - 1) gives sqrt(T(k)) ~ k^((1 - a)/2) = lambda_k^((a - 1) / 2a); and, for K-random, the line
    r = 1 / (2 (d + 1)), the r_a of a = 1 + 1/d with d = 3M - 7 (1/6 at M = 3). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    k_tr = trusted_at(key, N)["alpha"]
    ks = window_centres(k_tr)
    handles, labels = [], []
    for name, (lam_s, T_s) in tail_estimates(key, N, target).items():
        r_k, r_u, r_f = local_r(lam_s, T_s, ks)
        handles.append(_band(ax, ks, r_k, np.maximum(r_u, r_f), COLOURS[name]))
        labels.append(ESTIMATE[name])
        if target == "K-random":
            a, a_u, a_f = local_alpha(lam_s, ks)
            a_sem = np.maximum(a_u, a_f)
            ra = lambda a: (a - 1) / (2 * a)  # noqa: E731
            handles.append(_band(ax, ks, ra(a), (ra(a + a_sem) - ra(a - a_sem)) / 2, COLOURS[name], ls="--"))
            labels.append(rf"$r_\alpha(k) := (\alpha(k) - 1)\,/\,2\alpha(k)$, {ESTIMATE[name].split(':')[0]}")
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(rf"$r(k) := d\ln{TAIL}\,/\,d\ln\lambda_k$")
    _legend(ax, handles, labels, setting(key, N) + rf", $k \leq {k_tr:,}$ (trusted)" + "\n" + target_name(key, target), "best")
    if target == "K-random":
        d = 3 * key["M"] - 7
        _hline(ax, 1 / (2 * (d + 1)), rf"$r_\alpha$ of $\alpha = 1 + 1/d$, $d = {d}$")
    return ax.figure


# KRR


def gamma_centres(P):
    """The centres P' of the local-gamma windows: 60 geometric points between the checkpoints' ends."""
    return np.geomspace(P[0] * np.sqrt(2) * 1.01, P[-1] / np.sqrt(2) / 1.01, 60)


def krr_targets(key):
    """The targets whose KRR draws the key has saved: the entries of KRR_TARGETS with a file for every set of
    KRR_DRAWS in their folder of paths(key)["krr"] (keys.krr_file), a tuple in KRR_TARGETS' order. A run made with
    --targets K-random (pipeline.py) has "K-random" alone. Raises FileNotFoundError when there is none. Stops while the
    key has a KRR file of the layout before 2026-12-16 (keys.old_krr_files; split_krr_layout.py splits them). The
    default `targets` of the KRR figures."""
    old = old_krr_files(key)
    assert not old, f"{old[0]} and {len(old) - 1} more: KRR files of the layout before 2026-12-16 (split_krr_layout.py)"
    have = tuple(t for t in KRR_TARGETS if all(krr_file(key, t, p_max).exists() for p_max, _ in KRR_DRAWS))
    if not have:
        raise FileNotFoundError(2, "no KRR draws", str(paths(key)["krr"]))
    return have


def tail_targets(key):
    """The targets whose tails the key has saved: the entries of KRR_TARGETS whose folder in paths(key)["tails"] holds
    the tail of sample 0 at N_DEFAULT (pipeline.save_spectra), a tuple in KRR_TARGETS' order."""
    return tuple(t for t in KRR_TARGETS if (paths(key)["tails"] / t / f"L{key['depth']}_N{N_DEFAULT}_s0.npy").exists())


def plot_krr(key, p_range=P_FIT, targets=None, ax=None, eq12=None):
    """The KRR figure: the test loss against the training size for each target, SEM bands, the fit lines on the
    window, and the Cengiz Eqn curve per target when given.

    Inputs:
    p_range: the fit window (P_min, P_max) of gamma.
    targets: names in KRR_TARGETS (thrust, C-parameter, sphericity, K-random); None for the ones whose draws are saved
        (krr_targets).
    ax: the Axes to draw on; made here if None.
    eq12: None, or the Cengiz Eqn curve per target, {target: (Ps, E, band)}: Eq. (12)'s prediction E(P) at the
        training sizes Ps with its band (plots.eq12_vs_krr.eq12_curve, richardson_extrapolated_mode). Drawn faint
        (EQ12_ALPHA) and dash-dotted in the target's colour, labelled "<target>, Cengiz Eqn", up to the target's
        largest KRR training size (Amir, 2026-12-15).

    Output: the figure, and {"gamma": {target: (gamma, over the draws, of the fit)}}.
    """
    if ax is None:
        _, ax = style.figure()
    targets = krr_targets(key) if targets is None else targets
    eq12 = eq12 or {}
    gammas, handles, labels = {}, [], []
    for target in targets:
        P, table = krr_table(key, target)
        _, L, SEM, _ = KRR_final_loss_fn(key, target)
        gammas[target] = gamma_with_uncertainties(P, table, p_range)
        handles.append(_band(ax, P, L, SEM, TARGET_COLOURS[target]))
        labels.append(rf"{target}, fit: $\gamma$ = {exponent(*gammas[target])}")
        gamma, lnC = fit_gamma(P, L, p_range)
        Pf = P[(P >= p_range[0]) & (P <= p_range[1])]
        ax.plot(Pf, np.exp(lnC) * Pf**-gamma, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)
        if target in eq12:
            Ps, E, band = (x[eq12[target][0] <= P[-1]] for x in eq12[target])  # up to the KRR's largest P
            handles.append(_band(ax, Ps, E, band, TARGET_COLOURS[target], alpha=EQ12_ALPHA, ls="-."))
            labels.append(f"{target}, Cengiz Eqn")
    sets = load_krr_draws(key, targets[0])  # the sets of draws, the same for every target (KRR_DRAWS)
    draws = ", ".join(f"{int(d['n_draws'])} draws to $P = {int(d['p_max']):,}$" for d in sets)
    draws = f"KRR, ridge 0; {int(sets[0]['n_test']):,} test events per draw\n{draws}"
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training size $P$")
    ax.set_ylabel("test loss $L(P)$")
    _legend(ax, handles, labels, setting(key) + "\n" + draws, "upper right")
    return ax.figure, {"gamma": gammas}


def plot_local_gamma(key, targets=None, ax=None):
    """gamma(P') for each target with its band, the larger of its two uncertainties (post_processing.local_gamma);
    targets as in plot_krr (None: krr_targets). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    targets = krr_targets(key) if targets is None else targets
    handles, labels = [], []
    for target in targets:
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        handles.append(_band(ax, cP, g, np.maximum(g_u, g_f), TARGET_COLOURS[target]))
        labels.append(target)
    ax.set_xscale("log")
    ax.set_xlabel("training size $P$")
    ax.set_ylabel(r"$\gamma(P)$")
    _legend(ax, handles, labels, setting(key) + "\nKRR, ridge 0", "best")
    return ax.figure


# The local exponents of the three laws on one axis


def plot_exponents(key, N=N_DEFAULT, targets=None, ax=None):
    """gamma(P') and 2 a(k) r(k) for each target, and for K-random also 2 a(k) r_a(k) = a(k) - 1 with
    r_a(k) = (a(k) - 1) / 2 a(k), against one axis where the mode k and the training size P' are identified
    (k = P'); a(k) and r(k) from the Richardson estimates at N, up to the local exponents' trusted range; targets as
    in plot_krr (None: krr_targets). Output: the figure."""
    if ax is None:
        _, ax = style.figure()
    targets = krr_targets(key) if targets is None else targets
    handles, labels = [], []
    k_tr = trusted_at(key, N)["alpha"]
    ks = window_centres(k_tr)
    lam_s = richardson_samples(key, N)
    a, a_u, a_f = local_alpha(lam_s, ks)
    a_sem = np.maximum(a_u, a_f)
    for target in targets:
        c = TARGET_COLOURS[target]
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        handles.append(_band(ax, cP, g, np.maximum(g_u, g_f), c))
        labels.append(rf"{target}: $\gamma(P)$")
        r_k, r_u, r_f = local_r(lam_s, richardson_tails(key, N, target), ks)
        r_sem = np.maximum(r_u, r_f)
        handles.append(_band(ax, ks, 2 * a * r_k, 2 * np.hypot(r_k * a_sem, a * r_sem), c, ls="--"))
        labels.append(rf"{target}: $2\alpha(k)\,r(k)$")
        if target == "K-random":
            handles.append(_band(ax, ks, a - 1, a_sem, c, ls=":"))
            labels.append(rf"{target}: $2\alpha(k)\,r_\alpha(k) = \alpha(k) - 1$, $r_\alpha := (\alpha - 1)/2\alpha$")
    ax.set_xscale("log")
    ax.set_xlabel("mode $k$ = training size $P$")
    ax.set_ylabel("local exponent")
    _legend(ax, handles, labels, setting(key, N) + rf"; Richardson, $k \leq {k_tr:,}$ (trusted)", "best")
    return ax.figure


# The three laws and their local exponents on one figure


def plot_overview(key, targets=None, N=N_DEFAULT, k_range=K_FIT, p_range=P_FIT, eq12=None):
    """The overview figure: three panels on top, one wide panel below.

    Top left: lambda_k / lambda_1 of the Richardson estimate at N (each sample over its own lambda_1) up to the
    spectrum's trusted range, and the fit lambda_k = A k^(-alpha) on k_range (as plot_spectrum). Top middle: sqrt(T(k))
    against lambda_k of the Richardson estimate per target, up to the tail's trusted range (trusted_tail_at), and the
    fit sqrt(T(k)) = B lambda_k^r on k_range (as plot_r). Top right: the KRR test loss L(P) per target with the fit
    L = C P^(-gamma) on p_range (as plot_krr). Bottom: the local exponents 2 alpha(k) r(k) against the mode k (dashed)
    and gamma(P) against the training size P (solid) on one log axis, per target, alpha(k) and r(k) of the Richardson
    estimate at the window centres up to the smaller of the local exponents' trusted range (post_processing.trusted_range)
    and r(k)'s (trusted_tail). Bands: the SEM over the samples or the draws for the curves on top; for the local
    exponents the larger of the two uncertainties of post_processing, those of alpha(k) and r(k) added in quadrature
    for 2 alpha(k) r(k) (as plot_exponents). One colour per target (TARGET_COLOURS) in the three target panels.
    Legends (Amir, 2026-12-14): the fit lines only, "fit: alpha = ...", with no trusted ranges; with one target its
    name is left out everywhere, with several the r and KRR entries are the targets' lines, "<target>, fit: r = ...".
    The title is the setting's two lines only (Amir, 2026-12-15).

    Inputs:
    targets: names in KRR_TARGETS (thrust, C-parameter, sphericity, K-random); None for the ones whose KRR draws are saved
        (krr_targets).
    N: the sample size of the spectra and the tails (one of NTK_SIZES).
    k_range, p_range: the fit windows of alpha and r (ranks), and of gamma (training sizes).
    eq12: None, or the Cengiz Eqn curve per target, {target: (Ps, E, band)}: Eq. (12)'s prediction E(P) at the
        training sizes Ps with its band (plots.eq12_vs_krr.eq12_curve, richardson_extrapolated_mode; save_all passes
        it). Drawn faint (EQ12_ALPHA) and dash-dotted in the target's colour, labelled "Cengiz Eqn", up to the
        target's largest KRR training size (Amir, 2026-12-15): E(P) in the KRR panel, and its local exponent,
        -d ln E / d ln P by centred differences on the Ps grid, in the bottom panel.

    Output: the figure.
    """
    targets = krr_targets(key) if targets is None else targets
    eq12 = {t: tuple(x[c[0] <= krr_table(key, t)[0][-1]] for x in c) for t, c in (eq12 or {}).items()}  # up to the KRR's largest P
    fig = plt.figure(figsize=(11, 6.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    ax_l, ax_r, ax_k = (fig.add_subplot(grid[0, j]) for j in range(3))
    ax_b = fig.add_subplot(grid[1, :])
    lam_s = richardson_samples(key, N)
    # the spectrum
    k_tr = trusted_at(key, N)["spectrum"]
    assert k_range[1] <= k_tr, f"the fit window {k_range} reaches past the spectrum's trusted range {k_tr}"
    rel = (lam_s / lam_s[:, :1])[:, :k_tr]
    k = np.arange(1, k_tr + 1)
    _band(ax_l, k, rel.mean(axis=0), sem_over_rows(rel), COLOURS["richardson"])
    alpha, lnA = fit_alpha(rel.mean(axis=0), *k_range)
    kf = np.arange(k_range[0], k_range[1] + 1)
    fit_line = ax_l.plot(kf, np.exp(lnA) * kf**-alpha, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0]
    ax_l.set_xscale("log")
    ax_l.set_yscale("log")
    ax_l.set_xlabel("mode $k$")
    ax_l.set_ylabel(r"$\lambda_k / \lambda_1$")
    _legend(ax_l, [fit_line], [rf"fit: $\alpha$ = {exponent(*alpha_with_uncertainties(lam_s, *k_range))}"], None, "lower left")
    one = len(targets) == 1  # one target: its name is left out of the legends
    # the r plots
    handles, labels, k_tails = [], [], {}
    for target in targets:
        c = TARGET_COLOURS[target]
        T_s = richardson_tails(key, N, target)
        kt = trusted_tail_at(key, target, N)["tail"]
        assert k_range[1] <= kt, f"the fit window {k_range} reaches past the tail's trusted range {kt} ({target})"
        T = T_s.mean(axis=0)[:kt]
        err = sem_over_rows(T_s)[:kt] / (2 * np.sqrt(T))  # d sqrt(T) = dT / 2 sqrt(T)
        data_line = _band(ax_r, lam_s.mean(axis=0)[:kt], np.sqrt(T), err, c)
        r, lnB = fit_r(lam_s.mean(axis=0), T_s.mean(axis=0), *k_range)
        lf = lam_s.mean(axis=0)[k_range[0] - 1 : k_range[1]]
        fit_line = ax_r.plot(lf, np.exp(lnB) * lf**r, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0]
        fit = rf"fit: $r$ = {exponent(*r_with_uncertainties(lam_s, T_s, *k_range))}"
        handles.append(fit_line if one else data_line)
        labels.append(fit if one else f"{target}, {fit}")
        k_tails[target] = trusted_tail_at(key, target, N)["r"]
    ax_r.set_xscale("log")
    ax_r.set_yscale("log")
    ax_r.set_xlabel(r"$\lambda_k$")
    ax_r.set_ylabel(rf"${TAIL}$")
    _legend(ax_r, handles, labels, None, "lower right")
    # KRR
    handles, labels = [], []
    for target in targets:
        P, table = krr_table(key, target)
        _, L, SEM, _ = KRR_final_loss_fn(key, target)
        data_line = _band(ax_k, P, L, SEM, TARGET_COLOURS[target])
        gamma, lnC = fit_gamma(P, L, p_range)
        Pf = P[(P >= p_range[0]) & (P <= p_range[1])]
        fit_line = ax_k.plot(Pf, np.exp(lnC) * Pf**-gamma, "--", color=style.FIT, lw=style.FIT_LW, zorder=1)[0]
        fit = rf"fit: $\gamma$ = {exponent(*gamma_with_uncertainties(P, table, p_range))}"
        handles.append(fit_line if one else data_line)
        labels.append(fit if one else f"{target}, {fit}")
        if target in eq12:
            Ps, E, band = eq12[target]
            handles.append(_band(ax_k, Ps, E, band, TARGET_COLOURS[target], alpha=EQ12_ALPHA, ls="-."))
            labels.append(("" if one else f"{target}, ") + "Cengiz Eqn")
    ax_k.set_xscale("log")
    ax_k.set_yscale("log")
    ax_k.set_xlabel("training size $P$")
    ax_k.set_ylabel("test loss $L(P)$")
    _legend(ax_k, handles, labels, None, "lower left")
    # the local exponents
    handles, labels = [], []
    k_alpha = trusted_at(key, N)["alpha"]
    for target in targets:
        c = TARGET_COLOURS[target]
        ks = window_centres(min(k_alpha, k_tails[target]))
        a, a_u, a_f = local_alpha(lam_s, ks)
        r_k, r_u, r_f = local_r(lam_s, richardson_tails(key, N, target), ks)
        a_sem, r_sem = np.maximum(a_u, a_f), np.maximum(r_u, r_f)
        who = "" if one else f"{target}: "
        handles.append(_band(ax_b, ks, 2 * a * r_k, 2 * np.hypot(r_k * a_sem, a * r_sem), c, ls="--"))
        labels.append(who + r"$2\alpha(k)\,r(k)$")
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        handles.append(_band(ax_b, cP, g, np.maximum(g_u, g_f), c))
        labels.append(who + r"$\gamma(P)$")
    ax_b.set_xscale("log")
    ylim = ax_b.get_ylim()  # the data's range, kept when Eq. (12)'s local exponent runs out of it (a mode's last modes)
    for target in eq12:
        Ps, E, _ = eq12[target]
        slope = -np.gradient(np.log(E), np.log(Ps))
        handles.append(ax_b.plot(Ps, slope, color=TARGET_COLOURS[target], ls="-.", alpha=EQ12_ALPHA)[0])
        labels.append(("" if one else f"{target}: ") + r"$\gamma(P)$ of Cengiz Eqn")
    ax_b.set_ylim(ylim)
    ax_b.set_xlabel(r"mode $k$ (for $2\alpha(k)\,r(k)$), training size $P$ (for $\gamma(P)$)")
    ax_b.set_ylabel("local exponent")
    _legend(ax_b, handles, labels, None, "best")
    fig.suptitle(setting(key), fontsize=9)
    return fig


# The two uncertainties of each local exponent (saved under misc/)


def plot_uncertainties(key, N=N_DEFAULT, targets=None):
    """Three panels, the two uncertainties of each local exponent against its variable (post_processing: over the
    samples, solid; of the fit, dashed), Richardson estimates at N: a(k); r(k) per target of the tails
    (tail_targets); gamma(P') per target of the KRR draws (`targets`, as in plot_krr; None: krr_targets).
    Output: the figure."""
    targets = krr_targets(key) if targets is None else targets
    fig, axes = style.figure(width=2 * style.WIDTH, aspect=0.3, ncols=3)
    ks = window_centres(trusted_at(key, N)["alpha"])
    lam_s = richardson_samples(key, N)
    ax = axes[0]
    a, a_u, a_f = local_alpha(lam_s, ks)
    ax.plot(ks, a_u, color=COLOURS["richardson"], label="over the samples (SEM of the per-sample fits)")
    ax.plot(ks, a_f, color=COLOURS["richardson"], ls="--", label="of the fit (weighted by the mean's SEM)")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel(r"uncertainty of $\alpha(k)$")
    ax = axes[1]
    for target in tail_targets(key):
        r_k, r_u, r_f = local_r(lam_s, richardson_tails(key, N, target), ks)
        ax.plot(ks, r_u, color=TARGET_COLOURS[target], label=f"{target}: over the samples")
        ax.plot(ks, r_f, color=TARGET_COLOURS[target], ls="--", label=f"{target}: of the fit")
    ax.set_xlabel("mode $k$")
    ax.set_ylabel("uncertainty of $r(k)$")
    ax = axes[2]
    for target in targets:
        P, table = krr_table(key, target)
        cP = gamma_centres(P)
        g, g_u, g_f = local_gamma(P, table, cP)
        ax.plot(cP, g_u, color=TARGET_COLOURS[target], label=f"{target}: over the draws")
        ax.plot(cP, g_f, color=TARGET_COLOURS[target], ls="--", label=f"{target}: of the fit")
    ax.set_xlabel("training size $P$")
    ax.set_ylabel(r"uncertainty of $\gamma(P)$")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(loc="best", fontsize=7)
    fig.suptitle(setting(key, N) + "; Richardson", fontsize=8)
    return fig


# Tables and all of a key


def key_folder(key):
    """The key's plot folder, relative to plots/pdf, plots/png and plots/tables:
    NTK-r-KRR/<event name>/M<M>_<features>_<kernel_name>_L<depth> (with the target, _thrust_ or _none_, before the
    depth until 2026-12-16)."""
    return PLOTS / event_name(key) / f"M{key['M']}_{key['features']}_{kernel_name(key)}_L{key['depth']}"


def predicted(alpha, r):
    """2 alpha min(1, r), the KRR exponent the spectrum and the target predict, as (value, over the samples, of the
    fit) from alpha's and r's; the uncertainties add in quadrature (alpha and r taken independent)."""
    a, r_ = alpha[0], r[0]
    if r_ >= 1:
        return 2 * a, 2 * alpha[1], 2 * alpha[2]
    return tuple([2 * a * r_] + [2 * np.hypot(r_ * ea, a * er) for ea, er in zip(alpha[1:], r[1:])])


def cell(x, u_samples, u_fit):
    """An exponent's table cell: 'value(unc)  [over the samples, of the fit]' with the two uncertainties to one
    significant digit."""
    return f"{exponent(x, u_samples, u_fit)}  [{u_samples:.1g}, {u_fit:.1g}]"


def estimates_table(exponents, N):
    """The exponents of the spectrum and the tails at N as Markdown rows: a row per estimate, columns alpha and r per
    target, each cell by `cell`."""
    targets = list(exponents["r"])
    rows = [f"| N = {N:,} | α | " + " | ".join(f"r ({t})" for t in targets) + " |", "|---|---|" + "---|" * len(targets)]
    for est, label in [("N", "λ_k(N)"), ("richardson", "Richardson")]:
        rows.append(f"| {label} | " + " | ".join([cell(*exponents["alpha"][est])] + [cell(*exponents["r"][t][est]) for t in targets]) + " |")
    return "\n".join(rows)


def summary_table(exponents, estimate="richardson"):
    """A Markdown table, a row per target: alpha, r, the predicted 2 alpha min(1, r), the measured gamma, and the
    error (gamma - predicted) / predicted; alpha and r of the given estimate."""
    rows = ["| target | α | r | 2α min(1, r) | γ (KRR) | error |", "|---|---|---|---|---|---|"]
    for target, gamma in exponents["gamma"].items():
        alpha, r = exponents["alpha"][estimate], exponents["r"][target][estimate]  # both keyed by the target's name
        pred = predicted(alpha, r)
        rows.append(f"| {target} | {cell(*alpha)} | {cell(*r)} | {cell(*pred)} | {cell(*gamma)} | "
                    f"{100 * (gamma[0] - pred[0]) / pred[0]:+.0f}% |")
    return "\n".join(rows)


def table_figure(markdown, title=None):
    """A Markdown table (rows '| a | b |', the second row the rule) drawn as a figure in the style of the plots."""
    lines = [l for l in markdown.strip().split("\n") if not set(l) <= set("|-")]
    cells = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    fig, ax = style.figure(width=1.4 * style.WIDTH, aspect=0.06 + 0.05 * len(cells))
    ax.axis("off")
    table = ax.table(cellText=cells[1:], colLabels=cells[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(range(len(cells[0])))
    for (i, _), c in table.get_celld().items():
        c.set_linewidth(0.6 if i == 0 else 0)
        c.set_height(1 / (len(cells) + 1))
    if title:
        ax.set_title(title, fontsize=8)
    return fig


def save_all(key, N=N_DEFAULT, k_range=K_FIT, p_range=P_FIT, folder=None, eq12=None):
    """Writes every figure, the tables as figures among them, into plots/pdf/ and plots/png/, under the key's folder
    (key_folder, or folder, relative to those two) and NTK/, r/<target>/, KRR/, exponents/ or misc/; the departure
    figures also into the named folder (NAMED/NTK-4-panel, NAMED/r-4-panel/<target>), and the overview figures
    (plot_overview, one per target whose KRR draws are saved and, with several, one with all of them) into
    NAMED/OVERVIEW/<target, or the targets joined by -and-, as thrust-and-K-random>, all named
    <event name>__<key folder>; returns the exponents dict.
    The tail figures run over tail_targets, the KRR ones over krr_targets. A figure whose files are not there yet (a
    key that ran only some steps) is skipped and said so.
    eq12: the Cengiz Eqn curve per KRR target for the KRR figure and the overview (plot_krr, plot_overview), {target:
    (Ps, E, band)}; None computes it here (plots.eq12_vs_krr.eq12_curve in its richardson_extrapolated_mode: about two
    CPU hours per target, mostly the band)."""
    folder = Path(folder) if folder else key_folder(key)
    exponents, targets = {}, tail_targets(key)
    if eq12 is None:
        try:
            from plots.eq12_vs_krr import eq12_curve, richardson_extrapolated_mode  # imported here: eq12_vs_krr imports this module
            eq12 = {t: eq12_curve(key, t, N, richardson_extrapolated_mode)[:3] for t in krr_targets(key)}
        except FileNotFoundError as missing:
            eq12 = {}
            print(f"Cengiz Eqn: skipped, no data yet ({missing.filename})")
    figures = {"NTK/departure": (plot_departure, {}), "NTK/spectrum": (plot_spectrum, dict(N=N, fit=False)),
               "NTK/local_alpha": (plot_local_alpha, dict(N=N)), "NTK/spectrum_and_local_alpha": (plot_spectrum_and_alpha, dict(N=N)),
               "NTK/spectrum_fit": (plot_spectrum, dict(N=N, k_range=k_range)),
               "KRR/krr": (plot_krr, dict(p_range=p_range, eq12=eq12)), "KRR/local_gamma": (plot_local_gamma, {}),
               "exponents/local_exponents": (plot_exponents, dict(N=N)), "misc/uncertainties": (plot_uncertainties, dict(N=N))}
    for t in targets:
        figures[f"r/{t}/departure"] = (plot_r_departure, dict(target=t))
        figures[f"r/{t}/r_plot"] = (plot_r, dict(target=t, N=N, k_range=k_range))
        figures[f"r/{t}/r_local"] = (plot_local_r, dict(target=t, N=N))
        PLOT_TYPES.setdefault(f"r/{t}/departure", f"r-departure-4-panels-{t}")
        PLOT_TYPES.setdefault(f"r/{t}/r_plot", f"r-plot-{t}")
        PLOT_TYPES.setdefault(f"r/{t}/r_local", f"r-local-exponent-{t}")
    stem = f"{event_name(key)}__{folder.name}"  # the figure's name in plots/by-plot-type/<plot type>/ and NAMED
    copies = {"NTK/departure": NAMED / "NTK-4-panel", **{f"r/{t}/departure": NAMED / "r-4-panel" / t for t in targets}}
    for name, (fn, kw) in figures.items():
        try:
            out = fn(key, **kw)
        except FileNotFoundError as missing:
            print(f"{name}: skipped, no data yet ({missing.filename})")
            continue
        fig = out[0] if isinstance(out, tuple) else out
        if isinstance(out, tuple):
            for k, v in out[1].items():
                exponents.setdefault(k, {}).update(v)
        if name in copies:
            style.save_in(fig, copies[name], stem, close=False)
        style.save(fig, folder / name, by_type=(PLOT_TYPES[name], stem))
    try:
        have = krr_targets(key)
    except FileNotFoundError as missing:
        have = ()
        print(f"overview: skipped, no KRR draws yet ({missing.filename})")
    for sub, ts in [(t, (t,)) for t in have] + ([("-and-".join(have), have)] if len(have) > 1 else []):
        try:
            fig = plot_overview(key, ts, N, k_range, p_range, {t: eq12[t] for t in ts if t in eq12})
        except FileNotFoundError as missing:
            print(f"overview ({sub}): skipped, no data yet ({missing.filename})")
            continue
        style.save_in(fig, NAMED / OVERVIEW / sub, stem)
    tables = {}
    if "alpha" in exponents and "r" in exponents:
        tables["NTK/alpha_r_table"] = estimates_table(exponents, N)
    if {"alpha", "r", "gamma"} <= set(exponents):
        tables["exponents/summary_table"] = summary_table(exponents)
    trusted = trusted_range(key) if "alpha" in exponents else {}
    head = (f"{key_folder(key).name}: N = {N:,}; α and r fitted on k ∈ [{k_range[0]}, {k_range[1]}], γ on P' ∈ [{p_range[0]}, {p_range[1]}]\n"
            "value(uncertainty) [over the samples, of the fit]; Richardson estimates in the summary"
            + (f"; trusted up to k = {trusted['spectrum']:,} (spectrum), {trusted['alpha']:,} (local exponents)" if trusted else ""))
    for name, md in tables.items():
        style.save(table_figure(md, head), folder / name, by_type=(PLOT_TYPES[name], stem))
    return exponents
