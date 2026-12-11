"""UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at (by Amir); this code has not been
reviewed. Author: Claude (Anthropic), for Amir.

SEM experimentation, the plots: how large the error bars of the KRR loss L(P') are, and which noise they come from
(the training set or the test set). Terms (P', e^2, loss, SEM): sem_experiments.py's docstring. Reads the 10
production runs (the runs of KRR_gpu.sbatch, saved by save_krr in KRR_DIR, through load_krr) and the outputs of
sem_experiments.py and sem_draws.py; writes four figures to figures/ (.png and .pdf). Run it with python
sem_plots.py after sem_experiments.sbatch and sem_draws.sbatch, where data/krr/.../thrust/ is (on Rorqual, or after
copying it).

1. SEM_over_L_same_test: five SEMs of the loss against P', divided by the mean loss (the SEM over runs with their
   own test sets, the test-event SEM, the SEM over runs on one shared test set, and two combinations). Bands: the
   jackknife error over the runs.
2. SEM_vs_ntest: the SEM over the test set against the number of test events (one training set, P' = 1e5), divided
   by the mean loss. Band: the SEM's delta-method error (sem_curve).
3. SEM_vs_ntrain: the SEM over training sets against their number (P' = 100, one shared test set), divided by the
   mean loss. Band: as in 2.
4. max_over_P_SEM_vs_ndraws: the max over P' of SEM_n(P') / Lbar_n(P') (the SEM over n independent draws, each
   its own training set and its own test set of N_T events, relative to their mean loss), against n. Band: the
   error of the SEM at the P' of the max (max_over_P).

Each plot's title and note define what it shows. The bands are defined here only, so that the figures stay the ones
Amir looked at.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # NTK/, where post_processing_krr.py is
import plotstyle  # noqa: E402 (this folder's copy)
from post_processing_krr import load_krr  # noqa: E402

# the production runs' folder: the 10 runs of KRR_gpu.sbatch, saved by save_krr as L4_P100000_r<r>_gpu.npz
KRR_DIR = HERE.parents[1] / "data/krr/efpV3D20/Zqq_mZ_krr_M3/thrust"
OUT = KRR_DIR / "SEM_experimentation"  # sem_experiments.py's and sem_draws.py's outputs, a subfolder of it
FIGURES = HERE / "figures"
TARGETS = ("thrust", "K-random")
SETTING = r"$Z\to q\bar q$ at $m_Z$, $M=3$, efpV3D20, NTK depth 4, ridgeless KRR"


# 1. Five SEMs against P' ---------------------------------------------------------------------------------------------

def curves_over_Lbar(L, S, Ls):
    """The five SEM curves of plot 1, each over Lbar(P').

    Inputs: L, S: the production runs' losses L_r(P') and their test-event SEMs (each run on its own test set);
    Ls: the losses of the same training sets, all tested on run 0's test set (same_test.npz). Each of shape
    (R, n_P), one row per run.
    Output: shape (5, n_P): (1) SEM over runs of L_r; (2) the mean over runs of the test-event SEM; (3) SEM over runs
    of Ls_r; (4) (3) and (2) in quadrature; (5) (3) and (2)/sqrt(R) in quadrature; all divided by Lbar, the mean of
    L_r over runs.

    What to expect: (1)^2 = (the training-set variance + the test-set variance) / R. In (3) all runs share one test
    set, so its noise is common to them and drops out of the spread: (3)^2 ~ the training-set variance / R. Hence
    (5) ~ (1). (4) is the error of the mean over the R training sets when they all share one test set, whose noise
    does not average out.
    """
    R = len(L)
    sem = lambda x: x.std(axis=0, ddof=1) / np.sqrt(len(x))
    c1, c2, c3 = sem(L), S.mean(axis=0), sem(Ls)
    c4, c5 = np.sqrt(c3**2 + c2**2), np.sqrt(c3**2 + c2**2 / R)
    return np.array([c1, c2, c3, c4, c5]) / L.mean(axis=0)


def jackknife(L, S, Ls):
    """curves_over_Lbar and its jackknife error over the runs (run r left out of all three arrays at once).

    Inputs: as curves_over_Lbar. Output: (value, err), both of shape (5, n_P). value: curves_over_Lbar's; err: its
    jackknife standard error, sqrt((R - 1) / R * sum_r (v_(r) - mean_r v_(r))^2), with v_(r) the curves with run r
    left out.
    """
    R = len(L)
    value = curves_over_Lbar(L, S, Ls)
    loo = np.array([curves_over_Lbar(*(np.delete(x, r, 0) for x in (L, S, Ls))) for r in range(R)])
    return value, np.sqrt((R - 1) / R * ((loo - loo.mean(0)) ** 2).sum(0))


def plot_same_test():
    """Plot 1. Inputs: the production runs and same_test.npz. Output: the files written."""
    same = np.load(OUT / "same_test.npz")
    runs = {t: load_krr(KRR_DIR, t) for t in TARGETS}  # (P_array, L, SEM_L) per target
    P = runs["thrust"][0]
    assert np.array_equal(P, same["P_array"])
    R = len(runs["thrust"][1])
    title = SETTING + "\n" + rf"{R} runs, each: $P'\leq10^5$ training and $n_t=2\times10^5$ test events"
    note = (r"$L_r(P')$: run $r$'s loss, the mean over its $n_t$ test events of $e^2$, each event's squared error; "
            r"$\bar L(P')$: its mean over the runs" "\n"
            r"$\sigma_r(P')$: the standard deviation of $e^2$ over run $r$'s test events; "
            r"$L^{\rm same}_r(P')$: run $r$'s training set tested on run 0's test set" "\n"
            rf"(1) $\mathrm{{std}}_r\,L_r/\sqrt{{{R}}}$;   (2) $\frac{{1}}{{{R}}}\sum_r\sigma_r/\sqrt{{n_t}}$;   "
            rf"(3) $\mathrm{{std}}_r\,L^{{\rm same}}_r/\sqrt{{{R}}}$;   "
            r"(4) $\sqrt{(3)^2+(2)^2}$;   (5) $\sqrt{(3)^2+(2)^2/%d}$" % R)
    styles = [(plotstyle.SERIES[0], "-", "(1) SEM over runs, own test sets"),
              (plotstyle.SERIES[1], "-", "(2) each run's test-event SEM, mean over runs"),
              (plotstyle.SERIES[2], "-", "(3) SEM over runs, same test set"),
              (plotstyle.SERIES[6], "-", "(4) (3) and (2) in quadrature"),
              ("0.35", "--", rf"(5) (3) and (2)$/\sqrt{{{R}}}$ in quadrature")]
    fig, axes = plotstyle.figure(aspect=0.64, ncols=2)
    for ax, target in zip(axes, TARGETS):
        _, L, S = runs[target]
        value, err = jackknife(L, S, same["L_" + target])
        handles = []
        for v, e, (color, style, label) in zip(value, err, styles):
            band = ax.fill_between(P, v - e, v + e, color=color, alpha=0.15, linewidth=0)
            line, = ax.plot(P, v, color=color, linestyle=style, linewidth=1.1)
            handles.append((band, line))
        ax.set(xscale="log", yscale="log", xlabel=r"training size $P'$", title=target)
    axes[1].set_ylim(top=3)  # room for the legend above the curves
    axes[0].set_ylabel(r"SEM $/\ \bar L(P')$")
    axes[1].legend(handles, [st[-1] for st in styles], loc="upper right", fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.supxlabel(note, fontsize=6.5, color=plotstyle.INK_2)
    return plotstyle.save(fig, FIGURES / "SEM_over_L_same_test")


# 2 and 3. The SEM against a number of test events or of training sets --------------------------------------------------

def sem_curve(x, ns):
    """The SEM of the mean of x[:n] for each n in ns, with its error.

    Inputs: x: a 1D array of values; ns: the numbers n of values to use (each at least 2).
    Output: (sem, err), two arrays like ns: sem = s / sqrt(n), s the standard deviation of x[:n] (ddof = 1); err its
    delta-method error, sem * sqrt(m4 / m2^2 - 1) / (2 sqrt(n)), with m2, m4 the central moments of x[:n].
    """
    sem, err = [], []
    for n in ns:
        d = x[:n] - x[:n].mean()
        m2, m4 = (d**2).mean(), (d**4).mean()
        s = np.sqrt(m2 * n / (n - 1))
        sem.append(s / np.sqrt(n))
        err.append(s / np.sqrt(n) * np.sqrt(max(m4 / m2**2 - 1, 0)) / (2 * np.sqrt(n)))
    return np.array(sem), np.array(err)


def plot_sem_vs_n(ns, values, ref_mean, xlabel, ylabel, title, note, name):
    """One panel per target: SEM(n) / ref_mean with its band, and a dotted n^(-1/2) line through the last point.

    Inputs: ns: the numbers n; values: per target, the 1D array whose first n values give SEM(n); ref_mean: per
    target, the number the SEM is divided by; xlabel, ylabel, title, note: the figure's texts; name: the file name.
    Output: the files written.
    """
    fig, axes = plotstyle.figure(aspect=0.56, ncols=2)
    for ax, target in zip(axes, TARGETS):
        sem, err = sem_curve(values[target], ns)
        y, dy = sem / ref_mean[target], err / ref_mean[target]
        ax.fill_between(ns, y - dy, y + dy, color=plotstyle.SERIES[0], alpha=0.25, linewidth=0)
        ax.plot(ns, y, color=plotstyle.SERIES[0])
        ref = y[-1] * np.sqrt(ns[-1] / ns)
        ax.plot(ns, ref, ":", color="0.4", linewidth=1)
        k = len(ns) // 2
        ax.text(ns[k], ref[k] * 1.25, r"$\propto n^{-1/2}$", color="0.4", fontsize=7)
        ax.set(xscale="log", yscale="log", xlabel=xlabel, title=target)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=9)
    fig.supxlabel(note, fontsize=7, color=plotstyle.INK_2)
    return plotstyle.save(fig, FIGURES / name)


def plot_sem_vs_ntest():
    """Plot 2. Inputs: none (reads many_test_events.npz in OUT, at P' = 1e5). Output: the files written."""
    d = np.load(OUT / "many_test_events.npz")
    j = list(d["P"]).index(100000)
    e2 = {t: d["e2_" + t][j] for t in TARGETS}  # 1e6 test events: runs 0-4's test sets, run 0's first
    ns = np.unique(np.round(np.geomspace(100, len(e2["thrust"]), 121)).astype(int))
    return plot_sem_vs_n(
        ns, e2, {t: e2[t].mean() for t in TARGETS}, r"number of test events $n_t$",
        r"SEM over the test set $/\ L$" "\n" r"$=\sigma(n_t)/\sqrt{n_t}\ /\ L$",
        SETTING + "\n" + r"one training set (run 0), $P'=P_{\max}=10^5$; test events of runs 0-4 ($10^6$)",
        r"$e^2_i$: test event $i$'s squared error; $\sigma(n_t)$: the standard deviation of $e^2_i$ over the first "
        r"$n_t$ test events; $L$: the mean of $e^2_i$ over all $10^6$", "SEM_vs_ntest")


def plot_sem_vs_ntrain():
    """Plot 3. Inputs: none (reads many_training_sets.npz in OUT: 1000 training sets of 100 events, P' = 100).
    Output: the files written."""
    d = np.load(OUT / "many_training_sets.npz")
    L = {t: d["L_" + t] for t in TARGETS}
    ns = np.unique(np.round(np.geomspace(10, len(L["thrust"]), 81)).astype(int))
    return plot_sem_vs_n(
        ns, L, {t: L[t].mean() for t in TARGETS}, r"number of training sets $n$",
        r"SEM over training sets $/\ \bar L$" "\n" r"$=\mathrm{std}_s\,L_s/\sqrt{n}\ /\ \bar L$",
        SETTING + "\n" + r"$P'=100$; each training set tested on the same $n_t=2\times10^5$ test events (run 0's)",
        r"$L_s$: the loss of training set $s$ (100 events, from run 0's training rows), the mean of $e^2$ over the "
        "test events\n" r"std$_s$: the standard deviation over the first $n$ sets; $\bar L$: the mean of $L_s$ over "
        "all 1000", "SEM_vs_ntrain")


# 4. The max over P' of the SEM over n independent draws ---------------------------------------------------------------

def max_over_P(L, ns):
    """For each n: the max over P' of SEM_n(P') / Lbar_n(P'), with its error.

    Inputs: L: shape (draws, n_P), L[k, j] draw k's loss at the j-th P'; ns: the numbers n of draws used (each at
    least 2).
    Output: (vals, errs), two arrays like ns. SEM_n = the standard deviation (ddof = 1) of the first n draws' losses
    over sqrt(n); Lbar_n = their mean. errs: the error of SEM_n at the P' of the max, relative error
    sqrt(m4 / m2^2 - 1) / (2 sqrt(n)) (delta method, m2 and m4 the central moments of the n losses there), but at
    least 1 / sqrt(2 (n - 1)), its value for Gaussian losses (the moments of a few draws can make the first ~0).
    """
    vals, errs = [], []
    for n in ns:
        x = L[:n]
        rel = x.std(axis=0, ddof=1) / np.sqrt(n) / x.mean(axis=0)
        j = rel.argmax()
        d = x[:, j] - x[:, j].mean()
        m2, m4 = (d**2).mean(), (d**4).mean()
        vals.append(rel[j])
        errs.append(rel[j] * max(np.sqrt(max(m4 / m2**2 - 1, 0)) / (2 * np.sqrt(n)), 1 / np.sqrt(2 * (n - 1))))
    return np.array(vals), np.array(errs)


def plot_max_over_P():
    """Plot 4. Inputs: none (reads draws_NT<N_T>.npz in OUT, from sem_draws.py, and the 10 production runs).
    Output: the files written."""
    curves = []  # (label, color, {target: L of shape (n_max, 241)})
    for N, name, color in ((10**4, r"$10^4$", plotstyle.SERIES[0]), (10**5, r"$10^5$", plotstyle.SERIES[1]),
                           (10**6, r"$10^6$", plotstyle.SERIES[2])):
        d = np.load(OUT / f"draws_NT{N}.npz")
        curves.append((rf"$N_T=${name} ($n_{{\max}}={len(d['L_thrust'])}$)", color, {t: d["L_" + t] for t in TARGETS}))
    # the 10 production runs are 10 such draws, with N_T = 2e5
    curves.append((r"$N_T=2\times10^5$: the 10 production runs", "0.45", {t: load_krr(KRR_DIR, t)[1] for t in TARGETS}))
    title = SETTING + "\n" + r"$n$ independent draws, each its own training set ($P_{\max}=10^5$) and its own test set of $N_T$ events"
    note = (r"$L_k(P')$: draw $k$'s loss, the mean of $e^2$ over its $N_T$ test events; "
            r"SEM$_n(P')=\mathrm{std}_{k\leq n}L_k(P')/\sqrt{n}$; $\bar L_n(P')$: the mean of $L_k(P')$ over the $n$ "
            r"draws" "\n"
            r"max over the 241 training sizes $P'$ (1 to $10^5$, 60 per decade)" "\n"
            r"$n_{\max}$: the draws that fit in 53 min of one H100; $N_T=10^7$: not drawn (one draw takes about 1.6 h)" "\n"
            r"Band: the error of SEM$_n$ at the $P'$ of the max (delta method; at least $1/\sqrt{2(n-1)}$ of it)")
    fig, axes = plotstyle.figure(aspect=0.62, ncols=2)
    for ax, target in zip(axes, TARGETS):
        handles = []
        for label, color, Ls in curves:
            L = Ls[target]
            ns = np.unique(np.round(np.geomspace(2, len(L), 40)).astype(int))
            v, e = max_over_P(L, ns)
            band = ax.fill_between(ns, v - e, v + e, color=color, alpha=0.2, linewidth=0)
            line, = ax.plot(ns, v, "o-", color=color, markersize=2.5, linewidth=1.1)
            handles.append((band, line))
        ax.axhline(0.01, linestyle=":", color="0.4", linewidth=1)
        ax.text(2.2, 0.0108, "1%", color="0.4", fontsize=7, va="bottom")
        ax.set(xscale="log", yscale="log", xlabel=r"number of draws $n$", title=target)
    axes[0].set_ylabel(r"$\max_{P'}\ \mathrm{SEM}_n(P')\,/\,\bar L_n(P')$")
    axes[1].legend(handles, [c[0] for c in curves], loc="lower left", bbox_to_anchor=(0, 0.08), fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.supxlabel(note, fontsize=6.5, color=plotstyle.INK_2)
    return plotstyle.save(fig, FIGURES / "max_over_P_SEM_vs_ndraws")


if __name__ == "__main__":
    for plot in (plot_same_test, plot_sem_vs_ntest, plot_sem_vs_ntrain, plot_max_over_P):
        print(*plot())
