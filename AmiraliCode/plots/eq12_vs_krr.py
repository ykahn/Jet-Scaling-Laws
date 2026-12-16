"""The Eq. (12) figure of one target: the KRR test loss L(P) against the training size P, the target's tail T(k)
against the mode k, and Eq. (12)'s E(P) (eq12.py) on one log-log axis, as Steven's last cell of
StevensCode/plot_together.ipynb, for our data: each curve the mean over the samples (tail, Eq. (12)) or the draws
(KRR) with its SEM band, and Eq. (12) drawn to P just below the mode's last mode (K_DRAWN for the extrapolated mode,
whose modes go on to eq12.K_MODES; its band adds the samples' spread under their exponents' uncertainties,
eq12.extrapolated_error_samples).

plot(key, target, N, mode): the figure; save(key, mode): one figure per KRR target of the key, written to the named
folder plots/NTK-r-KRR/CengizEqnVsKRR/<target>/<event name>__<key folder>_<mode name>.{pdf,png} (style.save_in), where
the same figure from Steven's Q-vector data sits too (put there by hand). eq12_curve(key, target, N, mode): the curve
itself; in the richardson_extrapolated mode it is the "Cengiz Eqn" curve of ntk_r_krr's KRR and overview figures
(ntk_r_krr.save_all computes it). plot_modes(key, target, N):
the KRR loss with Eq. (12) in several modes on one axis (Amir, 2026-12-14: raw, Richardson, Richardson + extrapolated);
save_modes(key): one per KRR target, into plots/NTK-r-KRR/CengizEqnVsKRR/<target>/<event name>__<key folder>_modes.{pdf,png}.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from eq12 import (error_samples, extrapolated_error_samples, raw_mode, richardson_extrapolated_mode, richardson_mode,  # noqa: E402
                  richardson_trusted_mode, trusted_cut, trusted_ends)
from keys import NTK_SAMPLES, event_name  # noqa: E402
from plots import style  # noqa: E402
from plots.ntk_r_krr import (NAMED, N_DEFAULT, _band, _legend, key_folder, krr_name, krr_targets,  # noqa: E402
                             setting)
from post_processing import KRR_final_loss_fn, load_tails, sem_over_rows  # noqa: E402

FOLDER = NAMED / "CengizEqnVsKRR"  # the named folder of these figures, inside plots/NTK-r-KRR
N_P = 60  # the training sizes Eq. (12) is evaluated at: N_P geometric points from 1 to P_LAST times the mode's modes
P_LAST = 0.99
K_DRAWN = 1_000_000  # the extrapolated mode's modes drawn and Eq. (12) evaluated: a decade past the largest sample
COLOURS = {"tail": "k", "krr": style.BLUE, "eq12": style.FIT}
MODES = {raw_mode: "raw", richardson_mode: "Richardson", richardson_trusted_mode: "Richardson, trusted",
         richardson_extrapolated_mode: "Richardson, trusted + extrapolated"}  # legend words
MODE_COLOURS = {raw_mode: style.FIT, richardson_mode: style.ORANGE, richardson_trusted_mode: style.GREEN,
                richardson_extrapolated_mode: "#7b3fb5"}  # Eq. (12)'s colour per mode in plot_modes


def mode_words(key, N, target, mode, n):
    """A mode's words for the title: what stands in for the spectrum and the tail, with n, the modes it has."""
    if mode is raw_mode:
        return rf"the raw $\lambda_k(N)$ and $T(k)(N)$, all $N$ modes"
    if mode is richardson_mode:
        return rf"the Richardson estimates, all $N/2 = {n:,}$ modes"
    if mode is richardson_extrapolated_mode:
        k_lambda, k_T = trusted_ends(key, N, target)
        return (rf"the Richardson estimates to their trusted ends" + "\n"
                rf"($k \leq {k_lambda:,}$ for $\lambda_k$, $k \leq {k_T:,}$ for $T$), then power laws to $k = \infty$")
    return rf"the Richardson estimates, $k \leq {n:,}$ (trusted)"


def eq12_curve(key, target, N=N_DEFAULT, mode=raw_mode):
    """Eq. (12)'s prediction for one target: (Ps, E, band, T_s), the training sizes (N_P geometric points from 1 to
    P_LAST times the modes the mode has, at most K_DRAWN), E(P) over the samples and its band (the SEM over the samples;
    for the extrapolated mode combined in quadrature with the samples' mean spread under their exponents'
    uncertainties), and T_s, the samples' tails over the modes drawn, (NTK_SAMPLES, modes). Inputs as plot's."""
    lam_s, T_s = (np.stack(a) for a in zip(*((x[:K_DRAWN] for x in mode(key, N, target, s)[:2]) for s in range(NTK_SAMPLES))))
    n = lam_s.shape[1]  # the modes drawn
    Ps = np.unique(np.round(np.geomspace(1, P_LAST * n, N_P)).astype(int))
    if mode is richardson_extrapolated_mode:
        E_s, u_s = extrapolated_error_samples(key, N, target, Ps)
        band = np.hypot(u_s.mean(axis=0), sem_over_rows(E_s))
    else:
        E_s = error_samples(key, N, target, Ps, mode)
        band = sem_over_rows(E_s)
    return Ps, E_s.mean(axis=0), band, T_s


def plot(key, target, N=N_DEFAULT, mode=raw_mode, ax=None):
    """The Eq. (12) figure of one target (module docstring).

    Inputs:
    target: the key's labelled target, or "K-random".
    N: the sample size the tail and Eq. (12) come from (one of NTK_SIZES).
    mode: eq12's mode, the (lam, tail) of a sample that stand in for the whole spectrum and tail (eq12.raw_mode).
    ax: the Axes to draw on; made here if None.

    Output: the figure.
    """
    if ax is None:
        _, ax = style.figure()
    P, L, SEM, _ = KRR_final_loss_fn(key, target)
    Ps, E, E_band, T_s = eq12_curve(key, target, N, mode)
    n = T_s.shape[1]  # the modes drawn
    # the panel's floor: a decade under the lowest loss; the tail, which falls to 0 at its last mode, is drawn down to it
    floor = 0.1 * min(L.min(), E.min())
    T = T_s.mean(axis=0)
    ok = T > floor
    k = np.arange(1, n + 1)
    words = MODES[mode]
    handles = [_band(ax, k[ok], T[ok], sem_over_rows(T_s)[ok], COLOURS["tail"])]
    labels = [rf"$T(k) := \sum_{{j \geq k}} p_j$, {words}"]
    handles.append(_band(ax, P, L, SEM, COLOURS["krr"]))
    labels.append("KRR test loss $L(P)$")
    handles.append(_band(ax, Ps, E, E_band, COLOURS["eq12"]))
    labels.append(f"Eq. (12), {words}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=floor)
    ax.set_xlabel("mode $k$ (tail) or training size $P$ (KRR, Eq. (12))")
    ax.set_ylabel("target's units squared")
    _legend(ax, handles, labels, setting(key, N) + f"\n{krr_name(key, target)}; Eq. (12) from {mode_words(key, N, target, mode, n)}", "lower left")
    return ax.figure


def plot_modes(key, target, N=N_DEFAULT, modes=(raw_mode, richardson_mode, richardson_extrapolated_mode), curves=None, ax=None):
    """The KRR test loss L(P) and Eq. (12)'s E(P) in several modes on one log-log axis, one colour per mode
    (MODE_COLOURS), each with its band (as plot).

    Inputs:
    target, N, ax: as plot.
    modes: the modes drawn, in legend order.
    curves: None, or {mode: (Ps, E, band)} already computed (eq12_curve), for the modes it holds.

    Output: the figure.
    """
    if ax is None:
        _, ax = style.figure()
    curves = dict(curves or {})
    P, L, SEM, _ = KRR_final_loss_fn(key, target)
    handles, labels = [_band(ax, P, L, SEM, COLOURS["krr"])], ["KRR test loss $L(P)$"]
    words = []
    for mode in modes:
        if mode not in curves:
            curves[mode] = eq12_curve(key, target, N, mode)[:3]
        Ps, E, band = curves[mode]
        handles.append(_band(ax, Ps, E, band, MODE_COLOURS[mode]))
        labels.append(f"Eq. (12), {MODES[mode]}")
        n = len(richardson_mode(key, N, target, 0)[0]) if mode is richardson_mode else N
        words.append(f"{MODES[mode]}: " + mode_words(key, N, target, mode, n))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training size $P$")
    ax.set_ylabel("test loss")
    ax.set_title("Eq. (12) from\n" + "\n".join(words), fontsize=7)  # the modes' words are too wide for the legend
    _legend(ax, handles, labels, setting(key, N) + f"\n{krr_name(key, target)}", "lower left")
    return ax.figure


def save_modes(key, N=N_DEFAULT, modes=(raw_mode, richardson_mode, richardson_extrapolated_mode), curves=None):
    """Writes plot_modes' figure for each KRR target of the key into FOLDER/<target>/<event name>__<key folder>_modes.{pdf,png};
    curves: None, or {target: {mode: (Ps, E, band)}} already computed; returns the paths."""
    out = []
    for target in krr_targets(key):
        fig = plot_modes(key, target, N, modes, (curves or {}).get(target))
        out += style.save_in(fig, FOLDER / target, f"{event_name(key)}__{key_folder(key).name}_modes")
    return out


def save(key, mode=raw_mode, N=N_DEFAULT, folder=None):
    """Writes plot's figure for each KRR target of the key (ntk_r_krr.krr_targets) into
    FOLDER/<target>/<event name>__<key folder>_<mode name>.{pdf,png}, or, with folder (a path), into
    folder/<event name>__<key folder>__<target>_<mode name>.{pdf,png} (the figures of the differentSpectra folder lie
    loose, the target in the name); returns the paths."""
    short = mode.__name__.removesuffix("_mode")
    out = []
    for target in krr_targets(key):
        if folder is None:
            out += style.save_in(plot(key, target, N, mode), FOLDER / target, f"{event_name(key)}__{key_folder(key).name}_{short}")
        else:
            out += style.save_in(plot(key, target, N, mode), folder, f"{event_name(key)}__{key_folder(key).name}__{target}_{short}")
    return out


def save_different_spectra(key, N=N_DEFAULT):
    """The differentSpectra figures: plot in each mode of MODES for each KRR target, into FOLDER/differentSpectra;
    returns the paths."""
    return [p for mode in MODES for p in save(key, mode, N, FOLDER / "differentSpectra")]
