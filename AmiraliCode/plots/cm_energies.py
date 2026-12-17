"""The CMEnergies narrative: ridgeless KRR on the Z -> q qbar shower and on the uniform shower (M drawn from the Z
shower's final multiplicities) at 14 collision energies from 91.188 GeV to 2 TeV, for alpha_s = 0.05, 0.1365, 0.25 and 0.5,
fixed and running, except 0.5 running, which Pythia cannot shower (massless quarks, EFP20 standardized, NTK depth 4, sigma_b^2 = 0.1, the K-random target).

Figures (plots/CMEnergies/):
  KRRd_4E_as<alpha_s><fixed|running>   two panels at four energies (91.2, 250, 630, 1587 GeV): left the test loss L(P')
      against P with its SEM band over the draws; right the local d_eff(P) = 1 / gamma(P), gamma(P) the fitted
      exponent over P/sqrt(2) <= P'' <= sqrt(2) P (post_processing.local_gamma), its band the larger of gamma's two
      uncertainties carried through. The plots write P for the training size (P' in the code) and give no definition
      of gamma(P): the text does. One colour per energy (red the lowest, blue the highest); Z shower solid,
      uniform shower dashed.
  deffFit_vsE   d_eff of the fixed fit (post_processing.deff_fit, 10^4 <= P' <= 10^5) against sqrt(s), two panels
      sharing y: alpha_s fixed left, running right, the four alpha_s values in colour; Z shower stars, uniform shower
      circles; bars max(u_samples, u_fit) carried through 1 / gamma.
A key whose KRR files are not there yet is left out.

Run from AmiraliCode:  python plots/cm_energies.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plots import style  # noqa: E402  (sets matplotlib's look)
from plots.ntk_r_krr import gamma_centres  # noqa: E402
from post_processing import KRR_final_loss_fn, deff_fit, krr_table, local_gamma  # noqa: E402

PLOTS = Path(__file__).resolve().parent / "CMEnergies"  # where save writes: the narrative's own folder
ENERGIES = (91.188, 117, 151, 194, 250, 315, 397, 500, 630, 794, 1000, 1260, 1587, 2000)  # GeV, a log grid
FOUR = (91.188, 250, 630, 1587)  # the four-energy figures: about evenly spaced in ln E
ALPHAS = (0.05, 0.1365, 0.25, 0.5)
PROCESSES = ("Zqq", "uniform")
PROCESS_NAME = {"Zqq": r"$Z \to q\bar q$ shower", "uniform": r"uniform shower ($M$ from the $Z$ shower)"}
LS = {"Zqq": "-", "uniform": "--"}
MARKER = {"Zqq": "*", "uniform": "o"}
ALPHA_COLOUR = dict(zip(ALPHAS, (style.BLUE, style.ORANGE, style.GREEN, "#8e44ad")))
TARGET = "K-random"
ENERGY_COLOURS = ("#d62728", "#f39c12", "#3498db", "#1a237e")  # the four energies, red to blue


def key(process, ecm, alpha_s, running):
    """The shower key of the process at sqrt(s) = ecm with alpha_s fixed (running = False) or running."""
    # ecm as a float: pipeline.py parses --ecm as one, so the data folders read E151.0, not E151 (keys.event_name)
    return dict(process=process, ecm=float(ecm), alpha_s=alpha_s, alpha_s_running=running, massless=True, M="shower",
                features="efpV3D20", target="none", depth=4, normalize="none", sb2=0.1, gauss=None)


def energy_label(ecm):
    return rf"$\sqrt{{s}} = {ecm:g}$ GeV" if ecm < 1000 else rf"$\sqrt{{s}} = {ecm / 1000:g}$ TeV"


def alpha_label(alpha_s, running):
    return rf"$\alpha_s = {alpha_s}$ " + ("running" if running else "fixed")


SETTING = "massless quarks, EFP20 standardized; NTK $L = 4$, $\\sigma_b^2 = 0.1$"


def plot_four_energies(alpha_s, running, energies=FOUR):
    """The two-panel figure at one alpha_s setting: L(P') left, d_eff(P') right, for the Z shower and the uniform
    shower at the energies. Output: the figure and the number of curves drawn (of 2 x len(energies))."""
    fig, (ax_L, ax_d) = style.figure(width=2 * style.WIDTH, aspect=style.ASPECT / 2, ncols=2)
    colours = ENERGY_COLOURS[: len(energies)]  # red for the lowest energy, blue for the highest
    drawn, d_top = 0, 0
    for colour, ecm in zip(colours, energies):
        for process in PROCESSES:
            try:
                P, table = krr_table(key(process, ecm, alpha_s, running), TARGET)
            except FileNotFoundError:
                continue
            _, L, SEM, _ = KRR_final_loss_fn(key(process, ecm, alpha_s, running), TARGET)
            ax_L.plot(P, L, ls=LS[process], color=colour)
            ax_L.fill_between(P, L - SEM, L + SEM, color=colour, alpha=style.BAND_ALPHA, lw=0)
            cP = gamma_centres(P)
            g, g_u, g_f = local_gamma(P, table, cP)
            d, u = 1 / g, np.maximum(g_u, g_f) / g**2
            ax_d.plot(cP, d, ls=LS[process], color=colour)
            ax_d.fill_between(cP, d - u, d + u, color=colour, alpha=style.BAND_ALPHA, lw=0)
            d_top = max(d_top, np.nanmax(d[cP >= 30]))
            drawn += 1
    for ax in (ax_L, ax_d):
        ax.set_xscale("log")
        ax.set_xlabel("training size $P$")
    ax_L.set_yscale("log")
    ax_L.set_ylabel("test loss $L(P)$")
    ax_d.set_ylabel(r"$d_{\rm eff}(P) = 1/\gamma(P)$")
    if d_top > 0:
        ax_d.set_ylim(0, 1.05 * d_top)
        ax_d.set_xlim(left=30)
    handles = [plt.Line2D([], [], color=c, label=energy_label(e)) for c, e in zip(colours, energies)]
    handles += [plt.Line2D([], [], color="k", ls=LS[p], label=PROCESS_NAME[p]) for p in PROCESSES]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False,
               title=alpha_label(alpha_s, running) + "; " + SETTING, title_fontsize=9)
    return fig, drawn


def plot_deff_vs_E():
    """d_eff of the fixed fit against sqrt(s): alpha_s fixed left, running right, the three alpha_s in colour, Z shower
    stars, uniform shower circles. Output: the figure and the number of points drawn (of 2 x 3 x 14 x 2)."""
    fig, axes = style.figure(width=2 * style.WIDTH, aspect=style.ASPECT / 2, ncols=2, sharey=True)
    drawn = 0
    for ax, running in zip(axes, (False, True)):
        for alpha_s in ALPHAS:
            for process in PROCESSES:
                E, d, u = [], [], []
                for ecm in ENERGIES:
                    try:
                        value, err = deff_fit(key(process, ecm, alpha_s, running), TARGET)
                    except FileNotFoundError:
                        continue
                    E.append(ecm), d.append(value), u.append(err)
                if E:
                    ax.errorbar(E, d, u, ls="none", marker=MARKER[process], color=ALPHA_COLOUR[alpha_s],
                                mfc=ALPHA_COLOUR[alpha_s] if process == "Zqq" else "white", mec=ALPHA_COLOUR[alpha_s])
                    drawn += len(E)
        ax.set_xscale("log")
        ax.set_xlabel(r"$E_{\rm CM}$ (GeV)")
        ax.set_title(r"$\alpha_s$ " + ("running" if running else "fixed"))
    axes[0].set_ylabel(r"$d_{\rm eff} = 1/\gamma$,  $\gamma$ fitted over $10^4 \leq P \leq 10^5$")
    handles = [plt.Line2D([], [], color=ALPHA_COLOUR[a], marker="s", ls="none", label=rf"$\alpha_s = {a}$") for a in ALPHAS]
    handles += [plt.Line2D([], [], color="k", marker=MARKER[p], ls="none", mfc="k" if p == "Zqq" else "white",
                           label=PROCESS_NAME[p]) for p in PROCESSES]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False, title=SETTING, title_fontsize=9)
    return fig, drawn


def save():
    """Writes the four-energy figure of each alpha_s setting (KRRd_4E_as<alpha_s><fixed|running>) and deffFit_vsE into
    PLOTS (style.save_in), skipping a figure with nothing to draw. Returns the paths."""
    written = []
    for alpha_s in ALPHAS:
        for running in (False, True):
            if running and alpha_s == 0.5:  # not generated: Pythia's one-loop running at alpha_s(m_Z) = 0.5 does not shower
                continue
            fig, drawn = plot_four_energies(alpha_s, running)
            name = f"KRRd_4E_as{alpha_s}" + ("running" if running else "fixed")
            if drawn:
                written += style.save_in(fig, PLOTS, name)
            else:
                plt.close(fig)
            print(f"{name}: {drawn} of {2 * len(FOUR)} curves")
    fig, drawn = plot_deff_vs_E()
    print(f"deffFit_vsE: {drawn} of {2 * len(ALPHAS) * len(ENERGIES) * 2} points")
    if drawn:
        written += style.save_in(fig, PLOTS, "deffFit_vsE")
    else:
        plt.close(fig)
    return written


if __name__ == "__main__":
    for path in save():
        print(path)
