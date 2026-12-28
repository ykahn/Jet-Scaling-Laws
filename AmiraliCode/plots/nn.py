"""The figures of a key's networks (nn_pipeline.py), from their summary and their files, next to the key's KRR. Figures
of a narrative: they go into plots/NN/<event name>/M<M>_<features>_<network>/<target>/, .pdf and .png side by side.

  gap_and_kernel_vs_P          top: each network's gap to its own linearized model at its stop, against P;
                               bottom: its kernel's movement at its stop (both defined in nn_gpu.py's docstring)
  learning_curve_same_events   against P: the test loss of the networks' averaged prediction; of KRR on the same
                               draws; and of KRR over all the draws of its sets (post_processing.KRR_final_loss_fn)
  learning_curve               the same without KRR on the same draws
  training/P<P>                one per size: the networks' training loss (left) and test loss (right) against the
                               step, with the step at which each network is taken; drawn with --training, from the
                               networks' own files

The network lines of the learning curves. The first is over the N_DRAWS draws of N_NETS networks, at the sizes up to
10^4. Above 10^4 only the draws 0 ... N_DRAWS_BIG - 1 with the networks 0 ... N_NETS_BIG - 1 are trained, so a second
line is over those draws and networks alone, from P_FEW up: its part below 10^4 shows how far the fewer draws and
networks sit from the first line. It is drawn once a draw's networks of that line are done at a size above 10^4. A
run that is still training is drawn as far as it has come: a draw enters a line at a size once its networks of that
line are done there.

The KRR lines need the key's KRR file of the set with 10^5 training events (pipeline.save_krr_draws), in which every
size of the networks is a checkpoint; without that file the learning curves are not drawn. "KRR on the same draws"
is the KRR file's loss of those draws, which trained on the same rows as the networks except for the events the KRR
step replaced (nn_pipeline.py's docstring).

    python plots/nn.py --process Zuu ... --normalize 1 --sb2 0 [--targets thrust] [--training]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

import keys  # noqa: E402
from nn_pipeline import (ALPHA_0, LABELLED, N_DRAWS, N_DRAWS_BIG, N_NETS, N_NETS_BIG, P_KRR, S, SIZES,  # noqa: E402
                         SIZES_SMALL, WIDTH, network_file, network_name, nn_folder)
from plots import style  # noqa: E402
from plots.style import BLUE, ORANGE, plt  # noqa: E402
from post_processing import KRR_final_loss_fn  # noqa: E402

P_FEW = 1000  # the second network line starts at this size: a decade of overlap with the first
VIOLET = "#7b3fa0"  # that line
MARK = {"floor": "s", "flat at 1e4": "o", "flat later": "D", "cap": ">"}  # a network's marker, by why it is taken
MARK_TEXT = {"floor": "taken at the noise floor of its training loss",
             "flat at 1e4": "taken at step $10^4$: validation loss not improved by 1% since step 5000",
             "flat later": "taken later: first recorded step $t$ where the validation loss\nhas not improved by 1% since $t/2$",
             "cap": "taken at the last step ($10^6$)"}
PROCESS = {"Zuu": "$Z \\to u\\bar u$", "Zqq": "$Z \\to q\\bar q$"}


def save_all(key, target, with_training=False):
    """Writes the target's figures (module docstring) from its summary; the training figures too with
    with_training. Returns the paths written."""
    s = dict(np.load(nn_folder(key) / target / "summary.npz"))
    paths = gap_and_kernel_vs_P(key, target, s)
    krr = krr_same_draws(key, target)
    if krr is None:
        print(f"{target}: no KRR file of the set with {P_KRR} training events: the learning curves are not drawn")
    else:
        paths += learning_curves(key, target, s)
    if with_training:
        for P in SIZES:
            at_P = None if krr is None else krr[1][:, int(np.flatnonzero(krr[0] == P)[0])]
            paths += training(key, target, P, at_P) or []
    return paths


def gap_and_kernel_vs_P(key, target, s):
    """The figure gap_and_kernel_vs_P (module docstring). s: the target's summary (nn_pipeline.summary). Returns the
    paths written."""
    fig, (top, bottom) = style.figure(aspect=1.2, nrows=2, sharex=True)
    P = np.repeat(s["P"], N_DRAWS * N_NETS).astype(float)
    for ax, k, scale in ((top, "gap_stop", 1), (bottom, "kernel_move_stop", 100)):
        v = scale * s[k].reshape(len(s["P"]), -1)
        ax.plot(P, v.ravel(), ".", color=BLUE, ms=2.5, alpha=0.35, zorder=2)
        has = ~np.isnan(v).all(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a size with no network yet: nan
            med = np.nanmedian(v, axis=1)
        (ln,) = ax.plot(s["P"][has], med[has], "-", color="k", lw=1.2, zorder=3)
        ax.legend([Line2D([], [], color=BLUE, marker=".", ls="", ms=4), ln], ["one network", "median over the networks"],
                  loc="upper left")
        ax.set(xscale="log")
    top.set(yscale="log")
    top.set_ylabel("gap at the stop :=\nmean over the test events of\n(network $-$ its linearized model)$^2$"
                   "\n/ the network's test MSE", fontsize=8)
    bottom.set_xlabel("training events $P$")
    bottom.set_ylabel("kernel movement at the stop :=\n" r"$\|\Theta_{\rm stop} - \Theta_0\|_F\,/\,\|\Theta_0\|_F$ (%)",
                      fontsize=8)
    n = int(s["done"].sum())
    fig.suptitle(setting(key, target) + f"\n{n} networks, each at the step where the stopping rule takes it\n"
                 "linearized model: the network to first order in its weights around its start, same optimizer"
                 " (trained up to $P = 10^4$)\n"
                 "$\\Theta$: the network's own kernel on 1000 test events", fontsize=7)
    return style.save_in(fig, plot_folder(key, target), "gap_and_kernel_vs_P")


def learning_curves(key, target, s):
    """The two learning-curve figures (module docstring). s: the target's summary. Returns the paths written."""
    P = s["P"].astype(float)
    Pk, Lk = krr_same_draws(key, target)
    Lk = Lk[:, [int(np.flatnonzero(Pk == p)[0]) for p in s["P"]]].T  # (sizes, draws): every size is a KRR checkpoint
    Pa, La, SEMa, _ = KRR_final_loss_fn(key, target)
    many = np.where((s["P"] <= SIZES_SMALL[-1])[:, None], s["E_avg"], np.nan)  # N_DRAWS draws of N_NETS networks
    few = np.where((s["P"] >= P_FEW)[:, None], s["E_avg7"], np.nan)[:, :N_DRAWS_BIG]  # N_DRAWS_BIG draws of N_NETS_BIG
    title = (setting(key, target) + "\nNN: test loss of the average of a draw's networks' predictions, each network at "
             "its stop;\nmean over the draws of training and test events; bands: $\\pm$ SEM over the draws")
    out = []
    for name, with_same in (("learning_curve_same_events", True), ("learning_curve", False)):
        fig, ax = style.figure(aspect=0.8)
        keep = (Pa >= 1) & (Pa <= SIZES[-1])
        handles, labels = [banded_line(ax, Pa[keep], La[keep], SEMa[keep], BLUE, lw=1.0)], ["KRR, all its draws"]
        for E, color, same_color, nets, which in ((many, ORANGE, "k", N_NETS, ""),
                                                  (few, VIOLET, "0.5", N_NETS_BIG, f" (draws 0 to {N_DRAWS_BIG - 1})")):
            nn, nn_sem, n = mean_sem(E.T)
            has = n > 0
            if not has.any() or (E is few and not has[s["P"] > SIZES_SMALL[-1]].any()):
                continue  # nothing to draw; or no network above 10^4 yet: the second line would repeat a part of the first
            if with_same:  # KRR on the draws whose networks are done, per size
                same, same_sem, _ = mean_sem(np.where(np.isnan(E), np.nan, Lk[:, :E.shape[1]]).T)
                handles.append(banded_line(ax, P[has], same[has], same_sem[has], same_color, marker="o", ms=2.5, lw=0.9))
                labels.append(f"KRR on the same {draws_text(n)} draws")
            handles.append(banded_line(ax, P[has], nn[has], nn_sem[has], color, marker="o", ms=3.5))
            labels.append(f"NN: {draws_text(n)} draws{which}, {nets} networks each")
        ax.set(xscale="log", yscale="log", xlabel="training events $P$", ylabel=f"test loss $L(P)$ ({target}$^2$)")
        ax.legend(handles, labels, loc="lower left", fontsize=7, **style.LEGEND)
        fig.suptitle(title, fontsize=7.5)
        out += style.save_in(fig, plot_folder(key, target), name)
    return out


def training(key, target, P, krr_draws):
    """The figure training/P<P>: every finished network's training and test MSE against the step, and where it is
    taken. krr_draws: (N_DRAWS,), KRR's test loss at P on each draw, drawn dashed; None for no such lines. Returns
    the paths written, or None when no network of the size is finished."""
    colors = plt.cm.tab10(np.arange(N_DRAWS))
    fig, (left, right) = style.figure(width=2 * style.WIDTH, aspect=0.36, ncols=2)
    count, last, n, fast = dict.fromkeys(MARK, 0), 0, 0, 0
    for d in range(N_DRAWS):
        before = n
        for e in range(N_NETS):
            f = network_file(key, target, P, d, e)
            if not f.exists():
                continue
            with np.load(f) as z:
                if not int(z["done"]):
                    continue
                L, t, test, i = z["loss"], z["steps"], z["test_net"], int(np.flatnonzero(z["steps"] == z["stop_step"])[0])
                why, fast = str(z["stop_reason"]), int(z["fast"])
            n, last = n + 1, max(last, len(L) - 1)
            count[why] += 1
            thin = np.unique(np.round(np.logspace(2, np.log10(len(L) - 1), 800)).astype(int))  # thinned for drawing
            left.plot(thin, L[thin], color=colors[d], lw=0.5, alpha=0.8)
            keep = t >= 100
            right.plot(t[keep], test[keep], color=colors[d], lw=0.6, alpha=0.8)
            left.plot(t[i], L[t[i]], MARK[why], color=colors[d], mec="k", mew=0.6, ms=4.5, zorder=6)
            right.plot(t[i], test[i], MARK[why], color=colors[d], mec="k", mew=0.6, ms=4.5, zorder=6)
        if krr_draws is not None and n > before:  # the draws with a finished network
            right.axhline(krr_draws[d], color=colors[d], lw=0.6, ls=(0, (4, 3)), zorder=1)
    if n == 0:
        plt.close(fig)
        return None
    for ax in (left, right):
        ax.set(xscale="log", yscale="log", xlim=(100, max(1.5e4, 1.4 * last)), xlabel="training step $t$")
        ax.axvline(1e4, color="0.5", lw=0.7, ls=":")
    if krr_draws is not None:
        right.text(0.02, 0.03, "dashed: KRR on the draw's own events (one colour per draw)", transform=right.transAxes,
                   fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=7)
    left.set_ylabel(f"training MSE ({target}$^2$)")
    right.set_ylabel(f"test MSE ({target}$^2$)")
    handles = [Line2D([], [], color="0.6", marker=MARK[w], mec="k", mew=0.6, ls="", ms=5) for w in MARK if count[w]]
    left.legend(handles, [f"{count[w]} {MARK_TEXT[w]}" for w in MARK if count[w]], loc="lower left", fontsize=7)
    fig.suptitle(setting(key, target) + f"\n$P = {P}$ training events; {n} networks, one colour per draw of training "
                 f"events ({'fast products' if fast else '64-bit'})", fontsize=8)
    return style.save_in(fig, plot_folder(key, target) / "training", f"P{P}")


def krr_same_draws(key, target):
    """KRR's test loss on the networks' own draws: (P_array, L), L (N_DRAWS, len(P_array)) the losses of the draws
    0 ... N_DRAWS - 1 of the KRR set with P_KRR training events; None if that file is not there."""
    f = keys.krr_file(key, target, P_KRR)
    if not f.exists():
        return None
    with np.load(f) as K:
        return K["P_array"], K["L_" + target][:N_DRAWS]


def banded_line(ax, x, mean, sem, color, **line):
    """Draws a line with its +- SEM band; returns the legend handle (style.banded). The band runs only across
    neighbouring points that both have an SEM (a point of one draw has none); a point with an SEM between two points
    without one gets a vertical bar of the band's colour instead."""
    (ln,) = ax.plot(x, mean, color=color, **line)
    ok = ~np.isnan(sem)
    band = ax.fill_between(x, mean - sem, mean + sem, where=ok, color=color, alpha=style.BAND_ALPHA, lw=0)
    alone = ok & ~np.append(ok[1:], False) & ~np.insert(ok[:-1], 0, False)
    ax.vlines(x[alone], (mean - sem)[alone], (mean + sem)[alone], color=color, alpha=2 * style.BAND_ALPHA, lw=3)
    return style.banded(ln, band)


def mean_sem(rows):
    """rows (n, m) with nan for missing -> (mean, SEM, count) over the rows that are there, per column; the SEM is
    the sample standard deviation (1/(n - 1)) over sqrt(n), nan for n < 2."""
    n = (~np.isnan(rows)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a column with no entry: nan
        mean = np.nanmean(rows, axis=0)
        sem = np.where(n > 1, np.nanstd(rows, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)), np.nan)
    return mean, sem, n


def draws_text(n):
    """n: the draws per size (0 where none) -> "3", or "1 to 3" when the sizes differ."""
    n = n[n > 0]
    return f"{n.max()}" if n.min() == n.max() else f"{n.min()} to {n.max()}"


def setting(key, target):
    """The title's first lines: the events, the features, the target, the networks."""
    energy = f"{key['ecm'] / 1000:g} TeV" if key["ecm"] >= 1000 else f"{key['ecm']:g} GeV"
    return (f"{PROCESS.get(key['process'], key['process'])} at {energy}, $M = {key['M']}$; "
            f"{features_text(key['features'])}; target: {target}\n"
            f"networks: {key['depth']} hidden layers of {WIDTH} units, "
            f"$\\alpha = {ALPHA_0:g}\\sqrt{{n_0/2}}\\,\\mathrm{{sd}}$(target), learning rate ${S:g}\\,P/\\mu_{{\\max}}$")


def features_text(features):
    """"efpV3D20" -> "EFPs ($V \\leq 3$, $D \\leq 20$)"; "Q2048" -> "Q-vectors (2048 quantiles)"; else the name."""
    if features.startswith("efpV") and "D" in features:
        V, D = features[4:].split("D")
        return f"EFPs ($V \\leq {V}$, $D \\leq {D}$)"
    if features.startswith("Q") and features[1:].isdigit():
        return f"Q-vectors ({features[1:]} quantiles)"
    return features


def plot_folder(key, target):
    """The folder of a target's figures: plots/NN/<event name>/M<M>_<features>_<network>/<target>, a Path."""
    return style.PLOTS / "NN" / keys.event_name(key) / f"M{key['M']}_{key['features']}_{network_name(key)}" / target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    keys.key_from_args(parser)
    parser.add_argument("--targets", nargs="+", default=LABELLED, choices=LABELLED)
    parser.add_argument("--training", action="store_true", help="draw the training figures too, one per size")
    args = parser.parse_args()
    key = keys.key_of(args)
    for target in args.targets:
        if (nn_folder(key) / target / "summary.npz").exists():
            print(key["features"], target, len(save_all(key, target, args.training)), "files in", plot_folder(key, target))
        else:
            print(f"{target}: no summary.npz (python nn_pipeline.py --steps summary)")
