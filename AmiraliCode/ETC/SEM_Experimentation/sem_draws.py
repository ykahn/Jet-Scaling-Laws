"""UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at (by Amir); this code has not been
reviewed. Author: Claude (Anthropic), for Amir.

SEM experimentation: independent KRR draws, for the plot of the max over P' of SEM_n(P') / Lbar_n(P') against the
number of draws n (sem_plots.py, plot 4). Amir (2026-12-10): "Do n training draws each with its own test (diff
draws). These lead to an SME for a given P since each P has n results. And then we plot that vs n"; the max over P'
("Yes the max"); "Go to the max draw that is possible for each of these in less than an hour [...] So dynamic n max
per test size". Terms (P', e^2, loss, SEM): sem_experiments.py's docstring.

A draw is one KRR run, as in production (krr_gpu, P_MAX = 1e5), on new events: its own P_MAX training events and its
own N_T test events, none shared with another draw. Its output: the loss L(P') at the 241 checkpoints P', for both
targets. One job per N_T (sem_draws.sbatch) does draws one after the other until its time budget is spent, so the
number of draws n_max depends on N_T.

The new events: seed files of 1e5 Zqq events (seeds 1001 on, sem_draws_events.sbatch), whose features and thrust
labels (sem_draws_features.sbatch) are saved per group of 12 seeds: group g = seeds 1001 + 12 g, ..., 1012 + 12 g,
about 1.19e6 events with the M = 3 snapshot. Draws are cut from a group's rows in order: draw k of a group takes
rows k (P_MAX + N_T), ... (P_MAX training rows, then N_T test rows); the rows left at the end of a group are unused.
They are standardized as the production runs are (KRRrun_inputFeatures, KRRrun_targets): each feature shifted and
scaled by its mean and standard deviation over the first N_STD = 1e6 rows of the spectra's Zqq_mZ_M3.npy, and the
thrust labels shifted by their mean over those rows. All of it goes in DRAWS (about 260 GB for 40 groups: on
Rorqual, a folder in /scratch).
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # NTK/, where KRR_gpu.py and NTK_spectrum.py are
from KRR import P_MAX
from NTK_spectrum import N_STD, standardizer

DATA = Path(__file__).resolve().parents[2] / "data"  # AmiraliCode/data
DRAWS = DATA / "sem_draws"  # the draws' events, features and labels
STD_FEATURES = DATA / "features/efpV3D20/Zqq_mZ_M3.npy"  # the spectra's files, whose first N_STD rows standardize
STD_TARGETS = DATA / "targets/thrust/Zqq_mZ_M3.npy"
OUT = DATA / "krr/efpV3D20/Zqq_mZ_krr_M3/thrust/SEM_experimentation"  # as in sem_experiments.py


def group_draws(g, n_test, mean, sd, y_mean):
    """The draws of group g, one after the other (a generator).

    Inputs: g: the group's number; n_test: N_T, the number of test events per draw; mean, sd: each feature's mean and
    standard deviation over the standardization rows; y_mean: the thrust labels' mean over those rows.
    Output: for each draw of the group, (X_train, y_train, X_test, y_test), as KRRrun_inputFeatures and
    KRRrun_targets give them for a production run: P_MAX training and n_test test events (standardized, one event
    per row) and their labels minus y_mean.
    """
    F = np.load(DRAWS / f"features/efpV3D20/g{g}_M3.npy", mmap_mode="r")  # read from disk only the rows used
    y = np.load(DRAWS / f"targets/thrust/g{g}_M3.npy", mmap_mode="r")
    assert len(F) == len(y), f"group {g}: features and labels of different lengths"
    size = P_MAX + n_test
    for k in range(len(F) // size):
        train, test = slice(k * size, k * size + P_MAX), slice(k * size + P_MAX, (k + 1) * size)
        yield (F[train] - mean) / sd, y[train] - y_mean, (F[test] - mean) / sd, y[test] - y_mean


def read_ahead(items):
    """The items of an iterator, each taken from it while the caller works on the one before (a generator).

    Inputs: items: an iterator; here, the pairs (g, draw), with draw from group_draws(g, ...).
    Output: the same items, in the same order.
    Method: a second thread takes the next item while the caller works on the current one.
    Elaboration: here it reads and standardizes the next draw's events (numpy, on the CPU) while krr_gpu works on the
    current draw on the GPU; numpy releases Python's global interpreter lock during its array work, so the two threads
    run at the same time. When the caller stops early, the item being taken is finished first (one more draw read).
    """
    end = object()  # what next returns once items is used up (no item can be this object)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, items, end)
        while (item := future.result()) is not end:
            future = pool.submit(next, items, end)  # the next item, taken while the caller works on this one
            yield item


def draws(n_test, groups, budget):
    """Draws of N_T = n_test test events each, from the given groups in turn, until the time budget is spent.

    Inputs: n_test: N_T; groups: the groups' numbers, in the order used; budget: seconds. A new draw starts only if
    the time so far plus 1.2 times the longest draw so far stays within the budget.
    Output: nothing returned. After each draw, OUT/draws_NT<n_test>.npz is written again with all draws so far:
    P_array (the 241 checkpoints P'), L_thrust and L_K-random (shape (n, 241): L_<target>[k, j] is draw k's loss at
    P' = P_array[j]), and seconds (each draw's time: krr_gpu's, without reading the events).
    Method: krr_gpu on each draw in turn; the next draw's events are read and standardized on the CPU meanwhile
    (read_ahead), so the GPU waits for them only when reading takes longer than krr_gpu.
    """
    from KRR_gpu import krr_gpu  # imported here: it needs cupy, which only the GPU job has

    t0 = time.perf_counter()
    mean, sd = standardizer(np.load(STD_FEATURES, mmap_mode="r")[:N_STD])
    y_mean = np.load(STD_TARGETS, mmap_mode="r")[:N_STD].mean()
    L = {"thrust": [], "K-random": []}
    seconds = []
    # all the groups' draws in turn, each with its group's number; read_ahead reads the next draw while krr_gpu
    # works on the current one
    all_draws = ((g, draw) for g in groups for draw in group_draws(g, n_test, mean, sd, y_mean))
    for g, (X_train, y_train, X_test, y_test) in read_ahead(all_draws):
        if seconds and time.perf_counter() - t0 + 1.2 * max(seconds) > budget:
            return
        t = time.perf_counter()
        res = krr_gpu(X_train, y_train, X_test, y_test)
        for target in L:
            L[target].append(res["L_" + target])
        seconds.append(time.perf_counter() - t)
        np.savez(OUT / f"draws_NT{n_test}.npz", P_array=res["P_array"], seconds=np.array(seconds),
                 **{"L_" + t: np.array(v) for t, v in L.items()})
        print(f"draw {len(seconds)} (group {g}): {seconds[-1]:.0f} s", flush=True)
    print("out of events: add groups", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, required=True)
    parser.add_argument("--groups", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=float, default=53 * 60, help="seconds")
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    draws(a.n_test, a.groups, a.budget)
