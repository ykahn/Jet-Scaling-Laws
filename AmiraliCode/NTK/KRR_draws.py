"""Independent KRR draws, the default KRR runs, and the loss over them with its uncertainty.

Amir (2026-12-11): "as our default, lets do 2k draws for P=1e4 and 200 for P=1e5. and we do 10k test sizes. and so
P=1e4 draws effectively have 2k+200 draws. we define a given unc of Loss at a given P as its SEM over the draws. ofc
each draw has its own training set and test set."

A draw is one KRR run (krr_gpu, KRR_gpu.py) on events of its own: p_max training events and n_test test events,
shared with no other draw. It gives the loss L(P') at the checkpoints P' up to p_max (checkpoints, KRR.py), for both
targets, "thrust" and "K-random".

The events: files of 1e5 Zqq events, seeds 2001 on (KRR_draws_events.sbatch), whose features (efpV3D20, M = 3) and
thrust labels are saved per group of 12 seeds (KRR_draws_features.sbatch): group g = seeds 2001 + 12 g, ...,
2012 + 12 g, about 1.19e6 events. They are in DRAWS (on Rorqual, data/draws is a link to a folder in /scratch).
"""

import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from NTK_spectrum import N_STD, standardizer

DATA = Path(__file__).resolve().parent.parent / "data"  # AmiraliCode/data
DRAWS = DATA / "draws"  # the draws' events, features and labels
# the spectra's files: their first N_STD rows standardize the features and centre the labels, as for the production
# runs (KRRrun_inputFeatures, KRRrun_targets in KRR.py)
STD_FEATURES = DATA / "features/efpV3D20/Zqq_mZ_M3.npy"
STD_TARGETS = DATA / "targets/thrust/Zqq_mZ_M3.npy"
OUT = DATA / "krr/efpV3D20/Zqq_mZ_draws_M3/thrust"  # the draws' losses


def split_into_draws(g, p_max, n_test, mean, sd, y_mean):
    """The draws of group g, one after the other (a generator).

    Inputs:
    g: the group's number.
    p_max: the number of training events per draw.
    n_test: the number of test events per draw.
    mean: each feature's mean over the standardization rows (the first N_STD rows of STD_FEATURES).
    sd: each feature's standard deviation over those rows.
    y_mean: the thrust labels' mean over the first N_STD rows of STD_TARGETS.

    Output: for each draw of the group, (X_train, y_train, X_test, y_test): p_max training and n_test test events,
    standardized, one event per row, and their labels minus y_mean.
        Elaboration: draw k takes the group's rows k (p_max + n_test), ...: p_max training rows, then n_test test
        rows. The rows left at the end of the group are unused.
    """
    F = np.load(DRAWS / f"features/efpV3D20/g{g}_M3.npy", mmap_mode="r")  # reads from disk only the rows used
    y = np.load(DRAWS / f"targets/thrust/g{g}_M3.npy", mmap_mode="r")
    assert len(F) == len(y), f"group {g}: features and labels of different lengths"
    size = p_max + n_test
    for k in range(len(F) // size):
        train, test = slice(k * size, k * size + p_max), slice(k * size + p_max, (k + 1) * size)
        yield (F[train] - mean) / sd, y[train] - y_mean, (F[test] - mean) / sd, y[test] - y_mean


def read_ahead(items):
    """The items of an iterator, each taken from it while the caller works on the one before (a generator).

    Inputs:
    items: an iterator; here, the first n_draws draws of the groups (save_krr_draws).

    Output: the same items, in the same order.

    Method: a second thread takes the next item while the caller works on the current one.
    Elaboration: here it reads and standardizes the next draw's events (numpy, on the CPU) while krr_gpu works on the
    current draw on the GPU; numpy releases Python's global interpreter lock during its array work, so the two threads
    run at the same time.
    """
    end = object()  # what next returns once items is used up (no item can be this object)
    # a pool of one worker thread: pool.submit(f, *args) starts f(*args) there and returns a "future", whose
    # .result() waits for f's return value
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, items, end)
        while (item := future.result()) is not end:  # item := ...: assigns and tests in one step
            future = pool.submit(next, items, end)  # the next item, taken while the caller works on this one
            yield item


def save_krr_draws(p_max, n_test, groups, n_draws, depth=4):
    """Do n_draws KRR draws, each of p_max training and n_test test events, and save their losses.

    Inputs:
    p_max: the number of training events per draw, the largest training size P'.
    n_test: the number of test events per draw.
    groups: the numbers of the event groups the draws are cut from, in the order used.
        Elaboration: a group gives (its rows) // (p_max + n_test) draws: about 59 for p_max = n_test = 1e4, 10 for
        p_max = 1e5 and n_test = 1e4. Two sets of draws must use different groups, so that no event is in two draws.
    n_draws: the number of draws.
    depth: the number of hidden layers of the network whose NTK is used.

    Output: nothing returned; the file OUT/L<depth>_P<p_max>_NT<n_test>_gpu.npz holds P_array (the checkpoints P'),
    L_thrust and L_K-random, seconds, groups, n_test and depth. If the file exists, nothing is done.
        Elaboration: L_<target> has shape (n_draws, len(P_array)): row k is draw k's loss at each P'. seconds is each
        draw's time in krr_gpu. The name holds neither the groups nor n_draws: a rerun with other ones is skipped.

    Method: krr_gpu on each draw in turn, while the next draw's events are read and standardized (read_ahead).
    """
    from KRR_gpu import krr_gpu  # imported here: it needs cupy, which only GPU jobs have

    out = OUT / f"L{depth}_P{p_max}_NT{n_test}_gpu.npz"
    if out.exists():
        print(out, "exists, skipped")
        return
    assert n_draws > 0 and len(set(groups)) == len(groups), "n_draws > 0, and no group twice (its events would repeat)"
    # enough events, checked before any GPU work (mmap_mode="r" reads only each file's header)
    available = sum(len(np.load(DRAWS / f"features/efpV3D20/g{g}_M3.npy", mmap_mode="r")) // (p_max + n_test)
                    for g in groups)
    assert available >= n_draws, f"groups {groups} hold only {available} draws: add groups"
    mean, sd = standardizer(np.load(STD_FEATURES, mmap_mode="r")[:N_STD])
    y_mean = np.load(STD_TARGETS, mmap_mode="r")[:N_STD].mean()
    L = {"thrust": [], "K-random": []}  # each draw's loss (not the Cholesky factor), one list per target
    seconds = []
    # the first n_draws draws of the groups, in order (islice(it, n): the first n items of it, and no more)
    draws = islice((d for g in groups for d in split_into_draws(g, p_max, n_test, mean, sd, y_mean)), n_draws)
    for X_train, y_train, X_test, y_test in read_ahead(draws):
        t = time.perf_counter()
        res = krr_gpu(X_train, y_train, X_test, y_test, depth)
        seconds.append(time.perf_counter() - t)
        for target in L:
            L[target].append(res["L_" + target])
    OUT.mkdir(parents=True, exist_ok=True)
    # the losses are saved as L_thrust and L_K-random
    np.savez(out, P_array=res["P_array"], seconds=np.array(seconds), groups=np.array(groups), n_test=n_test,
             depth=depth, **{"L_" + t: np.array(v) for t, v in L.items()})
    print(out, f"{n_draws} draws, {sum(seconds) / 60:.1f} min in krr_gpu")


def KRR_final_loss_fn(paths, target):
    """The loss L(P') at each checkpoint P' and its SEM over the draws, pooling sets of draws of different p_max.
    Elaboration: a set of draws of p_max training events gives the loss at every P' <= p_max. At each P', the draws of
    every set that reaches P' are pooled: with Amir's default sets (p_max = 1e4 and 1e5), 2200 draws at P' <= 1e4
    and 200 above.

    Inputs:
    paths: the files of the sets of draws, written by save_krr_draws.
        Elaboration: they must share n_test and depth, and use different event groups (checked here).
    target: "thrust" or "K-random".

    Output:
    P_array: the checkpoints P' of the set with the largest p_max.
    L: the mean of the draws' losses at each P'.
    SEM: L's standard error, the sample standard deviation of the draws' losses (dividing by n - 1) over sqrt(n).
    n: the number of draws at each P'.

    Method: one table of all the draws' losses, with a row per draw and a column per P'; a set's draws are blank (NaN)
    at the P' above their p_max. Then the mean, the standard deviation and the count of each column, blanks left out.
    Elaboration: the checkpoints of a smaller p_max are the first ones of a larger p_max's (checkpoints, KRR.py), so a
    set's columns are the first ones of the table; checked here.
    """
    sets = sorted((np.load(p) for p in paths), key=lambda d: len(d["P_array"]))  # the set with the largest p_max last
    P_array = sets[-1]["P_array"]
    groups = np.concatenate([d["groups"] for d in sets])
    assert len(set(groups)) == len(groups), "two sets use the same event group"
    assert len({(int(d["n_test"]), int(d["depth"])) for d in sets}) == 1, "the sets differ in n_test or depth"
    rows = []
    for d in sets:
        L_set = d["L_" + target]  # shape (the set's draws, its checkpoints)
        m = L_set.shape[1]
        assert np.array_equal(d["P_array"], P_array[:m]), "a set's checkpoints are not the first ones of the largest"
        assert np.isfinite(L_set).all(), "a loss that is not a number"  # NaN marks only the padding below
        padded = np.full((len(L_set), len(P_array)), np.nan)  # NaN at the P' above this set's p_max
        padded[:, :m] = L_set
        rows.append(padded)
    table = np.concatenate(rows)
    n = (~np.isnan(table)).sum(axis=0)  # the draws at each P': the column's entries that are not NaN
    # np.nanmean, np.nanstd: the mean and the standard deviation, leaving out NaN
    return P_array, np.nanmean(table, axis=0), np.nanstd(table, axis=0, ddof=1) / np.sqrt(n), n


if __name__ == "__main__":
    # Command line: one save_krr_draws (used by KRR_draws.sbatch)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--p-max", type=int, required=True)
    parser.add_argument("--n-test", type=int, required=True)
    parser.add_argument("--groups", type=int, nargs="+", required=True)
    parser.add_argument("--n-draws", type=int, required=True)
    parser.add_argument("--depth", type=int, default=4)
    a = parser.parse_args()
    save_krr_draws(a.p_max, a.n_test, a.groups, a.n_draws, a.depth)
