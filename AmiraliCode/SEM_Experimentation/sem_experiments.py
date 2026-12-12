"""UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at (by Amir); this code has not been
reviewed. Author: Claude (Anthropic), for Amir.

SEM experimentation, the GPU part: three sets of extra KRR runs on one H100, for the plots of sem_plots.py (how
large the error bars of the KRR loss are, and which noise they come from). Run it with sem_experiments.sbatch.

Terms. P': the number of training events a fit uses (the first P' of a training set). e^2: a test event's squared
error (test_errors in KRR.py). The loss L(P'): the mean of e^2 over the test events. Two targets: "thrust" (the fit
to the thrust labels) and "K-random" (the squared error averaged over random targets with covariance K; no labels).
SEM: the standard error of a mean, std / sqrt(n). Checkpoints: the P' where the loss is read, 241 of them (60 per
decade, krr_gpu's P_array) or 48 coarse ones (10 per decade, P_array_coarse). P_MAX = 1e5 and N_TEST = 2e5 are
KRR.py's constants: the training and test events of each of the RUNS = 10 production runs (KRR_gpu.sbatch).

Each experiment saves one .npz file in OUT and is skipped when its file exists:

1. same_test.npz: the 10 runs' training sets (P_MAX = 1e5 events each), all tested on the same test set, run 0's
   (N_TEST = 2e5 events). For the SEM over runs when only the training set changes.
2. many_test_events.npz: one training set (run 0's) tested on 1e6 test events (the test sets of runs 0-4); each test
   event's e^2 at the 48 coarse checkpoints. For the SEM over the test set against the number of test events (the
   plot uses P' = 1e5 only).
3. many_training_sets.npz: 1000 training sets of 100 events (run 0's training rows, in blocks of 100), each tested
   on run 0's test set; the loss at P' = 100. For the SEM over training sets against their number.
"""

import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # NTK/, where KRR.py and KRR_gpu.py are
from KRR import RUNS, KRRrun_inputFeatures, KRRrun_targets
from KRR_gpu import cholesky_train_gpu, krr_gpu, test_errors_gpu, train_labels_gpu

DATA = Path(__file__).resolve().parents[2] / "data"  # AmiraliCode/data
FEATURES = (DATA / "features/efpV3D20/Zqq_mZ_krr_M3.npy", DATA / "features/efpV3D20/Zqq_mZ_M3.npy")
TARGETS = (DATA / "targets/thrust/Zqq_mZ_krr_M3.npy", DATA / "targets/thrust/Zqq_mZ_M3.npy")
# a subfolder of the production runs' folder (the 10 runs of KRR_gpu.sbatch, saved by save_krr as
# data/krr/efpV3D20/Zqq_mZ_krr_M3/thrust/L4_P100000_r<r>_gpu.npz); sem_draws.py writes here too, and sem_plots.py reads here
OUT = DATA / "krr/efpV3D20/Zqq_mZ_krr_M3/thrust/SEM_experimentation"


def run_events(r):
    """KRR run r's events and labels, as save_krr gives them to krr_gpu.

    Inputs: r: the run, 0, ..., RUNS - 1.
    Output: (X_train, y_train, X_test, y_test): its P_MAX training events and N_TEST test events (numpy arrays, one
    event per row; each feature shifted and scaled by its mean and standard deviation over the first N_STD = 1e6
    rows of Zqq_mZ_M3.npy, as in KRRrun_inputFeatures) and their labels (thrust minus its mean over those rows of
    the spectra's target file, as in KRRrun_targets).
    """
    X_train, X_test = KRRrun_inputFeatures(*FEATURES, r)
    y_train, y_test = KRRrun_targets(*TARGETS, r)
    return X_train, y_train, X_test, y_test


def same_test():
    """Experiment 1: each run's training set, tested on run 0's test set.

    Inputs: none (the data files above).
    Output: a dict: P_array (the 241 checkpoints P') and, for each target ("thrust", "K-random"), L_<target> and
    SEM_L_<target>, shape (RUNS, 241): krr_gpu's loss and its SEM over the test events, one row per training set.
    """
    _, _, X_test, y_test = run_events(0)
    out = {}
    for r in range(RUNS):
        X_train, y_train, _, _ = run_events(r)
        res = krr_gpu(X_train, y_train, X_test, y_test)
        for key in ("L_thrust", "SEM_L_thrust", "L_K-random", "SEM_L_K-random"):
            out.setdefault(key, []).append(res[key])
        out["P_array"] = res["P_array"]
        print(f"same_test: run {r} done, L(1e5) thrust {res['L_thrust'][-1]:.4e}", flush=True)
    return {k: np.array(v) for k, v in out.items()}


def many_test_events(n_runs=5):
    """Experiment 2: run 0's training set, tested on the test sets of runs 0, ..., n_runs - 1 (run 0's first).

    Inputs: n_runs: how many runs' test sets are used (5: 1e6 test events).
    Output: a dict: P (the 48 coarse checkpoints P', krr_gpu's P_array_coarse) and e2_<target> for each target,
    shape (48, n_runs * N_TEST): each test event's e^2 at each P'.
    """
    X_train, y_train, _, _ = run_events(0)
    tests = [run_events(r)[2:] for r in range(n_runs)]
    X_test = np.concatenate([t[0] for t in tests])
    y_test = np.concatenate([t[1] for t in tests])
    res = krr_gpu(X_train, y_train, X_test, y_test, skip_e2=False)  # each test event's e^2 is this experiment's output
    return {"P": res["P_array_coarse"], "e2_thrust": res["e2_thrust"], "e2_K-random": res["e2_K-random"]}


def many_training_sets(size=100):
    """Experiment 3: run 0's training rows cut into blocks of `size` events, each block a training set of its own,
    tested on run 0's test set.

    Inputs: size: the number of training events per set (100: 1000 sets).
    Output: a dict: L_<target> for each target, shape (P_MAX / size,): each set's loss at P' = size.
    """
    X, y, X_test, y_test = run_events(0)
    X_test = cp.asarray(X_test)  # the fixed test set, copied to the GPU once
    L = {"thrust": [], "K-random": []}  # each set's loss (not the Cholesky factor L_panels), one list per target
    for b in range(0, len(X), size):
        Xs, ys = cp.asarray(X[b : b + size]), y[b : b + size]
        L_panels, _ = cholesky_train_gpu(Xs)
        z = train_labels_gpu(L_panels, ys)
        # e^2 of every test event at P' = size (the whole set), for both targets; then their mean: the set's loss
        err2 = test_errors_gpu(L_panels, Xs, X_test, np.array([size]), tuple(L), z, y_test)
        for target in L:
            L[target].append(float(err2[target][0].mean()))  # err2 is a cupy array: float() copies its mean to the CPU
    return {"L_" + t: np.array(v) for t, v in L.items()}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for experiment in (same_test, many_test_events, many_training_sets):
        path = OUT / f"{experiment.__name__}.npz"
        if path.exists():
            print(path, "exists, skipped")
            continue
        t = time.perf_counter()
        np.savez(path, **experiment())
        cp.get_default_memory_pool().free_all_blocks()  # free the GPU memory before the next experiment
        print(f"{path.name}: {time.perf_counter() - t:.0f} s", flush=True)
