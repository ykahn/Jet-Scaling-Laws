from pathlib import Path

import numpy as np

from KRR import P_MAX, RUNS


def load_krr(krr_dir, target, depth=4, P=P_MAX, device="gpu"):
    """The learning curves of one target from the RUNS (10) KRR runs saved in krr_dir by save_krr (KRR.py).

    Inputs:
    krr_dir: the folder save_krr wrote, data/krr/<feature type>/<set>/<labels' target>/.
        Elaboration: e.g. data/krr/efpV3D20/Zqq_mZ_krr_M3/thrust.
    target: the loss to read, "thrust" (the fit to the labels) or "K-random" (random targets, no labels).
        Elaboration: every file holds both.
    depth: the number of hidden layers (the L<depth> in the file names).
    P: the number of training events of each run (the P<P> in the file names; save_krr uses P_MAX).
    device: which runs' files to read, "gpu" (written by krr_gpu) or "cpu" (by krr_cpu).
        Elaboration: the two agree up to rounding.

    Output:
    P_array: the training sizes P' at which the loss is read, the same in every run: a numpy array of n_P integers.
        Elaboration: checkpoints in KRR.py, 60 per decade from 1 to P: n_P = 241 at P = 1e5. The fit at P' uses the
        run's first P' training events.
    L: the loss, a numpy array of shape (RUNS, n_P); L[r, j] is run r's loss at P' = P_array[j].
        Elaboration: the loss, not the Cholesky factor: the mean over the run's test events of e^2, each event's
        squared error (test_errors in KRR.py).
    SEM_L: a numpy array of shape (RUNS, n_P); SEM_L[r, j] is the SEM of L[r, j] over run r's test events.
        Elaboration: SEM = sigma / sqrt(n), the standard error of the mean, with sigma the standard deviation of e^2
        over the run's n test events; the scatter between runs is not in it.
    """
    L, SEM_L = [], []
    for r in range(RUNS):
        # an .npz is read one array at a time, on access, so the per-event e^2 arrays (77 MB each) stay on disk
        with np.load(Path(krr_dir) / f"L{depth}_P{P}_r{r}_{device}.npz") as f:
            if r == 0:
                P_array = f["P_array"]
            # run 0 sets P_array; the others must match it
            assert np.array_equal(f["P_array"], P_array), f"run {r} has other checkpoints than run 0"
            L.append(f["L_" + target])
            SEM_L.append(f["SEM_L_" + target])
    return P_array, np.stack(L), np.stack(SEM_L)
