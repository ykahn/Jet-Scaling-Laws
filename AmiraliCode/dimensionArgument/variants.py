"""Two variants of the reconstructions, for a look (not on the slides), from the distances D of the event sets (event_sets.selected; EVENT_GROUP=gauss: the Gaussians), stored or recomputed from the rows:
the local sphere count without the event itself (n_A counts only the other events), and the tent rule without the
factor 1 + b omega^2 (b = 0). python variants.py <N> <ROOT> writes ROOT/<folder>/variants_N<N>_s<S>.npz
(t, N_sp: the local count without A; lam, k: the tent rule with b = 0).
"""

import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from GaussianAndCov.gaussian import gaussian_rows  # noqa: E402
from dimensionArgument import fast, reconstruct  # noqa: E402
from dimensionArgument.event_sets import ZQQ, selected  # noqa: E402
from dimensionArgument.reconstruct_gauss import GAUSSIANS  # noqa: E402
from keys import sample_slices  # noqa: E402
from dimensionArgument.reconstruct import T_MIN_EVENTS, T_POINTS  # noqa: E402
from dimensionArgument.reconstruct_tent import LAM_MIN_NEIGHBOUR, LAM_POINTS  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402


def k_local_without_self(D, ts):
    """N_sp(t) of the local sphere count when n_A(omega) counts only the other events: the ball around A stops at the
    first other event j (j = 0 the nearest) where omega n_A = r[A, j] (j + 1) / n reaches t, and holds j + 1 events;
    N_sp = the sum over A of 1 / (j + 1). As fast.d_local, with A itself left out of the sorted row."""
    n, ts = len(D), np.asarray(ts)
    count = np.empty((len(ts), n), np.int64)

    def search(rows):
        weight = np.sort(D[rows], axis=1)[:, 1:] * (np.arange(1, n) / n)
        for A, weight_A in enumerate(weight, start=rows.start):
            count[:, A] = np.minimum(np.searchsorted(weight_A, ts), n - 2) + 1  # the first index with weight >= t, then + 1 events

    fast.in_parallel(search, fast.blocks(n))
    return np.array([(1 / count[i]).sum() for i in range(len(ts))])


def variants(D):
    """The two variants from the distances D: dict(t, N_sp, lam, k) (the module docstring)."""
    ts = np.geomspace(*fast.t_range(D, T_MIN_EVENTS), T_POINTS)
    lams = np.geomspace(*fast.lam_range(D, 0.0, LAM_MIN_NEIGHBOUR, np.float64), LAM_POINTS)
    return dict(t=ts, N_sp=k_local_without_self(D, ts), lam=lams, k=fast.k_tent(D, lams, 0.0, np.float64))


if __name__ == "__main__":
    N = int(sys.argv[1])
    reconstruct.ROOT = Path(sys.argv[2])
    keys = [{**ZQQ, "gauss": m} for m in GAUSSIANS] if os.environ.get("EVENT_GROUP") == "gauss" else selected()
    for key in keys:
        out = reconstruct.folder(key) / f"variants_N{N}_s{S}.npz"
        if out.exists():
            continue
        stored = reconstruct.folder(key) / f"D_N{N}_s{S}.npy"
        if stored.exists():
            D = np.load(stored)
        else:  # the distances as reconstruct.py and reconstruct_gauss.py compute them, from the rows
            X = gaussian_rows(key, sample_slices(N, S)[0]) if key["gauss"] is not None else np.load(reconstruct.folder(key) / f"rows_N{N}_s{S}.npz")["X"]
            D = cdist(X, X) / np.sqrt(X.shape[1])
        v = variants(D)
        np.savez(out, **v)
        print(out.parent.name, N, "local without A: N_sp", v["N_sp"][0], v["N_sp"][-1], "tent b=0: k", v["k"][0], v["k"][-1], flush=True)
