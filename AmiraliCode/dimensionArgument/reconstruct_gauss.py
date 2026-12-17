"""The local sphere count and the tent rule for the Gaussians of ZQQ (event_sets.py; GaussianAndCov/gaussian.py): for
each m of GAUSSIANS, the rows of NTK sample S of size N of the key ZQQ with gauss = m are drawn (the rows whose
spectrum pipeline.save_spectra stored), and reconstruct.py's and reconstruct_tent.py's files are written to
ROOT/<the Gaussian's event name>/: reconstruction_N<N>_s<S>.npz and tent_N<N>_s<S>.npz. The distances
|x_A - x_B| / sqrt(n0) are not stored.

python reconstruct_gauss.py <N>
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument.dimensions import d_local  # noqa: E402
from dimensionArgument.event_sets import ZQQ  # noqa: E402
from dimensionArgument.reconstruct import T_MIN_EVENTS, T_POINTS, folder  # noqa: E402
from dimensionArgument.reconstruct_tent import LAM_POINTS, B, lam_range  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from dimensionArgument.tent import k_tent  # noqa: E402
from GaussianAndCov.gaussian import gaussian_rows  # noqa: E402
from keys import event_name, sample_slices  # noqa: E402

GAUSSIANS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 40, "full")  # the Gaussians with stored spectra: top m eigenvalues, or the whole covariance

if __name__ == "__main__":
    N = int(sys.argv[1])
    for m in GAUSSIANS:
        key = {**ZQQ, "gauss": m}
        if (folder(key) / f"tent_N{N}_s{S}.npz").exists():
            continue
        X = gaussian_rows(key, sample_slices(N, S)[0])
        D = cdist(X, X) / np.sqrt(X.shape[1])
        folder(key).mkdir(parents=True, exist_ok=True)

        nearest = np.partition(D, T_MIN_EVENTS - 1, axis=1)[:, T_MIN_EVENTS - 1]
        ts = np.geomspace(np.median(nearest) * T_MIN_EVENTS / N, D.max(axis=1).min(), T_POINTS)
        omega_bar, N_sp, d_eff = d_local(D, ts)
        np.savez(folder(key) / f"reconstruction_N{N}_s{S}.npz", t=ts, omega_bar=omega_bar, N_sp=N_sp, d_eff=d_eff)

        lams = np.geomspace(*lam_range(D), LAM_POINTS)
        np.savez(folder(key) / f"tent_N{N}_s{S}.npz", lam=lams, k=k_tent(D, lams, B))
        print(event_name(key), "N_sp", N_sp[0], N_sp[-1], flush=True)
