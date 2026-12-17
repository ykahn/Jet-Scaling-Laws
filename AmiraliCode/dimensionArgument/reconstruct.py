"""The distance matrices of the two event sets (event_sets.py) and the spectrum d_local reconstructs from them, for
one NTK sample of N events and for its half of N/2 (the rows of save_rows.py), in ROOT/<event name>/:
    D_N<n>_s<S>.npy              D[A, B] = |x_A - x_B| / sqrt(n0), float32, (n, n), n = N and N/2
    reconstruction_N<n>_s<S>.npz t, omega_bar, N_sp, d_eff of dimensions.d_local on T_POINTS weights t, geometric
                                 from the typical weight of a ball that holds T_MIN_EVENTS events (the median over
                                 the events) to the largest t d_local takes (the smallest, over the events, of the
                                 distance to the farthest event).
The reconstructed spectrum is lambda = t (up to one constant factor) at the mode k = N_sp.

python reconstruct.py <N> [ROOT]: ROOT is data/dimensionArgument unless given (on a cluster, save_rows.py's <out>).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument.dimensions import d_local  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from keys import DATA, event_name, normalize_rows  # noqa: E402

T_POINTS, T_MIN_EVENTS = 200, 3
ROOT = DATA / "dimensionArgument"


def folder(key):
    """Where the key's files of the dimension argument are: ROOT/<event name>, with _M<M> added for a Zqq key with a
    fixed M other than EVENT_SETS' 3 (its event name does not hold M, so the M = 3, 4, 5, 6 sets would share a folder),
    and _<features> for features other than EVENT_SETS' efpV3D20."""
    more_partons = key["process"] == "Zqq" and key["M"] not in (3, "shower")
    other_features = key["features"] != "efpV3D20"  # EVENT_SETS' features have no suffix
    normalized = key["normalize"] != "none"
    return ROOT / (event_name(key) + (f"_M{key['M']}" if more_partons else "") + (f"_{key['features']}" if other_features else "")
                   + (f"_norm{key['normalize']}" if normalized else ""))


if __name__ == "__main__":
    N = int(sys.argv[1])
    if len(sys.argv) > 2:
        ROOT = Path(sys.argv[2])
    for key in selected():
        rows = np.load(folder(key) / f"rows_N{N}_s{S}.npz")
        for X in (rows["X"], rows["X_half"]):
            n = len(X)
            if (folder(key) / f"reconstruction_N{n}_s{S}.npz").exists():  # done by an earlier run
                continue
            if key["normalize"] == "none":
                D = (cdist(X, X) / np.sqrt(X.shape[1])).astype(np.float32)
            else:  # the kernel sees the rows scaled to one norm: the chord between the unit vectors x / |x|
                X = normalize_rows(X, "1")
                D = cdist(X, X).astype(np.float32)
            np.save(folder(key) / f"D_N{n}_s{S}.npy", D)
            nearest = np.partition(D, T_MIN_EVENTS - 1, axis=1)[:, T_MIN_EVENTS - 1]  # the radius of the ball with T_MIN_EVENTS events
            ts = np.geomspace(np.median(nearest) * T_MIN_EVENTS / n, D.max(axis=1).min(), T_POINTS)
            omega_bar, N_sp, d_eff = d_local(D, ts)
            np.savez(folder(key) / f"reconstruction_N{n}_s{S}.npz", t=ts, omega_bar=omega_bar, N_sp=N_sp, d_eff=d_eff)
            print(event_name(key), n, "t", ts[0], ts[-1], "N_sp", N_sp[0], N_sp[-1], flush=True)
