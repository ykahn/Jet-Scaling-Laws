"""reconstruct.py, reconstruct_tent.py and reconstruct_tent.py with sij in one run, with fast.py's functions: for the
two event sets (event_sets.py), one NTK sample of N events and its half of N/2, from the rows (save_rows.py) and the
momenta (save_momenta.py) in IN/<event name>/, writes to OUT/<event name>/ the files of those scripts, under their
names and with their contents, bit for bit:
    D_N<n>_s<S>.npy, reconstruction_N<n>_s<S>.npz, tent_N<n>_s<S>.npz, tent_sij_N<n>_s<S>.npz      (n = N and N/2)
A file that is already in OUT is not made again (so a run cut by its time limit can be started again).

python fast_run.py <N> <IN> [OUT]: OUT is IN unless given. It uses every core the process may use.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument import fast  # noqa: E402
from dimensionArgument.event_sets import EVENT_SETS  # noqa: E402
from dimensionArgument.reconstruct import T_MIN_EVENTS, T_POINTS  # noqa: E402
from dimensionArgument.reconstruct_tent import B, LAM_MIN_NEIGHBOUR, LAM_POINTS  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from keys import event_name  # noqa: E402


def say(*words):
    """Print a line with the time since the start."""
    print(f"[{time.time() - START:6.0f} s]", *words, flush=True)


if __name__ == "__main__":
    START = time.time()
    N, IN = int(sys.argv[1]), Path(sys.argv[2])
    OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else IN
    say("threads", fast.THREADS)
    for key in EVENT_SETS:
        rows = np.load(IN / event_name(key) / f"rows_N{N}_s{S}.npz")
        momenta = np.load(IN / event_name(key) / f"momenta_N{N}_s{S}.npz")
        out = OUT / event_name(key)
        out.mkdir(parents=True, exist_ok=True)
        for X, P in ((rows["X"], momenta["P"]), (rows["X_half"], momenta["P_half"])):
            n = len(X)
            file = {name: out / f"{name}_N{n}_s{S}.np{'y' if name == 'D' else 'z'}"
                    for name in ("D", "reconstruction", "tent", "tent_sij")}
            if not (file["D"].exists() and file["reconstruction"].exists() and file["tent"].exists()):
                D = fast.distances(X)
                say(event_name(key), n, "distances")
                if not file["D"].exists():
                    np.save(file["D"], D)
                    say(event_name(key), n, "distances saved")
                if not file["reconstruction"].exists():
                    ts = np.geomspace(*fast.t_range(D, T_MIN_EVENTS), T_POINTS)
                    omega_bar, N_sp, d_eff = fast.d_local(D, ts)
                    np.savez(file["reconstruction"], t=ts, omega_bar=omega_bar, N_sp=N_sp, d_eff=d_eff)
                    say(event_name(key), n, "d_local: t", ts[0], ts[-1], "N_sp", N_sp[0], N_sp[-1])
                if not file["tent"].exists():
                    lams = np.geomspace(*fast.lam_range(D, B, LAM_MIN_NEIGHBOUR, np.float64), LAM_POINTS)
                    k = fast.k_tent(D, lams, B, np.float64)
                    np.savez(file["tent"], lam=lams, k=k)
                    say(event_name(key), n, "tent: lam", lams[0], lams[-1], "k", k[0], k[-1])
                del D
            if not file["tent_sij"].exists():
                D = fast.sij_distances(P)
                lams = np.geomspace(*fast.lam_range(D, B, LAM_MIN_NEIGHBOUR), LAM_POINTS)
                k = fast.k_tent(D, lams, B)
                np.savez(file["tent_sij"], lam=lams, k=k)
                say(event_name(key), n, "tent sij: lam", lams[0], lams[-1], "k", k[0], k[-1])
                del D
