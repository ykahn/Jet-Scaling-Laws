"""The mean radius of the tent rule's balls, for the geometrical dimension d = -d ln N_sp / d ln omega_bar of the tent
rule: for each event set (event_sets.py) and each n given, from the stored distances ROOT/<event name>/D_N<n>_s<S>.npy
and the weights lam of tent_N<n>_s<S>.npz, writes tent_radius_N<n>_s<S>.npz with lam and omega_bar
(tent.omega_bar_tent(D as float64, lam, B)). A file that exists is not made again.

python tent_radius.py <ROOT> <n> [<n> ...]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument import fast  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402
from dimensionArgument.reconstruct_tent import B  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from keys import event_name  # noqa: E402


def omega_bar_tent(D, ts, b=1.0):
    """tent.omega_bar_tent(D.astype(float64), ts, b), in row blocks in parallel and with one search per row for all
    the t (fast.py's way; the row's weights are sorted first, as in fast.k_tent, so the count is the reference's)."""
    n, ts = len(D), np.asarray(ts)
    j = np.arange(n - 1)

    def radii(rows):
        r = np.sort(D[rows].astype(np.float64), axis=1)[:, 1:]
        closer = np.cumsum(r, axis=1) - r
        weight = np.sort((j * r - closer) / n * (1 + b * r**2), axis=1)
        total = np.zeros(len(ts))
        for r_A, weight_A in zip(r, weight):
            total += r_A[np.searchsorted(weight_A, ts) - 1]
        return total

    return sum(fast.in_parallel(radii, fast.blocks(n))) / n


if __name__ == "__main__":
    ROOT = Path(sys.argv[1])
    for key in selected():
        for n in map(int, sys.argv[2:]):
            out = ROOT / event_name(key) / f"tent_radius_N{n}_s{S}.npz"
            if out.exists():
                continue
            lam = np.load(ROOT / event_name(key) / f"tent_N{n}_s{S}.npz")["lam"]
            D = np.load(ROOT / event_name(key) / f"D_N{n}_s{S}.npy", mmap_mode="r")
            np.savez(out, lam=lam, omega_bar=omega_bar_tent(D, lam, B))
            print(event_name(key), n, flush=True)
