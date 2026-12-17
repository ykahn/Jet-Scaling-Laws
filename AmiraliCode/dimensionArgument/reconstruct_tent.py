"""The tent rule's spectrum for the two event sets (event_sets.py), for one NTK sample of N events and for its half
of N/2, from reconstruct.py's stored distances D_N<n>_s<S>.npy, in ROOT/<event name>/:
    tent_N<n>_s<S>.npz     lam, k: tent.k_tent on LAM_POINTS eigenvalues lam, geometric from the typical weight of a
                           ball that reaches the LAM_MIN_NEIGHBOUR-th neighbour (the median over the events) to the
                           weight at which every ball holds every event.
The spectrum is lambda = lam (up to one constant factor) at the mode k(lam).

With "sij" as the third argument the rule is run on distances between the events' momenta instead (the events of
save_momenta.py, the same events in the same order) and saved as tent_sij_N<n>_s<S>.npz: each event is the vector of
its pair invariants s_ij = (p_i + p_j)^2, largest first (sij_sorted), and the distance is the Euclidean one between
these vectors, divided by half its largest value over the sample, so that the largest distance is 2.

python reconstruct_tent.py <N> <ROOT> [sij]: ROOT as in reconstruct.py.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument import reconstruct  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402
from dimensionArgument.tent import k_tent  # noqa: E402
from keys import event_name  # noqa: E402

LAM_POINTS, LAM_MIN_NEIGHBOUR, B = 200, 3, 1.0


def sij_sorted(P):
    """The pair invariants s_ij = (p_i + p_j)^2 of each event, largest first: an array (n, M (M - 1) / 2).

    Inputs:
    P: the events (n, M, 4), each particle as (E, px, py, pz).
    """
    M = P.shape[1]
    pairs = [P[:, i] + P[:, j] for i in range(M) for j in range(i + 1, M)]
    s = np.stack([q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(axis=1) for q in pairs], axis=1)
    return -np.sort(-s, axis=1)


def sij_distances(P):
    """The distances between the events' sorted pair invariants, divided by half the largest: an array (n, n)."""
    from scipy.spatial.distance import cdist

    X = sij_sorted(P)
    D = cdist(X, X)
    return D / (D.max() / 2)


def sij_relabelled_distances(P):
    """The distances between events as unlabelled sets of M particles, from their pair invariants, divided by half the
    largest: an array (n, n),
        d_AB^2 = min over the M! relabellings pi of B's particles of  sum_{i<j} (s^A_ij - s^B_pi(i)pi(j))^2
    (s_ij in units of the largest s_ij of the sample). At M = 3 the relabellings are all the orderings of the three
    s_ij, and this is sij_distances.

    Method: the sum is |s^A|^2 + |s^B|^2 - 2 s^A . (s^B relabelled), so the minimum is at the largest dot product; one
    matrix product per relabelling.
    """
    from itertools import permutations

    M = P.shape[1]
    pair = {(i, j): c for c, (i, j) in enumerate((i, j) for i in range(M) for j in range(i + 1, M))}  # the column of s_ij
    q = [P[:, i] + P[:, j] for i, j in pair]
    s = np.stack([x[:, 0] ** 2 - (x[:, 1:] ** 2).sum(axis=1) for x in q], axis=1)
    s = s / s.max()
    best = np.full((len(s), len(s)), -np.inf)  # the largest dot product so far
    for pi in permutations(range(M)):
        columns = [pair[tuple(sorted((pi[i], pi[j])))] for i, j in pair]
        np.maximum(best, s @ s[:, columns].T, out=best)
    norm = (s**2).sum(axis=1)
    D = np.sqrt(np.maximum(norm[:, None] + norm[None, :] - 2 * best, 0))
    return D / (D.max() / 2)


def lam_range(D):
    """The smallest and largest lam of the grid (the module docstring), from the weights of two balls per event."""
    n = len(D)
    near = np.sort(np.partition(D, LAM_MIN_NEIGHBOUR, axis=1)[:, : LAM_MIN_NEIGHBOUR + 1], axis=1)[:, 1:]  # the nearest others
    R = near[:, -1]
    low = (R[:, None] - near).sum(axis=1) / n * (1 + B * R**2)
    R = D.max(axis=1)
    high = (R[:, None] - D).sum(axis=1) / n * (1 + B * R**2)  # the event itself adds R - 0, so this is a little above
    return np.median(low), high.max()


if __name__ == "__main__":
    N = int(sys.argv[1])
    reconstruct.ROOT = Path(sys.argv[2])
    sij = sys.argv[3:] == ["sij"]
    for key in selected():
        for n, half in ((N, ""), (N // 2, "_half")):
            if sij:
                P = np.load(reconstruct.folder(key) / f"momenta_N{N}_s{S}.npz")["P" + half]
                D = sij_distances(P) if P.shape[1] == 3 else sij_relabelled_distances(P)
            else:
                D = np.load(reconstruct.folder(key) / f"D_N{n}_s{S}.npy").astype(np.float64)
            lams = np.geomspace(*lam_range(D), LAM_POINTS)
            k = k_tent(D, lams, B)
            np.savez(reconstruct.folder(key) / f"tent{'_sij' if sij else ''}_N{n}_s{S}.npz", lam=lams, k=k)
            print(event_name(key), n, "lam", lams[0], lams[-1], "k", k[0], k[-1], flush=True)
            del D
