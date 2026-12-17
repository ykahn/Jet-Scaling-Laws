"""Fast versions of the dimension argument's steps, with the same inputs and outputs, bit for bit, as the reference
definitions they stand for:
    distances(X)                  reconstruct.py's D = cdist(X, X) / sqrt(n0) as float32
    sij_distances(P)              reconstruct_tent.sij_distances(P)
    d_local(D, ts)                dimensions.d_local(D, ts)
    k_tent(D, ts, b, dtype)       tent.k_tent(D.astype(dtype), ts, b)
    t_range(D), lam_range(D, b)   the grids of reconstruct.py and reconstruct_tent.lam_range
What makes them fast:
- the rows of D are handled in blocks, in parallel threads (scipy's cdist and numpy's sort release Python's lock),
  so that no n x n temporary is made;
- each row of a ball's weight grows with the neighbour j, so the first j at which it reaches t is found for every t at
  once by one binary search per row (np.searchsorted), instead of one pass over the whole matrix per t.
The arithmetic of every value is the reference's own (the same expressions, row by row), so the outputs agree to the
last bit (checked against the reference's files at n = 5,000 and 10,000 on the PC, and 15,000 and 30,000 on Rorqual,
2026-12-15).
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument.reconstruct_tent import sij_sorted  # noqa: E402

THREADS = len(os.sched_getaffinity(0))  # the cores this process may use (a Slurm job's cores)


def blocks(n):
    """The row blocks of an n x n matrix: a list of slices of about 2^22 / n rows (about 2^22 entries each)."""
    size = max(1, 2**22 // n)
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def in_parallel(f, items):
    """f(item) for every item, in THREADS threads: a list in the order of items."""
    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(f, items))


def distances(X):
    """D[A, B] = |x_A - x_B| / sqrt(n0) as float32, an array (n, n): reconstruct.py's D, cdist's float64 values cast
    to float32, computed in row blocks in parallel (cdist gives each pair the same value whatever the block).
    X is copied to row order first: save_rows.py's X is in column order, on which cdist is about 3 times slower."""
    X = np.ascontiguousarray(X)
    D = np.empty((len(X), len(X)), np.float32)

    def fill(rows):
        D[rows] = (cdist(X[rows], X) / np.sqrt(X.shape[1])).astype(np.float32)

    in_parallel(fill, blocks(len(X)))
    return D


def sij_distances(P):
    """reconstruct_tent.sij_distances(P), the distances between the events' sorted pair invariants divided by half the
    largest: an array (n, n) of float64, computed in row blocks in parallel."""
    X = sij_sorted(P)
    D = np.empty((len(X), len(X)))

    def fill(rows):
        D[rows] = cdist(X[rows], X)

    in_parallel(fill, blocks(len(X)))
    scale = D.max() / 2
    in_parallel(lambda rows: np.divide(D[rows], scale, out=D[rows]), blocks(len(X)))
    return D


def d_local(D, ts):
    """omega_bar, N_sp and d_eff at each weight t, one value per t: dimensions.d_local(D, ts).

    For each event A and each t, j_A(t) is the first neighbour j at which the weight r[A, j] (j + 1) / n of the ball
    reaches t. The weight never decreases with j (r is sorted and the factor grows), so j_A(t) for all t is one
    np.searchsorted on the row.
    """
    n, ts = len(D), np.asarray(ts)
    n_A = np.arange(1, n + 1) / n
    j = np.empty((len(ts), n), np.int64)    # j[i, A] = j_A(ts[i])
    r_j = np.empty((len(ts), n), D.dtype)   # r_j[i, A] = r[A, j_A(ts[i])], the radius of that ball

    def search(rows):
        r = np.sort(D[rows], axis=1)
        weight = r * n_A
        assert max(ts) <= weight[:, -1].min(), "a t larger than the weight of a ball that holds every event"
        for A, (r_A, weight_A) in enumerate(zip(r, weight), start=rows.start):
            j[:, A] = np.searchsorted(weight_A, ts)  # the first index with weight >= t
            r_j[:, A] = r_A[j[:, A]]

    in_parallel(search, blocks(n))
    omega_bar = np.array([r_j[i].mean() for i in range(len(ts))])
    N_sp = np.array([(1 / n_A[j[i]]).mean() for i in range(len(ts))])
    d_eff = -np.gradient(np.log(N_sp), np.log(omega_bar))
    return omega_bar, N_sp, d_eff


def k_tent(D, ts, b=1.0, dtype=None):
    """N_sp(t) at each weight t, an array, one value per t: tent.k_tent(D.astype(dtype), ts, b) (dtype None: D's own),
    without the copy of D.

    The count of neighbours with weight < t is found by np.searchsorted on the sorted row of weights. The weight grows
    with j in exact arithmetic, but in floating point it could dip by a rounding error (none did at n = 10,000), so
    each row of weights is sorted first: the count of entries below t does not depend on their order.
    """
    n, ts = len(D), np.asarray(ts)
    j = np.arange(n - 1)
    count = np.empty((len(ts), n), np.int64)  # count[i, A] = the number of A's neighbours with weight < ts[i]

    def search(rows):
        r = np.sort(D[rows].astype(dtype or D.dtype), axis=1)[:, 1:]
        closer = np.cumsum(r, axis=1) - r
        weight = np.sort((j * r - closer) / n * (1 + b * r**2), axis=1)
        for A, weight_A in enumerate(weight, start=rows.start):
            count[:, A] = np.searchsorted(weight_A, ts)  # the number of entries < t

    in_parallel(search, blocks(n))
    return np.array([(1 / count[i]).sum() for i in range(len(ts))])


def t_range(D, t_min_events=3):
    """reconstruct.py's first and last t: the median over A of r[A, t_min_events - 1] t_min_events / n, and the
    smallest over A of the largest distance from A."""
    n = len(D)

    def per_row(rows):
        return np.partition(D[rows], t_min_events - 1, axis=1)[:, t_min_events - 1], D[rows].max(axis=1)

    nearest, farthest = map(np.concatenate, zip(*in_parallel(per_row, blocks(n))))
    return np.median(nearest) * t_min_events / n, farthest.min()


def lam_range(D, b=1.0, min_neighbour=3, dtype=None):
    """reconstruct_tent.lam_range(D.astype(dtype)) (with its LAM_MIN_NEIGHBOUR and B as min_neighbour and b): the
    median over A of the weight of the ball that reaches A's min_neighbour-th other event, and the largest over A of
    the weight of the ball that holds every event."""
    n = len(D)

    def per_row(rows):
        D_rows = D[rows].astype(dtype or D.dtype)
        near = np.sort(np.partition(D_rows, min_neighbour, axis=1)[:, : min_neighbour + 1], axis=1)[:, 1:]
        R = near[:, -1]
        low = (R[:, None] - near).sum(axis=1) / n * (1 + b * R**2)
        R = D_rows.max(axis=1)
        high = (R[:, None] - D_rows).sum(axis=1) / n * (1 + b * R**2)
        return low, high

    low, high = map(np.concatenate, zip(*in_parallel(per_row, blocks(n))))
    return np.median(low), high.max()
