"""The SEMD between events (semd.py) for events with different numbers of particles, in one pass over the two
staircases per pair of events, compiled (numba) and parallel over the rows.

semd.py's staircase of an event of M particles has K = M (M - 1) / 2 + 1 pieces, and semd_rows sums over all K_A x K_B
pairs of pieces of two events, which is too slow for shower events of many particles. Both staircases are constant on
pieces of u in [0, 1], so the integral
    SEMD(A, B)^2 = int_0^1 (Q_A(u) - Q_B(u))^2 du
is the sum over the stretches between consecutive breakpoints of the two staircases taken together (the pieces' ends,
merged), on each of which both are constant: (angle of A's piece - angle of B's piece)^2 times the stretch's length.
A walk that holds the current piece of each event and steps past whichever ends first (both when they end together)
visits every such stretch once, at most K_A + K_B - 1 steps. The stretch of A's piece a and B's piece b is the length
of u the two pieces share, min(end_a, end_b) - max(start_a, start_b), which is semd_rows' term for the pair (a, b);
every pair of pieces the walk skips shares no u and adds 0 there. So the sum is semd_rows' sum, term for term, added in
another order. (The ends never decrease, being a cumulative sum of weights >= 0, except where staircase sets the last
to exactly 1 against rounding; a piece that then starts above its end shares no u, in semd_rows and here.)

The staircases of all the events are kept in flat arrays, each event's pieces one after the other (staircases):
    theta[offset[A] : offset[A + 1]], end[offset[A] : offset[A + 1]]   event A's K_A pieces, by increasing angle
A piece of zero weight (its end equals its start) shares no u with any piece and adds nothing; pieces at equal angles
are pieces like any other.

    staircases(P, M)        the flat staircases of events padded to a common length (P, M as a shower key's momenta)
    semd_matrix(P, M)       SEMD between every two events, not divided: an array (n, n)
    semd_distances(P, M)    the same divided by half the largest: semd.semd_distances for events of any M
"""

import os
import sys
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument.semd import staircase  # noqa: E402


def staircases(P, M):
    """The staircases (semd.staircase) of events with M[A] particles each, in flat arrays.

    Inputs:
    P: the events (n, M_max, 4), each particle as (E, px, py, pz); event A's M[A] particles first, then rows of zeros.
    M: the number of particles of each event (n,).

    Output:
    theta: (sum of K_A,), the angle of each piece, event after event; K_A = M[A] (M[A] - 1) / 2 + 1.
    end: (sum of K_A,), the cumulative weight at the end of each piece; each event's last is 1.
    offset: (n + 1,), event A's pieces are offset[A] : offset[A + 1].

    Method: semd.staircase on the events of each M in turn, so that every value is the reference's own.
    """
    M = np.asarray(M)
    assert P.ndim == 3 and P.shape[2] == 4 and M.shape == (len(P),) and M.min() >= 1 and M.max() <= P.shape[1], (P.shape, M.shape)
    padding = np.arange(P.shape[1])[None, :] >= M[:, None]  # the rows of zeros after each event's particles
    assert not P[padding].any(), "a padding row is not zero"
    K = M * (M - 1) // 2 + 1
    offset = np.concatenate([[0], np.cumsum(K)])
    theta, end = np.empty(offset[-1]), np.empty(offset[-1])
    for m in np.unique(M):
        rows = np.flatnonzero(M == m)
        theta_m, end_m = staircase(P[rows, :m])  # (len(rows), K) each
        pieces = offset[rows][:, None] + np.arange(theta_m.shape[1])  # where these events' pieces go
        theta[pieces], end[pieces] = theta_m, end_m
    return theta, end, offset


@numba.njit(cache=False)
def _semd2_pair(theta, end, a0, a1, b0, b1, p=2):
    """SEMD(A, B)^2, the integral of (Q_A - Q_B)^2, for the events whose pieces are a0 : a1 and b0 : b1 of the flat
    arrays (staircases): a float.

    Method: i and j are the current pieces of A and B. Each step adds their shared length of u times their squared
    difference of angle, then steps past the piece that ends first (both when they end together).
    """
    total = 0.0
    i, j = a0, b0
    while i < a1 and j < b1:
        start_a = end[i - 1] if i > a0 else 0.0
        start_b = end[j - 1] if j > b0 else 0.0
        top = min(end[i], end[j])
        shared = top - max(start_a, start_b)  # semd_rows' shared length of the two pieces
        if shared > 0:
            d = theta[i] - theta[j]
            total += shared * (d * d if p == 2 else abs(d))  # p = 1: semd.semd_rows' deviation
        if end[i] <= top:
            i += 1
        if end[j] <= top:
            j += 1
    return total


@numba.njit(cache=False)
def _semd_row(D, theta, end, offset, A, p=2):
    """Fills D[A, B] and D[B, A] with SEMD(A, B) for every B > A (the flat staircases of staircases)."""
    for B in range(A + 1, len(offset) - 1):
        v = _semd2_pair(theta, end, offset[A], offset[A + 1], offset[B], offset[B + 1], p)
        if p == 2:
            v = np.sqrt(v)
        D[A, B] = v
        D[B, A] = v


@numba.njit(parallel=True, cache=False)
def _semd_matrix(theta, end, offset, p=2):
    """SEMD between every two events of the flat staircases, not divided: an array (n, n), symmetric, 0 on the
    diagonal.

    Method: the pairs A < B, by rows; step t of the parallel loop does the rows t and n - 1 - t, n - 1 pairs in all,
    so that the threads get equal shares.
    """
    n = len(offset) - 1
    D = np.zeros((n, n))
    for t in numba.prange((n + 1) // 2):
        A = np.int64(t)
        _semd_row(D, theta, end, offset, A, p)
        if n - 1 - A != A:  # not the middle row of an odd n
            _semd_row(D, theta, end, offset, n - 1 - A, p)
    return D


def semd_matrix(P, M, p=2):
    """SEMD(A, B) between every two events, not divided: an array (n, n). P, M: as staircases'. Runs on the cores this
    process may use (a Slurm job's cores)."""
    numba.set_num_threads(min(len(os.sched_getaffinity(0)), numba.config.NUMBA_NUM_THREADS))
    theta, end, offset = staircases(P, M)
    return _semd_matrix(theta, end, offset, p)


def semd_distances(P, M, p=2):
    """SEMD between every two events divided by half the largest, as semd.semd_distances: an array (n, n). P, M: as
    staircases'."""
    D = semd_matrix(P, M, p)
    D /= D.max() / 2
    return D
