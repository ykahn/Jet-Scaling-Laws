"""The local sphere count of a set of events: the reconstructed NTK spectrum and the effective dimension d_eff, from
the distances between the events.

The n events are rows x_A of a feature matrix X, and d_AB = |x_A - x_B| / sqrt(n0) is the distance between events A
and B, with n0 the number of features. n_A(omega) is the fraction of the n events within omega of A, A itself
included (with ties between distances broken by the sort). The weight of A's ball of radius omega is
omega n_A(omega). At a weight t, A's ball grows one neighbour at a time and stops at the first neighbour where its
weight is >= t; the distance from A to that neighbour is the radius omega_A(t). Then

    N_sp(t)      = (1/n) sum_A 1 / n_A(omega_A(t))    the number of balls of weight t needed to hold the n events,
    omega_bar(t) = (1/n) sum_A omega_A(t)            their mean radius,
    d_eff(t)     = - d ln N_sp / d ln omega_bar,

and the reconstructed NTK spectrum is lambda_k = C t at the mode k = N_sp(t), with C a constant the rule does not fix.

Usage: out = local_spheres(X); out["t"], out["omega_bar"], out["N_sp"] and out["d_eff"] are arrays of T_POINTS values.
local_spheres(X, t) computes them at given weights t instead (for instance the same t for two event sets).
Checked against a direct implementation that holds and sorts the full n x n distance matrix, and matches.
"""

import numpy as np

T_POINTS = 200  # the number of weights t, evenly spaced in ln t
T_MIN_EVENTS = 3  # the smallest t is the median, over the events A, of the weight t=omega_A(t).n_A(omega_A(t)) such that the omega_A-ball around A holds T_MIN_EVENTS events (including A itself)
BLOCK = 500  # the number of events A whose rows of the n x n distance matrix are held in memory at a time


def blocks(n):
    """The event numbers 0, ..., n - 1, cut into consecutive blocks of BLOCK: a list of integer arrays."""
    return [np.arange(start, min(start + BLOCK, n)) for start in range(0, n, BLOCK)]


def distances(X, A):
    """The distances d_AB = |x_A - x_B| / sqrt(n0) from each event A of the block A to every event B: the block's rows
    of the n x n distance matrix.

    Inputs:
    X: the n events, one per row: a float64 array (n, n0).
    A: the numbers of the events A: an integer array (m,).

    Output: a float64 array (m, n), whose entry [i, B] is d_AB for the event A = A[i].
    """
    sq = (X**2).sum(axis=1)  # sq[B] = |x_B|^2
    dot = X[A] @ X.T  # dot[i, B] = x_A . x_B, for the m events A and all n events B in one matrix product
    d2 = sq[A, None] + sq[None, :] - 2 * dot  # |x_A - x_B|^2 = |x_A|^2 + |x_B|^2 - 2 x_A . x_B
    np.maximum(d2, 0, out=d2)  # rounding can leave a tiny negative value where x_A = x_B
    d = np.sqrt(d2 / X.shape[1])
    d[np.arange(len(A)), A] = 0  # set d_AA to exactly 0: the formula above can leave a rounding residue
    return d


def t_grid(X):
    """The weights t: T_POINTS values evenly spaced in ln t.

    The smallest is the median, over the events A, of the weight of A's ball that holds T_MIN_EVENTS events. The
    largest is the smallest, over the events A, of the distance to A's farthest event: up to that t, every event has a
    ball of weight >= t (its ball that holds every event has n_A = 1, so its weight is that distance).

    Inputs:
    X: as in distances.

    Output: a float64 array (T_POINTS,).
    """
    n = len(X)
    r_small, r_far = np.empty(n), np.empty(n)
    for A in blocks(n):
        d = distances(X, A)  # d[i, B] = d_AB for the event A = A[i]
        # the radius of each event's ball with T_MIN_EVENTS events, and the distance to its farthest event
        r_small[A] = np.partition(d, T_MIN_EVENTS - 1, axis=1)[:, T_MIN_EVENTS - 1]
        r_far[A] = d.max(axis=1)
    return np.geomspace(np.median(r_small) * T_MIN_EVENTS / n, r_far.min(), T_POINTS)


def local_spheres(X, t=None):
    """The local sphere count of the n events of X, at the weights t (by default the T_POINTS weights of t_grid).

    Inputs:
    X: the n events, one per row, already standardized: an array (n, n0), n >= T_MIN_EVENTS; it is used as float64.
    t: the weights, K >= 2 of them, increasing, none above the largest of t_grid(X) (every event needs a ball of
        weight >= t): an array (K,); None (the default) for t_grid(X).

    Output: a dict of float64 arrays (K,), all at the same weights t:
    t: the weights t, increasing.
    omega_bar: the mean radius omega_bar(t) of the balls.
    N_sp: the number of balls N_sp(t); the reconstructed spectrum is lambda = C t at the mode k = N_sp.
    d_eff: the effective dimension - d ln N_sp / d ln omega_bar (np.gradient between neighbouring t).
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    t = t_grid(X) if t is None else np.asarray(t, dtype=np.float64)
    # n_A[j] = (j + 1) / n: the fraction of the events in the ball that reaches A's j-th nearest event (j = 0 is A),
    # the same for every A
    n_A = np.arange(1, n + 1) / n

    omega_sum, inverse_n_sum = np.zeros(len(t)), np.zeros(len(t))  # sums over A of omega_A(t), 1 / n_A(omega_A(t))
    for A in blocks(n):
        r = np.sort(distances(X, A), axis=1)  # r[i, j]: the distance from the event A[i] to its j-th nearest event
        weight = r * n_A  # weight[i, j]: omega n_A(omega) of the ball that reaches neighbour j; it grows with j
        assert (weight[:, -1] >= t[-1]).all(), "an event has no ball of weight >= the largest t"
        for r_A, weight_A in zip(r, weight):
            j = np.searchsorted(weight_A, t)  # for each t, the first neighbour j whose ball has weight >= t
            omega_sum += r_A[j]
            inverse_n_sum += 1 / n_A[j]

    omega_bar, N_sp = omega_sum / n, inverse_n_sum / n
    d_eff = -np.gradient(np.log(N_sp), np.log(omega_bar))
    return dict(t=t, omega_bar=omega_bar, N_sp=N_sp, d_eff=d_eff)
