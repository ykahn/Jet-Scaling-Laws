"""The tent rule: d_local's sphere count with another weight for a ball, and without the event itself. From the
matrix D of the distances between the events (D[A, B] = d_AB, n × n; reconstruct.py's, |x_A - x_B| / sqrt(n0)):

    n_A(omega)  = the fraction of the events within omega of event A, A itself not counted
    t           = (1 + b omega_A^2) × the integral of n_A(omega) from 0 to omega_A      fixes the radius omega_A of A's ball
                = (1 + b omega_A^2) × (1/n) × the sum of (omega_A - d_AB) over the other events B within omega_A
    N_sp(t)     = the mean over A of 1 / n_A(omega_A)

An event at the centre of the ball counts omega_A, one at its edge counts 0 (the tent); in d_local each counts omega_A.
The spectrum is lambda = t (up to one constant factor) at the mode k = N_sp(t).
"""

import numpy as np


def k_tent(D, ts, b=1.0):
    """N_sp(t) at each weight t: an array, one value per t.

    The ball around A grows one neighbour at a time. weight[A, j] is the weight of the ball that just reaches
    neighbour j; the ball of weight t holds the neighbours with weight < t.
    """
    n = len(D)
    r = np.sort(D, axis=1)[:, 1:]                      # r[A, j]: the distance from A to its j-th nearest other event (j = 0 the nearest)
    j = np.arange(n - 1)                               # the number of events closer than neighbour j
    closer = np.cumsum(r, axis=1) - r                  # the sum of their distances
    weight = (j * r - closer) / n * (1 + b * r**2)     # the weight at omega = r[A, j]: 0 for the nearest, and it grows with j
    return np.array([(1 / (weight < t).sum(axis=1)).sum() for t in ts])


def omega_bar_tent(D, ts, b=1.0):
    """The mean radius of the tent rule's balls at each weight t, an array, one value per t:
    omega_bar(t) = (1/M) sum_A omega_A(t), with omega_A(t) the largest ball around A whose weight is below t (the ball
    k_tent counts: it reaches A's neighbour number count - 1, count = the number of balls with weight < t; the ball of
    radius 0 has weight 0, so count >= 1). Inputs as k_tent."""
    n = len(D)
    r = np.sort(D, axis=1)[:, 1:]
    j = np.arange(n - 1)
    closer = np.cumsum(r, axis=1) - r
    weight = (j * r - closer) / n * (1 + b * r**2)
    return np.array([r[np.arange(n), (weight < t).sum(axis=1) - 1].mean() for t in ts])
