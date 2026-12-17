"""DRAFT, waiting for Amir's approval.

The two data dimensions of a set of events, from the matrix D of the distances between them (D[A, B] = d_AB, n × n):
d_global (the pairwise dimension d_pair) and d_local (the effective dimension d_eff).

n_A(omega) is the fraction of the events within omega of event A, A itself included.
"""

import numpy as np


def d_global(D, omegas):
    """d_pair at each radius omega: every ball has the same radius.

    N_pair(omega) = the mean over A of n_A(omega) = the fraction of the pairs (A, B) with d_AB <= omega
    d_pair        = d ln N_pair / d ln omega

    Returns N_pair and d_pair, one value per omega.
    """
    N_pair = np.array([(D <= omega).mean() for omega in omegas])
    d_pair = np.gradient(np.log(N_pair), np.log(omegas))
    return N_pair, d_pair


def d_local(D, ts):
    """d_eff at each weight t: every ball has the same weight omega_A n_A(omega_A) = t.

    N_sp(t)      = the mean over A of 1 / n_A(omega_A)
    omega_bar(t) = the mean over A of omega_A
    d_eff        = - d ln N_sp / d ln omega_bar

    Returns omega_bar, N_sp and d_eff, one value per t.

    The ball around A grows one neighbour at a time, and stops at the first neighbour where omega n_A reaches t.
    """
    n = len(D)
    r = np.sort(D, axis=1)                  # r[A, j]: the distance from A to its j-th nearest event (j = 0 is A itself)
    n_A = np.arange(1, n + 1) / n           # n_A[j]: the fraction of the events in the ball that reaches neighbour j
    weight = r * n_A                        # weight[A, j] = omega n_A of that ball; it grows with j
    assert max(ts) <= weight[:, -1].min(), "a t larger than the weight of a ball that holds every event"

    omega_bar, N_sp = [], []
    for t in ts:
        j = (weight >= t).argmax(axis=1)    # for each A, the first ball with weight >= t
        omega_bar.append(r[np.arange(n), j].mean())
        N_sp.append((1 / n_A[j]).mean())

    omega_bar, N_sp = np.array(omega_bar), np.array(N_sp)
    d_eff = -np.gradient(np.log(N_sp), np.log(omega_bar))
    return omega_bar, N_sp, d_eff
