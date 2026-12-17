"""The spectral energy mover's distance (SEMD) between events, from their momenta.

An event with particles of energies E_i and directions n_i has the pairwise angles theta_ij (the angle between n_i and
n_j, theta_ii = 0), each with the weight z_i z_j, z_i = E_i / sum E, over all ordered pairs (i, j), i = j included; the
weights sum to 1. Sorted by angle they are a staircase: Q_A(u), the angle at which the cumulative weight reaches u,
0 <= u <= 1 (qvectors.py's quantile function; a Q-vector samples it at nq levels). The distance is
    SEMD(A, B)^2 = int_0^1 (Q_A(u) - Q_B(u))^2 du,
the transport distance between the two weighted sets of angles. Both staircases are constant on pieces, so the integral
is a sum over pairs of pieces, (angle of A's piece - angle of B's piece)^2 times the length of u the two pieces share.
"""

import numpy as np


def staircase(P):
    """The events' staircases: for each event its K = M (M - 1) / 2 + 1 pieces, by increasing angle.

    Inputs:
    P: the events (n, M, 4), each particle as (E, px, py, pz).

    Output:
    theta: (n, K), the angle of each piece; the first piece is the pairs i = j, at angle 0.
    end: (n, K), the cumulative weight at the end of each piece; the last is 1.
    """
    n, M = P.shape[:2]
    z = P[:, :, 0] / P[:, :, 0].sum(axis=1, keepdims=True)
    direction = P[:, :, 1:] / np.linalg.norm(P[:, :, 1:], axis=2, keepdims=True)
    i, j = np.triu_indices(M, 1)
    theta = np.arccos(np.clip((direction[:, i] * direction[:, j]).sum(axis=2), -1, 1))  # (n, M (M - 1) / 2)
    weight = 2 * z[:, i] * z[:, j]  # the pair in both orders
    order = np.argsort(theta, axis=1)
    theta, weight = np.take_along_axis(theta, order, axis=1), np.take_along_axis(weight, order, axis=1)
    theta = np.concatenate([np.zeros((n, 1)), theta], axis=1)
    weight = np.concatenate([(z**2).sum(axis=1, keepdims=True), weight], axis=1)
    end = np.cumsum(weight, axis=1)
    end[:, -1] = 1  # exactly, against rounding
    return theta, end


def semd_rows(theta, end, A, p=2):
    """SEMD from the events in the slice A to every event, not yet divided: an array (len(A), n). theta, end: staircase's.
    p: the power of the transport distance, (int |Q_A - Q_B|^p du)^(1/p); 2 is the SEMD of the module docstring, 1 a
    deviation (its square is not linear in a small shift of weight between two pieces)."""
    start = np.concatenate([np.zeros((len(end), 1)), end[:, :-1]], axis=1)
    # shared[A, B, piece of A, piece of B]: the length of u on which both pieces lie
    shared = np.minimum(end[A, None, :, None], end[None, :, None, :]) - np.maximum(start[A, None, :, None], start[None, :, None, :])
    np.maximum(shared, 0, out=shared)
    shared *= np.abs(theta[A, None, :, None] - theta[None, :, None, :]) ** p
    return shared.sum(axis=(2, 3)) ** (1 / p)


def semd_distances(P, block=64):
    """SEMD between every two events, divided by half the largest: an array (n, n).

    Inputs:
    P: the events (n, M, 4).
    block: the events A handled at once (the temporaries are block x n x K x K numbers).
    """
    theta, end = staircase(P)
    D = np.concatenate([semd_rows(theta, end, slice(a, a + block)) for a in range(0, len(P), block)])
    return D / (D.max() / 2)
