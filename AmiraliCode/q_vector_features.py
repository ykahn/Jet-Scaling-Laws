#This code is taken from StevensCode/Make_Features.ipynb.

import numpy as np


def qvec_one(event, nq=1024, eps=1e-12):
    """The Q-vector of one event: nq quantiles of the energy-weighted distribution of the angle between two of its
    particles.

    Particles with |p| <= eps are left out first (their direction is undefined). Each ordered pair (i, j) of the
    remaining particles, i = j included, carries the opening angle theta_ij between their 3-momenta,
    arccos(p_i . p_j / (|p_i| |p_j|)), and the weight z_i z_j, with E_i the energy of particle i and
    z_i = E_i / (sum of the remaining particles' energies); the weights sum to 1. F(theta) is the total weight of the
    pairs with angle at most theta. Entry k of the Q-vector, k = 0, ..., nq - 1, is the smallest angle theta with
    F(theta) >= (k + 1/2) / nq.

    Inputs:
    event: array (M, 4), one row (E, px, py, pz) per particle; at least one particle must have |p| > eps.
    nq: int, the number of quantiles (default 1024).
    eps: float, the cut on |p| above (default 1e-12).

    Output:
    array (nq,) of angles in [0, pi], non-decreasing.
    """
    E, p = event[:, 0], event[:, 1:4]
    pn = np.linalg.norm(p, axis=1)
    keep = pn > eps
    E, p, pn = E[keep], p[keep], pn[keep]
    z = E / E.sum()
    cos = np.clip((p @ p.T) / np.outer(pn, pn), -1.0, 1.0)
    theta = np.arccos(cos)
    np.fill_diagonal(theta, 0.0)                        # i=j pairs exactly at 0, not 3e-8 from roundoff
    theta, w = theta.ravel(), np.outer(z, z).ravel()    # all ordered pairs, i=j included; w sums to 1
    order = np.argsort(theta)
    theta, cw = theta[order], np.cumsum(w[order])
    cw /= cw[-1]                                        # kill roundoff so F(pi) = 1 exactly
    u = (np.arange(nq) + 0.5) / nq
    return theta[np.searchsorted(cw, u, side='left')]   # min{theta : F(theta) >= u_k}


def qvec(events, nq=64, eps=1e-12):
    """The Q-vectors of several events, one row per event (qvec_one on each).

    Inputs:
    events: a list of n arrays (M, 4), one per event, as in qvec_one (M may differ between events).
    nq: int, the number of quantiles (default 64, not qvec_one's 1024).
    eps: float, as in qvec_one.

    Output:
    array (n, nq), one row per event. A final assert checks the shape, that the entries lie in [0, pi] and that each
    row is non-decreasing (an empty events list fails it too).
    """
    Q = np.array([qvec_one(e, nq, eps) for e in events])
    assert Q.shape == (len(events), nq) and Q.min() >= 0 and Q.max() <= np.pi and np.all(np.diff(Q, axis=1) >= 0)
    return Q
