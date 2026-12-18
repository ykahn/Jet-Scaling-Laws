import itertools

import numpy as np


def thrust(events):
    """T = max over unit vectors n of sum_i |p_i . n| / sum_i |p_i|, for each event: shape (n,).

    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum. For signs s_i = +-1,
    sum_i s_i p_i . n is largest for n along sum_i s_i p_i, so
    T = max over the signs of |sum_i s_i p_i| / sum_i |p_i|: exact, from 2^(M-1) sign choices
    (s_1 = +1; flipping every sign gives the same length).
    """
    p = events[..., 1:]
    rest = np.array(list(itertools.product((1.0, -1.0), repeat=p.shape[1] - 1))).reshape(-1, p.shape[1] - 1)
    signs = np.hstack([np.ones((len(rest), 1)), rest])
    longest = np.linalg.norm(np.einsum("sm,nmc->nsc", signs, p), axis=2).max(axis=1)
    return longest / np.linalg.norm(p, axis=2).sum(axis=1)


#Formula from https://arxiv.org/pdf/1411.6633. For massive partons.
def c_parameter(events):
    """The C-parameter of each event, Eq. (10) of arXiv:1411.6633 (cited above the function).

    Inputs:
    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum of particle i, and theta_ij the angle between p_i
    and p_j.

    Output: C = (3/2) sum_{i,j} |p_i| |p_j| sin^2(theta_ij) / (sum_i |p_i|)^2, shape (n,). It uses the 3-momenta only
    (E is never used), so it holds for massive partons, and it equals 3 (l1 l2 + l2 l3 + l3 l1), with l1, l2, l3 the
    eigenvalues of the 3 x 3 matrix sum_i p_i p_i^T / |p_i| divided by sum_i |p_i| (they sum to 1). So C is 0 for two
    back-to-back partons, 1 for an isotropic event (l1 = l2 = l3 = 1/3), and at most 3/4 for an event in a plane (one
    eigenvalue 0), as every 3-parton event is in its centre-of-mass frame.

    Method: the sum runs over all ordered pairs (i, j); the i = j terms are 0.
    """
    p = events[..., 1:]  # the 3-momenta p_i, (n, M, 3)
    norms = np.linalg.norm(p, axis=2)  # |p_i|, (n, M)
    unit = p / norms[..., None]  # the unit vectors p_i / |p_i|, (n, M, 3)
    cos = np.einsum("nia,nja->nij", unit, unit)  # cos(theta_ij) for every pair, (n, M, M)
    sin2 = 1 - cos**2  # sin^2(theta_ij), (n, M, M)
    pair_sum = np.einsum("ni,nj,nij->n", norms, norms, sin2)  # the sum over pairs in C, (n,)
    return 1.5 * pair_sum / norms.sum(axis=1) ** 2


# For 3 particles (M = 3, the keys we run now) A = 0 and P = (2/3) S, so A and P are no targets of their own there: the
# targets use the function sphericity, below.
#Definitions from https://arxiv.org/pdf/hep-ex/9511011 (appendix: Sphericity S, Aplanarity A, Planarity P).
def sphericity_aplanarity_planarity(events):
    """The sphericity S, aplanarity A and planarity P of each event, from the eigenvalues l1 >= l2 >= l3 of the 3 x 3
    tensor sum_i p_i p_i^T / sum_i |p_i|^2 (the sphericity tensor; its eigenvalues sum to 1).

    Inputs:
    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum of particle i.

    Output: a dict of three arrays, shape (n,) each:
    "sphericity": S = (3/2) (l2 + l3), in [0, 1];
    "aplanarity": A = (3/2) l3, in [0, 1/2];
    "planarity": P = l2 - l3 (the source's (2/3) (S - 2 A)), in [0, 1/2].
    For 3 partons the momenta sum to 0, so they lie in a plane: l3 = 0 up to rounding, A = 0 and P = l2 = (2/3) S.
    """
    p = events[..., 1:]  # the 3-momenta p_i, (n, M, 3)
    tensor = np.einsum("nia,nib->nab", p, p) / (p**2).sum(axis=(1, 2))[:, None, None]  # (n, 3, 3)
    l3, l2, l1 = np.moveaxis(np.linalg.eigvalsh(tensor), -1, 0)  # eigvalsh gives them in increasing order
    return {"sphericity": 1.5 * (l2 + l3), "aplanarity": 1.5 * l3, "planarity": l2 - l3}


#Definition from https://arxiv.org/pdf/hep-ex/9511011 (appendix: Sphericity S, Aplanarity A, Planarity P).
def sphericity(events):
    """The sphericity S of each event: S = (3/2) (l2 + l3), with l1 >= l2 >= l3 the eigenvalues of the 3 x 3 tensor
    sum_i p_i p_i^T / sum_i |p_i|^2 (the sphericity tensor; its eigenvalues sum to 1).

    Inputs:
    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum of particle i.

    Output: S, shape (n,), in [0, 1]: 0 for two back-to-back particles, 1 for an isotropic event (l1 = l2 = l3 = 1/3),
    at most 3/4 for an event in a plane (l3 = 0), as every 3-particle event is in its centre-of-mass frame.
    """
    p = events[..., 1:]  # the 3-momenta p_i, (n, M, 3)
    tensor = np.einsum("nia,nib->nab", p, p) / (p**2).sum(axis=(1, 2))[:, None, None]  # (n, 3, 3)
    l3, l2, _ = np.moveaxis(np.linalg.eigvalsh(tensor), -1, 0)  # eigvalsh gives them in increasing order
    return 1.5 * (l2 + l3)


TARGETS = {"thrust": thrust, "C-parameter": c_parameter, "sphericity": sphericity}
