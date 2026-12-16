"""Q-vectors, the feature set Q<nq> (keys.py: features = "Q2048"): for each event, nq quantiles of the energy-weighted
distribution of the angle between pairs of its particles, Steven's features: each event's Q-vector is qvec_one of
q_vector_features.py (Steven's function as it stands).

For an event with particles of energies E_i and momenta p_i, put the weight z_i z_j, z_i = E_i / sum E, on the angle
theta_ij between p_i and p_j, over all ordered pairs (i, j), i = j included (theta_ii = 0); the weights sum to 1.
F(theta) is the cumulative weight up to theta, and the Q-vector is the nq quantiles theta_k = min{theta : F(theta) >= u_k}
at the levels u_k = (k + 1/2) / nq, k = 0, ..., nq - 1, in [0, pi] and non-decreasing in k.

The diagonal pairs carry the weight sum_i z_i^2 >= 1/M at theta = 0, so the quantiles at levels u_k <= 1/M are 0 for
every M-particle event: these columns (k <= nq / M - 1/2, the first 683 of 2048 at M = 3) hold no information and would
stop the standardization (keys.standardizer, a constant column), so qvectors drops them; the kept columns are the rest,
in order. The rows are stored as float32, as Steven stores them (the angles have 7 digits, and the files are half the
size of float64 ones).
"""

import numpy as np

from q_vector_features import qvec_one


def first_column(nq, M):
    """The first quantile that is not 0 for every M-particle event: the smallest k with (k + 1/2) / nq > 1 / M (the
    module docstring); the columns before it are dropped. 683 for nq = 2048, M = 3."""
    return int(np.floor(nq / M - 0.5)) + 1


def qvectors(events, nq, M):
    """The Q-vectors of the events, the always-zero columns dropped: a float32 array (n, nq - first_column(nq, M)).

    Inputs:
    events: the M-particle events (n, M, 4) as (E, px, py, pz).
    nq: the number of quantiles (2048 for the feature set Q2048).
    M: the number of particles of every event (not a shower: its events differ in M).

    Checked on the way: the dropped columns are 0 in every event, and the kept ones lie in [0, pi] and do not decrease
    along a row.
    """
    assert events.shape[1] == M, f"events with {events.shape[1]} particles for M = {M}"
    Q = np.empty((len(events), nq), np.float32)
    for i, e in enumerate(events):
        Q[i] = qvec_one(e, nq)
    k0 = first_column(nq, M)
    assert not Q[:, :k0].any(), "a dropped column is not 0 in every event"
    assert Q.min() >= 0 and Q.max() <= np.pi and (np.diff(Q, axis=1) >= 0).all(), "a Q-vector outside [0, pi] or not sorted"
    return Q[:, k0:]
