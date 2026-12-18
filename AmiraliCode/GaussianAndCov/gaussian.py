"""The Gaussian counterparts of an event type: rows drawn from a Gaussian with the covariance of the event type's rows,
instead of read from its feature files.

The rows of an event type are its standardized features, normalized if its key says so (keys.standardized_rows); C is
their covariance (cov_spectrum.py: the eigenvalues lambda_1 >= ... >= lambda_n0, averaged over the NTK samples, and a
factor R with R^T R = C of all the samples' rows together). The m-Gaussian keeps the top m eigenvalues and sets the other
n0 - m to zero: a row is
    x = (sqrt(lambda_1) g_1, ..., sqrt(lambda_m) g_m, 0, ..., 0),    g_1, ..., g_m standard normal,
with n0 entries like an event's feature vector, so that the kernel's 1/n0 (ntk_gpu.py) is the events' one; it is written
in the eigenbasis of C, not in the features' basis, which the NTK cannot tell apart (it depends on x . x', |x| and |x'|
only). The full Gaussian keeps C whole: a row is x = z R, z standard normal in n0 dimensions, whose covariance is R^T R = C.

The drawn rows are neither standardized nor normalized: a Gaussian is made of the event type's rows as the event type's
key delivers them, and that is all (a Gaussian's own standardize or normalize fields may come later).

A Gaussian is a key of its own: the base key (the event type) plus gauss = m, an integer 1 <= m <= n0, or "full" (None
for the events themselves); its event name is the base's plus _gauss<m> or _gaussfull (keys.event_name). It has no
events, features or targets: its rows are drawn when asked for (keys.standardized_rows -> gaussian_rows), with a seed
fixed by the rows asked for, so that sample s of size N is the same rows in every run, and disjoint blocks of the row
table are independent draws. The spectra and KRR steps then run on it as on events; its rows carry no labels, so the
targets that need them (thrust, C-parameter, sphericity) cannot be asked for.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from GaussianAndCov.cov_spectrum import load_cov_factor, load_cov_spectrum  # noqa: E402

GAUSS_SEED = 2026  # the root of every draw's seed (gauss_seed)


def base_key(key):
    """The event type whose Gaussian the key is: the key with gauss = None."""
    return {**key, "gauss": None}


def variances(key):
    """The variances of the m-Gaussian's coordinates: (n0,), the base key's covariance spectrum (cov_spectrum.py)
    averaged over its samples, the top m kept and the other n0 - m set to zero. Stops unless 1 <= m <= n0."""
    lam = load_cov_spectrum(base_key(key)).mean(axis=0)
    m = key["gauss"]
    assert isinstance(m, int) and 1 <= m <= len(lam), f"gauss = {m!r}: need an integer from 1 to n0 = {len(lam)}"
    var = np.zeros_like(lam)
    var[:m] = lam[:m]
    return var


def factor(key):
    """The factor R (n0, n0) of the full Gaussian's covariance, R^T R = C: the base key's (cov_spectrum.load_cov_factor)."""
    assert key["gauss"] == "full", key["gauss"]
    return load_cov_factor(base_key(key))


def gauss_seed(key, rows):
    """The seed of the draw of the rows in the slice `rows`: fixed by the Gaussian (m, or 0 for the full one) and the
    rows, so that the same rows give the same draw and disjoint rows independent ones (numpy's SeedSequence of the four
    integers)."""
    m = 0 if key["gauss"] == "full" else key["gauss"]
    return np.random.SeedSequence([GAUSS_SEED, m, rows.start, rows.stop])


def gaussian_rows(key, rows):
    """The Gaussian key's rows in the slice `rows`: X (len(rows), n0), from a standard normal matrix g (len(rows), n0)
    of gauss_seed's draw: g R for the full Gaussian (factor), g times sqrt(variances) for the m-Gaussian."""
    n0 = len(load_cov_spectrum(base_key(key))[0])
    g = np.random.default_rng(gauss_seed(key, rows)).standard_normal((rows.stop - rows.start, n0))
    if key["gauss"] == "full":
        return g @ factor(key)
    return g * np.sqrt(variances(key))
