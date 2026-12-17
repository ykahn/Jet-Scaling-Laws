"""The covariance of a key's inputs: the eigenvalues of the covariance of its standardized features, sample by sample,
and one factor R of the covariance of all the samples' rows together, R^T R = C.

Both are ingredients of the Gaussian counterparts of an event type (gaussian.py): the m-Gaussian keeps the top m
eigenvalues (averaged over the samples), the full Gaussian the whole covariance through R. They are computed on the first
COV_N rows of each of the NTK_SAMPLES samples of the row table's largest size (keys.sample_slices), so no block is added
to the row table. For the spectra each sample is centred on its own mean; for R the stacked rows are centred on their
common mean.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode, so that this file imports its modules from anywhere

from keys import NTK_SAMPLES, NTK_SIZES, paths, sample_slices, save_atomic, standardization, standardized_rows  # noqa: E402

COV_N = 40_000  # events per sample of the covariance


def cov_eigenvalues(X):
    """The eigenvalues of the covariance of the rows of X, largest first: an array (n0,).

    Inputs:
    X: (n, n0), one event per row.

    Output: lambda_1 >= ... >= lambda_n0 of the covariance about X's own mean, with 1/n (population normalization),
    from the singular values sigma of the centred X: lambda = sigma^2 / n. The SVD gives each sigma to about EPS sigma_1,
    so eigenvalues below EPS^2 lambda_1 are rounding.
    """
    return np.linalg.svd(X - X.mean(axis=0), compute_uv=False) ** 2 / len(X)


def cov_name(n):
    """The file name of the covariance spectra of samples of n events: cov_N<n>.npz, in paths(key)["cov"]."""
    return f"cov_N{n}.npz"


def cov_factor(X):
    """An upper-triangular factor R (n0, n0) of the covariance of the rows of X, R^T R = C, C the covariance about X's
    own mean with 1/n: the R of the QR decomposition of the centred X / sqrt(n). A row x = z R, z standard normal in n0
    dimensions, has the covariance C."""
    return np.linalg.qr((X - X.mean(axis=0)) / np.sqrt(len(X)), mode="r")


def save_cov_spectrum(key, n=COV_N):
    """The covariance spectra of the key's NTK_SAMPLES samples of n standardized events, and the factor R of the
    covariance of all of them together.

    Output: cov_N<n>.npz in paths(key)["cov"], holding lam (NTK_SAMPLES, n0): row s is the spectrum of sample s
    (cov_eigenvalues); R (n0, n0): cov_factor of the NTK_SAMPLES x n rows stacked; and n. Skipped if it exists.

    Method: sample s is the first n rows of NTK sample s of the largest size in NTK_SIZES (keys.sample_slices),
    standardized as every stage standardizes (keys.standardized_rows).
    """
    out = paths(key)["cov"] / cov_name(n)
    if out.exists():
        print(out, "exists, skipped")
        return
    assert n <= NTK_SIZES[0], (n, NTK_SIZES[0])
    mean, sd, _ = standardization(key)  # the features' standardization; no labels are read
    samples = []
    for s in range(NTK_SAMPLES):
        rows = sample_slices(NTK_SIZES[0], s)[0]
        samples.append(standardized_rows(key, slice(rows.start, rows.start + n), mean, sd, {})[0])
    lam = np.array([cov_eigenvalues(X) for X in samples])
    R = cov_factor(np.concatenate(samples))
    out.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(np.savez, out, lam=lam, R=R, n=n)
    print(out)


def load_cov_spectrum(key, n=COV_N):
    """The saved covariance spectra of the key (save_cov_spectrum): an array (NTK_SAMPLES, n0), one sample per row."""
    with np.load(paths(key)["cov"] / cov_name(n)) as f:
        return f["lam"]


def load_cov_factor(key, n=COV_N):
    """The saved factor R of the key's covariance (save_cov_spectrum): an array (n0, n0), R^T R = C."""
    with np.load(paths(key)["cov"] / cov_name(n)) as f:
        return f["R"]
