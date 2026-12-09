import numpy as np
import scipy.linalg

from NTK_spectrum import EPS, N_STD, kernel_matrix, ntk, ntk_diag, set_blas_threads, standardizer

P_MAX, N_TEST, RUNS = 100_000, 200_000, 10


def krr_rows(r):
    """Rows of KRR run r in the KRR feature file: (training rows, test rows), two slices.

    Run r = 0, ..., RUNS - 1 takes P_MAX + N_TEST consecutive rows: P_MAX training events,
    then N_TEST test events.
    """
    start = r * (P_MAX + N_TEST)
    return slice(start, start + P_MAX), slice(start + P_MAX, start + P_MAX + N_TEST)


def KRRrun_inputFeatures(feature_path, std_path, r):
    """The inputs of KRR run r, its training and its test events from the KRR feature file at
    feature_path: two arrays.

    Each column is shifted and scaled by its mean and standard deviation over the standardization
    rows (the first N_STD) of the spectra's feature file at std_path, so the KRR kernel is the
    spectra's kernel. mmap_mode="r" reads from disk only the rows that are used.
    """
    F = np.load(feature_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(F), f"{feature_path} has {len(F)} rows, run {r} needs {test.stop}"
    mean, sd = standardizer(np.load(std_path, mmap_mode="r")[:N_STD])
    return (F[train] - mean) / sd, (F[test] - mean) / sd


def KRRrun_targets(target_path, std_target_path, r):
    """The labels of KRR run r, y - y_mean on its training and its test events: two arrays.

    y: the target file at target_path, one value per row of the KRR feature file. y_mean: the
    target's mean over the standardization rows (the first N_STD) of the spectra's target file at
    std_target_path, as in save_tails.
    """
    y = np.load(target_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(y), f"{target_path} has {len(y)} rows, run {r} needs {test.stop}"
    y_mean = np.load(std_target_path, mmap_mode="r")[:N_STD].mean()
    return y[train] - y_mean, y[test] - y_mean


def checkpoints(P_max=P_MAX, per_decade=60):
    """Training sizes P' where the learning curve is read: geometric, per_decade per decade from 1
    to P_max (included), rounded to distinct integers."""
    grid = np.geomspace(1, P_max, round(np.log10(P_max) * per_decade) + 1)
    return np.unique(np.round(grid).astype(int))


def cholesky_train(X, depth=4, threads=1):
    """K_P = L L^T, K_P[a, b] = K(x_a, x_b) over the P training events (rows of X): (L, rho).

    L: lower triangular, in K_P's memory (LAPACK dpotrf). rho[a] = L_aa^2 / K(x_a, x_a): sin^2 of the
    angle between x_a and the span of the events before it (in the kernel's feature space), i.e. how
    much x_a adds.
    """
    set_blas_threads(1)
    K = kernel_matrix(X, depth, threads, over_N=False)
    set_blas_threads(threads)
    L, info = scipy.linalg.lapack.dpotrf(K.T, lower=True, overwrite_a=True)
    assert info >= 0, f"dpotrf: argument {-info} is illegal"
    assert info == 0, f"K_P is not positive definite in float64 at event {info - 1}"
    rho = np.diagonal(L) ** 2 / ntk_diag(X, depth)
    # L_aa^2 = K(x_a, x_a) - sum_{b<a} L_ab^2 adds a terms, a <= P, each rounded by at most EPS relative,
    # and the sum is at most K(x_a, x_a): rho[a] is off by at most a EPS <= P EPS (an upper bound). If
    # this fires, compare rho[a] with a EPS and with sqrt(a) EPS, the typical error (roundings of
    # random sign add like a random walk).
    assert rho.min() > len(X) * EPS, f"rho = {rho.min():.1e} at event {rho.argmin()}, within rounding of 0"
    return L, rho


def train_labels(L, y_train):
    """z = L^{-1} y_train, the labels' half of f_P'(x) = sum_{a <= P'} w_a(x) z_a: shape (P,).
    L: the lower triangular factor of cholesky_train; y_train: the centred training labels."""
    return scipy.linalg.solve_triangular(L, y_train, lower=True, check_finite=False)


def test_errors(L, X_train, X_test, P_array, target, z=None, y_test=None, depth=4):
    """Each test event's squared error at the training sizes P' in P_array: shape (len(P_array), n).
    target "thrust": (f_P'(x_i) - y_i)^2, f_P'(x_i) = sum_{a <= P'} w_a(x_i) z_a (needs z and y_test);
    target "K-random": K(x_i, x_i) - sum_{a <= P'} w_a(x_i)^2, the squared error averaged over random
    targets drawn with covariance K.

    x_i: rows of X_test (n), y_test their centred labels; w(x_i) = L^{-1} k(x_i), k_a(x_i) = K(x_i, x_a),
    x_a: rows of X_train. Each sum over a is built up in steps: at each P', the terms of the training
    events since the previous P' are added.
    """
    assert target in ("thrust", "K-random"), target
    k = ntk(X_test, X_train, depth).T  # (P, n), in the memory order LAPACK wants
    W = scipy.linalg.solve_triangular(L, k, lower=True, overwrite_b=True, check_finite=False)
    Kxx = ntk_diag(X_test, depth)
    total, err = np.zeros(len(X_test)), np.empty((len(P_array), len(X_test)))
    start = 0
    for j, stop in enumerate(P_array):
        Wj = W[start:stop]
        if target == "thrust":
            total += z[start:stop] @ Wj
            err[j] = (total - y_test) ** 2
        elif target == "K-random":
            total += np.einsum("ai,ai->i", Wj, Wj)
            err[j] = Kxx - total
            # >= 0 in exact math; in float64 it may dip below 0 by its rounding, at most P' EPS K(x_i, x_i)
            assert (err[j] > -stop * EPS * Kxx).all(), f"K-random error < 0 beyond rounding at P' = {stop}"
        start = stop
    return err
