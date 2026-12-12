"""The NTK spectrum of a sample of events: the top eigenpairs on the GPU, the full spectrum on the CPU, and the tails.

For n standardized events x_1, ..., x_n (keys.py), the spectrum is the eigenvalues lambda_1 >= ... >= lambda_n of
K_ij = K(x_i, x_j) / n (K the NTK, ntk_gpu.py), with unit eigenvectors u_1, ..., u_n. The 1/n makes
(1/n) sum_j K(x_i, x_j) phi(x_j) the sample estimate of the integral of K(x_i, x') phi(x') over the event density,
so the lambda_k estimate the kernel's eigenvalues. A spectrum of n events is trusted for k <= trusted_k(n) = n/30.

A target f (a labelled target such as thrust, or the K-random target, keys.py) has power p_k = (u_k . f)^2 / n in
mode k and tail T(k) = sum_{j >= k} p_j; for the K-random target p_k = lambda_k exactly (averaged over its draws), so
its tail needs no eigenvectors.
"""

import numpy as np
import scipy.linalg

# cupy and ntk_gpu are imported inside the GPU functions, so that post_processing.py (CPU) can import this file

TRUST = 1 / 30


def trusted_k(N):
    """The number of modes a spectrum of N events is trusted for: int(N / 30) (Amir, 2026-12-07)."""
    return int(N * TRUST)


def spectrum_gpu(F, m, depth=4):
    """The m largest eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, and their unit eigenvectors, on the GPU.

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0); copied to the GPU as float64.
    m: the number of eigenpairs (trusted_k(n) for a sample).
    depth: the number of hidden layers (ntk_gpu).

    Output:
    lam: a numpy array (m,), lambda_1 >= ... >= lambda_m, eigenvalues of K / n.
    U: a numpy array (n, m), column k the unit eigenvector of lam[k] (sign arbitrary).

    Method: top_eigs_gpu on the panels of K itself; K and K / n have the same eigenvectors, so the eigenvalues are
    divided by n at the end.
    """
    import cupy as cp
    from ntk_gpu import kernel_panels_gpu

    K_panels = kernel_panels_gpu(cp.asarray(F, dtype=np.float64), depth)
    lam, U = top_eigs_gpu(K_panels, m)
    return lam / len(F), U


def spectrum_full(F, depth=4):
    """All n eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, largest first: a numpy array (n,).

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0).
    depth: the number of hidden layers (ntk_gpu).

    Method: K is built on the GPU in panels (kernel_panels_gpu), assembled in full in CPU memory (8 n^2 bytes: 80 GB
    at n = 1e5), and diagonalized by LAPACK's "evd" through scipy; the GPU holds no full diagonalization of this size.
    """
    import cupy as cp
    from ntk_gpu import kernel_panels_gpu

    K_panels = kernel_panels_gpu(cp.asarray(F, dtype=np.float64), depth)
    n = len(F)
    K = np.empty((n, n))
    for K_panel in K_panels:
        k0, b = n - len(K_panel), K_panel.shape[1]  # the panel's first column and its number of columns
        K[k0:, k0 : k0 + b] = cp.asnumpy(K_panel)  # the stored entries, rows k0, ..., n - 1
        K[k0 : k0 + b, k0 + b :] = K[k0 + b :, k0 : k0 + b].T  # their mirror images right of the top square
    K /= n
    # eigh works in K's own memory (overwrite_a) and skips the scan for NaNs; it returns increasing eigenvalues
    lam = scipy.linalg.eigh(K, eigvals_only=True, overwrite_a=True, check_finite=False, driver="evd")
    return lam[::-1]


def top_eigs_gpu(K_panels, m, tol=1e-13, seed=0, max_columns=None, check_columns=512):
    """The m largest eigenvalues of a symmetric positive semi-definite P x P matrix K and their unit eigenvectors, on the
    GPU, by block Krylov.

    Inputs:
    K_panels: K's lower triangle as panels (kernel_panels_gpu).
    m: the number of eigenpairs.
    tol: when to stop: once every residual |K u_k - lambda_k u_k| is at most tol lambda_1. Each lambda_k is then
        within tol lambda_1 of an eigenvalue of K; u_k is less accurate where eigenvalues nearly touch.
    seed: the seed of the random start vectors (another seed: the same results within tol, eigenvectors up to sign).
    max_columns: the largest basis allowed; the method stops with an error if the residuals are still above tol there.
        Default max(6 m, 30 b), b the block size, at most P.
    check_columns: how many residuals are computed at once; sets memory, not results.

    Output:
    lam: a numpy array (m,), lambda_1 >= ... >= lambda_m, the eigenvalues of K itself.
    U: a numpy array (P, m), column k the unit eigenvector of lam[k] (sign arbitrary).

    Method: an orthonormal basis Q of the span of V, K V, K^2 V, ... (V: b random vectors) is grown b columns at a
    time, and K is diagonalized inside that span (H = Q^T K Q, the Rayleigh-Ritz method); repeated multiplication by K
    grows the large-eigenvalue directions fastest, so the top m eigenpairs converge once the basis is a few times m.
    """
    import cupy as cp
    from ntk_gpu import panels_matvec_gpu

    P = len(K_panels[0])  # panel 0 holds all the rows of K
    b = min(256, max(16, m // 10 // 16 * 16))  # the block size: about m / 10, a multiple of 16, from 16 to 256
    d_max = min(P, max_columns or max(6 * m, 30 * b))
    # The basis Q, filled b columns at a time, and H = Q^T K Q on the filled part. order="F" (column after column in
    # memory) makes the filled part Q[:, :d] one contiguous block, so products with it need no copy.
    Q = cp.empty((P, d_max), order="F")
    H = cp.empty((d_max, d_max))
    V, _ = cp.linalg.qr(cp.asarray(np.random.default_rng(seed).standard_normal((P, b))))  # b orthonormal columns
    # d: the number of basis columns filled; d_check: the basis size at which the residuals are next checked. A check
    # multiplies K by all m vectors, as much work as m more basis columns, so checks are spaced out: at 3 m, 3.5 m, ...
    d, d_check = 0, 3 * m
    while True:
        W = panels_matvec_gpu(K_panels, V)  # K times the newest block
        Q[:, d : d + b] = V
        H[: d + b, d : d + b] = Q[:, : d + b].T @ W  # H's new columns: Q^T K V
        H[d : d + b, :d] = H[:d, d : d + b].T  # and its new rows, by symmetry
        d += b
        if d >= d_check or d + b > d_max:
            # Rayleigh-Ritz: the eigenpairs of H (cupy's eigh gives them in increasing order); the eigenvectors s of
            # H for the top m theta, turned into vectors of length P by u = Q s
            theta, S = cp.linalg.eigh(H[:d, :d])
            lam, U = theta[::-1][:m], Q[:, :d] @ S[:, ::-1][:, :m]
            # each residual |K u_k - lam_k u_k|, check_columns at a time; the norms on the host (cupy's reductions
            # can fail to compile with our CUDA 12.6)
            res = np.concatenate([
                np.linalg.norm(cp.asnumpy(panels_matvec_gpu(K_panels, U[:, c : c + check_columns])
                                          - U[:, c : c + check_columns] * lam[c : c + check_columns]), axis=0)
                for c in range(0, m, check_columns)])
            if res.max() <= tol * float(lam[0]):
                return cp.asnumpy(lam), cp.asnumpy(U)
            d_check += m // 2
        assert d + b <= d_max, f"no convergence with {d} basis columns (max_columns = {d_max})"
        # The next block: K V made orthogonal to all d basis columns, then orthonormal (QR). Done twice: when much of
        # K V already lies in the span of Q, what one pass leaves is small, and that pass's rounding errors along Q
        # (about 1e-16 |K V|) are not small next to it. QR scales the leftover up to unit length, and the errors with
        # it, into real overlaps with Q. The second pass removes them.
        for _ in range(2):
            W -= Q[:, :d] @ (Q[:, :d].T @ W)
        V, _ = cp.linalg.qr(W)


def target_power(U, y, y_mean=0.0):
    """p_k = (u_k . (y - y_mean))^2 / n, the target's power in each mode k of U: a numpy array (U.shape[1],).

    Inputs:
    U: the unit eigenvectors u_k as columns, (n, m), largest lambda_k first.
    y: the target's values on the same n events, (n,).
    y_mean: the target's mean over the standardization rows (keys.py), so that y - y_mean is centred.

    Method: phi_k(x_i) = sqrt(n) u_ik has mean square 1 over the events, so u_k . y / sqrt(n) estimates the integral
    of phi_k f, and p_k is its square; with all n eigenvectors, sum_k p_k = mean((y - y_mean)^2).
    """
    return (U.T @ (y - y_mean)) ** 2 / len(y)


def tail_from_head(p, total):
    """T(k) = total - sum_{j < k} p_j for k = 1, ..., len(p): the tail from the head p_1, ..., p_m and the total sum.

    Inputs:
    p: the powers p_1, ..., p_m of the top m modes (target_power, or the eigenvalues for the K-random target).
    total: sum of all n powers: mean((y - y_mean)^2) for a labelled target, the trace mean(K(x, x)) for K-random.

    Method: the n modes are an orthonormal basis, so the tail is the total minus the head, and the head needs only
    the top modes; T(m) is small next to total, so rounding costs it about 1e-16 total in absolute terms.
    """
    return total - np.concatenate([[0.0], np.cumsum(p)[:-1]])


def tail_sum(p):
    """T(k) = sum_{j >= k} p_j for k = 1, ..., len(p), from all n powers: a numpy array (n,).

    Method: summed from the smallest mode up, so that the small tail is not lost in rounding.
    """
    return np.cumsum(p[::-1])[::-1]
