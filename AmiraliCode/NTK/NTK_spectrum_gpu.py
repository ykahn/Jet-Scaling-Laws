import cupy as cp
import numpy as np

from NTK_gpu import panels_matvec_gpu


def top_eigs_gpu(K_panels, m, tol=1e-13, seed=0, max_columns=None, check_columns=512):
    """The m largest eigenvalues of a symmetric P x P matrix K and their unit eigenvectors, on the GPU, by block
    Krylov: the GPU twin of spectrum(F, vectors=m) in NTK_spectrum.py, for the top m eigenpairs only.

    Inputs: K_panels: K's lower triangle as panels (kernel_panels_gpu in NTK_gpu.py), K positive semi-definite (the
    NTK matrix). m: the number of eigenpairs (N/30 for a spectrum: trusted_k(N)). tol: when to stop. The residual of
    an approximate eigenpair (lambda_k, u_k), with u_k a unit vector, is |K u_k - lambda_k u_k|; it is zero for an
    exact eigenpair. The method stops once every residual is at most tol lambda_1. Each lambda_k is then within
    tol lambda_1 of an eigenvalue of K: an absolute error, so the relative error of lambda_k can be up to
    tol lambda_1 / lambda_k, largest for the small eigenvalues near k = m (a bound; the real error is often much
    smaller). The sine of the angle between u_k and the true eigenvector is at most tol lambda_1 over the distance
    from lambda_k to the nearest other eigenvalue: u_k is less accurate where eigenvalues nearly touch. seed: the seed
    of the random start vectors; another seed gives the same eigenvalues to within tol lambda_1, and the same
    eigenvectors up to sign and to within the bound above. max_columns: the largest number of basis columns allowed.
    The default is max(6 m, 30 b), b the block size, and never more than P; at P = 1e5 (m = 3333, b = 256) that is
    2e4 columns: the basis Q then takes 8 x 1e5 x 2e4 bytes = 16 GB of GPU memory, and H 3.2 GB more. If the
    residuals are still above tol at that size, the method stops with an error. check_columns: how many residuals are
    computed at once; it sets the memory used, not the results.
    Output: (lam, U), numpy arrays. lam: shape (m,), lambda_1 >= ... >= lambda_m, eigenvalues of K itself (for a
    spectrum, divide by N: the spectrum's matrix is K / N). U: shape (P, m), its column k the unit eigenvector of
    lam[k] (its sign is arbitrary, as with LAPACK).

    The method (block Krylov with full reorthogonalization). Start from b random vectors V (b = the block size, about
    m / 10, from 16 to 256; working b vectors at a time keeps the GPU busy with matrix-matrix products, and resolves
    eigenvalues that nearly coincide). Build an orthonormal basis Q of the span of V, K V, K^2 V, ..., b columns at a
    time: the next block is K times the last one, made orthogonal to all earlier columns (Gram-Schmidt: subtract the
    parts along the earlier columns; done twice, see the comment in the code) and orthonormal (QR). H = Q^T K Q is K
    written in the basis Q (H[i, j] = q_i . K q_j), a d x d matrix for d basis columns. Diagonalizing it is the
    variational method of quantum mechanics, a Hamiltonian diagonalized in a truncated basis (in linear algebra:
    Rayleigh-Ritz). Each eigenpair (theta, s) of H gives an approximate eigenpair (theta, u = Q s) of K; the k-th
    largest theta is at most the k-th largest eigenvalue of K, and rises toward it as the span grows. Repeated
    multiplication by K grows the large-eigenvalue directions fastest, so the top ones converge first: the top m
    converge once d is a few times m (between 3.07 m and 3.65 m at N = 8e4, in the GPU-vs-CPU spectrum study
    "NTK GPUvCPU"). The residuals are checked at the first d past 3 m, 3.5 m, 4 m, ... (d grows b columns at a time),
    and at the largest basis allowed. A check multiplies K by all m vectors, as much work as m more basis columns,
    which is why checks are spaced out.
    """
    P = len(K_panels[0])  # panel 0 holds all the rows of K
    b = min(256, max(16, m // 10 // 16 * 16))  # the block size: about m / 10, a multiple of 16, from 16 to 256
    d_max = min(P, max_columns or max(6 * m, 30 * b))
    # The basis Q, filled b columns at a time, and H = Q^T K Q on the filled part. order="F" (column after column in
    # memory) makes the filled part Q[:, :d] one contiguous block, so products with it need no copy.
    Q = cp.empty((P, d_max), order="F")
    H = cp.empty((d_max, d_max))
    V, _ = cp.linalg.qr(cp.asarray(np.random.default_rng(seed).standard_normal((P, b))))  # b orthonormal columns
    # d: the number of basis columns filled; d_check: the basis size at which the residuals are next checked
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
