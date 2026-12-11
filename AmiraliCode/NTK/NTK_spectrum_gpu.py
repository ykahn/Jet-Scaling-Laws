from pathlib import Path

import cupy as cp
import numpy as np

from NTK_gpu import kernel_panels_gpu, panels_matvec_gpu
from NTK_spectrum import (SIZES, NTKsample_inputFeatures, save_random_tails_pj_equals_lambdaj_method, save_tails,
                          trusted_k)


def top_eigs_gpu(K_panels, m, tol=1e-13, seed=0, max_columns=None, check_columns=512):
    """The m largest eigenvalues of a symmetric P x P matrix K and their unit eigenvectors, on the GPU, by block
    Krylov.
    Elaboration: the GPU twin of spectrum(F, vectors=m) in NTK_spectrum.py, for the top m eigenpairs only.

    Inputs:
    K_panels: K's lower triangle as panels (kernel_panels_gpu in NTK_gpu.py).
        Elaboration: K must be positive semi-definite, as the NTK matrix is.
    m: the number of eigenpairs (N/30 for a spectrum: trusted_k(N)).
    tol: when to stop: once every residual |K u_k - lambda_k u_k| is at most tol lambda_1.
        Elaboration: the residual of an approximate eigenpair (lambda_k, u_k), u_k a unit vector, is zero for an exact
        eigenpair. Each lambda_k is then within tol lambda_1 of an eigenvalue of K: an absolute error, so the relative
        error of lambda_k can be up to tol lambda_1 / lambda_k, largest for the small eigenvalues near k = m (a bound;
        the real error is often much smaller). The sine of the angle between u_k and the true eigenvector is at most
        tol lambda_1 over the distance from lambda_k to the nearest other eigenvalue: u_k is less accurate where
        eigenvalues nearly touch.
    seed: the seed of the random start vectors.
        Elaboration: another seed gives the same eigenvalues to within tol lambda_1, and the same eigenvectors up to
        sign and to within the bound under tol.
    max_columns: the largest number of basis columns allowed; past it, the method stops with an error.
        Elaboration: the error comes if the residuals are still above tol at that size. The default is max(6 m, 30 b),
        b the block size, and never more than P. At P = 1e5 (m = 3333,
        b = 256) that is 2e4 columns: the basis Q then takes 8 x 1e5 x 2e4 bytes = 16 GB of GPU memory, and H 3.2 GB
        more.
    check_columns: how many residuals are computed at once; it sets the memory used, not the results.

    Output:
    lam: a numpy array of shape (m,), lambda_1 >= ... >= lambda_m, the eigenvalues of K itself.
        Elaboration: for a spectrum, divide by N: the spectrum's matrix is K / N.
    U: a numpy array of shape (P, m), its column k the unit eigenvector of lam[k] (sign arbitrary, as with LAPACK).

    Method: build an orthonormal basis Q of the span of V, K V, K^2 V, ... (V: b random vectors), and diagonalize K
    inside that span; its top m eigenpairs converge to K's as the span grows.
    Elaboration: b is the block size, about m / 10, from 16 to 256; working b vectors at a time keeps the GPU busy
    with matrix-matrix products, and resolves eigenvalues that nearly coincide. Q grows b columns at a time: the next
    block is K times the last one, made orthogonal to all earlier columns (Gram-Schmidt: subtract the parts along the
    earlier columns; done twice, see the comment in the code) and orthonormal (QR). H = Q^T K Q is K written in the
    basis Q (H[i, j] = q_i . K q_j), a d x d matrix for d basis columns. Diagonalizing it is the variational method
    of quantum mechanics, a Hamiltonian diagonalized in a truncated basis (in linear algebra: Rayleigh-Ritz). Each
    eigenpair (theta, s) of H gives an approximate eigenpair (theta, u = Q s) of K; the k-th largest theta is at most
    the k-th largest eigenvalue of K, and rises toward it as the span grows. Repeated multiplication by K grows the
    large-eigenvalue directions fastest, so the top ones converge first: the top m converge once d is a few times m
    (between 3.07 m and 3.65 m at N = 8e4, in the GPU-vs-CPU spectrum study "NTK GPUvCPU"). The residuals are checked
    at the first d past 3 m, 3.5 m, 4 m, ... (d grows b columns at a time), and at the largest basis allowed. A check
    multiplies K by all m vectors, as much work as m more basis columns, which is why checks are spaced out.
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


def spectrum_gpu(F, m, depth=4):
    """The m largest eigenvalues of K_ij = K(x_i, x_j) / N over the N events x_i = F[i], and their unit eigenvectors,
    on the GPU.
    Elaboration: spectrum(F, depth, vectors=m) (NTK_spectrum.py) on the GPU. The eigenpairs come from top_eigs_gpu
    (block Krylov), not from LAPACK: each eigenvalue is within 1e-13 lambda_1 of an exact one (top_eigs_gpu's default
    tol; the bound is relative to lambda_1, so it is the same for K and K / N), and an eigenvector's sign can differ
    from spectrum's.

    Inputs:
    F: the N events, standardized (as by NTKsample_inputFeatures), one per row: a numpy or cupy array (N, n0).
        Elaboration: n0 = 337 for efpV3D20; F is copied to the GPU as float64.
    m: the number of eigenpairs (trusted_k(N) for a sample's trusted range).
    depth: the number of hidden layers of the ReLU network whose NTK this is.

    Output:
    lam: a numpy array of shape (m,), lambda_1 >= ... >= lambda_m, eigenvalues of K / N.
    U: a numpy array of shape (N, m), its column k the unit eigenvector of lam[k] (sign arbitrary).
    """
    K_panels = kernel_panels_gpu(cp.asarray(F, dtype=np.float64), depth)  # K itself, not K / N
    lam, U = top_eigs_gpu(K_panels, m)
    return lam / len(F), U  # the eigenvalues of K / N (K and K / N have the same eigenvectors)


def save_spectra_gpu(feature_path, N, s, depth=4):
    """The top m = trusted_k(N) eigenvalues and eigenvectors of sample s of size N and of its half, on the GPU, saved
    in files ending in _gpu.
    Elaboration: save_spectra(feature_path, N, s, depth, vectors=True) (NTK_spectrum.py) on the GPU, with two
    differences: only the top m eigenvalues are saved (save_spectra saves all n), and the file names end in _gpu,
    which keeps them apart from the CPU's files (ending in _cpu). The tails come from these files by save_tails and
    save_random_tails_pj_equals_lambdaj_method with device="gpu" (NTK_spectrum.py); code that sums all n eigenvalues
    (tail_samples in post_processing_specs.py) cannot use them.

    Inputs:
    feature_path: the feature file data/features/<feature type>/<set>.npy.
        Elaboration: its first N_STD rows set the standardization; sample s of size N and its half are the rows
        rows(N, s) (N_STD, SIZES, SAMPLES and rows are in NTK_spectrum.py).
    N: the sample size, one of SIZES.
    s: the sample, 0, ..., SAMPLES - 1.
    depth: the number of hidden layers of the ReLU network whose NTK this is.

    Output: nothing returned; for the sample (n = N) and its half (n = N/2), two files named L<depth>_N<n>_s<s>_gpu.npy.
        Elaboration: in data/spectra/<feature type>/<set>/, lambda_1 >= ... >= lambda_m, the m largest eigenvalues of
        K(x_i, x_j) / n over that sample's n events, shape (m,); in data/eigvecs/<feature type>/<set>/, their unit
        eigenvectors as the columns of an (n, m) array. Here m = trusted_k(N) = int(N/30) for both (2666 at
        N = 80,000), so the half gets about twice its own trusted range int(N/60), as in save_spectra, and the sample
        and its half can be combined up to k = m (Richardson: 2 lambda_k(N) - lambda_k(N/2)). If both files of a pair
        exist, the pair is skipped; if only one exists, both are computed again.
    """
    assert N // 2 not in SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    feature_path = Path(feature_path)
    # data/spectra/<feature type>/<set>/ and data/eigvecs/<feature type>/<set>/, next to data/features/
    spec_dir = feature_path.parents[2] / "spectra" / feature_path.parent.name / feature_path.stem
    vec_dir = feature_path.parents[2] / "eigvecs" / feature_path.parent.name / feature_path.stem
    spec_dir.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)
    for X in NTKsample_inputFeatures(feature_path, N, s):  # the sample, then its half
        name = f"L{depth}_N{len(X)}_s{s}_gpu.npy"
        if (spec_dir / name).exists() and (vec_dir / name).exists():
            print(spec_dir / name, "and its eigenvectors exist, skipped")
            continue
        lam, U = spectrum_gpu(X, trusted_k(N), depth)
        np.save(spec_dir / name, lam)
        np.save(vec_dir / name, U)
        print(spec_dir / name, vec_dir / name)


if __name__ == "__main__":
    # Command line: for each sample s and size N, the GPU spectrum of the sample and of its half (save_spectra_gpu),
    # then their tails from these _gpu files: the random target's, and each --targets file's (used by
    # NTK_spectra_gpu.sbatch)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--N", type=int, nargs="+", required=True)
    parser.add_argument("--s", type=int, nargs="+", required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--targets", nargs="*", default=[])
    parser.add_argument("--no-centre", action="store_true")
    a = parser.parse_args()
    for s in a.s:
        for N in a.N:
            save_spectra_gpu(a.features, N, s, a.depth)
            save_random_tails_pj_equals_lambdaj_method(a.features, N, s, a.depth, device="gpu")
            for target in a.targets:
                save_tails(a.features, target, N, s, a.depth, centre=not a.no_centre, device="gpu")
