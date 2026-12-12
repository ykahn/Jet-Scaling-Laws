"""LEGACY: the NTK, its spectrum and the tails on the CPU, on the old event layout (data/features/<set>.npy). Nothing live
imports this file; the live code is ntk_gpu.py, spectrum.py and pipeline.py (Amir, 2026-12-11: "lets name the ntk cpu
file LEGACY_ntk_cpu and we stop using it"). Kept as the record of the CPU-versus-GPU checks of 2026-12-09 and -10: ntk_gpu
reproduces ntk bit for bit, and the GPU spectra agree with these to rounding. The file is the old NTK/NTK_spectrum.py
unchanged; it lives in ETC/ with the experiments.
"""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg

EPS = 2.0**-53  # float64 rounding: one operation is off by at most EPS relative (1.1e-16)


def standardizer(X_std):
    mean, sd = X_std.mean(axis=0), X_std.std(axis=0)
    assert (sd > 1e-12 * np.abs(mean)).all(), "constant column"
    return mean, sd


N_STD = 1_000_000
SIZES = (80_000, 10_000, 3_000, 1_000)
SAMPLES = 10
TRUST = 1 / 30


def trusted_k(N):
    """By default a spectrum of N events is trusted for k <= N/30 (Amir, 2026-12-07)."""
    return int(N * TRUST)


def rows(N, s):
    """Rows of sample s of size N in the feature file, and of its half-size sample: two slices.

    Rows 0, ..., N_STD - 1 are the standardization set. Then, for each N in SIZES and
    s = 0, ..., SAMPLES - 1 in that order: N rows (sample s of size N), then N/2 rows (its half).
    """
    before = sum(SAMPLES * (n + n // 2) for n in SIZES[: SIZES.index(N)])
    start = N_STD + before + s * (N + N // 2)
    return slice(start, start + N), slice(start + N, start + N + N // 2)


SW2, SB2 = 2.0, 0.1


def arccos_relu(Sigma12, Sigma11, Sigma22, offset=None):
    """The two Gaussian averages of one ReLU layer, for every pair of events (x, x').

    Sigma12: (n, n') matrix Sigma(x, x'); Sigma11: (n,) Sigma(x, x); Sigma22: (n',) Sigma(x', x').
    cos theta = Sigma12 / sqrt(Sigma11 Sigma22). Returns, each (n, n'):
    relu_relu = <relu(u) relu(u')> = sqrt(Sigma11 Sigma22) (sin theta + (pi - theta) cos theta)/2pi
    step_step = <step(u) step(u')> = (pi - theta) / 2pi, the chance that u and u' are both positive,
    (u, u') a centred Gaussian pair with covariance Sigma; step = relu' (1 if u > 0, else 0).
    offset: x' number a + offset is the same event as x number a (see ntk), or None. For those
    pairs cos theta = 1 is set exactly (see the comment below).
    """
    norm = np.sqrt(np.outer(Sigma11, Sigma22))
    cos = np.clip(Sigma12 / norm, -1.0, 1.0)
    # In our calculations we set cos theta = 1 by hand for an event with itself, since otherwise
    # the rounding error would enter as its square root: the computed ratio is 1 - delta with
    # delta ~ 1e-16, and arccos(1 - delta) ~ sqrt(2 delta) ~ 1e-8. Alternatively, one can make the
    # calculation more robust by tracking 1 - cos theta in the recursion instead of cos theta;
    # that would also help pairs of different events at tiny angles.
    if offset is not None:
        np.fill_diagonal(cos[:, offset:], 1.0)  # the pairs (a, a + offset)
    theta = np.arccos(cos)
    relu_relu = norm * (np.sqrt(1 - cos**2) + (np.pi - theta) * cos) / (2 * np.pi)
    step_step = (np.pi - theta) / (2 * np.pi)
    return relu_relu, step_step


def ntk(X1, X2, depth=4, sw2=SW2, sb2=SB2, offset=None):
    """NTK matrix K(x, x') of a ReLU network with `depth` hidden layers; x: rows of X1, x': of X2.

    X1: (n, n0), X2: (n', n0), standardized events; n0 = X1.shape[1], the features per event (337).
    Start:      Sigma(x, x') = sw2 x.x' / n0 + sb2,  K = Sigma
    Each layer: Sigma(x, x') = sw2 relu_relu + sb2,  K = K sw2 step_step + Sigma
    On the diagonal theta = 0, so Sigma(x, x) becomes sw2 Sigma(x, x) / 2 + sb2.
    offset: when X1 is a block of X2's rows, X1[a] = X2[a + offset]; the pairs of an event with
    itself then get theta = 0 exactly (arccos_relu). None: no event is in both.
    Returns K, (n, n').
    """
    n0 = X1.shape[1]
    Sigma12 = sw2 * (X1 @ X2.T) / n0 + sb2
    Sigma11 = sw2 * np.einsum("ij,ij->i", X1, X1) / n0 + sb2
    Sigma22 = sw2 * np.einsum("ij,ij->i", X2, X2) / n0 + sb2
    K = Sigma12.copy()
    for _ in range(depth):
        relu_relu, step_step = arccos_relu(Sigma12, Sigma11, Sigma22, offset)
        Sigma12 = sw2 * relu_relu + sb2
        Sigma11, Sigma22 = sw2 * Sigma11 / 2 + sb2, sw2 * Sigma22 / 2 + sb2
        K = K * sw2 * step_step + Sigma12
    return K


def ntk_diag(X, depth=4, sw2=SW2, sb2=SB2):
    """K(x, x) of each event x, a row of X (n, n0): shape (n,). The theta = 0 formulas of ntk:
    Sigma(x, x) = sw2 x.x / n0 + sb2, K = Sigma; each layer: Sigma -> sw2 Sigma / 2 + sb2, K -> K sw2 / 2 + Sigma.
    """
    Sigma = sw2 * np.einsum("ij,ij->i", X, X) / X.shape[1] + sb2
    K = Sigma.copy()
    for _ in range(depth):
        Sigma = sw2 * Sigma / 2 + sb2
        K = K * sw2 / 2 + Sigma
    return K


def kernel_matrix(F, depth=4, threads=1, rows=100, over_N=True):
    """K_ij := K(x_i, x_j) / N over the N events of F (N, n0), standardized: shape (N, N).

    The 1/N makes (1/N) sum_j K(x_i, x_j) phi(x_j) the sample estimate of the integral of
    K(x_i, x') phi(x') over the event density, so the eigenvalues of K_ij estimate the lambda_k.
    Filled `rows` rows at a time: block(i) is rows i, ..., i + rows - 1 against all N events.
    `threads` blocks run at once (numpy releases Python's lock in its array work, so they run in
    parallel); each block writes its own rows of K, so the result does not depend on `threads`.
    over_N=False: K(x_i, x_j) itself, without the 1/N (for KRR).
    """
    N = len(F)
    K = np.empty((N, N))

    def block(i):
        K[i : i + rows] = ntk(F[i : i + rows], F, depth, offset=i) / (N if over_N else 1)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, N, rows)))
    return K


def set_blas_threads(n):
    """Sets the threads of the math library (BLAS/LAPACK) to n; returns the number now set.

    On Rorqual numpy and scipy call it through FlexiBLAS; the copy numpy loaded is found in
    /proc/self/maps (Rorqual also offers another FlexiBLAS version, whose unloaded copy crashes
    when called). Returns None without FlexiBLAS (the PC: there OPENBLAS_NUM_THREADS sets it).
    """
    loaded = sorted({line.split()[-1] for line in open("/proc/self/maps") if "/libflexiblas.so" in line})
    if not loaded:
        return None
    lib = ctypes.CDLL(loaded[0])
    lib.flexiblas_set_num_threads(ctypes.c_int(n))
    return int(lib.flexiblas_get_num_threads())


def spectrum(F, depth=4, threads=1, driver="evd", vectors=0):
    """lambda_k(N), the eigenvalues of K_ij = K(x_i, x_j) / N, largest first: shape (N,).
    vectors = m > 0: instead lambda_1, ..., lambda_m and the unit eigenvectors u_1, ..., u_m, the
    columns of U (N, m); returns (lam, U). These come from LAPACK's "evr" with subset_by_index:
    "evd" with vectors needs a work array of about 2N^2 numbers, more than 32-bit LAPACK can
    index (2^31) once N > 32,000.

    Filling K: `threads` blocks at once, 1 BLAS thread each; eigh: `threads` BLAS threads.
    eigh(K.T, overwrite_a=True) lets LAPACK work in K's own memory: K is symmetric, so K.T is
    the same matrix in the memory layout LAPACK wants, and no second N x N copy is made (51 GB at
    N = 80,000). check_finite=False skips a scan for NaNs. driver "evd": the LAPACK method of our
    Rorqual runs. eigh returns increasing eigenvalues; [::-1] makes lam[0] = lambda_1.
    """
    set_blas_threads(1)
    K = kernel_matrix(F, depth, threads)
    set_blas_threads(threads)
    if not vectors:
        lam = scipy.linalg.eigh(
            K.T, eigvals_only=True, overwrite_a=True, check_finite=False, driver=driver
        )
        return lam[::-1]
    N = len(K)
    lam, U = scipy.linalg.eigh(
        K.T, subset_by_index=[N - vectors, N - 1], overwrite_a=True, check_finite=False, driver="evr"
    )
    return lam[::-1], U[:, ::-1]


def tail_sum(p):
    """T(k) = sum_{j >= k} p_j for k = 1, ..., len(p): shape (len(p),); p[0] is p_1.

    Summed from the last mode up, smallest terms first, so the small tail is not lost in rounding.
    """
    return np.cumsum(p[::-1])[::-1]


def target_power(U, y, y_mean=0.0):
    """p_k = (u_k . (y - y_mean))^2 / N, the target's power in mode k: shape (U.shape[1],).

    U: (N, n) unit eigenvectors u_k of K_ij = K(x_i, x_j) / N as columns, largest lambda_k first;
    y: (N,) target values y_i = f(x_i) on the same events. phi_k(x_i) = sqrt(N) u_ik has mean
    square 1 over the events, so (1/N) sum_i phi_k(x_i) y_i = u_k . y / sqrt(N) estimates the
    integral of phi_k f, and p_k is its square. With all N eigenvectors, sum_k p_k = mean(y^2).
    y_mean: the target's mean over the standardization rows (thrust), or 0 (random target).
    """
    return (U.T @ (y - y_mean)) ** 2 / len(y)


def NTKsample_inputFeatures(feature_path, N, s):
    """The inputs of NTK from sample s of size N and of its half, from the feature file at feature_path: two arrays.

    Each column is shifted and scaled by its mean and standard deviation over the standardization
    rows. mmap_mode="r" reads from disk only the rows that are used.
    """
    F = np.load(feature_path, mmap_mode="r")
    full, half = rows(N, s)
    assert half.stop <= len(F), f"{feature_path} has {len(F)} rows, sample needs {half.stop}"
    mean, sd = standardizer(F[:N_STD])
    return (F[full] - mean) / sd, (F[half] - mean) / sd


def save_spectra(feature_path, N, s, depth=4, threads=1, vectors=False):
    """All the eigenvalues of sample s of size N and of its half, on the CPU, saved in files ending in _cpu.
    Elaboration: the eigenvalues lambda_1 >= ... >= lambda_n of K_ij = K(x_i, x_j) / n, K the NTK (ntk) and
    x_1, ..., x_n the n events of the sample (n = N) or of its half (n = N/2), standardized (NTKsample_inputFeatures).

    Inputs:
    feature_path: the feature file data/features/<feature type>/<set>.npy.
        Elaboration: its first N_STD rows set the standardization; sample s of size N and its half are the rows
        rows(N, s).
    N: the sample size, one of SIZES.
    s: the sample, 0, ..., SAMPLES - 1.
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    threads: the number of CPU threads (see spectrum).
    vectors: True to also save the unit eigenvectors u_1, ..., u_m, m = trusted_k(N) (int(N/30)).

    Output: nothing returned; for the sample and its half, files named L<depth>_N<n>_s<s>_cpu.npy.
        Elaboration: in data/spectra/<feature type>/<set>/, all n eigenvalues, largest first, shape (n,).
        vectors=True: also, in data/eigvecs/<feature type>/<set>/, u_1, ..., u_m as the columns of an (n, m) array;
        the half gets m too, about twice its own trusted range int(N/60). Each file is checked on its own: one that
        exists is skipped, the other is made.

    Method: spectrum: all n eigenvalues by LAPACK's "evd"; vectors=True: a second eigh, by "evr", for the top m.
    Elaboration: "evd" cannot give vectors at N = 80,000 (see spectrum).
    """
    assert N // 2 not in SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    feature_path = Path(feature_path)
    spec_dir = feature_path.parents[2] / "spectra" / feature_path.parent.name / feature_path.stem
    vec_dir = feature_path.parents[2] / "eigvecs" / feature_path.parent.name / feature_path.stem
    spec_dir.mkdir(parents=True, exist_ok=True)
    if vectors:
        vec_dir.mkdir(parents=True, exist_ok=True)
    for X in NTKsample_inputFeatures(feature_path, N, s):
        spec, vec = spec_dir / f"L{depth}_N{len(X)}_s{s}_cpu.npy", vec_dir / f"L{depth}_N{len(X)}_s{s}_cpu.npy"
        if spec.exists():
            print(spec, "exists, skipped")
        else:
            np.save(spec, spectrum(X, depth, threads))
            print(spec)
        if vectors and vec.exists():
            print(vec, "exists, skipped")
        elif vectors:
            np.save(vec, spectrum(X, depth, threads, vectors=trusted_k(N))[1])
            print(vec)


def save_tails(feature_path, target_path, N, s, depth=4, centre=True, device="gpu"):
    """A target's tail T(k) = sum_{j >= k} p_j, k = 1, ..., m (m = trusted_k(N)), on sample s of size N and on its
    half, from the eigenvectors that the GPU or the CPU saved.
    Elaboration: p_j = (u_j . (y - y_mean))^2 / n is the target's power in the unit eigenvector u_j (target_power),
    y the target's values on the n events of the sample (n = N) or of its half (n = N/2).

    Inputs:
    feature_path: the feature file data/features/<feature type>/<set>.npy.
        Elaboration: only its number of rows and its place are used: the eigenvectors are read from, and the tails
        written to, folders named after it. Sample s of size N and its half are the rows rows(N, s).
    target_path: the target file data/targets/<target>/<set>.npy, one value per row of the feature file.
        Elaboration: <target>, the name of its folder (e.g. thrust), names the output folder.
    N: the sample size, one of SIZES.
    s: the sample, 0, ..., SAMPLES - 1.
    depth: the number of hidden layers (the L<depth> in the file names).
    centre: True to centre the target by y_mean, its mean over the first N_STD rows (the standardization rows).
        Elaboration: False: y_mean = 0, and the output folder is <target>_uncentred/.
    device: "gpu" or "cpu": whose eigenvectors are read, save_spectra_gpu's (NTK_spectrum_gpu.py) or save_spectra's.
        Elaboration: the file L<depth>_N<n>_s<s>_<device>.npy in data/eigvecs/<feature type>/<set>/; for either
        device an (n, m) array, its columns u_1, ..., u_m.

    Output: nothing returned; for the sample and its half, a file L<depth>_N<n>_s<s>_<device>.npy in
    data/tails/<feature type>/<set>/<target>/, holding T(1), ..., T(m), shape (m,). A file that exists is skipped.

    Method: T(k) = mean((y - y_mean)^2) - sum_{j < k} p_j, the mean over the n events.
    Elaboration: the n eigenvectors u_1, ..., u_n are an orthonormal basis, so sum_{j=1}^{n} p_j = mean((y - y_mean)^2):
    the tail is the total minus the head, and the head needs only u_1, ..., u_{k-1}.
    """
    assert device in ("cpu", "gpu"), f"device is 'cpu' or 'gpu', not {device!r}"
    feature_path, target_path = Path(feature_path), Path(target_path)
    y = np.load(target_path, mmap_mode="r")
    assert len(y) == len(np.load(feature_path, mmap_mode="r")), "target and features differ in rows"
    y_mean = y[:N_STD].mean() if centre else 0.0
    vec_dir = feature_path.parents[2] / "eigvecs" / feature_path.parent.name / feature_path.stem
    target = target_path.parent.name + ("" if centre else "_uncentred")
    out_dir = feature_path.parents[2] / "tails" / feature_path.parent.name / feature_path.stem / target
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows(N, s):
        name = f"L{depth}_N{r.stop - r.start}_s{s}_{device}.npy"
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        p = target_power(np.load(vec_dir / name), y[r], y_mean)
        T = np.mean((y[r] - y_mean) ** 2) - np.concatenate([[0.0], np.cumsum(p)[:-1]])
        np.save(out_dir / name, T)
        print(out_dir / name)


def save_random_tails_pj_equals_lambdaj_method(feature_path, N, s, depth=4, device="gpu"):
    """The K-random target's tail T(k) = sum_{j >= k} lambda_j, k = 1, ..., m (m = trusted_k(N)), on sample s of size
    N and on its half, from the eigenvalues that the GPU or the CPU saved.
    Elaboration: the K-random target f is drawn from a Gaussian process with covariance K(x, x'). Averaged over draws
    of f, its power in the unit eigenvector u_j, (u_j . f)^2 / n, is u_j^T K u_j / n = lambda_j exactly, on any n
    events: so p_j = lambda_j, and no draw and no eigenvectors are needed.

    Inputs:
    feature_path: the feature file data/features/<feature type>/<set>.npy.
        Elaboration: the spectra are read from, and the tails written to, folders named after it. With device="gpu"
        the events of sample s and of its half are read too, for the trace (Method), and its first N_STD rows for
        their standardization.
    N: the sample size, one of SIZES.
    s: the sample, 0, ..., SAMPLES - 1.
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    device: "gpu" or "cpu": whose eigenvalues are read, save_spectra_gpu's (NTK_spectrum_gpu.py) or save_spectra's.
        Elaboration: the file L<depth>_N<n>_s<s>_<device>.npy in data/spectra/<feature type>/<set>/. The CPU's holds
        all n eigenvalues, the GPU's only the top m.

    Output: nothing returned; for the sample and its half, a file L<depth>_N<n>_s<s>_<device>.npy in
    data/tails/<feature type>/<set>/random_pj_equals_lambdaj_method/, holding T(1), ..., T(m), shape (m,). A file
    that exists is skipped.

    Method: "cpu": the sum of the eigenvalues from the smallest up (tail_sum). "gpu": T(k) = tr - sum_{j < k} lambda_j,
    tr the trace of K(x_i, x_j) / n, which is the mean of K(x, x) over the n events (ntk_diag).
    Elaboration: the n eigenvalues of a matrix sum to its trace, so the tail is the trace minus the head, as in
    save_tails, and the head needs only lambda_1, ..., lambda_{k-1}. ntk_diag's K(x, x) is the diagonal the GPU's
    matrix has (to 2e-15), since ntk sets the angle of an event with itself to 0. The subtraction costs precision
    where T(k) is small next to tr: T(m) is 0.4% of tr (sample 0, N = 80,000 and its half). Rounding then gives about
    1e-12 of T(k) at most (measured on sample 0's CPU spectra), and the GPU's eigenvalues, each within 1e-13 lambda_1
    of an exact one (top_eigs_gpu), at most 3e-8 of T(m).
    """
    assert device in ("cpu", "gpu"), f"device is 'cpu' or 'gpu', not {device!r}"
    feature_path = Path(feature_path)
    spec_dir = feature_path.parents[2] / "spectra" / feature_path.parent.name / feature_path.stem
    out_dir = (feature_path.parents[2] / "tails" / feature_path.parent.name / feature_path.stem
               / "random_pj_equals_lambdaj_method")
    out_dir.mkdir(parents=True, exist_ok=True)
    X_pair = None  # "gpu": the events of the sample and of its half, standardized; read once a file is to be made
    for i, n in enumerate((N, N // 2)):  # the sample (i = 0), then its half (i = 1)
        name = f"L{depth}_N{n}_s{s}_{device}.npy"
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        lam = np.load(spec_dir / name)
        if device == "cpu":
            T = tail_sum(lam)[: trusted_k(N)]  # all n eigenvalues: summed from the smallest up
        else:
            if X_pair is None:
                X_pair = NTKsample_inputFeatures(feature_path, N, s)
            # the top m eigenvalues only: T(k) = tr - (lambda_1 + ... + lambda_{k-1}), tr = the mean of K(x, x)
            T = ntk_diag(X_pair[i], depth).mean() - np.concatenate([[0.0], np.cumsum(lam)[:-1]])
        np.save(out_dir / name, T)
        print(out_dir / name)

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--N", type=int, nargs="+", required=True)
    parser.add_argument("--s", type=int, required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--vectors", action="store_true")
    parser.add_argument("--targets", nargs="*", default=[])
    parser.add_argument("--no-centre", action="store_true")
    a = parser.parse_args()
    for N in a.N:
        save_spectra(a.features, N, a.s, a.depth, a.threads, a.vectors)
        for target in a.targets:
            save_tails(a.features, target, N, a.s, a.depth, centre=not a.no_centre, device="cpu")
