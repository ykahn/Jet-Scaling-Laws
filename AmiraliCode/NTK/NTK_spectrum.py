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
    """lambda_k of sample s of size N and of its half, each saved as L<depth>_N<n>_s<s>.npy.

    The feature file data/features/<feature type>/<set>.npy at feature_path gives the folder
    data/spectra/<feature type>/<set>/. vectors=True: also u_1, ..., u_{N/30} of each, the
    sample's trusted range (for its half too), as the columns of an (n, N/30) array in
    data/eigvecs/<feature type>/<set>/, same file name (a second eigh, as "evd" cannot give
    vectors at N = 80,000; see spectrum). A file that exists is skipped.
    """
    assert N // 2 not in SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    feature_path = Path(feature_path)
    spec_dir = feature_path.parents[2] / "spectra" / feature_path.parent.name / feature_path.stem
    vec_dir = feature_path.parents[2] / "eigvecs" / feature_path.parent.name / feature_path.stem
    spec_dir.mkdir(parents=True, exist_ok=True)
    if vectors:
        vec_dir.mkdir(parents=True, exist_ok=True)
    for X in NTKsample_inputFeatures(feature_path, N, s):
        spec, vec = spec_dir / f"L{depth}_N{len(X)}_s{s}.npy", vec_dir / f"L{depth}_N{len(X)}_s{s}.npy"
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


def save_tails(feature_path, target_path, N, s, depth=4, centre=True):
    """T(k) = sum_{j >= k} p_j of a target, k = 1, ..., N/30, on sample s of size N and on its half,
    each saved as L<depth>_N<n>_s<s>.npy in data/tails/<feature type>/<set>/<target>/.

    target_path: data/targets/<target>/<set>.npy, one value per row of the feature file at
    feature_path. centre=True: the target is centred by y_mean, its mean over the
    standardization rows; centre=False: y_mean = 0, and the folder is <target>_uncentred/.
    Uses the vectors u_1, ..., u_{N/30} that save_spectra(vectors=True) saved: summed over all
    k, p_k = mean((y - y_mean)^2), so T(k) = mean((y - y_mean)^2) - sum_{j < k} p_j. A file
    that exists is skipped.
    """
    feature_path, target_path = Path(feature_path), Path(target_path)
    y = np.load(target_path, mmap_mode="r")
    assert len(y) == len(np.load(feature_path, mmap_mode="r")), "target and features differ in rows"
    y_mean = y[:N_STD].mean() if centre else 0.0
    vec_dir = feature_path.parents[2] / "eigvecs" / feature_path.parent.name / feature_path.stem
    target = target_path.parent.name + ("" if centre else "_uncentred")
    out_dir = feature_path.parents[2] / "tails" / feature_path.parent.name / feature_path.stem / target
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows(N, s):
        name = f"L{depth}_N{r.stop - r.start}_s{s}.npy"
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        p = target_power(np.load(vec_dir / name), y[r], y_mean)
        T = np.mean((y[r] - y_mean) ** 2) - np.concatenate([[0.0], np.cumsum(p)[:-1]])
        np.save(out_dir / name, T)
        print(out_dir / name)


def save_random_tails_pj_equals_lambdaj_method(feature_path, N, s, depth=4):
    """T(k) = sum_{j >= k} lambda_j of sample s of size N and of its half, k = 1, ..., N/30, each saved as
    L<depth>_N<n>_s<s>.npy in data/tails/<feature type>/<set>/random_pj_equals_lambdaj_method/.

    The random target with p_j = lambda_j: its power averaged over draws, exact on any events, so
    no draw and no eigenvectors are needed. Uses all n of the lambda_k that save_spectra saved
    (the feature file itself is not read). A file that exists is skipped.
    """
    feature_path = Path(feature_path)
    spec_dir = feature_path.parents[2] / "spectra" / feature_path.parent.name / feature_path.stem
    out_dir = (feature_path.parents[2] / "tails" / feature_path.parent.name / feature_path.stem
               / "random_pj_equals_lambdaj_method")
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in (N, N // 2):
        name = f"L{depth}_N{n}_s{s}.npy"
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        np.save(out_dir / name, tail_sum(np.load(spec_dir / name))[: trusted_k(N)])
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
            save_tails(a.features, target, N, a.s, a.depth, centre=not a.no_centre)
