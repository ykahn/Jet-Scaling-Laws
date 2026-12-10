from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    # Computing L_aa^2 involves a sum of a terms, so we estimate rho[a]'s rounding error by a EPS, which has the
    # upper bound P EPS (P = P_MAX in our runs). We use this as a preliminary estimate of rho's noise, to alert if
    # rho falls below it. The real numerical noise in rho can be higher (the KRR speed study found 7e-10 for the
    # smallest rho, 2.7e-6, at P = 1e5: 60 times P EPS), so a rho that passes this assert is not necessarily safe.
    # We might add a better numerical uncertainty estimate later.
    assert rho.min() > len(X) * EPS, f"rho = {rho.min():.1e} at event {rho.argmin()}, within rounding of 0"
    return L, rho


def train_labels(L, y_train):
    """z = L^{-1} y_train, the labels' half of f_P'(x) = sum_{a <= P'} w_a(x) z_a: shape (P,).
    L: the lower triangular factor of cholesky_train; y_train: the centred training labels."""
    return scipy.linalg.solve_triangular(L, y_train, lower=True, check_finite=False)


def test_errors(L, X_train, X_test, P_array, target, z=None, y_test=None, depth=4, threads=1, rows=100):
    """Each test event's squared error at the training sizes P' in P_array: shape (len(P_array), n).
    target "thrust": (f_P'(x_i) - y_i)^2, f_P'(x_i) = sum_{a <= P'} w_a(x_i) z_a (needs z and y_test);
    target "K-random": K(x_i, x_i) - sum_{a <= P'} w_a(x_i)^2, the squared error averaged over random
    targets drawn with covariance K.

    x_i: rows of X_test (n), y_test their centred labels; w(x_i) = L^{-1} k(x_i), k_a(x_i) = K(x_i, x_a),
    x_a: rows of X_train. Each sum over a is built up in steps: at each P', the terms of the training
    events since the previous P' are added.

    k is filled as in kernel_matrix: `rows` test events at a time, `threads` blocks at once with 1 BLAS thread
    each; the triangular solve then uses `threads` BLAS threads.
    """
    assert target in ("thrust", "K-random"), target
    kT = np.empty((len(X_test), len(X_train)))  # k^T: row i holds K(x_i, x_a) for all training events x_a

    def block(i):
        kT[i : i + rows] = ntk(X_test[i : i + rows], X_train, depth)  # test events i, ..., i + rows - 1

    set_blas_threads(1)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, len(X_test), rows)))
    set_blas_threads(threads)
    k = kT.T  # (P, n), in the memory order LAPACK wants
    W = scipy.linalg.solve_triangular(L, k, lower=True, overwrite_b=True, check_finite=False)
    Kxx = ntk_diag(X_test, depth)
    total, err2 = np.zeros(len(X_test)), np.empty((len(P_array), len(X_test)))
    start = 0
    for j, stop in enumerate(P_array):
        Wj = W[start:stop]
        if target == "thrust":
            total += z[start:stop] @ Wj
            err2[j] = (total - y_test) ** 2
        elif target == "K-random":
            total += np.einsum("ai,ai->i", Wj, Wj)
            err2[j] = Kxx - total
            assert (err2[j] >= 0).all(), f"e^2_K-random < 0 at P' = {stop}"  # a squared length
        start = stop
    return err2


def krr_cpu(X_train, y_train, X_test, y_test, depth=4, threads=1, chunk=5000):
    """One KRR run on the CPU, both targets: a dict of arrays (shapes at P = 1e5 training, n = 2e5 test events).

    "P_array"          (241,)          the checkpoints P'
    "P_array_coarse"   (48,)           the 10-per-decade checkpoints
    "rho"              (100000,)       cholesky_train's, one value per training event
    "L_thrust"         (241,)          the loss at each P' in P_array: the mean over test events of e^2_thrust,i
    "SEM_L_thrust"     (241,)          its SEM over the test events
    "e2_thrust"        (48, 200000)    each test event's e^2_thrust,i at each P' in P_array_coarse
    "L_K-random"       (241,)          the same three, for e^2_K-random,i
    "SEM_L_K-random"   (241,)
    "e2_K-random"      (48, 200000)

    e^2: test_errors. SEM = sigma / sqrt(n), sigma^2 = <(e^2)^2> - <e^2>^2 over the n test events. Test events go
    `chunk` at a time.
    """
    L, rho = cholesky_train(X_train, depth, threads)
    z = train_labels(L, y_train)
    n = len(X_test)
    P_array = checkpoints(len(X_train))
    # the first P' in P_array at or above each 10-per-decade checkpoint (the same P' when P is a power of 10)
    rows = np.unique(np.searchsorted(P_array, checkpoints(len(X_train), 10)))
    P_array_coarse = P_array[rows]
    out = dict(P_array=P_array, P_array_coarse=P_array_coarse, rho=rho)
    for target in ("thrust", "K-random"):
        sum1, sum2 = np.zeros(len(P_array)), np.zeros(len(P_array))  # sums over test events of e^2 and (e^2)^2
        e2 = np.empty((len(P_array_coarse), n))
        for i in range(0, n, chunk):
            c = slice(i, i + chunk)
            err2 = test_errors(L, X_train, X_test[c], P_array, target, z, y_test[c], depth, threads)
            sum1 += err2.sum(axis=1)
            sum2 += (err2**2).sum(axis=1)
            e2[:, c] = err2[rows]
        out["L_" + target] = sum1 / n
        out["SEM_L_" + target] = np.sqrt((sum2 / n - (sum1 / n) ** 2) / n)
        out["e2_" + target] = e2
    return out


def save_krr(feature_path, std_feature_path, target_path, std_target_path, r, depth=4, threads=1, gpu=False):
    """Do KRR run r, by krr_cpu or (gpu=True) krr_gpu, and save its output in data/krr/.

    Inputs: feature_path: the KRR feature file, data/features/<feature type>/<set>.npy, e.g.
    data/features/efpV3D20/Zqq_mZ_krr_M3.npy (run r's rows: krr_rows); the output folder is built from this layout.
    std_feature_path: the spectra's feature file (e.g. data/features/efpV3D20/Zqq_mZ_M3.npy), whose first N_STD
    rows give each feature's mean and standard deviation (KRRrun_inputFeatures). target_path: the target file
    data/targets/<target>/<set>.npy, one value per row of the KRR feature file. std_target_path: the spectra's
    target file, whose first N_STD rows give the mean subtracted from the labels (KRRrun_targets). r: the run,
    0, ..., RUNS - 1. depth: the number of hidden layers of the network. threads: the number of CPU threads
    (krr_cpu only). gpu: True to run krr_gpu (needs cupy and an 80 GB GPU) instead of krr_cpu.
    Output: nothing returned. The file data/krr/<feature type>/<set>/<target>/L<depth>_P<P_MAX>_r<r>_<cpu or
    gpu>.npz holds the dict of krr_cpu (or krr_gpu), one array per key (keys listed in krr_cpu's docstring); read
    it with np.load. The K-random results do not use the labels, but are saved in the same file. A file that
    exists is skipped.
    """
    feature_path, target_path = Path(feature_path), Path(target_path)
    std_feature_path, std_target_path = Path(std_feature_path), Path(std_target_path)
    # the four paths are easy to swap: features and targets must be of the same set, and so must the two
    # standardization files, which are of another set
    assert feature_path.stem == target_path.stem, "features and targets of different sets"
    assert std_feature_path.stem == std_target_path.stem != feature_path.stem, "check the standardization files"
    # data/krr/<feature type>/<set>/<target>/, next to data/features/ and data/targets/
    out_dir = feature_path.parents[2] / "krr" / feature_path.parent.name / feature_path.stem / target_path.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"L{depth}_P{P_MAX}_r{r}_{'gpu' if gpu else 'cpu'}.npz"
    if out.exists():
        print(out, "exists, skipped")
        return
    X_train, X_test = KRRrun_inputFeatures(feature_path, std_feature_path, r)
    y_train, y_test = KRRrun_targets(target_path, std_target_path, r)
    if gpu:
        # imported here, not at the top: CPU jobs then need no cupy, and KRR_gpu (which imports checkpoints from
        # this file) loads only once this file is complete
        from KRR_gpu import krr_gpu

        result = krr_gpu(X_train, y_train, X_test, y_test, depth)
    else:
        result = krr_cpu(X_train, y_train, X_test, y_test, depth, threads)
    np.savez(out, **result)
    print(out)


if __name__ == "__main__":
    # Command line: save_krr's four paths and the runs (--r 0 1 ...); one save_krr per run, each writing one .npz
    # (used by KRR_gpu.sbatch and KRR_cpu.sbatch)
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--std-features", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--std-targets", required=True)
    parser.add_argument("--r", type=int, nargs="+", required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--gpu", action="store_true")
    a = parser.parse_args()
    for r in a.r:
        save_krr(a.features, a.std_features, a.targets, a.std_targets, r, a.depth, a.threads, a.gpu)
