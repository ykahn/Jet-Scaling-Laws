"""LEGACY: the KRR on the CPU and the ten-run layout (krr_rows on data/features/<set>_krr.npy), with the reader of the
ten runs' files (load_krr). Nothing live imports this file; the live code is krr_gpu.py, pipeline.py and
post_processing.py (Amir, 2026-12-11: "legacy"). Kept as the record of the CPU-versus-GPU check of the KRR at full size
(2026-12-10): krr_gpu agrees with krr_cpu to rounding. The file is the old NTK/KRR.py unchanged, with load_krr from the
old NTK/post_processing_krr.py appended.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg

from LEGACY_ntk_cpu import EPS, N_STD, kernel_matrix, ntk, ntk_diag, set_blas_threads, standardizer

P_MAX, N_TEST, RUNS = 100_000, 200_000, 10


def krr_rows(r):
    """The rows of KRR run r in the KRR feature file: (training rows, test rows), two slices.
    Elaboration: KRR is kernel regression with the NTK (neural tangent kernel), no ridge. A KRR run is one fit, on
    its own rows of the KRR feature file (the events kept for KRR; save_krr's feature_path). Run r = 0, ...,
    RUNS - 1 takes P_MAX + N_TEST consecutive rows, from row r * (P_MAX + N_TEST) on: P_MAX training events, then
    N_TEST test events (P_MAX = 1e5, N_TEST = 2e5, RUNS = 10, set at the top of this file).

    Inputs:
    r: the run, 0, ..., RUNS - 1.

    Output:
    train: the slice of the run's P_MAX training rows.
    test: the slice of its N_TEST test rows, right after them.
    """
    start = r * (P_MAX + N_TEST)
    return slice(start, start + P_MAX), slice(start + P_MAX, start + P_MAX + N_TEST)


def KRRrun_inputFeatures(feature_path, std_path, r):
    """The inputs of KRR run r: its training and its test events from the KRR feature file at feature_path,
    standardized, two arrays.
    Elaboration: each column (one feature) is shifted and scaled by its mean and standard deviation over the
    standardization rows (the first N_STD, 1e6, set in NTK_spectrum.py) of the spectra's feature file at std_path.
    The spectra are the NTK eigenvalues that NTK_spectrum.py computes, from another event set. So KRR and the spectra
    use the same standardization, hence the same kernel. mmap_mode="r" reads from disk only the rows that are used.

    Inputs:
    feature_path: the path of the KRR feature file, a .npy array with one event per row and one feature per column.
        Elaboration: run r's rows in it are krr_rows(r).
    std_path: the path of the spectra's feature file, whose first N_STD rows set the standardization.
    r: the run, 0, ..., RUNS - 1.

    Output:
    X_train: the run's P_MAX training events, standardized, one per row: a numpy array of shape (P_MAX, n0).
        Elaboration: n0 is the number of features per event (337 for efpV3D20).
    X_test: its N_TEST test events, the same way: shape (N_TEST, n0).
    """
    F = np.load(feature_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(F), f"{feature_path} has {len(F)} rows, run {r} needs {test.stop}"
    mean, sd = standardizer(np.load(std_path, mmap_mode="r")[:N_STD])
    return (F[train] - mean) / sd, (F[test] - mean) / sd


def KRRrun_targets(target_path, std_target_path, r):
    """The labels of KRR run r: y - y_mean on its training and its test events, two arrays.
    Elaboration: y is the target file at target_path; the target here is the labelled quantity (e.g. thrust). y_mean
    is the target's mean over the standardization rows (the first N_STD) of the spectra's target file at
    std_target_path (the spectra's events: see KRRrun_inputFeatures), as in save_tails (NTK_spectrum.py).

    Inputs:
    target_path: the path of the target file y, a .npy array with one value per row of the KRR feature file.
    std_target_path: the path of the spectra's target file, whose first N_STD rows give y_mean.
    r: the run, 0, ..., RUNS - 1.

    Output:
    y_train: y - y_mean on the run's P_MAX training events (rows krr_rows(r)[0]), a numpy array of shape (P_MAX,).
    y_test: y - y_mean on its N_TEST test events (rows krr_rows(r)[1]), a numpy array of shape (N_TEST,).
    """
    y = np.load(target_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(y), f"{target_path} has {len(y)} rows, run {r} needs {test.stop}"
    y_mean = np.load(std_target_path, mmap_mode="r")[:N_STD].mean()
    return y[train] - y_mean, y[test] - y_mean


def checkpoints(P_max=P_MAX, per_decade=60):
    """The training sizes P' where the learning curve (the test loss as a function of P') is read: geometric,
    per_decade per decade from 1 to P_max (included), rounded to distinct integers.

    Inputs:
    P_max: the largest training size, the last checkpoint.
    per_decade: the number of geometric steps per decade (a factor of 10), before rounding.
        Elaboration: small sizes that round to the same integer are kept once, so there are fewer checkpoints than
        per_decade per decade at small P': 241 in all for P_max = 1e5 and per_decade = 60.

    Output:
    P_array (the name its callers use): the checkpoints P', a numpy array of distinct integers, increasing, 1 to P_max.
    """
    grid = np.geomspace(1, P_max, round(np.log10(P_max) * per_decade) + 1)
    return np.unique(np.round(grid).astype(int))


def cholesky_train(X, depth=4, threads=1):
    """The Cholesky factorization K_P = L L^T of the training events' NTK matrix, K_P[a, b] = K(x_a, x_b) over the P
    training events x_a (rows of X), and rho, how much each event adds.
    Elaboration: K(x, x') is ntk in NTK_spectrum.py.

    Inputs:
    X: the P training events, standardized, one per row: a numpy array of shape (P, n0) (as from KRRrun_inputFeatures).
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    threads: the number of CPU threads.
        Elaboration: K_P is filled by kernel_matrix (NTK_spectrum.py) with `threads` blocks at once, 1 BLAS thread
        each; the factorization then uses `threads` BLAS threads.

    Output:
    L: the Cholesky factor of K_P, lower triangular, a P x P numpy array, in K_P's memory (LAPACK dpotrf).
    rho: a numpy array of P numbers, rho[a] = L_aa^2 / K(x_a, x_a): how much x_a adds to the events before it.
        Elaboration: rho[a] is sin^2 of the angle between x_a and the span of the events before it, in the kernel's
        feature space (where each event is a vector phi(x), with K(x, x') = phi(x) . phi(x')): 1 for a new direction,
        0 for a repeat.

    Stops (AssertionError) if K_P is not positive definite in float64, or if some rho is at most P EPS.
    Elaboration: EPS = 2^-53 (NTK_spectrum.py); a rho that small could be pure rounding (see the comment in the code).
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
    """z = L^{-1} y_train, the factor of the KRR fit that depends on the labels.
    Elaboration: the fit on the first P' training events is f_P'(x) = sum_{a < P'} w_a(x) z_a (a = 0, ..., P' - 1),
    with w(x) the factor that depends on x (test_errors).

    Inputs:
    L: the lower triangular Cholesky factor of K_P, from cholesky_train.
    y_train: the P centred training labels (y - y_mean, as from KRRrun_targets), a numpy array of shape (P,).

    Output:
    z: a numpy array of shape (P,).
    """
    return scipy.linalg.solve_triangular(L, y_train, lower=True, check_finite=False)


def test_errors(L, X_train, X_test, P_array, target, z=None, y_test=None, depth=4, threads=1, rows=100):
    """Each test event's squared error e^2 at the training sizes P' in P_array, for one target.

    Inputs:
    L: the lower triangular Cholesky factor of K_P, from cholesky_train.
    X_train: the P training events x_a, standardized, one per row: a numpy array of shape (P, n0).
    X_test: the n test events x_i, the same way: shape (n, n0).
    P_array: the training sizes P', increasing integers up to P (as from checkpoints).
    target: "thrust" (the fit to the labels y_i, thrust in our runs) or "K-random" (random targets, no labels).
        Elaboration: their squared errors are defined under Output.
    z: train_labels' output; needed only for target "thrust".
    y_test: the n test events' centred labels y_i (as from KRRrun_targets); needed only for target "thrust".
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    threads: the number of CPU threads.
        Elaboration: the kernel values K(x_i, x_a) are filled as in kernel_matrix: `rows` (below) test events at a
        time, `threads` blocks at once with 1 BLAS thread each; the triangular solve then uses `threads` BLAS threads.
    rows: the number of test events whose kernel values K(x_i, x_a) are computed in one block.

    Output:
    err2: a numpy array of shape (len(P_array), n); err2[j, i] is test event i's e^2 at P' = P_array[j].
        Elaboration: with k_a(x_i) = K(x_i, x_a) and w(x_i) = L^{-1} k(x_i), the fit on the first P' training events
        (a = 0, ..., P' - 1) is f_P'(x_i) = sum_{a < P'} w_a(x_i) z_a. target "thrust": e^2 = (f_P'(x_i) - y_i)^2.
        target "K-random": e^2 = K(x_i, x_i) - sum_{a < P'} w_a(x_i)^2, the squared error averaged over random
        targets drawn with mean 0 and covariance K.

    Method: compute k for all test and training events and solve for w once; then build up each sum over a in steps.
    Elaboration: one w serves every P' because the top-left P' x P' block of L is the Cholesky factor of K_P' (the
    first P' events' kernel matrix). At each P', the terms of the training events since the previous P' are added.

    Stops (AssertionError) if some e^2 of target "K-random" comes out negative: it is a squared length.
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


def krr_cpu(X_train, y_train, X_test, y_test, depth=4, threads=1, chunk=5000, skip_e2=True):
    """One KRR run on the CPU, for both targets, "thrust" (the fit to the labels) and "K-random" (random targets, no
    labels): a dict of arrays.

    Inputs:
    X_train: the P training events, standardized, one per row: a numpy array (as from KRRrun_inputFeatures).
        Elaboration: the fit at P' uses its first P' rows.
    y_train: their centred labels, shape (P,) (as from KRRrun_targets).
        Elaboration: used by target "thrust" only, but always needed (z is computed for both targets).
    X_test: the n test events, the same way.
    y_test: their centred labels, shape (n,); always needed, as y_train.
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    threads: the number of CPU threads (of cholesky_train and test_errors).
    chunk: the number of test events whose errors are computed at once (one test_errors call per chunk and target).
    skip_e2: True: leave out each test event's e^2 ("e2_thrust", "e2_K-random" below); False: keep it.
        Elaboration: they are needed only to resample the test events (the SEM experiments); at n = 2e5 they take
        150 MB.

    Output: a dict of numpy arrays, one per key below; the shapes given are those at P = 1e5 training and n = 2e5 test
    events.
        Elaboration: e^2_thrust,i and e^2_K-random,i are test event i's squared errors for the two targets
        (test_errors).
    "P_array": shape (241,), the checkpoints P'.
    "P_array_coarse": shape (48,), the 10-per-decade checkpoints.
        Elaboration: precisely, the first P' in P_array at or above each 10-per-decade checkpoint (the same P' when P
        is a power of 10).
    "rho": shape (100000,), cholesky_train's, one value per training event.
    "L_thrust": shape (241,), the loss at each P' in P_array: the mean over test events of e^2_thrust,i.
        Elaboration: L here is the loss, not the Cholesky factor L.
    "SEM_L_thrust": shape (241,), its SEM over the test events.
        Elaboration: SEM = sigma / sqrt(n), the standard error of the mean, with sigma^2 = <(e^2)^2> - <e^2>^2 over
        the n test events.
    "e2_thrust": shape (48, 200000), each test event's e^2_thrust,i at each P' in P_array_coarse; only if skip_e2 is
        False.
    "L_K-random", "SEM_L_K-random", "e2_K-random": the same three, for e^2_K-random,i.

    Method: factor K_P once (cholesky_train) and solve for z (train_labels); then, for each target, run test_errors on
    the test events chunk by chunk, and sum e^2 and (e^2)^2 over the test events to get the loss and its SEM.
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
        e2 = None if skip_e2 else np.empty((len(P_array_coarse), n))  # each test event's e^2 at P_array_coarse
        for i in range(0, n, chunk):
            c = slice(i, i + chunk)
            err2 = test_errors(L, X_train, X_test[c], P_array, target, z, y_test[c], depth, threads)
            sum1 += err2.sum(axis=1)
            sum2 += (err2**2).sum(axis=1)
            if not skip_e2:
                e2[:, c] = err2[rows]
        out["L_" + target] = sum1 / n
        out["SEM_L_" + target] = np.sqrt((sum2 / n - (sum1 / n) ** 2) / n)
        if not skip_e2:
            out["e2_" + target] = e2
    return out


def save_krr(feature_path, std_feature_path, target_path, std_target_path, r, depth=4, threads=1, gpu=False):
    """Do KRR run r, by krr_cpu or (gpu=True) krr_gpu, and save its output in data/krr/.
    Elaboration: the function checks, by file name (<set>), that the features and targets are of one set, and the
    two standardization files of one other set.

    Inputs:
    feature_path: the KRR feature file, data/features/<feature type>/<set>.npy.
        Elaboration: e.g. data/features/efpV3D20/Zqq_mZ_krr_M3.npy; run r's rows in it: krr_rows. The output folder
        is built from this layout.
    std_feature_path: the spectra's feature file (e.g. data/features/efpV3D20/Zqq_mZ_M3.npy).
        Elaboration: the spectra are the NTK eigenvalues that NTK_spectrum.py computes, from these events. The file's
        first N_STD rows give each feature's mean and standard deviation (KRRrun_inputFeatures).
    target_path: the target file data/targets/<target>/<set>.npy, one value per row of the KRR feature file.
        Elaboration: <target> is the labelled quantity (e.g. thrust), whose fit is krr_cpu's target "thrust".
    std_target_path: the spectra's target file.
        Elaboration: its first N_STD rows give the mean subtracted from the labels (KRRrun_targets).
    r: the run, 0, ..., RUNS - 1.
    depth: the number of hidden layers of the network.
    threads: the number of CPU threads (krr_cpu only).
    gpu: True to run krr_gpu (needs cupy and an 80 GB GPU) instead of krr_cpu.

    Output: nothing returned; the file data/krr/<feature type>/<set>/<target>/L<depth>_P<P_MAX>_r<r>_<cpu or gpu>.npz
    holds the dict of krr_cpu (or krr_gpu).
        Elaboration: one array per key (keys listed in krr_cpu's docstring; no e2_<target>, by skip_e2's default);
        read it with np.load. The K-random results do not use the labels, but are saved in the same file. A file
        that exists is skipped.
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



def load_krr(krr_dir, target, depth=4, P=P_MAX, device="gpu"):
    """The learning curves of one target from the RUNS (10) KRR runs saved in krr_dir by save_krr (KRR.py).

    Inputs:
    krr_dir: the folder save_krr wrote, data/krr/<feature type>/<set>/<labels' target>/.
        Elaboration: e.g. data/krr/efpV3D20/Zqq_mZ_krr_M3/thrust.
    target: the loss to read, "thrust" (the fit to the labels) or "K-random" (random targets, no labels).
        Elaboration: every file holds both.
    depth: the number of hidden layers (the L<depth> in the file names).
    P: the number of training events of each run (the P<P> in the file names; save_krr uses P_MAX).
    device: which runs' files to read, "gpu" (written by krr_gpu) or "cpu" (by krr_cpu).
        Elaboration: the two agree up to rounding.

    Output:
    P_array: the training sizes P' at which the loss is read, the same in every run: a numpy array of n_P integers.
        Elaboration: checkpoints in KRR.py, 60 per decade from 1 to P: n_P = 241 at P = 1e5. The fit at P' uses the
        run's first P' training events.
    L: the loss, a numpy array of shape (RUNS, n_P); L[r, j] is run r's loss at P' = P_array[j].
        Elaboration: the loss, not the Cholesky factor: the mean over the run's test events of e^2, each event's
        squared error (test_errors in KRR.py).
    SEM_L: a numpy array of shape (RUNS, n_P); SEM_L[r, j] is the SEM of L[r, j] over run r's test events.
        Elaboration: SEM = sigma / sqrt(n), the standard error of the mean, with sigma the standard deviation of e^2
        over the run's n test events; the scatter between runs is not in it.
    """
    L, SEM_L = [], []
    for r in range(RUNS):
        # an .npz is read one array at a time, on access, so the per-event e^2 arrays (77 MB each) stay on disk
        with np.load(Path(krr_dir) / f"L{depth}_P{P}_r{r}_{device}.npz") as f:
            if r == 0:
                P_array = f["P_array"]
            # run 0 sets P_array; the others must match it
            assert np.array_equal(f["P_array"], P_array), f"run {r} has other checkpoints than run 0"
            L.append(f["L_" + target])
            SEM_L.append(f["SEM_L_" + target])
    return P_array, np.stack(L), np.stack(SEM_L)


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
