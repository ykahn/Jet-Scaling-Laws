"""All n eigenvalues of the NTK matrix of n events, and the powers p_j of a target in all n modes, on one H100.

Route: K is built in full on the GPU (ntk_gpu.kernel_full_gpu, 8 n^2 bytes: 80 GB at n = 1e5), reduced in place to a
tridiagonal T = Q^T K Q by Householder reflections (cuSOLVER sytrd, sytrd_gpu; the reflections that make up Q stay in
K's memory), and T's eigenvalues come from LAPACK's sterf on the CPU (all_eigenvalues). The route is backward
stable: each eigenvalue is exact for a matrix within about n EPS ||K|| of K, so it carries an absolute error of order
n EPS lambda_1 (1e-11 lambda_1 at n = 1e5, a bound; the measured error is far smaller), far below the sampling
uncertainties of the modes that are trusted (post_processing.trusted_range), and the reason the far tail is not
trusted. For a labelled target the
powers p_j = (u_j . y)^2 / n need the eigenvectors u_j = Q z_j of K, z_j those of T; u_j . y = z_j . (Q^T y), so Q^T y
is formed once on the GPU (qt_vector_gpu) and the z_j come from LAPACK's stemr on the CPU (target_powers), never the
n x n matrix U. For the K-random target p_j = lambda_j. The files hold all n eigenvalues; how far in k a spectrum of
N events is trusted as an estimate of the N -> infinity spectrum is measured afterwards (post_processing.trusted_range).

cupy and the cuSOLVER call are inside the GPU functions, so that CPU code can import this file.
"""

import ctypes

import numpy as np

_LOWER = 0  # CUBLAS_FILL_MODE_LOWER: the lower triangle of K is the one sytrd reads
CANARY = -1.2345678912345e301  # fills the guard after sytrd's workspace; the guard must be unchanged afterwards
GUARD = 40_000_000  # doubles of guard (320 MB)
X_ON_GPU_MAX = 2**31  # bytes: features larger than this (as float64) stay on the host while K is built (reduce_gpu)


# The spectrum


def spectrum_gpu(F, depth=4, sb2=0.1):
    """All n eigenvalues of K_ij = K(x_i, x_j) / n over the n events of F, largest first: a numpy array (n,).

    Inputs:
    F: the n events, standardized, one per row: a numpy or cupy array (n, n0); copied to the GPU as float64.
    depth, sb2: the number of hidden layers and the bias variance (ntk_gpu; sb2's default is ntk_gpu.SB2).

    Method: reduce_gpu, then all_eigenvalues, divided by n. The GPU memory (8 n^2 bytes) is freed on return.
    """
    import cupy as cp

    d, e, K, _ = reduce_gpu(F, depth, sb2)
    del K
    cp.get_default_memory_pool().free_all_blocks()
    return all_eigenvalues(d, e) / len(F)


def reduce_gpu(F, depth=4, sb2=0.1):
    """The tridiagonal form of the NTK matrix of the n events F: ntk_gpu.kernel_full_gpu, then sytrd_gpu.

    Inputs:
    F, depth, sb2: as in spectrum_gpu. F larger than X_ON_GPU_MAX as float64 stays on the host, and kernel_full_gpu
        copies it to the GPU a block at a time: beside K (8 n^2 bytes, 75 GiB at n = 1e5) the GPU has no room for, e.g.,
        the 16 GiB of 1e5 Q32768 rows. The entries of K are the same either way.

    Output:
    d, e: T's diagonal and off-diagonal (sytrd_gpu).
    reflectors, tau: Q's reflectors (the n x n cupy array that held K) and their scale factors (sytrd_gpu).
    """
    import cupy as cp
    from ntk_gpu import kernel_full_gpu, to_gpu

    on_gpu = isinstance(F, cp.ndarray) or 8 * np.size(F) <= X_ON_GPU_MAX
    K = kernel_full_gpu(to_gpu(F) if on_gpu else np.asarray(F, dtype=np.float64), depth, sb2)
    cp.get_default_memory_pool().free_all_blocks()  # the blocks of the build, so that sytrd's workspace fits beside K
    cp.get_default_pinned_memory_pool().free_all_blocks()  # the host buffers of the block copies (ntk_gpu.to_gpu)
    d, e, tau = sytrd_gpu(K)
    return d, e, K, tau


def all_eigenvalues(d, e):
    """All n eigenvalues of the tridiagonal T with diagonal d (n,) and off-diagonal e (n - 1,), largest first: a numpy
    array (n,), by LAPACK's dsterf (the QR iteration for eigenvalues only, through scipy). Stops if it does not converge."""
    from scipy.linalg import lapack

    w, info = lapack.dsterf(d, e)
    if info != 0:
        raise RuntimeError(f"dsterf info = {info}")
    return w[::-1]


# The Householder reduction K = Q T Q^T (cuSOLVER sytrd, through ctypes: cupy does not wrap it)


def _cusolver():
    """cupy's cuSOLVER handle and the libcusolver that cupy loaded (its path from /proc/self/maps), as a ctypes
    library with sytrd's two entry points declared."""
    import cupy as cp

    handle = cp.cuda.device.get_cusolver_handle()
    with open("/proc/self/maps") as maps:
        path = next(line.split()[-1] for line in maps if "libcusolver.so" in line)
    lib = ctypes.CDLL(path)
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.cusolverDnDsytrd_bufferSize.argtypes = [P, I, I, P, I, P, P, P, P]
    lib.cusolverDnDsytrd.argtypes = [P, I, I, P, I, P, P, P, P, I, P]
    return handle, lib


def _raise_unless_ok(status, info=None):
    """Stops on a cuSOLVER error: a non-zero return status, or a non-zero info written by the routine."""
    import cupy as cp

    cp.cuda.Device().synchronize()
    if status != 0:
        raise RuntimeError(f"cuSOLVER status {status}")
    if info is not None and int(info.get()[0]) != 0:
        raise RuntimeError(f"cuSOLVER info {int(info.get()[0])}")


SYTRD_FLOOR = 22_000_000  # doubles (176 MB): the least workspace handed to Dsytrd (measured; the guard after the call checks it)


def sytrd_workspace(n):
    """The doubles cuSOLVER's Dsytrd writes in its workspace at size n, n^2/32 + 258 n: about half of what it asks
    for (measured; the guard after the call in sytrd_gpu checks it)."""
    return n * n // 32 + 258 * n


def sytrd_gpu(K):
    """K = Q T Q^T, T tridiagonal and Q orthogonal, by Householder reflections in K's own memory (cuSOLVER Dsytrd).

    Inputs:
    K: the n x n float64 cupy array of kernel_full_gpu (Fortran order; only the lower triangle is read).

    Output:
    d (n,), e (n - 1,): T's diagonal and off-diagonal, numpy arrays.
    tau (n - 1,): the reflectors' scale factors, a cupy array. K's lower triangle now holds the reflectors that
        make up Q (the input of the tails' Q^T y); K itself is gone.

    Method: Dsytrd asks for about twice the workspace it writes (sytrd_workspace), which at n = 1e5 does not fit
    beside K on one H100, so it is handed 1.15 times sytrd_workspace(n) plus 1e6 doubles (at least SYTRD_FLOOR, and
    never more than it asks for), followed by GUARD doubles of CANARY. Dsytrd ignores a smaller lwork and writes what
    it needs, so the guard, checked after the call, is the only protection (a cuSOLVER that writes more stops the run;
    the fallback is then a second GPU for the workspace, TODO.md).
    Stops: on a cuSOLVER error or a changed guard.
    """
    import cupy as cp

    assert K.flags.f_contiguous and K.shape[0] == K.shape[1], "K must be square and in Fortran order"
    n = K.shape[0]
    handle, lib = _cusolver()
    d, e, tau, info = cp.empty(n), cp.empty(n - 1), cp.empty(n - 1), cp.zeros(1, dtype=cp.int32)
    lwork = ctypes.c_int()
    _raise_unless_ok(lib.cusolverDnDsytrd_bufferSize(handle, _LOWER, n, K.data.ptr, n, d.data.ptr, e.data.ptr,
                                                     tau.data.ptr, ctypes.byref(lwork)))
    lwork = min(lwork.value, max(int(1.15 * sytrd_workspace(n)) + 1_000_000, SYTRD_FLOOR))
    buffer = cp.full(lwork + GUARD, CANARY)
    _raise_unless_ok(lib.cusolverDnDsytrd(handle, _LOWER, n, K.data.ptr, n, d.data.ptr, e.data.ptr, tau.data.ptr,
                                          buffer.data.ptr, lwork, info.data.ptr), info)
    # the guard is compared on the host: a .all() over a true/false cupy array fails to compile with our CUDA 12.6
    if not np.all(cp.asnumpy(buffer[lwork:]) == CANARY):
        raise RuntimeError("cuSOLVER sytrd wrote past its workspace")
    return cp.asnumpy(d), cp.asnumpy(e), tau



# The target powers


def qt_vector_gpu(reflectors, tau, y):
    """Q^T y for one vector y, or for each column of a matrix y: a numpy array of y's shape, (n,) or (n, m).

    Inputs:
    reflectors, tau: sytrd_gpu's (the n x n cupy array and the scale factors).
    y: the centred labels of the n events, numpy (n,); or (n, m), one target's labels per column.

    Method: Q = H_0 H_1 ... H_{n-2}, so Q^T y = H_{n-2} ... H_0 y, one reflection H_i = I - tau_i v_i v_i^T at a time
    on the GPU, applied to every column at once. LAPACK stores v_i as zeros up to entry i, a 1 at entry i + 1, and
    entries i + 2, ..., n - 1 in column i of the array below its first subdiagonal.
    """
    import cupy as cp

    n = len(y)
    q = cp.asarray(y, dtype=np.float64).reshape(n, -1)  # one column per vector
    for i in range(n - 1):
        v = reflectors[i + 2 :, i]  # v_i's entries below its unit entry
        s = tau[i] * (q[i + 1] + v @ q[i + 2 :])  # tau_i (v_i . q) for each column, with the unit entry written out
        q[i + 1] -= s
        q[i + 2 :] -= v[:, None] * s  # s v_i, column by column
    return cp.asnumpy(q).reshape(np.shape(y))


STEMR_ENTRIES = 1_000_000_000  # entries (8 GB) of one dstemr call's eigenvector array n x k (target_powers): k <= STEMR_ENTRIES / n
STEMR_WINDOW = 0.25  # a cut between ranges is looked for within +- this fraction of a range's length around its even position
STEMR_THREADS = 12  # dstemr calls at once (STEMR_THREADS x 8 GB of host memory)


def target_powers(d, e, q):
    """p_j = (u_j . y)^2 / n for all n modes of K, largest eigenvalue first: a numpy array (n,), or (n, m) with one
    column per vector y when q has m columns. (T here is the tridiagonal matrix; the tail T(k) of tail_sum is another
    T.)

    Inputs:
    d, e: T's diagonal and off-diagonal (sytrd_gpu).
    q: Q^T y (qt_vector_gpu), (n,) or (n, m).

    Method: u_j = Q z_j with z_j the eigenvectors of T, so u_j . y = z_j . (Q^T y). The z_j come from LAPACK's dstemr
    (the MRRR algorithm) in index ranges whose n x k eigenvector arrays have at most STEMR_ENTRIES entries,
    STEMR_THREADS ranges at a time, each range's z_j dotted with q and dropped: an n x n array of all of them (80 GB
    at n = 1e5) is never held, and no array has more than 2^31 entries, which LAPACK's 32-bit indices cannot address
    (a larger array makes dstemr crash). The ranges are cut where neighbouring eigenvalues are far apart
    (stemr_cuts): eigenvectors from different dstemr calls are orthogonal only to the extent that their eigenvalues
    are separated, so a cut inside a cluster of near-equal eigenvalues would spoil the powers there. Where
    eigenvalues are degenerate to rounding, the single p_j within the cluster are arbitrary but their sum is not.
    Stops on a dstemr error or if a call returns fewer eigenpairs than asked.
    """
    from concurrent.futures import ThreadPoolExecutor

    n = len(d)
    p = np.empty(np.shape(q))  # (n,) or (n, m), like q
    bounds = stemr_cuts(d, e, stemr_ranges(n))
    assert max(b - a for a, b in zip(bounds[:-1], bounds[1:])) * n <= STEMR_ENTRIES, bounds

    def powers(a, b):  # the eigenpairs a, ..., b - 1 (0-based, ascending)
        Z = _stemr_range(d, e, a + 1, b)
        p[a:b] = (Z.T @ q) ** 2 / n

    with ThreadPoolExecutor(STEMR_THREADS) as pool:
        for job in [pool.submit(powers, a, b) for a, b in zip(bounds[:-1], bounds[1:])]:
            job.result()
    return p[::-1]  # dstemr's order is ascending


# LAPACK's dstemr and dstebz through ctypes, from scipy's own LAPACK (scipy.linalg.cython_lapack): scipy's Python
# wrapper of dstemr always allocates an n x n eigenvector array, and we need only n x (range) at a time.


def _lapack(name):
    """The address of scipy's Cython LAPACK function `name`, for ctypes."""
    import scipy.linalg.cython_lapack as cython_lapack

    capsule = cython_lapack.__pyx_capi__[name]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype, get_pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return get_pointer(capsule, get_name(capsule))


_P, _I, _D = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)
_ptr = lambda a: a.ctypes.data_as(_P)  # noqa: E731
# dstemr(jobz, range, n, d, e, vl, vu, il, iu, m, w, z, ldz, nzc, isuppz, tryrac, work, lwork, iwork, liwork, info)
_DSTEMR = None
# dstebz(range, order, n, vl, vu, il, iu, abstol, d, e, m, nsplit, w, iblock, isplit, work, iwork, info)
_DSTEBZ = None


def _stemr_range(d, e, il, iu):
    """The eigenvectors il, ..., iu (1-based, ascending) of the tridiagonal T: a Fortran-order numpy array
    (n, iu - il + 1), one unit eigenvector per column, by LAPACK's dstemr."""
    global _DSTEMR
    if _DSTEMR is None:
        _DSTEMR = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p, _I, _P, _P, _D, _D, _I, _I, _I, _P, _P,
                                   _I, _I, _P, _I, _P, _I, _P, _I, _I)(_lapack("dstemr"))
    n, k = len(d), iu - il + 1
    c = ctypes.c_int
    d_, e_ = np.array(d, dtype=np.float64), np.zeros(n)  # dstemr overwrites d and e, and wants e of length n
    e_[: n - 1] = e
    w, Z = np.zeros(n), np.zeros((n, k), order="F")
    isuppz, work, iwork = np.zeros(2 * k, dtype=np.int32), np.zeros(18 * n), np.zeros(10 * n, dtype=np.int32)
    m, info, vl, vu = c(0), c(0), ctypes.c_double(0.0), ctypes.c_double(0.0)
    _DSTEMR(b"V", b"I", c(n), _ptr(d_), _ptr(e_), vl, vu, c(il), c(iu), m, _ptr(w), _ptr(Z), c(n), c(k),
            _ptr(isuppz), c(1), _ptr(work), c(18 * n), _ptr(iwork), c(10 * n), info)
    if info.value != 0 or m.value != k:
        raise RuntimeError(f"dstemr info = {info.value}, {m.value} of {k} eigenpairs")
    return Z


def _eigenvalues_by_index(d, e, il, iu):
    """The eigenvalues il, ..., iu (1-based, ascending) of T by bisection (LAPACK's dstebz): a numpy array."""
    global _DSTEBZ
    if _DSTEBZ is None:
        _DSTEBZ = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p, _I, _D, _D, _I, _I, _D, _P, _P, _I, _I,
                                   _P, _P, _P, _P, _P, _I)(_lapack("dstebz"))
    n, k = len(d), iu - il + 1
    c = ctypes.c_int
    d_, e_ = np.array(d, dtype=np.float64), np.array(e, dtype=np.float64)
    w, iblock, isplit = np.zeros(n), np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
    work, iwork = np.zeros(4 * n), np.zeros(3 * n, dtype=np.int32)
    m, nsplit, info = c(0), c(0), c(0)
    vl, vu, abstol = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
    _DSTEBZ(b"I", b"E", c(n), vl, vu, c(il), c(iu), abstol, _ptr(d_), _ptr(e_), m, nsplit, _ptr(w), _ptr(iblock),
            _ptr(isplit), _ptr(work), _ptr(iwork), info)
    if info.value != 0 or m.value != k:
        raise RuntimeError(f"dstebz info = {info.value}, {m.value} of {k} eigenvalues")
    return w[:k]


def stemr_ranges(n, entries=None, window=STEMR_WINDOW):
    """How many index ranges target_powers cuts the n eigenvectors into: the fewest whose widest range (the even
    length plus the two cut windows) keeps n x width within `entries` (STEMR_ENTRIES if None): 1 up to n = 2.5e4, 2 at
    3e4, 15 at 1e5."""
    entries = STEMR_ENTRIES if entries is None else entries
    return int(np.ceil(n / (entries / n / (1 + 2 * window))))


def stemr_cuts(d, e, ranges, window=STEMR_WINDOW):
    """Where to cut the n eigenvalues of T (0-based, ascending) into `ranges` index ranges of about n / ranges each:
    the cut indices 0 = b_0 < b_1 < ... < b_ranges = n, range r being b_r, ..., b_{r+1} - 1.

    Each cut goes before the eigenvalue with the largest relative gap (lambda_i - lambda_{i-1}) / |lambda_i| within
    +- window of a range's length around its even position; the eigenvalues there come from _eigenvalues_by_index.
    """
    from concurrent.futures import ThreadPoolExecutor

    n = len(d)
    if ranges <= 1:
        return [0, n]
    size = n / ranges
    half = max(2, int(window * size))

    def cut(r):
        t = int(round(r * size))
        a, b = max(t - half, 1), min(t + half, n - 1)  # the cut goes before an index i with a < i <= b
        lam = _eigenvalues_by_index(d, e, a + 1, b + 1)
        gap = (lam[1:] - lam[:-1]) / np.abs(lam[1:])
        return a + 1 + int(np.argmax(gap))

    with ThreadPoolExecutor(ranges - 1) as pool:  # the bisections run at once (ctypes releases Python's lock)
        bounds = [0] + list(pool.map(cut, range(1, ranges))) + [n]
    if not all(x < y for x, y in zip(bounds[:-1], bounds[1:])):
        raise RuntimeError(f"dstemr cuts not increasing: {bounds}")
    return bounds


def tail_sum(p):
    """T(k) = sum_{j >= k} p_j for k = 1, ..., len(p), from all n powers: a numpy array (n,); for p of shape (n, m),
    the tail of each column, (n, m).

    Method: summed from the smallest mode up, so that the small tail is not lost in rounding.
    """
    return np.cumsum(p[::-1], axis=0)[::-1]
