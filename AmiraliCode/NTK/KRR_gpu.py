import cupy as cp
import cupy.cublas  # for cp.cublas.gemm, a matrix product written into an existing array
import numpy as np
from cupy_backends.cuda.libs import cublas, cusolver
from cupyx.scipy.linalg import solve_triangular

from KRR import checkpoints
from NTK_gpu import kernel_panels_gpu, ntk_gpu
from NTK_spectrum import EPS, ntk_diag


def potrf_gpu(A):
    """The Cholesky factorization A = L L^T of one square matrix A on the GPU, in place (cuSOLVER's dpotrf).
    Elaboration: in this file, A is a panel's top square (cholesky_train_gpu). cuSOLVER is called directly because
    cupy.linalg.cholesky does not report at which diagonal entry the factorization failed.

    Inputs:
    A: a symmetric positive definite matrix: a square float64 cupy array, stored row by row (numpy's default).
        Elaboration: only its lower triangle is read.

    Output:
    info: an integer: 0 if the factorization worked; a > 0 (counting from 1) if it stopped at diagonal entry a.
        Elaboration: it stops at entry a when the number whose square root would be L_aa, A_aa - sum_{b<a} L_ab^2
        (the pivot), comes out <= 0; A is then only partly factored. info < 0 means that argument -info of the
        dpotrf call is illegal (a bug in the call).
    A (not returned; overwritten in place): its lower triangle becomes L and the part above the diagonal becomes 0.
    """
    assert A.flags.c_contiguous  # stored row by row, with no gaps
    n = len(A)
    handle = cp.cuda.device.get_cusolver_handle()  # cuSOLVER's working context on this GPU
    info = cp.empty(1, dtype=np.int32)  # where dpotrf writes its info, in GPU memory
    # cuSOLVER reads a matrix column by column, while A is stored row by row, so cuSOLVER sees A^T, which equals A
    # (A is symmetric). Asked for the upper factor U (A = U^T U), it writes U = L^T, which in A's row-by-row
    # storage is L in the lower triangle.
    lwork = cusolver.dpotrf_bufferSize(handle, cublas.CUBLAS_FILL_MODE_UPPER, n, A.data.ptr, n)  # in float64s
    work = cp.empty(lwork)  # cuSOLVER's scratch memory
    cusolver.dpotrf(handle, cublas.CUBLAS_FILL_MODE_UPPER, n, A.data.ptr, n, work.data.ptr, lwork, info.data.ptr)
    A[...] = cp.tril(A)  # the part above the diagonal still holds A's old entries: set it to 0
    return int(info.get()[0])


def cholesky_train_gpu(X, depth=4, panel_width=2048, rows=8192):
    """cholesky_train (KRR.py) on the GPU: the Cholesky factorization K_P = L L^T of the training events' NTK matrix,
    and rho, how much each event adds.

    Inputs:
    X: the P standardized training events, one event per row: a float64 cupy array, P x 337.
    depth: the number of hidden layers of the ReLU network whose NTK this is, as in kernel_panels_gpu.
    panel_width: the number of columns per panel, as in kernel_panels_gpu.
    rows: the number of rows of a panel computed at once, as in kernel_panels_gpu.

    Output:
    L_panels: L, lower triangular, as a list of float64 cupy arrays laid out like kernel_panels_gpu's.
        Elaboration: panel k = L[k0:, k0 : k0 + panel_width], k0 = k * panel_width, with zeros above the diagonal of
        each top square. It is written over K_P, which is not kept.
    rho: a numpy array of P numbers, rho[a] = L_aa^2 / K(x_a, x_a): how much event a adds to the events before it.
        Elaboration: sin^2 of the angle between its kernel feature vector and their span; 1 for a new direction, 0
        for a repeat; as in cholesky_train.

    Method: a blocked Cholesky factorization, one panel at a time: factor the panel's top square, solve for the rows
    below it, and subtract their contribution from the later panels.
    Elaboration: split the events into the first b (b = the first panel's number of columns) and the rest:
    K_P = [[K_11, K_21^T], [K_21, K_22]] and L = [[L_11, 0], [L_21, L_22]]. Multiplying out L L^T gives
    K_11 = L_11 L_11^T, K_21 = L_21 L_11^T and K_22 - L_21 L_21^T = L_22 L_22^T. So, for the first panel: (1) factor
    its top square, K_11, giving L_11; (2) solve for the rows below it, giving L_21; (3) subtract L_21 L_21^T from the
    later panels. They then hold the lower triangle of K_22 - L_21 L_21^T, whose Cholesky factor is L_22, and the
    next panel applies (1) to (3) to this matrix.

    Stops (AssertionError) as cholesky_train does: if K_P is not positive definite in float64, or if some rho is at
    most P EPS.
    """
    L_panels = kernel_panels_gpu(X, depth, panel_width, rows)  # K_P's panels for now; they become L in place
    for k, panel in enumerate(L_panels):
        b = panel.shape[1]  # the panel covers the events k0, ..., k0 + b - 1, with k0 = k * panel_width
        # (1) The top square: K_P's block for these events, after the step-(3) subtractions of all earlier panels.
        #     Factored in place as L_11 L_11^T; its diagonal holds these events' L_aa.
        info = potrf_gpu(panel[:b])
        # The same two stops as in cholesky_train. info < 0: argument -info of the dpotrf call is illegal (a bug in
        # this code). info > 0: a pivot came out <= 0, so K_P is not positive definite once rounding is included;
        # the failed entry is info - 1 counted from 0 in the panel, which is event k0 + info - 1.
        assert info >= 0, f"dpotrf: argument {-info} is illegal"
        assert info == 0, f"K_P is not positive definite in float64 at event {k * panel_width + info - 1}"
        if len(panel) > b:  # the last panel has no rows below its square
            # (2) The rows below the square, K_21 (rows: the later events; columns: this panel's events). From
            #     K_21 = L_21 L_11^T: L_21^T = L_11^{-1} K_21^T, a triangular solve. L_21 is written over K_21.
            panel[b:] = solve_triangular(panel[:b], panel[b:].T, lower=True).T
        # (3) Subtract L_21 L_21^T from each later panel j. Panel j holds the columns j0, ..., j0 + b_j - 1 (j0 =
        #     j * panel_width, b_j its number of columns) from row j0 down, so it needs L_21 L_21^T for the rows
        #     j0, ..., P - 1 and the columns j0, ..., j0 + b_j - 1. Event e is row e - k0 of this panel, so these
        #     are panel[off:] times panel[off : off + b_j].T, with off = j0 - k0.
        for j in range(k + 1, len(L_panels)):
            off = (j - k) * panel_width
            # L_panels[j] -= panel[off:] @ panel[off : off + b_j].T, in place (cp.cublas.gemm(ta, tb, A, B, out=C,
            # alpha, beta): C = alpha A B + beta C, with "T": transposed, "N": not)
            cp.cublas.gemm("N", "T", panel[off:], panel[off : off + L_panels[j].shape[1]], out=L_panels[j],
                           alpha=-1.0, beta=1.0)
    # rho[a] = L_aa^2 / K(x_a, x_a), with L_aa read off the diagonals of the panels' top squares
    L_aa = cp.concatenate([cp.diagonal(p[: p.shape[1]]) for p in L_panels])
    rho = cp.asnumpy(L_aa**2 / ntk_diag(X, depth))
    # a rho below P EPS could be pure rounding: the run stops there (cholesky_train's comment gives the reasoning)
    assert rho.min() > len(X) * EPS, f"rho = {rho.min():.1e} at event {rho.argmin()}, within rounding of 0"
    return L_panels, rho


def forward_solve_gpu(L_panels, B, panel_width=2048):
    """Solve L W = B for W on the GPU, panel by panel (forward substitution), in place: W is written over B.

    Inputs:
    L_panels: the Cholesky factor L of K_P (P x P, lower triangular), as the list of panels from cholesky_train_gpu.
    B: m right-hand sides, one per column: a float64 cupy array of shape (P, m).
        Elaboration: row a belongs to training event a.
    panel_width: the number of columns per panel; it must be the value given to cholesky_train_gpu.
        Elaboration: a different value would misplace every panel, with no error.

    Output:
    B: B itself, now holding W = L^{-1} B_0, where B_0 is B's original content (same shape).

    Method: at each panel, solve for its own rows of W with the panel's top square, then subtract their contribution
    from B's later rows.
    Elaboration: at the current panel, block 1 is its b events and block 2 the later events: L = [[L_11, 0],
    [L_21, L_22]], W = [W_1; W_2], B = [B_1; B_2], where L_11 is the panel's top square and L_21 the rows below it.
    L W = B reads L_11 W_1 = B_1 and L_21 W_1 + L_22 W_2 = B_2. So: solve L_11 W_1 = B_1 (a small triangular
    solve), then subtract L_21 W_1 from B_2. What remains, L_22 W_2 = B_2 - L_21 W_1, is the same problem on the
    later events, which the next panels solve the same way.
    """
    for k, L_panel in enumerate(L_panels):
        k0, b = k * panel_width, L_panel.shape[1]  # the panel covers the events k0, ..., k0 + b - 1
        # these events' rows of B, already reduced by the earlier panels' subtractions (a view: writing to it
        # writes to B)
        B_1 = B[k0 : k0 + b]
        B_1[...] = solve_triangular(L_panel[:b], B_1, lower=True)  # W_1 = L_11^{-1} B_1: these rows of W are final
        if len(L_panel) > b:  # the last panel has no rows below its square
            # B_2 -= L_21 W_1, in place, with B_2 = B[k0 + b :], L_21 = L_panel[b:] (the rows below the square) and
            # W_1 = B_1 (cp.cublas.gemm(ta, tb, A, B, out=C, alpha, beta): C = alpha A B + beta C, "N": not transposed)
            cp.cublas.gemm("N", "N", L_panel[b:], B_1, out=B[k0 + b :], alpha=-1.0, beta=1.0)
    return B


def train_labels_gpu(L_panels, y_train, panel_width=2048):
    """train_labels (KRR.py) on the GPU: z = L^{-1} y_train.

    Inputs:
    L_panels: the Cholesky factor L of K_P, as the list of panels from cholesky_train_gpu.
    y_train: the P training labels, minus the target's mean over the standardization rows: a numpy array, shape (P,).
        Elaboration: as from KRRrun_targets, in the order of the events given to cholesky_train_gpu.
    panel_width: the number of columns per panel; it must be the value given to cholesky_train_gpu.

    Output:
    z: a float64 cupy array of shape (P,): the factor of the fit that depends on the labels.
        Elaboration: the fit on the first P' training events is f_P'(x) = sum_{a < P'} w_a(x) z_a (see
        test_errors_gpu).
    """
    z = cp.asarray(y_train, dtype=np.float64).reshape(-1, 1)  # one right-hand side, as a column
    # .copy(): forward_solve_gpu writes over its input, which must not be y_train itself if it is a cupy array
    return forward_solve_gpu(L_panels, z.copy(), panel_width)[:, 0]


def test_errors_gpu(L_panels, X_train, X_test, P_array, targets, z=None, y_test=None, depth=4, panel_width=2048,
                    rows=2048):
    """test_errors (KRR.py) on the GPU, for several targets at once: each test event's squared error e^2 at the
    training sizes P' in P_array.
    Elaboration: k and W (defined under Output) do not depend on the target, so they are computed once for all the
    targets given. k comes from ntk_gpu (NTK_gpu.py), which gives the same numbers as ntk, bit for bit.

    Inputs:
    L_panels: the Cholesky factor L of K_P, as the list of panels from cholesky_train_gpu.
    X_train: the P training events x_a given to cholesky_train_gpu, in the same order: a float64 cupy array.
        Elaboration: standardized, one event per row.
    X_test: the n test events x_i, the same way: a float64 cupy array.
        Elaboration: none of them may also be a training event (ntk_gpu is called without its offset for an event
        paired with itself).
    P_array: the training sizes P', increasing integers, at most P.
        Elaboration: the fit at P' uses the first P' training events, a = 0, ..., P' - 1.
    targets: a tuple of targets, each "thrust" (the fit to the labels y_i, thrust in our runs) or "K-random" (random
        targets, no labels).
        Elaboration: one target is a tuple of one, ("thrust",). Their squared errors are defined under Output.
    z: train_labels_gpu's output; needed only if "thrust" is in targets.
    y_test: the n test labels y_i, minus the same mean as the training labels: a numpy array.
        Elaboration: needed only if "thrust" is in targets.
    depth: the number of hidden layers of the ReLU network whose NTK this is, as given to cholesky_train_gpu.
    panel_width: the number of columns per panel; it must be the value given to cholesky_train_gpu.
    rows: the number of training events whose kernel values K(x_a, x_i) are computed at once, as in kernel_panels_gpu.
        Elaboration: one block of rows of k (k is defined under Output).

    Output:
    err2: a dict with one cupy array per target (in GPU memory), of shape (len(P_array), n): err2[target][j, i] is test
        event i's e^2 for that target at P' = P_array[j].
        Elaboration: k[a, i] = K(x_a, x_i), the kernel between training event a and test event i, and W = L^{-1} k;
        column i of W is w(x_i). The fit on the first P' events at x_i is f_P'(x_i) = sum_{a < P'} w_a(x_i) z_a.
        Then:
        target "thrust": e^2_thrust,i = (f_P'(x_i) - y_i)^2.
        target "K-random": e^2_K-random,i = K(x_i, x_i) - sum_{a < P'} w_a(x_i)^2: the squared error averaged over
        random targets f with mean 0 and <f(x) f(x')> = K(x, x') (<...>: the average over the random targets).

    Method: W = L^{-1} k is computed once, for all P'; each P' then only needs the first P' rows of W and of z. The
    sums over a < P', for all the P' at once, are one matrix product each.
    Elaboration: the first step works because the top-left P' x P' block of L, call it L_P', is the Cholesky factor
    of K_P' (the first P' events' kernel matrix). With k_P' and y_P' the first P' rows of k and of the training
    labels, the fit on the first P' events at x_i is f_P'(x_i) = k_P'^T K_P'^{-1} y_P' = (L_P'^{-1} k_P')^T
    (L_P'^{-1} y_P') = sum_{a < P'} w_a(x_i) z_a, since L_P'^{-1} k_P' and L_P'^{-1} y_P' are the first P' rows of W
    and of z. For the second step, let M be the 0/1 matrix of shape (len(P_array), P) with M[j, a] = 1 if a < P'
    (P' = P_array[j]): row j of M picks the first P' training events. Then sum_{a < P'} z_a w_a(x_i) is entry
    [j, i] of the product (M diag(z)) W, where diag(z) is the diagonal matrix with z_a at position (a, a), so
    (M diag(z))[j, a] = M[j, a] z_a (M * z in the code); and sum_{a < P'} w_a(x_i)^2 is entry [j, i] of M W^2,
    where W^2 holds the squares of W's entries.

    Stops (AssertionError) if some e^2 of target "K-random" comes out negative: it is a squared length.
    """
    assert all(target in ("thrust", "K-random") for target in targets), targets
    P, n = len(X_train), len(X_test)
    # k, shape (P, n), computed `rows` training events at a time, since ntk_gpu's intermediate arrays take about 3
    # times the block. Assumed: no event is in both sets, so ntk_gpu's offset (for an event paired with itself) is
    # not needed.
    k = cp.empty((P, n))
    for r in range(0, P, rows):
        k[r : r + rows] = ntk_gpu(X_train[r : r + rows], X_test, depth)
    W = forward_solve_gpu(L_panels, k, panel_width)  # W = L^{-1} k, written over k
    # M[j, a] = 1 if training event a is among the first P' = P_array[j] events (a < P'), else 0
    M = (cp.arange(P) < cp.asarray(P_array)[:, None]).astype(np.float64)
    out = {}  # the output err2, one array per target
    # thrust must come first: the K-random part squares W in place
    if "thrust" in targets:
        f = (M * z) @ W  # f[j, i] = sum_{a < P'} z_a w_a(x_i) = f_P'(x_i), with P' = P_array[j]
        out["thrust"] = (f - cp.asarray(y_test, dtype=np.float64)) ** 2
    if "K-random" in targets:
        W *= W  # w_a(x_i)^2, in place
        err2 = ntk_diag(X_test, depth) - M @ W  # K(x_i, x_i) - sum_{a < P'} w_a(x_i)^2, with P' = P_array[j]
        # e^2_K-random is the squared distance from x_i's kernel feature vector to the span of the first P' training
        # events' vectors, so it must not be negative. Each row's smallest e^2 is found on the GPU and tested on the
        # CPU: (err2 < 0).any(axis=1), a reduction over a true/false cupy array, fails to compile with our CUDA 12.6,
        # while .min(axis=1) works.
        negative = cp.asnumpy(err2.min(axis=1)) < 0  # one entry per P'
        assert not negative.any(), f"e^2_K-random < 0 at P' = {P_array[negative.argmax()]}"
        out["K-random"] = err2
    return {target: out[target] for target in targets}  # in the order of targets


def krr_gpu(X_train, y_train, X_test, y_test, depth=4, panel_width=2048, chunk=10_000, skip_e2=True):
    """krr_cpu (KRR.py) on the GPU: one KRR run (kernel regression with the NTK, no ridge), for both targets.
    Elaboration: the targets are "thrust" (the fit to the thrust labels) and "K-random" (random targets, no labels;
    see test_errors_gpu).

    Inputs:
    X_train: the P training events, standardized, one event per row: a float64 numpy array, P x 337.
        Elaboration: as from KRRrun_inputFeatures; the fit at P' uses its first P' rows.
    y_train: the training events' thrust labels minus the target's mean over the standardization rows, shape (P,).
        Elaboration: as from KRRrun_targets: the standardization rows are the first N_STD rows of the spectra's
        target file. Used by target "thrust" only, but always needed (z is computed for both targets).
    X_test: the n test events, the same way as X_train: n x 337.
        Elaboration: none of them may also be a training event.
    y_test: the test events' thrust labels minus the same mean, shape (n,); always needed, as y_train.
    depth: the number of hidden layers of the network.
    panel_width: the number of columns per panel in which the Cholesky factor L of K_P (K_P = L L^T) is stored.
        Elaboration: as in kernel_panels_gpu; it changes the memory and the speed, not the result.
    chunk: the number of test events whose errors are computed at once.
    skip_e2: True: leave out each test event's e^2 ("e2_<target>" below); False: keep it.
        Elaboration: they are needed only to resample the test events (the SEM experiments); keeping them takes
        2 x len(P_array_coarse) x n float64s (150 MB at n = 2e5) and about 0.1-0.2 s per 1e6 test events.

    Output: a dict of numpy arrays with the same keys and shapes as krr_cpu's (listed in its docstring).
        Elaboration: the values agree with krr_cpu's up to rounding (the GPU adds in another order).
    "P_array": the training sizes P' (checkpoints, 60 per decade).
    "P_array_coarse": about 10 per decade of them.
    "rho": cholesky_train_gpu's (how much each training event adds).
    "L_<target>", for each target ("thrust" or "K-random"): the loss at each P', the mean over the test events of e^2.
        Elaboration: e^2 is test_errors_gpu's squared error; L here is the loss, not the factor L.
    "SEM_L_<target>": its SEM, the standard error of the mean over the n test events.
        Elaboration: SEM = sigma / sqrt(n), with sigma^2 = <(e^2)^2> - <e^2>^2 over the n test events.
    "e2_<target>": each test event's e^2 at the P' in P_array_coarse; only if skip_e2 is False.

    Method: krr_cpu's, with cholesky_train_gpu, train_labels_gpu and test_errors_gpu in place of the CPU functions.
    Elaboration: one test_errors_gpu call per chunk of test events gives both targets' errors. Its errors stay on the
    GPU, which sums them over the test events; only these sums and the errors at P_array_coarse are copied to the
    CPU.

    Memory: everything must fit on one 80 GB H100; at P = 1e5 and chunk = 1e4, 51 GB in cupy's memory pool (measured).
    Elaboration: L takes 41 GB; each chunk adds its kernel block k (P x chunk numbers, 8 GB) and ntk_gpu's
    intermediate arrays (about 0.5 GB). Chunks of 2e4 and 3e4 took 59 and 71 GB (measured) and were no faster: at
    P = 1e5 and n = 1e5 test events, 31.1 s with either, against 31.3 s with chunks of 1e4.
    """
    # copied to the GPU, which computes the kernel; y_train and y_test stay numpy arrays (the functions below copy
    # them over)
    X_train, X_test = cp.asarray(X_train, dtype=np.float64), cp.asarray(X_test, dtype=np.float64)
    L_panels, rho = cholesky_train_gpu(X_train, depth, panel_width)
    z = train_labels_gpu(L_panels, y_train, panel_width)
    # From here on: the test events, a chunk at a time, for both targets.
    n = len(X_test)
    P_array = checkpoints(len(X_train))
    # P_array_coarse: the first P' in P_array at or above each 10-per-decade checkpoint (exactly those
    # checkpoints when P is a power of 10, since they are then in P_array); `rows`: their positions in P_array
    rows = np.unique(np.searchsorted(P_array, checkpoints(len(X_train), 10)))
    P_array_coarse = P_array[rows]
    out = dict(P_array=P_array, P_array_coarse=P_array_coarse, rho=rho)
    targets = ("thrust", "K-random")
    # for each target: the sums over test events of e^2 and of (e^2)^2 (on the GPU), and each test event's e^2 at
    # P_array_coarse (on the CPU; unless skip_e2)
    sum1 = {target: cp.zeros(len(P_array)) for target in targets}
    sum2 = {target: cp.zeros(len(P_array)) for target in targets}
    e2 = {} if skip_e2 else {target: np.empty((len(P_array_coarse), n)) for target in targets}
    for i in range(0, n, chunk):
        c = slice(i, i + chunk)  # this chunk: the test events i, ..., i + chunk - 1 (fewer in the last chunk)
        # err2: a dict of cupy arrays, one per target; err2[target][j, m] = e^2 of the chunk's m-th test event at
        # P' = P_array[j].
        err2 = test_errors_gpu(L_panels, X_train, X_test[c], P_array, targets, z, y_test[c], depth, panel_width)
        for target in targets:
            sum1[target] += err2[target].sum(axis=1)
            sum2[target] += (err2[target] ** 2).sum(axis=1)
            if not skip_e2:  # each test event's e^2 is kept at the coarse checkpoints only, on the CPU
                e2[target][:, c] = cp.asnumpy(err2[target][rows])
    for target in targets:
        sum1[target], sum2[target] = cp.asnumpy(sum1[target]), cp.asnumpy(sum2[target])  # copied to the CPU
        out["L_" + target] = sum1[target] / n
        # SEM = sigma / sqrt(n), sigma^2 = <(e^2)^2> - <e^2>^2 over the n test events
        out["SEM_L_" + target] = np.sqrt((sum2[target] / n - (sum1[target] / n) ** 2) / n)
        if not skip_e2:
            out["e2_" + target] = e2[target]
    return out
