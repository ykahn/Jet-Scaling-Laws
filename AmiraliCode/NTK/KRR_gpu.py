import cupy as cp
import numpy as np
from cupy_backends.cuda.libs import cublas, cusolver
from cupyx.scipy.linalg import solve_triangular

from KRR import checkpoints
from NTK_spectrum import EPS, ntk, ntk_diag


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """K_P, the NTK (neural tangent kernel) matrix of the training events, on the GPU: its lower triangle, stored
    as column panels (each panel's top square is stored in full).

    Inputs: X, the P training events, standardized (each of the 337 efpV3D20 features shifted and scaled, as by
    KRRrun_inputFeatures): a float64 cupy array, P x 337, one event per row; event a is row a (counting from 0).
    depth: the number of hidden layers of the network. panel_width: the number of columns per panel. rows: the
    number of rows of a panel computed at once.
    Output: K_panels, a list of float64 cupy arrays. Panel k holds the columns k0, ..., k0 + panel_width - 1 of K_P
    (k0 = k * panel_width), from row k0 down to row P - 1: panel k = K_P[k0:, k0 : k0 + panel_width], where
    K_P[a, a'] = K(x_a, x_a'). The last panel may be narrower.

    Why panels: all of K_P takes 8 P^2 bytes (8 bytes per float64 entry), so 80 GB at P = 1e5: all the memory of
    an 80 GB GPU. The Cholesky factorization needs only the lower triangle, half of it. The entries come from ntk
    in NTK_spectrum.py, used as written: it calls numpy functions, and numpy hands each call on cupy arrays to
    cupy, which runs it on the GPU.
    """
    P = len(X)
    K_panels = []
    for k0 in range(0, P, panel_width):  # k0 = 0, panel_width, 2 panel_width, ...: each panel's first column
        b = min(panel_width, P - k0)  # the panel's number of columns: panel_width, or what is left (last panel)
        # GPU memory for the rows k0, ..., P - 1 and the columns k0, ..., k0 + b - 1: row i of the panel is event
        # k0 + i. Its top b x b square is filled in full: above the diagonal it holds the mirror image of the
        # entries below it (K_P is symmetric).
        K_panel = cp.empty((P - k0, b))
        # ntk's intermediate arrays take about 9 times the memory of the block it returns, so the panel is filled
        # `rows` rows at a time, from the diagonal down
        for r in range(k0, P, rows):
            # The block computed now holds the rows r, ..., r + rows - 1 of K_P (row i of the block is event r + i)
            # and the panel's columns (column c is event k0 + c). ntk's offset marks the entries that pair an event
            # with itself, whose angle it sets to exactly 0: row i and column c are the same event when
            # c = i + (r - k0), so offset = r - k0. Only blocks that reach the diagonal (r - k0 < b) contain such
            # entries; for the others, offset is None.
            offset = r - k0 if r - k0 < b else None
            # into the panel's rows from r - k0 on (near the bottom the slices stop at P, so the last block is
            # shorter)
            K_panel[r - k0 : r - k0 + rows] = ntk(X[r : r + rows], X[k0 : k0 + b], depth, offset=offset)
        K_panels.append(K_panel)
    return K_panels


def potrf_gpu(A):
    """The Cholesky factorization A = L L^T of one square block on the GPU, in place (cuSOLVER's dpotrf).

    Input: A, a symmetric positive definite matrix: a square float64 cupy array, stored row by row (numpy's
    default). Only its lower triangle is read.
    Output: info, an integer. 0 if the factorization worked. a > 0 (counting from 1) if it stopped at diagonal
    entry a, because the number whose square root would be L_aa, A_aa - sum_{b<a} L_ab^2 (the pivot), came out
    <= 0; A is then only partly factored. A is overwritten: its lower triangle becomes L and the part above the
    diagonal becomes 0.

    cuSOLVER is called directly because cupy.linalg.cholesky does not report which pivot failed.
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
    """cholesky_train on the GPU: the Cholesky factorization K_P = L L^T of the training events' NTK matrix.

    Inputs: X, the P standardized training events (a float64 cupy array, P x 337, one event per row); depth,
    panel_width, rows: as in kernel_panels_gpu.
    Output: (L_panels, rho). L_panels: L, lower triangular, as a list of float64 cupy arrays laid out like
    kernel_panels_gpu's (panel k = L[k0:, k0 : k0 + panel_width], k0 = k * panel_width; zeros above the diagonal
    of each top square). It is written over K_P, which is not kept. rho: a numpy array of P numbers,
    rho[a] = L_aa^2 / K(x_a, x_a): how much event a adds to the events before it (sin^2 of the angle between its
    kernel feature vector and their span; 1 for a new direction, 0 for a repeat), as in cholesky_train.

    The method (a blocked Cholesky factorization). Split the events into the first b (b = the first panel's
    number of columns) and the rest: K_P = [[K_11, K_21^T], [K_21, K_22]] and L = [[L_11, 0], [L_21, L_22]].
    Multiplying out L L^T gives K_11 = L_11 L_11^T, K_21 = L_21 L_11^T and K_22 - L_21 L_21^T = L_22 L_22^T. So,
    for the first panel: (1) factor its top square, K_11, giving L_11; (2) solve for the rows below it, giving
    L_21; (3) subtract L_21 L_21^T from the later panels. They then hold the lower triangle of K_22 - L_21 L_21^T,
    whose Cholesky factor is L_22, and the next panel applies (1) to (3) to this matrix.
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
            L_panels[j] -= panel[off:] @ panel[off : off + L_panels[j].shape[1]].T
    # rho[a] = L_aa^2 / K(x_a, x_a), with L_aa read off the diagonals of the panels' top squares
    L_aa = cp.concatenate([cp.diagonal(p[: p.shape[1]]) for p in L_panels])
    rho = cp.asnumpy(L_aa**2 / ntk_diag(X, depth))
    # a rho below P EPS could be pure rounding: the run stops there (cholesky_train's comment gives the reasoning)
    assert rho.min() > len(X) * EPS, f"rho = {rho.min():.1e} at event {rho.argmin()}, within rounding of 0"
    return L_panels, rho


def forward_solve_gpu(L_panels, B, panel_width=2048):
    """Solve L W = B for W on the GPU, panel by panel (forward substitution), in place: W is written over B.

    Inputs: L_panels: the Cholesky factor L of K_P (P x P, lower triangular), from cholesky_train_gpu. B: a float64
    cupy array of shape (P, m), m right-hand sides, one per column; row a belongs to training event a. panel_width:
    the value given to cholesky_train_gpu (a different value would misplace every panel, with no error).
    Output: B itself, now holding W = L^{-1} B_0, where B_0 is B's original content (same shape).

    The method. At the current panel, block 1 is its b events and block 2 the later events: L = [[L_11, 0],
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
            B[k0 + b :] -= L_panel[b:] @ B_1  # B_2 - L_21 W_1, with L_21 = L_panel[b:], the rows below the square
    return B


def train_labels_gpu(L_panels, y_train, panel_width=2048):
    """train_labels (KRR.py) on the GPU: z = L^{-1} y_train.

    Inputs: L_panels: the Cholesky factor L of K_P, from cholesky_train_gpu. y_train: the P training labels, minus
    the target's mean over the standardization rows (as from KRRrun_targets), a numpy array, in the order of the
    events given to cholesky_train_gpu. panel_width: the value given to cholesky_train_gpu.
    Output: z, a float64 cupy array of shape (P,): the factor of the fit that depends on the labels. The fit on the
    first P' training events is f_P'(x) = sum_{a < P'} w_a(x) z_a (see test_errors_gpu).
    """
    z = cp.asarray(y_train, dtype=np.float64).reshape(-1, 1)  # one right-hand side, as a column
    # .copy(): forward_solve_gpu writes over its input, which must not be y_train itself if it is a cupy array
    return forward_solve_gpu(L_panels, z.copy(), panel_width)[:, 0]


def test_errors_gpu(L_panels, X_train, X_test, P_array, target, z=None, y_test=None, depth=4, panel_width=2048,
                    rows=2048):
    """test_errors (KRR.py) on the GPU: each test event's squared error e^2 at the training sizes P' in P_array.

    Inputs: L_panels: the Cholesky factor L of K_P, from cholesky_train_gpu. X_train: the P training events given
    to cholesky_train_gpu, in the same order; X_test: the n test events x_i; both standardized, float64 cupy
    arrays, one event per row. P_array: the training sizes P' (increasing integers, at most P); the fit at P' uses
    the first P' training events, a = 0, ..., P' - 1. target: "thrust" or "K-random". z: train_labels_gpu's output
    (needed only for target "thrust"). y_test: the n test labels y_i, minus the same mean as the training labels, a
    numpy array (needed only for target "thrust"). depth, panel_width: as given to cholesky_train_gpu. rows: the
    number of rows of k (training events) computed at once, as in kernel_panels_gpu.
    Output: err2, a numpy array of shape (len(P_array), n): err2[j, i] is test event i's e^2 at P' = P_array[j].

    The quantities. k[a, i] = K(x_a, x_i), the kernel between training event a and test event i, and
    W = L^{-1} k; column i of W is w(x_i). Because the top-left P' x P' block of L is the Cholesky factor of
    K_P' (the first P' events' kernel matrix), the fit on the first P' events at x_i is
    f_P'(x_i) = k^T K_P'^{-1} y = sum_{a < P'} w_a(x_i) z_a. Then:
    target "thrust": e^2_thrust,i = (f_P'(x_i) - y_i)^2.
    target "K-random": e^2_K-random,i = K(x_i, x_i) - sum_{a < P'} w_a(x_i)^2: the squared error averaged over
    random targets f with mean 0 and <f(x) f(x')> = K(x, x').
    """
    assert target in ("thrust", "K-random"), target
    P, n = len(X_train), len(X_test)
    # k, shape (P, n), computed `rows` training events at a time, since ntk's intermediate arrays take about 9
    # times the block. Assumed: no event is in both sets, so ntk's offset (for an event paired with itself) is not
    # needed.
    k = cp.empty((P, n))
    for r in range(0, P, rows):
        k[r : r + rows] = ntk(X_train[r : r + rows], X_test, depth)
    W = forward_solve_gpu(L_panels, k, panel_width)  # W = L^{-1} k, written over k
    Kxx = ntk_diag(X_test, depth)  # K(x_i, x_i) of each test event
    y = None if y_test is None else cp.asarray(y_test, dtype=np.float64)
    # The same running sums as in test_errors. `total` holds, for each test event, the sum over a < P' of
    # z_a w_a(x_i) (thrust) or of w_a(x_i)^2 (K-random). At each P', the terms of the training events
    # a = start, ..., stop - 1 (since the previous P') are added, then the errors are recorded.
    total, err2 = cp.zeros(n), cp.empty((len(P_array), n))
    start = 0
    for j, stop in enumerate(P_array):
        Wj = W[start:stop]
        if target == "thrust":
            total += z[start:stop] @ Wj  # now f_P'(x_i), with P' = stop
            err2[j] = (total - y) ** 2
        elif target == "K-random":
            total += cp.einsum("ai,ai->i", Wj, Wj)  # now sum_{a < P'} w_a(x_i)^2, with P' = stop
            err2[j] = Kxx - total
        start = stop
    err2 = cp.asnumpy(err2)
    # e^2_K-random is the squared distance from x_i's kernel feature vector to the span of the first P' training
    # events' vectors, so it must not be negative. Checked here, on the CPU: a whole-array test on the GPU (.all(),
    # .min()) would need cupy's CUB reductions, which fail to compile with our CUDA 12.6.
    if target == "K-random":
        negative = (err2 < 0).any(axis=1)  # one entry per P'
        assert not negative.any(), f"e^2_K-random < 0 at P' = {P_array[negative.argmax()]}"
    return err2


def krr_gpu(X_train, y_train, X_test, y_test, depth=4, panel_width=2048, chunk=10_000):
    """krr_cpu (KRR.py) on the GPU: one KRR run (kernel regression with the NTK, no ridge), for both targets,
    "thrust" (the fit to the thrust labels) and "K-random" (random targets, no labels; see test_errors_gpu).

    Inputs: X_train: the P training events, standardized, a float64 numpy array, P x 337, one event per row (as
    from KRRrun_inputFeatures); the fit at P' uses its first P' rows. X_test: the n test events, the same way,
    n x 337; none of them may also be a training event. y_train, y_test: the thrust labels of these events, shapes
    (P,) and (n,), minus their mean over the standardization rows (as from KRRrun_targets); used by target
    "thrust" only. depth: the number of hidden layers of the network. panel_width: the number of columns per
    panel in which the Cholesky factor L of K_P (K_P = L L^T) is stored (as in kernel_panels_gpu); it changes the
    memory and the speed, not the result. chunk: the number of test events whose errors are computed at once.
    Output: a dict of numpy arrays with the same keys and shapes as krr_cpu's (listed in its docstring); the
    values agree with krr_cpu's up to rounding (the GPU adds in another order). P_array: the training sizes P'
    (checkpoints, 60 per decade); P_array_coarse: about 10 per decade of them; rho: cholesky_train_gpu's (how
    much each training event adds); for each target, the loss L_<target> at each P' (the mean over the test
    events of e^2, test_errors_gpu's squared error; not the factor L), its SEM, and each test event's e^2 at the
    P' in P_array_coarse.

    Memory: everything must fit on one 80 GB H100. At P = 1e5 and chunk = 1e4, L takes 41 GB; each chunk adds
    its kernel block k (P x chunk numbers, 8 GB), the product L_21 W_1 in forward_solve_gpu (up to 8 GB) and
    ntk's intermediate arrays (about 1.5 GB): about 60 GB in all. Chunks of 2e4 took 77.7 GB (measured), too
    close to the limit: hence the default 1e4.
    """
    # copied to the GPU, which computes the kernel; y_train and y_test stay numpy arrays (the functions below copy
    # them over)
    X_train, X_test = cp.asarray(X_train, dtype=np.float64), cp.asarray(X_test, dtype=np.float64)
    L_panels, rho = cholesky_train_gpu(X_train, depth, panel_width)
    z = train_labels_gpu(L_panels, y_train, panel_width)
    # From here on as in krr_cpu, with test_errors_gpu in place of test_errors.
    n = len(X_test)
    P_array = checkpoints(len(X_train))
    # P_array_coarse: the first P' in P_array at or above each 10-per-decade checkpoint (exactly those
    # checkpoints when P is a power of 10, since they are then in P_array); `rows`: their positions in P_array
    rows = np.unique(np.searchsorted(P_array, checkpoints(len(X_train), 10)))
    P_array_coarse = P_array[rows]
    out = dict(P_array=P_array, P_array_coarse=P_array_coarse, rho=rho)
    for target in ("thrust", "K-random"):
        sum1, sum2 = np.zeros(len(P_array)), np.zeros(len(P_array))  # sums over test events of e^2 and (e^2)^2
        e2 = np.empty((len(P_array_coarse), n))
        for i in range(0, n, chunk):
            c = slice(i, i + chunk)  # this chunk: the test events i, ..., i + chunk - 1 (fewer in the last chunk)
            # err2[j, m] = e^2 of the chunk's m-th test event at P' = P_array[j], a numpy array. test_errors_gpu
            # builds the chunk's kernel block k (P x chunk) and solves W = L^{-1} k on every call, so each chunk
            # does this twice, once per target, as krr_cpu does: double the work, for simpler code.
            err2 = test_errors_gpu(L_panels, X_train, X_test[c], P_array, target, z, y_test[c], depth, panel_width)
            sum1 += err2.sum(axis=1)
            sum2 += (err2**2).sum(axis=1)
            e2[:, c] = err2[rows]  # each test event's e^2 is kept at the coarse checkpoints only
        out["L_" + target] = sum1 / n
        # SEM = sigma / sqrt(n), sigma^2 = <(e^2)^2> - <e^2>^2 over the n test events
        out["SEM_L_" + target] = np.sqrt((sum2 / n - (sum1 / n) ** 2) / n)
        out["e2_" + target] = e2
    return out
