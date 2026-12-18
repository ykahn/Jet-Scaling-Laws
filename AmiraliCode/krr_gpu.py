"""One KRR run on the GPU: kernel regression with the NTK, no ridge, on P training events, read at the checkpoints P'.

The fit on the first P' training events x_a (a < P') with labels y_a is f_P'(x) = k_P'(x)^T K_P'^{-1} y_P', where
K_P' is their NTK matrix (ntk_gpu.py) and k_P'(x)_a = K(x_a, x). With the Cholesky factor K_P = L L^T of all P
training events, L's top-left P' x P' block is the Cholesky factor of K_P', so one factorization serves every P':
with W = L^{-1} k(x) and z = L^{-1} y, f_P'(x) = sum_{a < P'} W_a(x) z_a.

A test event x_i has, at each P', a squared error for each target (keys.py): for a labelled target (thrust,
C-parameter, sphericity) e^2 = (f_P'(x_i) - y_i)^2, with f fitted to that target's labels; for the K-random target (random functions
f with <f(x) f(x')> = K(x, x'), averaged over them) e^2 = K(x_i, x_i) - sum_{a < P'} W_a(x_i)^2, the squared distance
from x_i's kernel feature vector to the span of the first P' training events' vectors. The loss L(P') is the mean of e^2
over the test events, and its SEM over them is the standard error of that mean. (L names both the Cholesky factor and
the loss; the context says which.)

rho_a = L_aa^2 / K(x_a, x_a) is how much training event a adds to the events before it: sin^2 of the angle between
its kernel feature vector and their span, 1 for a new direction, 0 for a repeat. The features are read standardized
(keys.standardized_rows); the labels are only centred, not scaled, so L(P') is in units of the target squared.
ETC/LEGACY_krr_cpu.py holds the same computation in numpy and scipy, on a full matrix.
"""

import cupy as cp
import cupy.cublas  # for cp.cublas.gemm, a matrix product written into an existing array
import numpy as np
from cupy_backends.cuda.libs import cublas, cusolver
from cupyx.scipy.linalg import solve_triangular

from ntk_gpu import EPS, SB2, kernel_panels_gpu, ntk_diag, ntk_gpu, to_gpu

NEGATIVE_TOL = 1e-6  # a K-random e^2 above -NEGATIVE_TOL K(x, x) is rounding, set to 0 (test_errors_gpu)


class DegenerateEvent(AssertionError):
    """K_P is not positive definite in float64, or training event `event` (0-based, in the draw's order) has rho
    within rounding of 0: the event adds nothing to the events before it, so the ridgeless fit does not exist.
    Shower keys at small alpha_s have such pairs: to first order in eta = m^2/s of a collinear pair, the EFPs of a
    3-parton final state depend on eta only, so two such events with the same pair mass have the same features to
    O(eta^2), below float64's resolution of the NTK's angles. pipeline.save_krr_draws replaces the event and redoes
    the draw."""

    def __init__(self, event, why):
        self.event = int(event)
        super().__init__(f"{why}: training event {self.event}")


def krr_gpu(X_train, Y_train, X_test, Y_test, depth=4, sb2=SB2, targets=("thrust", "K-random"), panel_width=2048,
            chunk=10_000, skip_e2=True):
    """One KRR run: the loss L(P') of each target at the checkpoints P' up to P, and its SEM over the test events.

    Inputs:
    X_train: the P training events, standardized, one per row: a numpy array (P, n0); the fit at P' uses the first P'.
    Y_train: their centred labels, a dict target -> (P,), one entry per labelled target among `targets` (more entries
        are ignored); {} or None if there is none.
    X_test: the n test events, the same way, (n, n0); none may also be a training event.
    Y_test: their centred labels, a dict target -> (n,), likewise.
    depth, sb2: the number of hidden layers and the bias variance (ntk_gpu).
    targets: any of the labelled targets (thrust, C-parameter, sphericity: the keys of Y_train) and "K-random" (KRR_TARGETS in
        keys.py), all from the one Cholesky factorization.
    panel_width: the columns per panel of the Cholesky factor (kernel_panels_gpu); memory and speed, not results.
    chunk: the test events whose errors are computed at once; memory, not results.
    skip_e2: True leaves out each test event's e^2 ("e2_<target>"), which only resampling the test events needs.

    Output: a dict of numpy arrays:
    "P_array": the checkpoints P' (checkpoints, 60 per decade); "P_array_coarse": about 10 per decade of them.
    "rho": cholesky_train_gpu's, (P,).
    "L_<target>": the loss at each P', (len(P_array),); "SEM_L_<target>": its SEM over the n test events.
    "e2_<target>": each test event's e^2 at P_array_coarse, (len(P_array_coarse), n); only if skip_e2 is False.

    Raises DegenerateEvent (cholesky_train_gpu) when a training event adds nothing to the events before it.

    Method: cholesky_train_gpu, train_labels_gpu, then test_errors_gpu on the test events a chunk at a time, summed
    on the GPU. Everything must fit on one H100: L is 8 P^2 / 2 bytes (41 GB at P = 1e5), each chunk adds 8 P chunk.
    """
    labelled = [t for t in targets if t != "K-random"]  # the targets with labels, each fitted to its own
    assert all(t in (Y_train or {}) and t in (Y_test or {}) for t in labelled), f"labels missing for {labelled}"
    # copied to the GPU, which computes the kernel; the labels stay numpy arrays (the functions below copy them over)
    X_train, X_test = to_gpu(X_train), to_gpu(X_test)  # in blocks: a one-piece copy pins twice X's size in host memory
    L_panels, rho = cholesky_train_gpu(X_train, depth, sb2, panel_width)
    # Z = L^{-1} Y, one column per labelled target, and y_test, the test labels in the same columns
    Z = train_labels_gpu(L_panels, np.column_stack([Y_train[t] for t in labelled]), panel_width) if labelled else None
    y_test = np.column_stack([Y_test[t] for t in labelled]) if labelled else None
    # From here on: the test events, a chunk at a time, for the targets.
    n = len(X_test)
    P_array = checkpoints(len(X_train))
    # P_array_coarse: the first P' in P_array at or above each 10-per-decade checkpoint (exactly those
    # checkpoints when P is a power of 10, since they are then in P_array); `rows`: their positions in P_array
    rows = np.unique(np.searchsorted(P_array, checkpoints(len(X_train), 10)))
    P_array_coarse = P_array[rows]
    out = dict(P_array=P_array, P_array_coarse=P_array_coarse, rho=rho)
    # for each target: the sums over test events of e^2 and of (e^2)^2 (on the GPU), and each test event's e^2 at
    # P_array_coarse (on the CPU; unless skip_e2)
    sum1 = {target: cp.zeros(len(P_array)) for target in targets}
    sum2 = {target: cp.zeros(len(P_array)) for target in targets}
    e2 = {} if skip_e2 else {target: np.empty((len(P_array_coarse), n)) for target in targets}
    for i in range(0, n, chunk):
        c = slice(i, i + chunk)  # this chunk: the test events i, ..., i + chunk - 1 (fewer in the last chunk)
        # err2[target][j, m] = e^2 of the chunk's m-th test event at P' = P_array[j], a cupy array per target
        err2 = test_errors_gpu(L_panels, X_train, X_test[c], P_array, targets, Z, None if y_test is None else y_test[c],
                               depth, sb2, panel_width)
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


def checkpoints(P_max, per_decade=60):
    """The training sizes P' where the learning curve is read: geometric, per_decade per decade from 1 to P_max
    (included), rounded to distinct increasing integers: a numpy array.

    Inputs:
    P_max: the largest training size, the last checkpoint.
    per_decade: geometric steps per factor of 10, before rounding; small sizes that round alike are kept once.
    """
    grid = np.geomspace(1, P_max, round(np.log10(P_max) * per_decade) + 1)
    return np.unique(np.round(grid).astype(int))


def cholesky_train_gpu(X, depth=4, sb2=SB2, panel_width=2048, rows=8192):
    """The Cholesky factorization K_P = L L^T of the training events' NTK matrix, in panels, and rho.

    Inputs:
    X: the P training events, standardized, one per row: a float64 cupy array (P, n0).
    depth, sb2, panel_width, rows: as in kernel_panels_gpu.

    Output:
    L_panels: L, lower triangular, as a list of panels laid out like kernel_panels_gpu's (zeros above the diagonal of
        each top square), written over K_P's panels.
    rho: a numpy array (P,), rho[a] = L_aa^2 / K(x_a, x_a) (module docstring).

    Method: a blocked Cholesky factorization, one panel at a time: factor the panel's top square, solve for the rows
    below it, subtract their contribution from the later panels. Raises DegenerateEvent (with the event) if K_P is
    not positive definite in float64, or if some rho is at most P EPS, within rounding of 0.
    """
    L_panels = kernel_panels_gpu(X, depth, sb2, panel_width, rows)  # K_P's panels for now; they become L in place
    # With the panel's b events as block 1 and the later events as block 2, K_P = [[K_11, K_21^T], [K_21, K_22]] and
    # L = [[L_11, 0], [L_21, L_22]] give K_11 = L_11 L_11^T, K_21 = L_21 L_11^T and K_22 - L_21 L_21^T = L_22 L_22^T.
    for k, panel in enumerate(L_panels):
        b = panel.shape[1]  # the panel covers the events k0, ..., k0 + b - 1, with k0 = k * panel_width
        # (1) The top square K_11 (after the step-(3) subtractions of all earlier panels), factored in place as
        #     L_11 L_11^T; its diagonal holds these events' L_aa.
        info = potrf_gpu(panel[:b])
        # info < 0: argument -info of the dpotrf call is illegal (a bug in this code). info > 0: a pivot came out
        # <= 0, so K_P is not positive definite once rounding is included; the failed entry is event k0 + info - 1.
        assert info >= 0, f"dpotrf: argument {-info} is illegal"
        if info > 0:
            raise DegenerateEvent(k * panel_width + info - 1, "K_P is not positive definite in float64")
        if len(panel) > b:  # the last panel has no rows below its square
            # (2) The rows below the square, K_21: from K_21 = L_21 L_11^T, L_21^T = L_11^{-1} K_21^T, a triangular
            #     solve. L_21 is written over K_21.
            panel[b:] = solve_triangular(panel[:b], panel[b:].T, lower=True).T
        # (3) Subtract L_21 L_21^T from each later panel j, which holds the columns j0, ..., j0 + b_j - 1 from row j0
        #     down (j0 = j * panel_width): it needs the rows and columns of those events, which are the rows of this
        #     panel from off = j0 - k0 on.
        for j in range(k + 1, len(L_panels)):
            off = (j - k) * panel_width
            # L_panels[j] -= panel[off:] @ panel[off : off + b_j].T, in place (cp.cublas.gemm(ta, tb, A, B, out=C,
            # alpha, beta): C = alpha A B + beta C, with "T": transposed, "N": not)
            cp.cublas.gemm("N", "T", panel[off:], panel[off : off + L_panels[j].shape[1]], out=L_panels[j],
                           alpha=-1.0, beta=1.0)
    # rho[a] = L_aa^2 / K(x_a, x_a), with L_aa read off the diagonals of the panels' top squares
    L_aa = cp.concatenate([cp.diagonal(p[: p.shape[1]]) for p in L_panels])
    rho = cp.asnumpy(L_aa**2 / ntk_diag(X, depth, sb2=sb2))
    # L_aa^2 is a sum of a <= P terms, so its rounding error is of order a EPS <= P EPS: a rho below P EPS could be
    # pure rounding, and the event is reported as degenerate (DegenerateEvent; save_krr_draws replaces it). This
    # floor is preliminary: the measured noise of the smallest rho was larger (TODO.md, a better uncertainty for rho),
    # so a rho that passes is not necessarily safe.
    if not rho.min() > len(X) * EPS:
        raise DegenerateEvent(rho.argmin(), f"rho = {rho.min():.1e}, within rounding of 0")
    return L_panels, rho


def potrf_gpu(A):
    """The Cholesky factorization A = L L^T of one square matrix on the GPU, in place (cuSOLVER's dpotrf): returns info.

    Inputs:
    A: a symmetric positive definite float64 cupy array, stored row by row; only its lower triangle is read. On
        return its lower triangle holds L and the part above the diagonal is 0.

    Output:
    info: 0 if the factorization worked; a > 0 if it stopped at diagonal entry a (counting from 1), the pivot
        A_aa - sum_{b<a} L_ab^2 having come out <= 0, A then only partly factored; < 0 if argument -info of the call
        is illegal.

    Method: cuSOLVER is called directly because cupy.linalg.cholesky does not report where a factorization failed.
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


def train_labels_gpu(L_panels, y_train, panel_width=2048):
    """z = L^{-1} y_train, the factor of the fit that depends on the labels: a float64 cupy array of y_train's shape,
    (P,), or (P, m) for m targets' labels, one per column.

    Inputs:
    L_panels: the Cholesky factor L of K_P (cholesky_train_gpu).
    y_train: the P centred training labels, in the order of the events given to cholesky_train_gpu: a numpy array (P,),
        or (P, m), one target's labels per column.
    panel_width: the value given to cholesky_train_gpu.
    """
    z = cp.asarray(y_train, dtype=np.float64).reshape(len(y_train), -1)  # the right-hand sides, one per column
    # .copy(): forward_solve_gpu writes over its input, which must not be y_train itself if it is a cupy array
    return forward_solve_gpu(L_panels, z.copy(), panel_width).reshape(np.shape(y_train))


def forward_solve_gpu(L_panels, B, panel_width=2048):
    """Solve L W = B for W on the GPU, panel by panel, in place: returns B, now holding W.

    Inputs:
    L_panels: the Cholesky factor L of K_P (P x P, lower triangular), as the panels from cholesky_train_gpu.
    B: m right-hand sides, one per column, row a belonging to training event a: a float64 cupy array (P, m).
    panel_width: the value given to cholesky_train_gpu; another value would misplace every panel, with no error.

    Method: at each panel, with block 1 its b events and block 2 the later events, L W = B reads L_11 W_1 = B_1 and
    L_21 W_1 + L_22 W_2 = B_2: solve the small triangular system for W_1, subtract L_21 W_1 from B_2, and what remains
    is the same problem on the later events.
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


def test_errors_gpu(L_panels, X_train, X_test, P_array, targets, z=None, y_test=None, depth=4, sb2=SB2,
                    panel_width=2048, rows=2048):
    """Each test event's squared error e^2 at the training sizes P' in P_array, for several targets at once.

    Inputs:
    L_panels: the Cholesky factor L of K_P (cholesky_train_gpu).
    X_train: the P training events given to cholesky_train_gpu, in the same order (cupy, standardized).
    X_test: the n test events (cupy, standardized); none may also be a training event.
    P_array: the training sizes P', increasing, at most P (checkpoints); the fit at P' uses the first P' events.
    targets: a tuple of target names (keys.py): the labelled ones (thrust, C-parameter, sphericity), in the order of the columns of
        z and y_test, and/or "K-random".
    z: train_labels_gpu's z = L^{-1} y_train, (P, m), column j for the j-th labelled target of `targets`; None if
        there is none.
    y_test: the n centred test labels (numpy), (n, m), the same columns; None likewise.
    depth, sb2, panel_width: as given to cholesky_train_gpu.
    rows: training events per block of k; sets memory, not results.

    Output:
    err2: {target: cupy array (len(P_array), n)}, err2[t][j, i] = e^2 of test event i at P' = P_array[j], where, with
        k[a, i] = K(x_a, x_i) and W = L^{-1} k, f_P'(x_i) = sum_{a < P'} W[a, i] z[a, j] for the j-th labelled target:
        a labelled target: (f_P'(x_i) - y_i)^2;  "K-random": K(x_i, x_i) - sum_{a < P'} W[a, i]^2, a K-random e^2
        negative by rounding (above -NEGATIVE_TOL K(x_i, x_i)) set to 0. Stops if a K-random e^2 is more negative than
        that.

    Method: W is computed once, for all P' (module docstring); the sums over a < P' for all P' at once are one matrix
    product each, with the 0/1 matrix M that picks the first P' events.
    """
    labelled = [t for t in targets if t != "K-random"]  # the labelled targets, in the order of z's columns
    assert len(set(targets)) == len(targets), targets
    assert (z is None) == (not labelled), "z must be given exactly when a labelled target is asked for"
    assert z is None or z.shape[1] == len(labelled) == y_test.shape[1], "z, y_test and the labelled targets differ"
    P, n = len(X_train), len(X_test)
    # k, shape (P, n), computed `rows` training events at a time, since ntk_gpu's intermediate arrays take about 3
    # times the block. Assumed: no event is in both sets, so ntk_gpu's offset (for an event paired with itself) is
    # not needed.
    k = cp.empty((P, n))
    for r in range(0, P, rows):
        k[r : r + rows] = ntk_gpu(X_train[r : r + rows], X_test, depth, sb2=sb2)
    W = forward_solve_gpu(L_panels, k, panel_width)  # W = L^{-1} k, written over k
    # M[j, a] = 1 if training event a is among the first P' = P_array[j] events (a < P'), else 0
    M = (cp.arange(P) < cp.asarray(P_array)[:, None]).astype(np.float64)
    out = {}  # the output err2, one array per target
    # the labelled targets must come first: the K-random part squares W in place
    for j, target in enumerate(labelled):
        f = (M * z[:, j]) @ W  # f[l, i] = sum_{a < P'} z_aj w_a(x_i) = f_P'(x_i), with P' = P_array[l]
        out[target] = (f - cp.asarray(y_test[:, j], dtype=np.float64)) ** 2
    if "K-random" in targets:
        W *= W  # w_a(x_i)^2, in place
        diag = ntk_diag(X_test, depth, sb2=sb2)  # K(x_i, x_i)
        err2 = diag - M @ W  # K(x_i, x_i) - sum_{a < P'} w_a(x_i)^2, with P' = P_array[j]
        # a squared distance, so it is not negative, except by rounding once the fit is exact to rounding precision
        # (rows that span few directions, as the m = 1 Gaussian's: exact beyond a few hundred training events). Then
        # e^2 is the difference of two nearly equal numbers, and a few rounding errors can make it negative. Such
        # values, above -NEGATIVE_TOL K(x_i, x_i), are set to 0; a deeper one is a bug and stops. The smallest
        # e^2 / K(x_i, x_i) is found on the GPU and tested on the CPU: (err2 < 0).any(), a reduction over a
        # true/false cupy array, fails to compile with our CUDA 12.6, while .min() works.
        worst = float(cp.asnumpy((err2 / diag).min()))
        assert worst >= -NEGATIVE_TOL, f"e^2_K-random = {worst:.1e} K(x, x) < 0 beyond rounding"
        out["K-random"] = cp.maximum(err2, 0.0)
    return {target: out[target] for target in targets}  # in the order of targets
