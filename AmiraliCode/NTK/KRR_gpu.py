import cupy as cp
import numpy as np
from cupy_backends.cuda.libs import cublas, cusolver
from cupyx.scipy.linalg import solve_triangular

from NTK_spectrum import EPS, ntk, ntk_diag


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """K_P, the NTK (neural tangent kernel) matrix of the training events, on the GPU: its lower triangle, stored
    as column panels (each panel's top square is stored in full).

    Inputs: X, the P training events, standardized (each of the 337 efpV3D20 features shifted and scaled, as by
    KRRrun_inputFeatures): a float64 cupy array, P x 337, one event per row; event a is row a (counting from 0).
    depth: the number of hidden layers of the network. panel_width: the number of columns per panel. rows: the
    number of rows of a panel computed at once.
    Output: panels, a list of float64 cupy arrays. Panel k holds the columns k0, ..., k0 + panel_width - 1 of K_P
    (k0 = k * panel_width), from row k0 down to row P - 1: panel k = K_P[k0:, k0 : k0 + panel_width], where
    K_P[a, a'] = K(x_a, x_a'). The last panel may be narrower.

    Why panels: all of K_P takes 8 P^2 bytes (8 bytes per float64 entry), so 80 GB at P = 1e5: all the memory of
    an 80 GB GPU. The Cholesky factorization needs only the lower triangle, half of it. The entries come from ntk
    in NTK_spectrum.py, used as written: it calls numpy functions, and numpy hands each call on cupy arrays to
    cupy, which runs it on the GPU.
    """
    P = len(X)
    panels = []
    for k0 in range(0, P, panel_width):  # k0 = 0, panel_width, 2 panel_width, ...: each panel's first column
        b = min(panel_width, P - k0)  # the panel's number of columns: panel_width, or what is left (last panel)
        # GPU memory for the rows k0, ..., P - 1 and the columns k0, ..., k0 + b - 1: row i of the panel is event
        # k0 + i. Its top b x b square is filled in full: above the diagonal it holds the mirror image of the
        # entries below it (K_P is symmetric).
        panel = cp.empty((P - k0, b))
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
            panel[r - k0 : r - k0 + rows] = ntk(X[r : r + rows], X[k0 : k0 + b], depth, offset=offset)
        panels.append(panel)
    return panels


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
    Output: (panels, rho). panels: L, lower triangular, as a list of float64 cupy arrays laid out like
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
    panels = kernel_panels_gpu(X, depth, panel_width, rows)  # K_P's lower triangle; it becomes L in place
    for k, panel in enumerate(panels):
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
        for j in range(k + 1, len(panels)):
            off = (j - k) * panel_width
            panels[j] -= panel[off:] @ panel[off : off + panels[j].shape[1]].T
    # rho[a] = L_aa^2 / K(x_a, x_a), with L_aa read off the diagonals of the panels' top squares
    L_aa = cp.concatenate([cp.diagonal(p[: p.shape[1]]) for p in panels])
    rho = cp.asnumpy(L_aa**2 / ntk_diag(X, depth))
    # a rho below P EPS could be pure rounding: the run stops there (cholesky_train's comment gives the reasoning)
    assert rho.min() > len(X) * EPS, f"rho = {rho.min():.1e} at event {rho.argmin()}, within rounding of 0"
    return panels, rho
