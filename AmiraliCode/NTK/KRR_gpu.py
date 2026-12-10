import cupy as cp

from NTK_spectrum import ntk


def kernel_panels_gpu(X, depth=4, width=2048, rows=8192):
    """K_P's lower triangle on the GPU, cut into column panels: a list of cupy arrays.

    K_P[a, a'] = K(x_a, x_a'), x_a: the rows of X (a cupy array, P rows). Panel k covers the columns k0, ...,
    k0 + width - 1, where k0 = k * width, and the rows from k0 down to P - 1: panel k = K_P[k0:, k0 : k0 + width].
    The last panel may be narrower.

    Why panels: all of K_P takes 8 P^2 bytes, 80 GB at P = 1e5, a whole GPU; the Cholesky factor needs only the
    lower triangle, half of it. Each panel is filled `rows` rows at a time by ntk from NTK_spectrum.py, unchanged:
    its inputs are cupy arrays, and numpy passes each of its operations on cupy arrays to cupy, which runs it on
    the GPU.
    """
    P = len(X)
    panels = []
    for k0 in range(0, P, width):  # k0 = 0, width, 2 width, ...: the first column of each panel
        b = min(width, P - k0)  # the panel's number of columns: width, or what is left for the last panel
        # GPU memory for the rows k0, ..., P - 1 and the columns k0, ..., k0 + b - 1: row i of the panel is event
        # k0 + i. Its top b x b square is filled in full; the part above the diagonal is a copy (K_P is symmetric).
        panel = cp.empty((P - k0, b))
        # `rows` rows at a time, from the diagonal down: ntk's temporaries take about 9 times the block
        for r in range(k0, P, rows):
            # Row i of this block is event r + i, column c is event k0 + c: the same event when c = i + (r - k0),
            # so ntk's offset is r - k0. Only blocks that reach the diagonal (r - k0 < b) contain an event paired
            # with itself; for the others, offset is None.
            offset = r - k0 if r - k0 < b else None
            # K_P between the events r, ..., r + rows - 1 and k0, ..., k0 + b - 1, into the panel's rows from
            # r - k0 on (near the bottom the slices stop at P, so the last block is shorter)
            panel[r - k0 : r - k0 + rows] = ntk(X[r : r + rows], X[k0 : k0 + b], depth, offset=offset)
        panels.append(panel)
    return panels
