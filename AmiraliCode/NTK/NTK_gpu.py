import cupy as cp

from NTK_spectrum import ntk


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """The NTK (neural tangent kernel) matrix of P events on the GPU, K[a, a'] = K(x_a, x_a'), x_a = X[a] (K(x, x')
    from ntk in NTK_spectrum.py, with its defaults sw2 = 2, sb2 = 0.1): its lower triangle, stored as column panels
    (each panel's top square is stored in full). Used for K_P, the matrix of the KRR training events
    (cholesky_train_gpu in KRR_gpu.py), and for the spectrum of a sample of N = P events (NTK_spectrum_gpu.py, to be
    written). The spectrum's matrix is K / N (kernel_matrix in NTK_spectrum.py); its eigenvalues are those of K
    divided by N, with the same eigenvectors. So the panels hold K itself, and the caller divides the eigenvalues by N.

    Inputs: X, the P events, standardized (each of the 337 efpV3D20 features shifted and scaled, as by
    KRRrun_inputFeatures or NTKsample_inputFeatures): a float64 cupy array, P x 337, one event per row; event a is
    row a (counting from 0). depth: the number of hidden layers of the ReLU network whose NTK this is. panel_width:
    the number of columns per panel. rows: the number of rows of a panel computed at once.
    Output: K_panels, a list of float64 cupy arrays. Panel k holds the columns k0, ..., k0 + panel_width - 1 of K
    (k0 = k * panel_width), from row k0 down to row P - 1: panel k = K[k0:, k0 : k0 + panel_width]. The last panel
    may be narrower.

    Why panels: all of K takes 8 P^2 bytes (8 bytes per float64 entry), so 80 GB at P = 1e5: all the memory of an
    80 GB GPU. K is symmetric, so its lower triangle holds all of it, in about half the memory (a little more, since
    each panel's top square is stored in full: about 41 GB at P = 1e5). The Cholesky factorization (KRR) works from
    it, and so will the products K V of the spectra (V a block of P-long vectors; to be written). The entries come
    from ntk, used as written: it calls numpy functions, and numpy hands each call on cupy arrays to cupy, which
    runs it on the GPU.
    """
    P = len(X)
    K_panels = []
    for k0 in range(0, P, panel_width):  # k0 = 0, panel_width, 2 panel_width, ...: each panel's first column
        b = min(panel_width, P - k0)  # the panel's number of columns: panel_width, or what is left (last panel)
        # GPU memory for the rows k0, ..., P - 1 and the columns k0, ..., k0 + b - 1: row i of the panel is event
        # k0 + i. Its top b x b square is filled in full: above the diagonal it holds the mirror image of the
        # entries below it (K is symmetric; computed by ntk, not copied, so equal to them up to rounding).
        K_panel = cp.empty((P - k0, b))
        # ntk's intermediate arrays take about 9 times the memory of the block it returns, so the panel is filled
        # `rows` rows at a time, from the diagonal down
        for r in range(k0, P, rows):
            # The block computed now holds the rows r, ..., r + rows - 1 of K (row i of the block is event r + i)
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
