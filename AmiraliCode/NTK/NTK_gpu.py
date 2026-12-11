import cupy as cp

from NTK_spectrum import ntk


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """The NTK (neural tangent kernel) matrix of P events on the GPU, K[a, a'] = K(x_a, x_a'), x_a = X[a] (K(x, x')
    from ntk in NTK_spectrum.py, with its defaults sw2 = 2, sb2 = 0.1): its lower triangle, stored as column panels
    (each panel's top square is stored in full). Used for K_P, the matrix of the KRR training events
    (cholesky_train_gpu in KRR_gpu.py), and for the spectrum of a sample of N = P events (top_eigs_gpu in
    NTK_spectrum_gpu.py). The spectrum's matrix is K / N (kernel_matrix in NTK_spectrum.py); its eigenvalues are
    those of K divided by N, with the same eigenvectors. So the panels hold K itself, and the caller divides the
    eigenvalues by N.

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
    it, and so do the spectra, through the products K V (panels_matvec_gpu; V a block of P-long vectors). The
    entries come from ntk, used as written: it calls numpy functions, and numpy hands each call on cupy arrays to
    cupy, which runs it on the GPU.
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


def panels_matvec_gpu(K_panels, V):
    """The product K V, from K's lower-triangle panels, on the GPU.

    Inputs: K_panels: the panels of a symmetric P x P matrix K, as kernel_panels_gpu returns them: panel k =
    K[k0:, k0 : k0 + b], with k0 its first column and b its number of columns, and its top b x b square stored in
    full. Together the panels cover the columns 0, ..., P - 1 once each. Each panel's k0 is read off as P minus its
    number of rows. V: a float64 cupy array of shape (P, s): s vectors of length P, as columns (s = 1 for one
    vector, shape (P, 1)).
    Output: K V, a float64 cupy array of shape (P, s).

    How: K is never built in full. Take an entry K[i, j] (row i, column j of K), and let k0 be the first column of
    the panel that holds column j. If i >= k0, the entry is in that panel, in the panel's row i - k0. If i < k0 (row
    i lies above that panel), the entry is stored nowhere. But K[i, j] = K[j, i], and K[j, i] is in the panel that
    holds column i, in its part below the top square (j lies past that panel's columns). So each panel (first column
    k0, b columns) adds two products to K V. The first is the panel times V's rows k0, ..., k0 + b - 1: the entries
    it stores. The second is the panel's part below its top square, transposed, times V's rows k0 + b, ..., P - 1:
    the entries K[i, j] with i = k0, ..., k0 + b - 1 and j = k0 + b, ..., P - 1, which lie right of the top square,
    in K's upper triangle.
    """
    P = len(V)
    KV = cp.zeros_like(V)
    for K_panel in K_panels:
        k0 = P - len(K_panel)  # the panel's first column (and row): it holds the rows k0, ..., P - 1
        b = K_panel.shape[1]  # its number of columns: K's columns k0, ..., k0 + b - 1
        # the entries the panel stores, K[i, j] for i = k0, ..., P - 1 and j = k0, ..., k0 + b - 1: row i of K V gets
        # the sum over these j of K[i, j] V[j]
        KV[k0:] += K_panel @ V[k0 : k0 + b]
        # the entries right of the panel's top square, in K's upper triangle: K[i, j] for i = k0, ..., k0 + b - 1 and
        # j = k0 + b, ..., P - 1. No panel stores them, but K[i, j] = K[j, i], which is the panel's part below its top
        # square (its rows from b on); so that part, transposed, times V's rows k0 + b, ..., P - 1
        KV[k0 : k0 + b] += K_panel[b:].T @ V[k0 + b :]
    return KV
