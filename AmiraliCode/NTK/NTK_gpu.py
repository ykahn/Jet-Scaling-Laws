import cupy as cp

from NTK_spectrum import SB2, SW2

# A GPU kernel (a function compiled for the GPU and run by many threads in parallel; not the NTK kernel) that does
# one layer of ntk (NTK_spectrum.py: the loop body of ntk, with arccos_relu) for the entries Sigma(x, x') and K(x, x')
# of every pair of events at once, in one pass over the GPU memory; ntk_gpu updates Sigma(x, x) and Sigma(x', x')
# itself. Each thread takes one pair: row i // n2, column i % n2 of the block (i counts the pairs row by row; n2 is
# the number of columns). Its inputs are Sigma(x, x), Sigma(x', x') (s11, s22) and its entries of Sigma(x, x') and
# K (s12, k), which it overwrites with the next layer's.
# The operations and their order are those of ntk, so the result is the same to the last bit. This needs two things:
# - Each +, -, *, / is a CUDA function that rounds it on its own, as ntk's array operations do: __dadd_rn(a, b) = a + b,
#   __dsub_rn(a, b) = a - b, __dmul_rn(a, b) = a * b, __ddiv_rn(a, b) = a / b. Written a * b + c, the compiler would
#   fuse the product and the sum into one rounding, which changes the last bits.
# - cos^2 is pow(c, 2.0), as cupy computes cos**2 (c * c differs in the last bit).
# The constants are np.pi and 2 * np.pi, written out in full.
_NTK_LAYER = cp.ElementwiseKernel(
    "float64 s11, float64 s22, float64 sw2, float64 sb2, int64 n2, int64 offset",
    "float64 s12, float64 k",
    """
    // __dadd_rn, __dsub_rn, __dmul_rn, __ddiv_rn: a + b, a - b, a * b, a / b
    double norm = sqrt(__dmul_rn(s11, s22));                           // norm = sqrt(s11 * s22)
    double c = __ddiv_rn(s12, norm);                                   // c = cos theta = s12 / norm
    c = c < -1.0 ? -1.0 : (c > 1.0 ? 1.0 : c);                         // clipped to [-1, 1]
    if ((long long)(i % n2) - (long long)(i / n2) == offset) c = 1.0;  // the same event: cos theta = 1 exactly
    double theta = acos(c);
    double pi_minus_theta = __dsub_rn(3.141592653589793, theta);       // pi - theta
    // relu_relu = norm * (sqrt(1 - c^2) + (pi - theta) * c) / (2 pi), with sqrt(1 - c^2) = sin theta
    double relu_relu = __ddiv_rn(__dmul_rn(norm, __dadd_rn(sqrt(__dsub_rn(1.0, pow(c, 2.0))),
                                                           __dmul_rn(pi_minus_theta, c))), 6.283185307179586);
    double step_step = __ddiv_rn(pi_minus_theta, 6.283185307179586);  // step_step = (pi - theta) / (2 pi)
    s12 = __dadd_rn(__dmul_rn(sw2, relu_relu), sb2);                   // Sigma = sw2 * relu_relu + sb2
    k = __dadd_rn(__dmul_rn(__dmul_rn(k, sw2), step_step), s12);       // K = K * sw2 * step_step + Sigma
    """,
    "ntk_layer",
)


def ntk_gpu(X1, X2, depth=4, sw2=SW2, sb2=SB2, offset=None):
    """ntk (NTK_spectrum.py) on the GPU with each layer in one GPU kernel (_NTK_LAYER, a function compiled for the
    GPU; not the NTK kernel): the same numbers, bit for bit, about 4 times faster.
    Elaboration: ntk on cupy arrays runs each layer as about twenty array operations, each a pass over the GPU
    memory; here _NTK_LAYER does a layer's operations for every pair of events at once, in the same order and with
    the same rounding.

    Inputs:
    X1: the events x, standardized, one per row: a float64 cupy array, n x n0 (n0 = 337 features).
    X2: the events x', the same way: n' x n0.
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    sw2: the variance of the network's weights, as in ntk.
    sb2: the variance of its biases, as in ntk.
    offset: as in ntk: when X1 is a block of X2's rows, X1[a] = X2[a + offset], and each pair of an event with itself
        gets theta = 0 exactly. None: no event is in both.

    Output:
    K: the NTK matrix K(x, x'), a float64 cupy array, n x n'.
    """
    n0 = X1.shape[1]
    # the start, as in ntk
    Sigma12 = sw2 * (X1 @ X2.T) / n0 + sb2
    Sigma11 = sw2 * cp.einsum("ij,ij->i", X1, X1) / n0 + sb2
    Sigma22 = sw2 * cp.einsum("ij,ij->i", X2, X2) / n0 + sb2
    K = Sigma12.copy()
    # _NTK_LAYER marks a pair as the same event when its column minus its row equals offset. offset = None is
    # replaced by n' (= n2): column minus row is at most n' - 1, so no pair is marked.
    n2 = X2.shape[0]
    offset = n2 if offset is None else offset
    for _ in range(depth):
        # Sigma12 and K are overwritten with the next layer's; Sigma11[:, None] and Sigma22[None, :] give each pair
        # its row's Sigma(x, x) and its column's Sigma(x', x')
        _NTK_LAYER(Sigma11[:, None], Sigma22[None, :], sw2, sb2, n2, offset, Sigma12, K)
        Sigma11, Sigma22 = sw2 * Sigma11 / 2 + sb2, sw2 * Sigma22 / 2 + sb2
    return K


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """The NTK (neural tangent kernel) matrix K of P events on the GPU, K[a, a'] = K(x_a, x_a') with x_a = X[a]: its
    lower triangle, stored as column panels (blocks of panel_width columns; see Output).
    Elaboration: K(x, x') is ntk in NTK_spectrum.py, with its defaults sw2 = 2, sb2 = 0.1 (the variances of the
    network's weights and biases). Used for K_P, the matrix of the training events of KRR (kernel regression with the
    NTK, no ridge; cholesky_train_gpu in KRR_gpu.py), and for the spectrum of a sample of N = P events (top_eigs_gpu
    in NTK_spectrum_gpu.py). The spectrum's matrix is K / N (kernel_matrix in NTK_spectrum.py); its eigenvalues are
    those of K divided by N, with the same eigenvectors. So the panels hold K itself, and the caller divides the
    eigenvalues by N.

    Inputs:
    X: the P events, standardized, one event per row: a float64 cupy array, P x 337.
        Elaboration: standardized means each of the 337 features of the efpV3D20 feature set is shifted and scaled,
        as by KRRrun_inputFeatures (KRR.py) or NTKsample_inputFeatures (NTK_spectrum.py). Event a is row a (counting
        from 0).
    depth: the number of hidden layers of the ReLU network whose NTK this is.
    panel_width: the number of columns per panel.
    rows: the number of rows of a panel computed at once.
        Elaboration: it caps the GPU memory used, since ntk_gpu's intermediate arrays take about 3 times the memory of
        the block it returns.

    Output:
    K_panels: a list of float64 cupy arrays; panel k = K[k0:, k0 : k0 + panel_width], with k0 = k * panel_width.
        Elaboration: panel k holds the columns k0, ..., k0 + panel_width - 1 of K, from row k0 down to row P - 1. The
        last panel may be narrower. A panel's top square (its first rows, as many as it has columns) is stored in
        full: above the diagonal it holds the mirror image of the entries below it.

    Method: the entries come from ntk_gpu, which gives the same numbers as ntk, bit for bit.

    Why panels: all of K takes 8 P^2 bytes (8 bytes per float64 entry), so 80 GB at P = 1e5: all the memory of an
    80 GB GPU. K is symmetric, so its lower triangle holds all of it, in about half the memory.
    Elaboration: a little more than half, since each panel's top square is stored in full: about 41 GB at P = 1e5.
    The Cholesky factorization (KRR) works from the lower triangle, and so do the spectra, through the products K V
    (panels_matvec_gpu; V a block of P-long vectors).
    """
    P = len(X)
    K_panels = []
    for k0 in range(0, P, panel_width):  # k0 = 0, panel_width, 2 panel_width, ...: each panel's first column
        b = min(panel_width, P - k0)  # the panel's number of columns: panel_width, or what is left (last panel)
        # GPU memory for the rows k0, ..., P - 1 and the columns k0, ..., k0 + b - 1: row i of the panel is event
        # k0 + i. Its top b x b square is filled in full: above the diagonal it holds the mirror image of the
        # entries below it (K is symmetric; computed by ntk_gpu, not copied, so equal to them up to rounding).
        K_panel = cp.empty((P - k0, b))
        # ntk_gpu's intermediate arrays take about 3 times the memory of the block it returns, so the panel is filled
        # `rows` rows at a time, from the diagonal down
        for r in range(k0, P, rows):
            # The block computed now holds the rows r, ..., r + rows - 1 of K (row i of the block is event r + i)
            # and the panel's columns (column c is event k0 + c). ntk_gpu's offset marks the entries that pair an event
            # with itself, whose angle it sets to exactly 0: row i and column c are the same event when
            # c = i + (r - k0), so offset = r - k0. Only blocks that reach the diagonal (r - k0 < b) contain such
            # entries; for the others, offset is None.
            offset = r - k0 if r - k0 < b else None
            # into the panel's rows from r - k0 on (near the bottom the slices stop at P, so the last block is
            # shorter)
            K_panel[r - k0 : r - k0 + rows] = ntk_gpu(X[r : r + rows], X[k0 : k0 + b], depth, offset=offset)
        K_panels.append(K_panel)
    return K_panels


def panels_matvec_gpu(K_panels, V):
    """The product K V, from K's lower-triangle panels, on the GPU.

    Inputs:
    K_panels: the panels of a symmetric P x P matrix K, as kernel_panels_gpu returns them.
        Elaboration: panel k = K[k0:, k0 : k0 + b], with k0 its first column and b its number of columns, and its top
        b x b square stored in full. Together the panels cover the columns 0, ..., P - 1 once each. Each panel's k0 is
        read off as P minus its number of rows.
    V: s vectors of length P, as columns: a float64 cupy array of shape (P, s).
        Elaboration: s = 1 for one vector, shape (P, 1).

    Output:
    KV: the product K V, a float64 cupy array of shape (P, s).

    Method: K is never built in full. Each panel adds two products to K V: one for the entries it stores, and one for
    their mirror images in K's upper triangle, which no panel stores.
    Elaboration: take an entry K[i, j] (row i, column j of K), and let k0 be the first column of the panel that holds
    column j. If i >= k0, the entry is in that panel, in the panel's row i - k0. If i < k0 (row i lies above that
    panel), the entry is stored nowhere. But K[i, j] = K[j, i], and K[j, i] is in the panel that holds column i, in
    its part below the top square (j lies past that panel's columns). So each panel (first column k0, b columns) adds
    two products to K V. The first is the panel times V's rows k0, ..., k0 + b - 1: the entries it stores. The second
    is the panel's part below its top square, transposed, times V's rows k0 + b, ..., P - 1: the entries K[i, j] with
    i = k0, ..., k0 + b - 1 and j = k0 + b, ..., P - 1, which lie right of the top square, in K's upper triangle.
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
