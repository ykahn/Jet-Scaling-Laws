"""The NTK (neural tangent kernel) of a ReLU network on the GPU: the matrix of pairs of events, in panels, and products with it.

K(x, x') is the NTK of a fully connected ReLU network with `depth` hidden layers, weight variance SW2 and bias
variance SB2, on standardized events x, x' (keys.py) with n0 features. With Sigma(x, x') the covariance of the
pre-activations of a layer, the recursion over the layers is
    start:      Sigma(x, x') = SW2 x.x' / n0 + SB2,                 K = Sigma
    each layer: Sigma(x, x') = SW2 relu_relu(Sigma) + SB2,          K = K SW2 step_step(Sigma) + Sigma
where, with cos theta = Sigma(x, x') / sqrt(Sigma(x, x) Sigma(x', x')), the two Gaussian averages of a ReLU layer are
    relu_relu = <relu(u) relu(u')> = sqrt(Sigma(x, x) Sigma(x', x')) (sin theta + (pi - theta) cos theta) / 2 pi,
    step_step = <step(u) step(u')> = (pi - theta) / 2 pi,
(u, u') a centred Gaussian pair with covariance Sigma; step = relu' (1 if u > 0, else 0). An event with itself has
theta = 0, set exactly (the diagonal fix): computed, cos theta would be 1 - delta with delta ~ 1e-16 and
arccos(1 - delta) ~ sqrt(2 delta) ~ 1e-8. So Sigma(x, x) = SW2 Sigma(x, x) / 2 + SB2 and K(x, x) = K SW2 / 2 + Sigma
on the diagonal (ntk_diag). ETC/LEGACY_ntk_cpu.py holds the same recursion in numpy (ntk, arccos_relu).
"""

import cupy as cp

EPS = 2.0**-53  # float64 rounding: one operation is off by at most EPS relative (1.1e-16)
SW2, SB2 = 2.0, 0.1  # the variances of the network's weights and biases

# One layer of the recursion for every pair of events at once, as a GPU kernel (a function compiled for the GPU and
# run by many threads in parallel; not the NTK kernel). Each thread takes one pair: row i // n2, column i % n2 of the
# block (n2 columns). Inputs s11, s22 = Sigma(x, x), Sigma(x', x'); s12, k = Sigma(x, x'), K(x, x'), overwritten with
# the next layer's. The operations and their order are those of ETC/LEGACY_ntk_cpu.py's arccos_relu, so the result is
# the same to the last bit: each +, -, *, / is its own CUDA function (__dadd_rn(a, b) = a + b, etc.), so that the
# compiler cannot fuse a product and a sum into one rounding, and cos^2 is pow(c, 2.0), as cupy computes cos**2.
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
    """The NTK matrix K(x, x') for the events x of X1 and x' of X2, on the GPU: a float64 cupy array (n, n').

    Inputs:
    X1: the n events x, standardized, one per row: a float64 cupy array (n, n0).
    X2: the n' events x', the same way: (n', n0).
    depth: the number of hidden layers.
    sw2, sb2: the variances of the weights and biases (SW2, SB2).
    offset: when X1 is a block of X2's rows, X1[a] = X2[a + offset]: the pairs of an event with itself get theta = 0
        exactly. None: no event is in both.

    Method: each layer of the recursion (module docstring) is one call of the GPU kernel _NTK_LAYER.
    """
    n0 = X1.shape[1]
    Sigma12 = sw2 * (X1 @ X2.T) / n0 + sb2
    Sigma11 = sw2 * cp.einsum("ij,ij->i", X1, X1) / n0 + sb2
    Sigma22 = sw2 * cp.einsum("ij,ij->i", X2, X2) / n0 + sb2
    K = Sigma12.copy()
    # _NTK_LAYER marks a pair as the same event when its column minus its row equals offset; offset = None becomes
    # n' (column minus row is at most n' - 1, so no pair is marked)
    n2 = X2.shape[0]
    offset = n2 if offset is None else offset
    for _ in range(depth):
        # Sigma12 and K are overwritten with the next layer's; Sigma11[:, None] and Sigma22[None, :] give each pair
        # its row's Sigma(x, x) and its column's Sigma(x', x')
        _NTK_LAYER(Sigma11[:, None], Sigma22[None, :], sw2, sb2, n2, offset, Sigma12, K)
        Sigma11, Sigma22 = sw2 * Sigma11 / 2 + sb2, sw2 * Sigma22 / 2 + sb2
    return K


def ntk_diag(X, depth=4, sw2=SW2, sb2=SB2):
    """K(x, x) of each event x, a row of X (n, n0), numpy or cupy: an array (n,) of the same kind.

    Method: the diagonal recursion of the module docstring (theta = 0).
    """
    xp = cp.get_array_module(X)  # numpy or cupy, whichever X is
    Sigma = sw2 * xp.einsum("ij,ij->i", X, X) / X.shape[1] + sb2
    K = Sigma.copy()
    for _ in range(depth):
        Sigma = sw2 * Sigma / 2 + sb2
        K = K * sw2 / 2 + Sigma
    return K


def kernel_panels_gpu(X, depth=4, panel_width=2048, rows=8192):
    """The NTK matrix K[a, a'] = K(x_a, x_a') of the P events x_a = X[a], on the GPU, as the panels of its lower triangle.

    Inputs:
    X: the P events, standardized (keys.py), one per row: a float64 cupy array (P, n0).
    depth: the number of hidden layers (ntk_gpu).
    panel_width: the columns per panel.
    rows: the rows of a panel computed at once; sets memory, not results.

    Output:
    K_panels: a list of float64 cupy arrays; panel k = K[k0:, k0 : k0 + panel_width], k0 = k * panel_width, the last
        one narrower. A panel's top square is stored in full (its upper half mirrors the lower).

    Method: K is symmetric, so its lower triangle holds all of it in half the memory (K in full is 8 P^2 bytes, 80 GB
    at P = 1e5, one whole H100). The Cholesky factorization and the products K V (panels_matvec_gpu) work from panels.
    """
    P = len(X)
    K_panels = []
    for k0 in range(0, P, panel_width):
        b = min(panel_width, P - k0)  # the panel's columns: events k0, ..., k0 + b - 1
        K_panel = cp.empty((P - k0, b))  # its rows: events k0, ..., P - 1
        for r in range(k0, P, rows):  # a few rows at a time: ntk_gpu's temporaries are ~3x its block
            # row i of this block is event r + i and column c is event k0 + c: the same event when c = i + (r - k0),
            # which ntk_gpu's offset marks (angle exactly 0); None for blocks below the diagonal
            offset = r - k0 if r - k0 < b else None
            K_panel[r - k0 : r - k0 + rows] = ntk_gpu(X[r : r + rows], X[k0 : k0 + b], depth, offset=offset)
        K_panels.append(K_panel)
    return K_panels


def panels_matvec_gpu(K_panels, V):
    """The product K V from K's panels (kernel_panels_gpu), on the GPU: a float64 cupy array (P, s).

    Inputs:
    K_panels: the panels of a symmetric P x P matrix K.
    V: s vectors of length P, as columns: a float64 cupy array (P, s).

    Method: each panel adds two products to K V: the entries it stores times V's rows of its columns, and their mirror
    images in K's upper triangle, which no panel stores: the panel's part below its top square, transposed.
    """
    P = len(V)
    KV = cp.zeros_like(V)
    for K_panel in K_panels:
        k0 = P - len(K_panel)  # the panel's first column (and row): it holds the rows k0, ..., P - 1
        b = K_panel.shape[1]  # its columns: K's columns k0, ..., k0 + b - 1
        KV[k0:] += K_panel @ V[k0 : k0 + b]  # the stored entries K[i, j], i >= k0, j in the panel's columns
        # K[i, j] for i in the panel's columns and j > k0 + b - 1 (right of the top square, in the upper triangle)
        # equals K[j, i], the panel's part below its top square: that part transposed, times V's rows k0 + b, ...
        KV[k0 : k0 + b] += K_panel[b:].T @ V[k0 + b :]
    return KV
