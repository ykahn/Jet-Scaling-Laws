"""Toy example: the NTK spectrum when the features are the spherical harmonics Y_lm, l <= L, of points uniform on S^2.

The features are scaled so that x.x'/n0 = K_L(gamma) = (1/n_L) sum_{l<=L} (2l+1) P_l(cos gamma), n_L = (L+1)^2 (the
addition theorem), so the NTK is a function g(K_L(gamma)) of the angle gamma between the two points alone. Such a kernel
has the Y_lm of every l as eigenfunctions, with the eigenvalue
    lambda_l = (1/2) int_0^pi g(K_L(gamma)) P_l(cos gamma) sin(gamma) dgamma,   repeated 2l+1 times.
The NTK is AmiraliCode's (ETC/LEGACY_ntk_cpu.ntk: ReLU, depth 4, sw2 = 2, sb2 = 0.1), written here for one pair.
Run from AmiraliCode: python dimensionArgument/toy_s2.py -> plots/dimensionArgument/toy_s2_ntk_spectrum.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import roots_legendre

DEPTH, SW2, SB2 = 4, 2.0, 0.1
LS = (1, 4, 16, 64)
L_MAX = 700  # eigenvalues up to this l


def ntk_of_overlap(rho):
    """The NTK of two points with x.x/n0 = x'.x'/n0 = 1 and x.x'/n0 = rho (an array)."""
    s12, s11 = SW2 * rho + SB2, SW2 + SB2
    K = s12.copy()
    for _ in range(DEPTH):
        cos = np.clip(s12 / s11, -1, 1)
        theta = np.arccos(cos)
        s12 = SW2 * s11 * (np.sqrt(1 - cos**2) + (np.pi - theta) * cos) / (2 * np.pi) + SB2
        s11 = SW2 * s11 / 2 + SB2
        K = K * SW2 * (np.pi - theta) / (2 * np.pi) + s12
    return K


nodes, weights = roots_legendre(20000)
gamma, w = np.pi * (nodes + 1) / 2, np.pi * weights / 2  # Gauss-Legendre on [0, pi]
c = np.cos(gamma)
P = np.empty((L_MAX + 1, len(c)))  # P[l] = P_l(cos gamma), by the recurrence (l + 1) P_{l+1} = (2l + 1) c P_l - l P_{l-1}
P[0], P[1] = 1, c
for l in range(1, L_MAX):
    P[l + 1] = ((2 * l + 1) * c * P[l] - l * P[l - 1]) / (l + 1)
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))
colours = plt.cm.viridis(np.linspace(0, 0.85, len(LS)))
for L, colour in zip(LS, colours):
    n_L = (L + 1) ** 2
    K_L = (2 * np.arange(L + 1) + 1) @ P[: L + 1] / n_L
    g = ntk_of_overlap(K_L)
    ells = np.arange(1, L_MAX + 1)
    lam = 0.5 * P[1:] @ (w * np.sin(gamma) * g)
    k_first, k_last = ells**2 + 1, (ells + 1) ** 2  # the modes of l: k = l^2 + 1, ..., (l + 1)^2 (k = 1 is l = 0)
    k = np.ravel(np.column_stack([k_first, k_last]))
    left.plot(k, np.repeat(np.abs(lam) / lam[0], 2), color=colour, label=rf"$L = {L}$,  $n_L = {n_L:,}$")
    left.axvline(n_L, color=colour, ls=":", lw=1)
    right.plot(gamma, g / g[0], color=colour, label=rf"$L = {L}$")
kk = np.array([3e3, 3e5])
left.plot(kk, 3e-3 * (kk / kk[0]) ** -1.5, "k--", lw=1, label=r"$\propto k^{-3/2}$  ($d = 2$)")
left.set(xscale="log", yscale="log", xlabel="mode $k$", ylabel=r"$\lambda_k / \lambda_2$   ($k = 1$, the constant mode, left out)",
         title=r"dotted: $k = n_L$")
left.legend(fontsize=9)
right.set(xscale="log", xlabel=r"angle $\gamma$ between the two points", ylabel=r"NTK$(\gamma)$ / NTK$(0)$")
right.legend(fontsize=9)
fig.suptitle(r"Toy: NTK ($L_\mathrm{NTK} = 4$, $\sigma_b^2 = 0.1$) on the features $Y_{\ell m}$, $\ell \leq L$, of points uniform on $S^2$" + "\n"
             r"eigenvalue of every $\ell$ from the Legendre integral of the kernel (no sampling), drawn over its $2\ell + 1$ modes", fontsize=11)
fig.tight_layout()
fig.savefig("plots/dimensionArgument/toy_s2_ntk_spectrum.png", dpi=150)
