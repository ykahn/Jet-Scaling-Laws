"""The loss of ridgeless KRR on the Gaussian-process target, from a kernel spectrum alone.

The target f* is a Gaussian process with <f*(x) f*(x')> = K(x, x') (krr_gpu.py's K-random target): its coefficient on
mode k has variance lambda_k, the kernel's eigenvalue (of K / N on N events). The learning-curve theory of kernel
regression (the eigenlearning equations; quoted, not derived here) gives the test loss at P training events as
    L(P) = E_0 sum_k (1 - L_k)^2 lambda_k,   L_k = lambda_k / (lambda_k + kappa),   E_0 = P / (P - sum_k L_k^2),
with kappa(P) the solution of   sum_k lambda_k / (lambda_k + kappa) = P   (ridge 0).
Since (1 - L_k)^2 lambda_k = kappa L_k (1 - L_k) and sum_k L_k = P, the sum is kappa (P - sum_k L_k^2), and
    L(P) = P kappa(P).
"""

import numpy as np


def extend(k, lam, k_cut, k_end=1_000_000):
    """A spectrum on the integer modes 1, ..., k_end from a curve lam(k) known at some k: the curve interpolated
    (linearly in ln k, ln lam) up to k_cut, and beyond k_cut the power law lam_cut (k / k_cut)^(-a), a the slope
    -d ln lam / d ln k of the curve over k_cut / 2 <= k <= k_cut (least squares).

    Inputs:
    k, lam: the curve, k increasing.
    k_cut: the last mode taken from the curve.

    Output: lam on the modes 1, ..., k_end, and a.
    """
    window = (k >= k_cut / 2) & (k <= k_cut)
    a = -np.polyfit(np.log(k[window]), np.log(lam[window]), 1)[0]
    modes = np.arange(1, k_end + 1)
    out = np.exp(np.interp(np.log(np.minimum(modes, k_cut)), np.log(k), np.log(lam)))
    out[modes > k_cut] *= (modes[modes > k_cut] / k_cut) ** -a
    return out, a


def krr_loss(lam, a, Ps):
    """L(P) = P kappa(P) at each P of Ps (the module docstring), an array.

    Inputs:
    lam: the spectrum on the modes 1, ..., len(lam) (extend).
    a: the power law the spectrum follows beyond its last mode, lam_k = lam[-1] (k / len(lam))^(-a), a > 1; its modes
        enter the sum as  sum_{k > K} lam_k / kappa = lam[-1] K / ((a - 1) kappa)  (they have lam_k << kappa).
    Ps: the training sizes, each well below len(lam).
    """
    tail = lam[-1] * len(lam) / (a - 1)  # sum of lam_k over the modes beyond the last, as an integral
    out = []
    for P in Ps:
        low, high = np.log(lam[-1]), np.log(lam.sum() + tail)  # kappa lies between: the sum falls from > P to < 1
        for _ in range(60):  # bisection in ln kappa
            kappa = np.exp((low + high) / 2)
            if (lam / (lam + kappa)).sum() + tail / kappa > P:
                low = np.log(kappa)
            else:
                high = np.log(kappa)
        out.append(P * kappa)
    return np.array(out)
