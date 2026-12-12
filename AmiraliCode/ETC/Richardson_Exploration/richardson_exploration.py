"""Richardson exploration, tabled for now (Amir, 2026-12-07): up to which k a Richardson spectrum is trusted
(the spike rule and the slope rule), and the uncertainty of the local exponents beyond the SEM (the bias bound B).
The default meanwhile is post_processing_specs.trusted_k: k <= N/30. Author: Claude (Anthropic), for Amir."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from post_processing_specs import WINDOW, centres, local_exponent, local_exponents, sample_exponents, window


def u_bar(lam_cal, lam_ref):
    """The centres k and u_bar(k), the mean of u_k' = lam_cal_k' / lam_ref_k' - 1 over k's window.

    lam_cal: the mean Richardson spectrum of N_cal events (N_cal/2 values); lam_ref: that of
    N_ref >> N_cal events, standing in for the true spectrum.
    """
    J = len(lam_cal)
    u = lam_cal / lam_ref[:J] - 1
    ks = centres(J)
    return ks, np.array([u[window(k) - 1].mean() for k in ks])


def trust_fraction(lam_cal, lam_ref):
    """x* = k*(N_cal) / (N_cal/2): a Richardson spectrum of N events is trusted for k <= k*(N) = x* N/2.

    k*(N_cal) is the centre right after u_bar's last change of sign from negative to non-negative
    (the "spike"); lam_cal, lam_ref as in u_bar. Assumes the bias depends on k/N only.
    """
    ks, ub = u_bar(lam_cal, lam_ref)
    up = np.flatnonzero((ub[:-1] < 0) & (ub[1:] >= 0))
    return ks[up[-1] + 1] / len(lam_cal) if len(up) else np.nan


def bias_curve(cal, ref):
    """The bias of a(k) at N_cal against N_ref, as a function of x = k / (N_cal/2): x, delta_bar, se.

    cal, ref: Richardson samples (rows) of N_cal and of N_ref >> N_cal events, ref standing in for the truth.
    delta_{s s'}(k) = a(k) of cal sample s - a(k) of ref sample s', at the centres k of N_cal/2, then averaged
    over the centres k' with k / WINDOW <= k' <= k * WINDOW (only k with that whole range).
    delta_bar: the mean over the pairs (s, s'); se: its standard error, the SEMs over s and over s' in quadrature.
    """
    J = cal.shape[1]
    ks = centres(J)
    d = sample_exponents(cal, ks)[:, None, :] - sample_exponents(ref, ks)[None, :, :]
    inner = (ks >= ks[0] * WINDOW) & (ks <= ks[-1] / WINDOW)
    d = np.stack([d[:, :, (ks >= k / WINDOW) & (ks <= k * WINDOW)].mean(axis=-1) for k in ks[inner]], axis=-1)
    se = np.sqrt(d.mean(axis=1).var(axis=0, ddof=1) / len(cal) + d.mean(axis=0).var(axis=0, ddof=1) / len(ref))
    return ks[inner] / J, d.mean(axis=(0, 1)), se


def bias_bound(x_b, delta_bar, se, x):
    """B(x) = min over x' >= x of |delta_bar(x')| + se(x'), interpolated in ln x at x.

    x_b, delta_bar, se: from bias_curve. Below x_b's range B is its smallest value (the min over all x');
    above it, NaN. The min assumes the bias does not grow as x shrinks.
    """
    B = np.minimum.accumulate((np.abs(delta_bar) + se)[::-1])[::-1]
    return np.interp(np.log(x), np.log(x_b), B, left=B[0], right=np.nan)


def local_exponents_unc(samples, cal, ks):
    """a(k) of the mean of the samples at the centres ks, its uncertainty sqrt(SEM^2 + B^2), the SEM and B.

    samples: Richardson samples (rows) of N events; cal: those of N_cal < N events, whose bias against
    samples gives B at x = k / (N/2) (bias_curve, bias_bound). Assumes the bias depends on k/N only.
    """
    a, sem = local_exponents(samples, ks)
    B = bias_bound(*bias_curve(cal, samples), ks / samples.shape[1])
    return a, np.hypot(sem, B), sem, B


def slope_rule(cal, ref, n_sigma=1, far=15):
    """x* = k* / (N_cal/2) of the slope rule, and k*, the centres k, s(k) and sigma_s(k).

    cal, ref: Richardson samples (rows) of N_cal and of N_ref >> N_cal events, ref standing in for the truth.
    At the centres k of N_cal/2: s(k) = a(k) of ref's mean - a(k) of cal's mean (the slope of
    ln(lam_cal_k' / lam_ref_k') against ln k' over k's window). sigma_s: for each pair (cal sample i, ref sample i'),
    s_ii'(k) = a(k) of ref_i' - a(k) of cal_i; the SEM over i of the mean over i' and the SEM over i' of the mean
    over i (ddof=1), in quadrature.
    k* = the centre right after the last centre with |s| <= n_sigma sigma_s. Patch ("if we get too far that's bad",
    Amir 2026-12-07): only the centres before the first one with |s| > far sigma_s count (far=np.inf: all count).
    far=15: on the Yoni Tests sets |s|/sigma_s before the unpatched k* is at most 10 without a late zero crossing of s
    and at least 21 with one; far=5 also cut at single blips at k < 20.
    NaN if no counted centre has |s| <= n_sigma sigma_s, or the last centre has it.
    """
    J = cal.shape[1]
    ks = centres(J)
    s = np.array([local_exponent(ref.mean(axis=0), k) - local_exponent(cal.mean(axis=0), k) for k in ks])
    pairs = sample_exponents(ref, ks)[None, :, :] - sample_exponents(cal, ks)[:, None, :]
    sigma_s = np.hypot(pairs.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(len(cal)),
                       pairs.mean(axis=0).std(axis=0, ddof=1) / np.sqrt(len(ref)))
    counted = np.cumsum(np.abs(s) > far * sigma_s) == 0
    ok = np.flatnonzero(counted & (np.abs(s) <= n_sigma * sigma_s))
    if len(ok) == 0 or ok[-1] == len(ks) - 1:
        return np.nan, np.nan, ks, s, sigma_s
    return ks[ok[-1] + 1] / J, ks[ok[-1] + 1], ks, s, sigma_s
