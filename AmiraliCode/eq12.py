"""Eq. (12): the KRR test error predicted from the kernel's eigenvalues and the target's power per mode, ridgeless
and noiseless (the paper's Eq. (CengizFullAnalytic) with eta = 0 and sigma_epsilon = 0):

    E(P) = kappa^2 / (1 - gamma) sum_k p_k / (lambda_k + kappa)^2,
    kappa = kappa(P) the root of df_1(kappa) = sum_k lambda_k / (lambda_k + kappa) = P,
    gamma = (1 / P) sum_k lambda_k^2 / (lambda_k + kappa)^2,

lambda_k the kernel's eigenvalues under the data distribution and p_k the target's power in mode k (the tails' p_j).
Written after Steven's krr_theory (StevensCode/plot_together.ipynb, cell 65), in four modes of what stands in for the
infinitely many lambda_k and p_k (the modes, each a function of (key, N, target, sample) giving (lam, tail), or
(lam, tail, beyond) when the modes continue beyond the arrays):
    raw_mode:                      his: the raw spectrum lambda_k(N) and tail T(k)(N) of one sample, all N modes;
    richardson_mode:               the sample's Richardson estimates 2x(N) - x(N/2), all the N/2 modes they have;
    richardson_trusted_mode:       the Richardson estimates cut at the trusted range, the smaller of the spectrum's
                                   (post_processing.trusted_at) and the tail's (trusted_tail_at); the tail is cut too,
                                   so the power beyond the range is dropped, not lumped into the last mode;
    richardson_extrapolated_mode:  the Richardson estimates to each quantity's own trusted end, continued by power laws
                                   with the sample's own exponents alpha*, r* (sample_exponents) up to K_MODES explicit
                                   modes, and beyond them the sums in closed form (`error`).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))  # AmiraliCode, so that this file imports its modules from anywhere

from keys import NTK_SAMPLES  # noqa: E402
from post_processing import (WINDOW_FACTOR, fit_alpha, fit_r, load_spectra, load_tails, richardson_samples,  # noqa: E402
                             richardson_tails, trusted_at, trusted_tail_at, window_centres, window_ranks)

K_MODES = 10_000_000  # the extrapolated mode's explicit modes; the sums beyond them are added in closed form (`error`)
WINDOW_SPAN = 5  # alpha* and r* are the means of the local exponents over the last factor WINDOW_SPAN of the trusted range


def kappa(lam, P, alpha=None):
    """kappa(P): the root of df_1(kappa) = sum_k lam_k / (lam_k + kappa) = P.

    Inputs:
    lam: the eigenvalues lambda_k the sum runs over, an array (n,); which modes stand in for the whole spectrum is the
        caller's choice (the module docstring).
    P: the training size, 0 < P < the number of eigenvalues (df_1 falls from len(lam) at kappa = 0 to 0 as
        kappa -> infinity, so the root exists only then).
    alpha: None, or the exponent of the power law the modes continue with beyond the array, lambda_k =
        lam[n-1] (k / n)^(-alpha) for k > n (`error`'s beyond): df_1 then has the sum over k > n added in closed form,
        lam[n-1] n / ((alpha - 1) kappa) (`error`, Method).

    Output: kappa, a float. Found in ln kappa by scipy's brentq (a bracketing root finder), as Steven's krr_theory
    does. The bracket: kappa >= lambda_{2P} when 2P <= n (the first 2P terms are then each >= 1/2), else below every
    eigenvalue; kappa <= lambda_{P/10} is tried first, the largest eigenvalue times e^5 when that fails. The sum runs in one preallocated buffer: at
    millions of modes, allocating a temporary array per term costs more than the arithmetic.
    """
    n = len(lam)
    assert 0 < P < n, f"P = {P} needs 0 < P < {n} eigenvalues"
    rest = 0 if alpha is None else lam[-1] * n / (alpha - 1)
    buf = np.empty(n)

    def df_1(t):  # t = ln kappa
        k = np.exp(t)
        np.add(lam, k, out=buf)
        np.divide(lam, buf, out=buf)
        return buf.sum() + rest / k - P

    i2, i10 = int(np.ceil(2 * P)), max(int(P // 10), 1)  # the ranks of the bracket (P need not be an integer)
    lo = np.log(lam[i2 - 1]) if i2 <= n and lam[i2 - 1] > 0 else np.log(lam[lam > 0].min()) - 40
    hi = np.log(lam[i10 - 1])
    if df_1(hi) > 0:
        hi = np.log(lam.max()) + 5
    return float(np.exp(brentq(df_1, lo, hi, xtol=1e-8)))


def error(lam, tail, Ps, beyond=None, kappas=None):
    """E(P) of the module docstring at each training size in Ps: kappa(P) from `kappa`, then
    gamma = (1 / P) sum_k lam_k^2 / (lam_k + kappa)^2 and E = kappa^2 / (1 - gamma) sum_k p_k / (lam_k + kappa)^2.

    Inputs:
    lam: the eigenvalues lambda_k, an array (n,), the modes the sums run over (the module docstring).
    tail: the target's tail on the same modes, T(k) = sum_{j >= k} p_j, an array (n,), tail[0] = T(1); the power per
        mode is recovered as p_k = T(k) - T(k + 1), with T(n + 1) = 0 (the tails of pipeline.save_spectra) unless
        beyond gives it.
    Ps: the training sizes P, an array; each needs 0 < P < n (`kappa`).
    beyond: None, or (alpha, T_rest) when the modes continue past the array: lambda_k = lam[n-1] (k / n)^(-alpha) for
        k > n, and T_rest = T(n + 1), the target's power beyond the array; the three sums then have their part over
        k > n added in closed form (Method).
    kappas: kappa(P) at each P when already known (the extrapolated mode's band evaluates several tails on one
        spectrum); found by `kappa` otherwise.

    Output: E, an array like Ps, in the target's units squared (as the KRR test loss).

    Method, with beyond: for n >> P the modes beyond the array have lambda_k << kappa, so their terms are lambda_k /
    kappa, lambda_k^2 / kappa^2 and p_k, and sum_{k > n} (k / n)^(-a) = n / (a - 1) up to a relative O(1 / n):
    df_1 gains lam[n-1] n / ((alpha - 1) kappa), gamma's sum lam[n-1]^2 n / ((2 alpha - 1) kappa^2), and E's sum
    T_rest. The result must not move with n once n >> P.
    """
    assert lam.shape == tail.shape, f"{lam.shape} eigenvalues, {tail.shape} tail entries"
    n = len(lam)
    alpha, T_rest = (None, 0.0) if beyond is None else beyond
    p = np.append(-np.diff(tail), tail[-1] - T_rest)  # p_k = T(k) - T(k + 1), the last one T(n) - T(n + 1)
    if kappas is None:
        kappas = [kappa(lam, P, alpha) for P in Ps]
    lam2, d2, buf = lam**2, np.empty(n), np.empty(n)  # the sums run in two preallocated buffers (as in `kappa`)
    out = []
    for P, k in zip(Ps, kappas):
        np.add(lam, k, out=d2)
        np.multiply(d2, d2, out=d2)  # (lam_k + kappa)^2
        gamma_rest = 0 if alpha is None else lam[-1] ** 2 * n / ((2 * alpha - 1) * k**2)
        gamma = (np.divide(lam2, d2, out=buf).sum() + gamma_rest) / P
        out.append((k**2 * np.divide(p, d2, out=buf).sum() + T_rest) / (1 - gamma))
    return np.array(out)


# Modes: what stands in for the whole spectrum and the whole tail


def raw_mode(key, N, target, s):
    """Steven's mode for one of our samples: the raw spectrum lambda_k(N) of sample s, all N eigenvalues, and the
    raw tail T(k)(N) of the same sample, no Richardson, no cut (post_processing.load_spectra, load_tails).

    Inputs:
    N: the sample size (one of NTK_SIZES).
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    s: the sample, 0 <= s < NTK_SAMPLES.

    Output: (lam, tail), two arrays (N,), as `error` takes them.
    """
    return load_spectra(key, N)[s], load_tails(key, N, target)[s]


def error_samples(key, N, target, Ps, mode=raw_mode):
    """E(P) of `error` on each sample of a key: an array (NTK_SAMPLES, len(Ps)), row s from the mode's (lam, tail)
    of sample s. Its mean over the rows and their SEM (post_processing.sem_over_rows) are the curve and its band.

    Inputs:
    N, target: as in the mode.
    Ps: the training sizes, each below the number of modes the mode returns (`kappa`).
    mode: the function giving (lam, tail), or (lam, tail, beyond), of sample s: raw_mode (Steven's), or another of
        this module.
    """
    rows = []
    for s in range(NTK_SAMPLES):
        lam, tail, *beyond = mode(key, N, target, s)
        rows.append(error(lam, tail, Ps, *beyond))
    return np.stack(rows)


def richardson_mode(key, N, target, s):
    """The Richardson mode (module docstring): the sample's Richardson estimates, lambda^inf_k = 2 lambda_k(N) -
    lambda_k(N/2) and T^inf(k) = 2 T(k)(N) - T(k)(N/2), all the N/2 modes they have, no cut
    (post_processing.richardson_samples, richardson_tails). Inputs as raw_mode; output (lam, tail), arrays (N/2,)."""
    return richardson_samples(key, N)[s], richardson_tails(key, N, target)[s]


def richardson_trusted_mode(key, N, target, s):
    """The trusted Richardson mode (module docstring): richardson_mode cut at k_tr, the smaller of the spectrum's
    trusted range at N (post_processing.trusted_at) and the tail's (trusted_tail_at): the modes k <= k_tr, with the
    tail counted within them, T(k) - T(k_tr + 1), so that `error` recovers p_k exactly for every kept mode and the
    power beyond k_tr is dropped. Inputs as raw_mode; output (lam, tail), arrays (k_tr,)."""
    lam, tail = richardson_mode(key, N, target, s)
    k_tr = trusted_cut(key, N, target)
    return lam[:k_tr], tail[:k_tr] - tail[k_tr]


def trusted_cut(key, N, target):
    """richardson_trusted_mode's k_tr: the smaller of the spectrum's and the tail's trusted range at N."""
    return min(trusted_at(key, N)["spectrum"], trusted_tail_at(key, target, N)["tail"])


def trusted_ends(key, N, target):
    """The extrapolated mode's two ends: (k_lambda, k_T), the spectrum's trusted range at N (post_processing.trusted_at)
    and the tail's (trusted_tail_at)."""
    return trusted_at(key, N)["spectrum"], trusted_tail_at(key, target, N)["tail"]


def sample_exponents(key, N, target, s):
    """alpha* and r* of one sample, the exponents its extrapolation continues with, each with its uncertainty:
    (alpha, u_alpha, r, u_r).

    alpha*: the mean of the sample's local exponent a(k), minus the slope of ln lambda^inf_k against ln k over the
    window k / WINDOW_FACTOR <= k' <= WINDOW_FACTOR k (post_processing.fit_alpha on window_ranks), over the centres
    k of window_centres(k_lambda) with k > k_lambda / WINDOW_SPAN: the windows within the last factor WINDOW_SPAN of
    the spectrum's trusted range, k_lambda (trusted_ends); u_alpha, the SEM of a(k) over those centres.
    r*, u_r: the same for the local r(k), the slope of ln sqrt(T^inf(k')) against ln lambda^inf_k' over the window
    (fit_r), within the smaller of k_lambda and the tail's trusted range k_T, since r(k) uses both.

    Inputs as raw_mode.
    """
    lam, tail = richardson_mode(key, N, target, s)
    k_lambda, k_T = trusted_ends(key, N, target)
    k_r = min(k_lambda, k_T)
    ks_alpha = window_centres(k_lambda)
    ks_alpha = ks_alpha[ks_alpha > k_lambda / WINDOW_SPAN]
    ks_r = window_centres(k_r)
    ks_r = ks_r[ks_r > k_r / WINDOW_SPAN]
    a = np.array([fit_alpha(lam, window_ranks(k)[0], window_ranks(k)[-1])[0] for k in ks_alpha])
    r = np.array([fit_r(lam, tail, window_ranks(k)[0], window_ranks(k)[-1])[0] for k in ks_r])
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), r.mean(), r.std(ddof=1) / np.sqrt(len(r))


def richardson_extrapolated_mode(key, N, target, s, exponents=None, K=K_MODES):
    """The extrapolated mode (module docstring): the Richardson estimates to each quantity's own trusted end, the
    spectrum's k_lambda and the tail's k_T (trusted_ends), continued by power laws anchored at the ends,
        lambda_k = lambda^inf_{k_lambda} (k / k_lambda)^(-alpha*)   for k > k_lambda,
        T(k) = T^inf(k_T) (k / k_T)^(-2 alpha* r*)                   for k > k_T,
    out to K explicit modes; `error` adds the sums beyond K in closed form.

    Inputs:
    key, N, target, s: as raw_mode.
    exponents: (alpha*, r*) to continue with; None: the sample's own (sample_exponents).
    K: the explicit modes.

    Output: (lam, tail, beyond): two arrays (K,) and beyond = (alpha*, T(K + 1)), as `error` takes them.
    """
    lam_r, tail_r = richardson_mode(key, N, target, s)
    k_lambda, k_T = trusted_ends(key, N, target)
    if exponents is None:
        alpha, _, r, _ = sample_exponents(key, N, target, s)
    else:
        alpha, r = exponents
    k = np.arange(1, K + 2, dtype=float)  # modes 1, ..., K + 1
    lam, tail = np.empty(K + 1), np.empty(K + 1)
    lam[:k_lambda], lam[k_lambda:] = lam_r[:k_lambda], lam_r[k_lambda - 1] * (k[k_lambda:] / k_lambda) ** -alpha
    tail[:k_T], tail[k_T:] = tail_r[:k_T], tail_r[k_T - 1] * (k[k_T:] / k_T) ** (-2 * alpha * r)
    return lam[:K], tail[:K], (alpha, tail[K])


def extrapolated_error_samples(key, N, target, Ps, K=K_MODES):
    """E(P) of the extrapolated mode on each sample, with each sample's spread under its exponents' uncertainties:
    (E_s, u_s), two arrays (NTK_SAMPLES, len(Ps)). Row s of E_s: `error` on richardson_extrapolated_mode of sample s;
    u_s: half the range of E over the four corners (alpha* +- u_alpha, r* +- u_r) of sample_exponents. The curve is
    the mean of E_s over the rows and its band sqrt(mean_s(u_s)^2 + SEM_s(E)^2) (plots.eq12_vs_krr).

    Inputs: as richardson_extrapolated_mode and `error`.
    """
    E, u = np.empty((NTK_SAMPLES, len(Ps))), np.empty((NTK_SAMPLES, len(Ps)))
    for s in range(NTK_SAMPLES):
        alpha, u_alpha, r, u_r = sample_exponents(key, N, target, s)
        lam, tail, beyond = richardson_extrapolated_mode(key, N, target, s, (alpha, r), K)
        E[s] = error(lam, tail, Ps, beyond)
        corners = []
        for a in (alpha - u_alpha, alpha + u_alpha):
            kappas = None
            for rr in (r - u_r, r + u_r):
                lam, tail, beyond = richardson_extrapolated_mode(key, N, target, s, (a, rr), K)
                if kappas is None:
                    kappas = [kappa(lam, P, a) for P in Ps]
                corners.append(error(lam, tail, Ps, beyond, kappas))
        u[s] = (np.max(corners, axis=0) - np.min(corners, axis=0)) / 2
    return E, u
