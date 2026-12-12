"""Reading the saved spectra, tails and KRR draws of a key, and the quantities the plots show.

Spectra: lambda_{s,k}(N), the eigenvalues of sample s of size N (spectrum.py), one row per sample; their mean over
the samples with its SEM; the Richardson extrapolation lambda^inf_k = 2 lambda_k(N) - lambda_k(N/2) from a sample
and its half, which cancels the 1/N term of the mean's N-dependence. Local exponents: a(k) is the slope -alpha of the
least-squares line through (ln k', ln lambda_k') over the window k / sqrt(2) <= k' <= sqrt(2) k; r(k) is the slope of
ln sqrt(T(k')) against ln lambda_k' over the same window (the r plots). SEMs over the samples use 1/(S - 1).

KRR: the loss L(P') at each checkpoint P', pooled over the sets of draws that reach P' (a set with p_max gives the
loss at every P' <= p_max), and its uncertainty, the SEM over the draws (Amir, 2026-12-11).
"""

import numpy as np

from keys import KRR_DRAWS, KRR_N_TEST, NTK_SAMPLES, paths
from spectrum import tail_sum

PER_DECADE, J_MIN, WINDOW = 1000, 3, np.sqrt(2)  # window centres per decade, the first centre, the window's half-width factor


# Spectra


def load_spectra(key, N, suffix="onlyTop_gpu"):
    """lambda_{s,k}(N) of the NTK_SAMPLES samples with N events: an array (NTK_SAMPLES, m), row s sample s.

    Inputs:
    N: the sample size (one of NTK_SIZES), or a half's size: the files are named by their own n (pipeline.sample_name).
    suffix: "onlyTop_gpu" (m = trusted_k of the sample's size, also for its half) or "full_cpu" (m = N).
    """
    return np.stack([np.load(paths(key)["spectra"] / f"L{key['depth']}_N{N}_s{s}_{suffix}.npy")
                     for s in range(NTK_SAMPLES)])


def spectrum_mean(key, N, relative=False, suffix="onlyTop_gpu"):
    """The mean over the samples of lambda_k(N) and its SEM: two arrays (m,).

    Inputs:
    relative: True divides each sample's lambda_k by its own lambda_1 first (the SEM then includes lambda_1's scatter).
    """
    lam = load_spectra(key, N, suffix)
    if relative:
        lam = lam / lam[:, :1]
    return lam.mean(axis=0), lam.std(axis=0, ddof=1) / np.sqrt(len(lam))


def richardson_samples(key, N, suffix="onlyTop_gpu"):
    """lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2) of each sample, from the sample and its half: (NTK_SAMPLES, m).

    Inputs:
    N: the sample size, not the half's. m is the half's number of eigenvalues (N/2 for "full_cpu").
    """
    lam = load_spectra(key, N, suffix)[:, : N // 2]
    return 2 * lam - load_spectra(key, N // 2, suffix)


def richardson_mean(key, N, relative=False, suffix="onlyTop_gpu"):
    """The mean over the samples of lambda^inf_{s,k} (richardson_samples) and its SEM: two arrays (m,); relative as in
    spectrum_mean."""
    lam_inf = richardson_samples(key, N, suffix)
    if relative:
        lam_inf = lam_inf / lam_inf[:, :1]
    return lam_inf.mean(axis=0), lam_inf.std(axis=0, ddof=1) / np.sqrt(len(lam_inf))


# Local exponents


def fit_alpha(lam, k_min=50, k_max=1000):
    """(alpha, ln A) of lambda_k = A k^(-alpha) on k_min <= k <= k_max: the least-squares line through the points
    (ln k, ln lambda_k), one point per k. lam[0] is lambda_1."""
    k = np.arange(k_min, k_max + 1)
    slope, intercept = np.polyfit(np.log(k), np.log(lam[k_min - 1 : k_max]), 1)
    return -slope, intercept


def centres(J, per_decade=PER_DECADE, j_min=J_MIN, window=WINDOW):
    """Window centres k from j_min to J / window (real numbers), geometric, per_decade per decade."""
    I = int(np.log10(J / window / j_min) * per_decade) + 1
    return np.geomspace(j_min, J / window, I)


def window(k):
    """The indices k' with k / WINDOW <= k' <= k * WINDOW (the 1e-9 keeps an integer end inside)."""
    return np.arange(int(np.ceil(k / WINDOW - 1e-9)), int(np.floor(k * WINDOW + 1e-9)) + 1)


def local_exponent(lam, k):
    """a(k): alpha of lam over k's window (fit_alpha on window(k))."""
    w = window(k)
    return fit_alpha(lam, w[0], w[-1])[0]


def sample_exponents(samples, ks):
    """a(k) of each sample (rows of samples) at the centres ks: (samples, len(ks))."""
    return np.array([[local_exponent(x, k) for k in ks] for x in samples])


def local_exponents(samples, ks):
    """a(k) of the mean of the samples (rows of samples), and the SEM of the per-sample a(k): two arrays (len(ks),)."""
    mean = samples.mean(axis=0)
    a = np.array([local_exponent(mean, k) for k in ks])
    a_s = sample_exponents(samples, ks)
    return a, a_s.std(axis=0, ddof=1) / np.sqrt(len(samples))


def fit_r(lam, T, k_min=50, k_max=1000):
    """(r, ln B) of sqrt(T(k)) = B lambda_k^r on k_min <= k <= k_max: the least-squares line through the points
    (ln lambda_k, ln sqrt(T(k))), one point per k. lam[0] is lambda_1, T[0] is T(1)."""
    k = slice(k_min - 1, k_max)
    return tuple(np.polyfit(np.log(lam[k]), 0.5 * np.log(T[k]), 1))


def local_r(lam, T, k):
    """r(k): r of fit_r over k's window."""
    w = window(k)
    return fit_r(lam, T, w[0], w[-1])[0]


def local_rs(lam_samples, T_samples, ks):
    """r(k) of the mean of the samples (rows of lam_samples and T_samples), and the SEM of the per-sample r(k): two
    arrays (len(ks),)."""
    lam, T = lam_samples.mean(axis=0), T_samples.mean(axis=0)
    r = np.array([local_r(lam, T, k) for k in ks])
    r_s = np.array([[local_r(l, t, k) for k in ks] for l, t in zip(lam_samples, T_samples)])
    return r, r_s.std(axis=0, ddof=1) / np.sqrt(len(r_s))


# Tails


def load_tails(key, N, target):
    """T_{s,k}, a target's tail on each sample with N events (pipeline.save_tails, save_random_tails): (NTK_SAMPLES, m).

    Inputs:
    N: the sample size or a half's size (files named by their own n).
    target: the key's labelled target, or "K-random".
    """
    return np.stack([np.load(paths(key)["tails"] / target / f"L{key['depth']}_N{N}_s{s}_onlyTop_gpu.npy")
                     for s in range(NTK_SAMPLES)])


def richardson_tails(key, N, target):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from the saved tails of the sample and its half:
    (NTK_SAMPLES, m); N the sample size, not the half's."""
    return 2 * load_tails(key, N, target) - load_tails(key, N // 2, target)


def tail_samples_full(key, N):
    """The K-random tail T_{s,k}(N) = sum_{j >= k} lambda_{s,j}(N), k = 1, ..., N, from the full spectra (tail_sum): (NTK_SAMPLES, N)."""
    return np.array([tail_sum(x) for x in load_spectra(key, N, "full_cpu")])


def richardson_tails_full(key, N):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) from the full spectra of each sample and its half: (NTK_SAMPLES, N/2)."""
    return 2 * tail_samples_full(key, N)[:, : N // 2] - tail_samples_full(key, N // 2)


# KRR


def load_krr_draws(key):
    """The saved sets of KRR draws of the key (pipeline.save_krr_draws), one npz per entry of KRR_DRAWS, as a list of
    dicts: P_array, L_<target> (shape (n_draws, len(P_array))), seconds, p_max, n_test, n_draws, depth."""
    return [dict(np.load(paths(key)["krr"] / f"L{key['depth']}_P{p_max}_NT{KRR_N_TEST}_gpu.npz"))
            for p_max, _ in KRR_DRAWS]


def KRR_final_loss_fn(key, target):
    """The loss L(P') at each checkpoint P' and its SEM over the draws, pooling the sets of draws that reach P'.

    Inputs:
    target: "thrust" (the key's labelled target) or "K-random".

    Output:
    P_array: the checkpoints P' of the set with the largest p_max.
    L: the mean of the draws' losses at each P'.
    SEM: L's standard error: the sample standard deviation of the draws' losses (1/(n - 1)) over sqrt(n).
    n: the number of draws at each P'.

    Method: one table of all the draws' losses, a row per draw and a column per P', blank (NaN) where a set's p_max
    is below P'; then the mean, the standard deviation and the count of each column, blanks left out. For p_max values
    that are powers of ten, a smaller p_max's checkpoints are the first ones of a larger p_max's (krr_gpu.checkpoints),
    so a set fills the first columns; checked here.
    """
    sets = sorted(load_krr_draws(key), key=lambda d: len(d["P_array"]))  # the set with the largest p_max last
    P_array = sets[-1]["P_array"]
    assert len({int(d["p_max"]) for d in sets}) == len(sets), "two sets with the same p_max"
    assert len({(int(d["n_test"]), int(d["depth"])) for d in sets}) == 1, "the sets differ in n_test or depth"
    rows = []
    for d in sets:
        L_set = d["L_" + target]  # shape (the set's draws, its checkpoints)
        m = L_set.shape[1]
        assert np.array_equal(d["P_array"], P_array[:m]), "a set's checkpoints are not the first ones of the largest"
        assert np.isfinite(L_set).all(), "a loss that is not a number"  # NaN marks only the padding below
        padded = np.full((len(L_set), len(P_array)), np.nan)  # NaN at the P' above this set's p_max
        padded[:, :m] = L_set
        rows.append(padded)
    table = np.concatenate(rows)
    n = (~np.isnan(table)).sum(axis=0)  # the draws at each P': the column's entries that are not NaN
    # np.nanmean, np.nanstd: the mean and the standard deviation, leaving out NaN
    return P_array, np.nanmean(table, axis=0), np.nanstd(table, axis=0, ddof=1) / np.sqrt(n), n
