"""Reading the saved spectra, tails and KRR draws of a key, and the quantities the plots show.

Spectra: lambda_{s,k}(N), all N eigenvalues of sample s of size N (spectrum.py), one row per sample; their mean over
the samples with its SEM; the Richardson extrapolation lambda^inf_k = 2 lambda_k(N) - lambda_k(N/2), k <= N/2, from
a sample and its half, which cancels the 1/N term of the mean's N-dependence. How far in k an estimate is trusted
is measured, not assumed ("The trusted range" below): the Richardson estimate at the second size N_SMALL is compared
with the one at the largest size N_BIG, k* is the mode from which it departs, and (N_BIG / N_SMALL) k* is the last
mode trusted at N_BIG (trusted_range); the spectrum and the local exponent a(k) each get their own k*. The same
departure is measured for a target's tail T(k) and its local exponent r(k) (tail_departure, r_departure), for the
r departure figure; it sets no trusted range yet.
Local exponents: a(k), the local alpha, is minus
the slope of the least-squares line through (ln k', ln lambda_k') over the window k / sqrt(2) <= k' <= sqrt(2) k; r(k) is the slope of
ln sqrt(T(k')) against ln lambda_k' over the same window (the r plots). SEMs over the samples use 1/(S - 1).

KRR: the loss L(P') at each checkpoint P', pooled over the sets of draws that reach P' (a set with p_max gives the
loss at every P' <= p_max), and its uncertainty, the SEM over the draws.
"""

import json

import numpy as np

from keys import KRR_DRAWS, NTK_SAMPLES, NTK_SIZES, krr_file, old_krr_files, paths

# The local exponents' windows: centres per decade, the first centre, the half-width factor (k / factor <= k' <= k * factor)
CENTRES_PER_DECADE, FIRST_CENTRE, WINDOW_FACTOR = 1000, 3, np.sqrt(2)


# Spectra


def load_spectra(key, N):
    """lambda_{s,k}(N) of the NTK_SAMPLES samples with N events: an array (NTK_SAMPLES, N), row s sample s.

    Inputs:
    N: the sample size (one of NTK_SIZES), or a half's size: the files are named by their own n (pipeline.sample_name).
    """
    return np.stack([np.load(paths(key)["spectra"] / f"L{key['depth']}_N{N}_s{s}.npy") for s in range(NTK_SAMPLES)])


def spectrum_mean(key, N, relative=False):
    """The mean over the samples of lambda_k(N) and its SEM: two arrays (N,).

    Inputs:
    relative: True divides each sample's lambda_k by its own lambda_1 first (the SEM then includes lambda_1's scatter).
    """
    lam = load_spectra(key, N)
    if relative:
        lam = lam / lam[:, :1]
    return lam.mean(axis=0), lam.std(axis=0, ddof=1) / np.sqrt(len(lam))


def richardson_samples(key, N):
    """lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2) of each sample, from the sample and its half, for
    k <= N/2: (NTK_SAMPLES, N/2).

    Inputs:
    N: the sample size, not the half's.
    """
    return 2 * load_spectra(key, N)[:, : N // 2] - load_spectra(key, N // 2)


def richardson_mean(key, N, relative=False):
    """The mean over the samples of lambda^inf_{s,k} (richardson_samples) and its SEM: two arrays (N/2,); relative as
    in spectrum_mean."""
    lam_inf = richardson_samples(key, N)
    if relative:
        lam_inf = lam_inf / lam_inf[:, :1]
    return lam_inf.mean(axis=0), lam_inf.std(axis=0, ddof=1) / np.sqrt(len(lam_inf))


# Fits and their two uncertainties

# Three exponents: alpha of lambda_k = A k^(-alpha), r of sqrt(T(k)) = B lambda_k^r, gamma of L(P') = C P'^(-gamma).
# Each has two functions:
#   fit_<exponent>: the plain least-squares line through one curve's points in log-log, returning (exponent, intercept);
#       given several curves as rows, one fit per row. This is what the figures draw as the fit line.
#   <exponent>_with_uncertainties: the exponent of the mean curve with its two uncertainties, the triple
#       (value, u_samples, u_fit):
#       value:      fit_<exponent> on the mean curve;
#       u_samples:  fit_<exponent> on each sample's own curve (each spectrum, each tail, each KRR draw), then the SEM
#                   of those exponents, SD / sqrt(number of samples);
#       u_fit:      the standard error of the slope of the weighted least-squares line through the mean curve, with
#                   weights 1 / SEM^2 from the mean's SEM at each point (weighted_line_fit), which treats the points as
#                   independent.
# The tables call u_samples "over the samples" and u_fit "of the fit".
# For gamma, the samples are the draws whose curve covers the whole fit window: all the draws when the window ends at
# or below the smaller set's p_max, the longer draws alone when it goes beyond.
# The local exponents (next block) are the same triples over the window k / sqrt(2) <= k' <= sqrt(2) k around each
# centre k (or P').


def fit_alpha(lam, k_min=50, k_max=1000):
    """(alpha, ln A) of lambda_k = A k^(-alpha): the least-squares line through the points (ln k, ln lambda_k),
    k_min <= k <= k_max.

    Inputs:
    lam: a spectrum, lam[0] = lambda_1 (load_spectra's row, or a mean over rows); or several spectra as rows.
    k_min, k_max: the fit window in ranks k.

    Output: alpha and ln A, scalars; arrays (rows,) when lam holds several spectra, one fit per row.
    """
    k = np.arange(k_min, k_max + 1)
    slope, intercept = np.polyfit(np.log(k), np.log(lam[..., k_min - 1 : k_max]).T, 1)
    return -slope, intercept


def fit_r(lam, T, k_min=50, k_max=1000):
    """(r, ln B) of sqrt(T(k)) = B lambda_k^r: the least-squares line through the points (ln lambda_k, ln sqrt(T(k))),
    k_min <= k <= k_max.

    Inputs:
    lam: a spectrum, lam[0] = lambda_1; or several spectra as rows.
    T: the tail of the same sample, T[0] = T(1) (load_tails); or several tails as rows, row s against row s of lam.
    k_min, k_max: the fit window in ranks k.

    Output: r and ln B, scalars; arrays (rows,) when lam and T hold several samples, one fit per row.
    """
    w = slice(k_min - 1, k_max)
    if lam.ndim == 1:
        return tuple(np.polyfit(np.log(lam[w]), 0.5 * np.log(T[w]), 1))
    return tuple(np.array([fit_r(l, t, k_min, k_max) for l, t in zip(lam, T)]).T)


def fit_gamma(P, L, p_range=(50, 1000)):
    """(gamma, ln C) of L(P') = C P'^(-gamma): the least-squares line through the points (ln P', ln L(P')) at the
    checkpoints P' in the window.

    Inputs:
    P: the checkpoints P' (krr_table's P_array).
    L: the loss at each checkpoint, e.g. the mean over the draws (KRR_final_loss_fn); or several curves as rows.
    p_range: the fit window (P_min, P_max) in training sizes P'.

    Output: gamma and ln C, scalars; arrays (rows,) when L holds several curves, one fit per row.
    """
    m = (P >= p_range[0]) & (P <= p_range[1])
    slope, intercept = np.polyfit(np.log(P[m]), np.log(L[..., m]).T, 1)
    return -slope, intercept


def weighted_line_fit(x, y, sigma):
    """(slope, intercept, slope's standard error) of the least-squares line through the points (x, y) with weights
    1 / sigma^2.

    Inputs:
    x, y: the points, arrays of one length.
    sigma: the uncertainty of each y, the same length.

    Output: the slope, the intercept and the standard error of the slope, from the sigmas alone (the covariance is not
    rescaled by the residuals), as if the points were independent with error bars sigma.
    """
    (slope, intercept), cov = np.polyfit(x, y, 1, w=1 / sigma, cov="unscaled")
    return slope, intercept, np.sqrt(cov[0, 0])


def sem_over_rows(samples):
    """The SEM of each column of samples over its rows: SD (1/(S - 1)) over sqrt(S), with S the rows that are not NaN
    in that column.

    Inputs:
    samples: (rows, columns), one sample per row; NaN entries are left out.

    Output: an array (columns,).
    """
    S = (~np.isnan(samples)).sum(axis=0)
    return np.nanstd(samples, axis=0, ddof=1) / np.sqrt(S)


def alpha_with_uncertainties(samples, k_min=50, k_max=1000):
    """alpha of the mean spectrum on k_min <= k <= k_max with its two uncertainties: (alpha, u_samples, u_fit).

    Inputs:
    samples: the spectra, one per row (load_spectra or richardson_samples).
    k_min, k_max: the fit window in ranks k.

    Output: alpha of fit_alpha on the mean of the rows; u_samples, the SEM of fit_alpha's alpha over the rows; u_fit,
    the slope error of weighted_line_fit through the mean with the SEM of ln lambda_k as error bars.
    """
    mean, err = samples.mean(axis=0), sem_over_rows(samples)
    k, w = np.arange(k_min, k_max + 1), slice(k_min - 1, k_max)
    alpha_per_sample = fit_alpha(samples, k_min, k_max)[0]
    u_samples = alpha_per_sample.std(ddof=1) / np.sqrt(len(samples))
    u_fit = weighted_line_fit(np.log(k), np.log(mean[w]), err[w] / mean[w])[2]  # d ln lambda = d lambda / lambda
    return fit_alpha(mean, k_min, k_max)[0], u_samples, u_fit


def r_with_uncertainties(lam_samples, T_samples, k_min=50, k_max=1000):
    """r of the mean spectrum and the mean tail on k_min <= k <= k_max with its two uncertainties: (r, u_samples, u_fit).

    Inputs:
    lam_samples: the spectra, one per row (load_spectra or richardson_samples).
    T_samples: the tails of the same samples, one per row (load_tails or richardson_tails).
    k_min, k_max: the fit window in ranks k.

    Output: r of fit_r on the means of the rows; u_samples, the SEM of fit_r's r over the rows; u_fit, the slope error
    of weighted_line_fit through the means with the SEM of ln sqrt(T(k)) as error bars, lambda_k taken exact.
    """
    lam, T, T_err = lam_samples.mean(axis=0), T_samples.mean(axis=0), sem_over_rows(T_samples)
    w = slice(k_min - 1, k_max)
    r_per_sample = fit_r(lam_samples, T_samples, k_min, k_max)[0]
    u_samples = r_per_sample.std(ddof=1) / np.sqrt(len(lam_samples))
    u_fit = weighted_line_fit(np.log(lam[w]), 0.5 * np.log(T[w]), 0.5 * T_err[w] / T[w])[2]  # d ln sqrt(T) = dT / 2T
    return fit_r(lam, T, k_min, k_max)[0], u_samples, u_fit


def gamma_with_uncertainties(P, table, p_range=(50, 1000)):
    """gamma of the mean loss on the window p_range with its two uncertainties: (gamma, u_samples, u_fit).

    Inputs:
    P, table: the checkpoints and the draws' losses, one draw per row, NaN beyond the draw's p_max (krr_table).
    p_range: the fit window (P_min, P_max) in training sizes P'.

    Output: gamma of fit_gamma on the mean, over the covering draws (those whose row has no NaN in the window), of the
    loss at each checkpoint; u_samples, the SEM of fit_gamma's gamma over the covering draws; u_fit, the slope error of
    weighted_line_fit through that mean with the SEM of ln L(P') over the covering draws as error bars. So the value and
    both uncertainties come from the same draws: all of them below the shortest set's p_max, the longer sets above.
    """
    m = (P >= p_range[0]) & (P <= p_range[1])
    covering = table[~np.isnan(table[:, m]).any(axis=1)]  # the draws whose curve reaches the window's end
    L, L_err = np.nanmean(covering, axis=0), sem_over_rows(covering)
    gamma_per_draw = fit_gamma(P, covering, p_range)[0]
    u_samples = gamma_per_draw.std(ddof=1) / np.sqrt(len(covering))
    u_fit = weighted_line_fit(np.log(P[m]), np.log(L[m]), L_err[m] / L[m])[2]  # d ln L = dL / L
    return fit_gamma(P, L, p_range)[0], u_samples, u_fit


DEFF_P_RANGE = (1e4, 1e5)  # the fixed fit's window in P': the draws of the largest KRR set


def deff_fit(key, target="K-random", p_range=DEFF_P_RANGE):
    """d_eff of the fixed fit: (d_eff, u), with d_eff = 1 / gamma, gamma from gamma_with_uncertainties on the window
    p_range (the checkpoints of the draws that reach its end: the largest set's), and u the larger of gamma's two
    uncertainties carried through, max(u_samples, u_fit) / gamma^2.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    p_range: the fit window (P_min, P_max) in training sizes P'.
    """
    P, table = krr_table(key, target)
    gamma, u_samples, u_fit = gamma_with_uncertainties(P, table, p_range)
    return 1 / gamma, max(u_samples, u_fit) / gamma**2


# Local exponents

# a(k), r(k) and gamma(P'): the triples (value, u_samples, u_fit) above, fitted on the window
# k / WINDOW_FACTOR <= k' <= k * WINDOW_FACTOR around each centre k (or P'). The centres are real numbers, geometric,
# CENTRES_PER_DECADE per decade from FIRST_CENTRE; the window's ranks are the integers inside it.


def window_centres(k_max, per_decade=CENTRES_PER_DECADE, first=FIRST_CENTRE, factor=WINDOW_FACTOR):
    """The centres k of the local-exponent windows, from first up to k_max / factor, so that every window stays
    within k' <= k_max.

    Inputs:
    k_max: the last rank the windows may use (the number of modes of an estimate, or its trusted range).
    per_decade, first, factor: the centres per decade, the first centre, the window's half-width factor.

    Output: an array of real numbers, geometric, per_decade per decade.
    """
    I = int(np.log10(k_max / factor / first) * per_decade) + 1
    return np.geomspace(first, k_max / factor, I)


def window_ranks(k):
    """The integer ranks k' in the window of centre k, k / WINDOW_FACTOR <= k' <= k * WINDOW_FACTOR: an array of ints.
    The 1e-9 keeps an end that is an integer up to rounding inside the window."""
    return np.arange(int(np.ceil(k / WINDOW_FACTOR - 1e-9)), int(np.floor(k * WINDOW_FACTOR + 1e-9)) + 1)


def local_alpha(samples, ks):
    """a(k) at the centres ks: alpha_with_uncertainties over each centre's window.

    Inputs:
    samples: the spectra, one per row (load_spectra or richardson_samples).
    ks: the centres (window_centres).

    Output: three arrays (len(ks),): a(k), u_samples, u_fit.
    """
    return np.array([alpha_with_uncertainties(samples, window_ranks(k)[0], window_ranks(k)[-1]) for k in ks]).T


def local_r(lam_samples, T_samples, ks):
    """r(k) at the centres ks: r_with_uncertainties over each centre's window.

    Inputs:
    lam_samples, T_samples: the spectra and the tails of the same samples, one per row.
    ks: the centres (window_centres).

    Output: three arrays (len(ks),): r(k), u_samples, u_fit.
    """
    return np.array([r_with_uncertainties(lam_samples, T_samples, window_ranks(k)[0], window_ranks(k)[-1])
                     for k in ks]).T


def local_gamma(P, table, centres_P, min_points=5):
    """gamma(P') at the centres centres_P: gamma_with_uncertainties over the window
    P' / WINDOW_FACTOR <= P'' <= P' * WINDOW_FACTOR.

    Inputs:
    P, table: the checkpoints and the draws' losses (krr_table).
    centres_P: the centres P', real numbers.
    min_points: a window with fewer checkpoints than this gives NaN (the checkpoint grid is coarse below P' = 10).

    Output: three arrays (len(centres_P),): gamma(P'), u_samples, u_fit.
    """
    out = []
    for c in centres_P:
        p_range = (c / WINDOW_FACTOR, c * WINDOW_FACTOR)
        enough = ((P >= p_range[0]) & (P <= p_range[1])).sum() >= min_points
        out.append(gamma_with_uncertainties(P, table, p_range) if enough else (np.nan, np.nan, np.nan))
    return np.array(out).T


# The trusted range: where a smaller N's Richardson estimate departs from a larger N's

# An estimate from N events (lambda_k(N), or its Richardson extrapolation) follows the N -> infinity curve up to some
# mode and leaves it beyond, mode by mode worse. Where the Richardson estimate at N_BIG leaves it cannot be seen at
# N_BIG itself, so it is measured one step down: the Richardson estimate at N_SMALL is compared with the one at
# N_BIG, mode by mode, on the same modes; its deviation is the mean over the samples of the paired difference
# (sample s at N_SMALL minus sample s at N_BIG: disjoint events, keys.layout), with the SEM over the pairs; k* is the
# first mode from which the deviation's moving average stays beyond SEM_FACTOR SEMs for a factor RUN in k (departure);
# at 1 SEM a constant offset of the size of the SEM counts as a departure, at 2 SEMs it does not. The
# N_BIG estimate then departs at (N_BIG / N_SMALL) k*, the mode where its sample size stands in the same ratio to
# the mode as N_SMALL does at k*; that is its trusted range (trusted_range). The spectrum lambda_k (relative
# deviation) and the local exponent a(k) (plain deviation) each get their own k*; a target's tail T(k) (relative) and
# its local exponent r(k) (plain) are measured the same way (tail_departure, r_departure). The moving average runs
# over k / MA_FACTOR <= k' <= MA_FACTOR k, and the SEM is smoothed the same way before the comparison.
N_BIG, N_SMALL = NTK_SIZES[0], NTK_SIZES[1]
MA_FACTOR = 2 ** 0.25  # the moving average's half-width, as a factor in k
SEM_FACTOR = 2  # the departure's threshold, in SEMs of the deviation (1 SEM fires on the thrust tail's constant 3% offset)
RUN = 2.0  # the deviation must stay beyond the threshold over this factor in k to count as the departure


def local_alpha_samples(samples, ks):
    """a_s(k) of each sample at the centres ks, and u_fit at each centre.

    Inputs:
    samples: the spectra, one per row (load_spectra or richardson_samples).
    ks: the centres (window_centres).

    Output: a_s, (rows, len(ks)), row s the local alpha of sample s (fit_alpha on each centre's window, window_ranks);
    u_fit, (len(ks),), the slope error of the weighted line through the mean spectrum on the same window, as in
    alpha_with_uncertainties. The SEM of the rows (sem_over_rows) is local_alpha's u_samples; their mean is the slope
    of the mean of ln lambda over the samples, which differs from local_alpha's a(k), the slope of ln of the mean
    spectrum, by the mean-of-logs against log-of-mean gap (far below the uncertainties).
    """
    a_s, u_fit = np.empty((len(samples), len(ks))), np.empty(len(ks))
    mean, err = samples.mean(axis=0), sem_over_rows(samples)
    for j, k in enumerate(ks):
        ranks = window_ranks(k)
        lo, hi = ranks[0], ranks[-1]
        a_s[:, j] = fit_alpha(samples, lo, hi)[0]
        u_fit[j] = weighted_line_fit(np.log(ranks), np.log(mean[lo - 1 : hi]), err[lo - 1 : hi] / mean[lo - 1 : hi])[2]
    return a_s, u_fit


def moving_average(x, y, factor=MA_FACTOR):
    """The mean of y over the points with x / factor <= x' <= factor x, at each x: an array like y.

    Inputs:
    x: the positions, increasing.
    y: the values at x.
    """
    cs = np.concatenate([[0.0], np.cumsum(y)])
    lo = np.searchsorted(x, x / factor, side="left")
    hi = np.searchsorted(x, x * factor, side="right")
    return (cs[hi] - cs[lo]) / (hi - lo)


def departure(k, ma, sem, threshold=SEM_FACTOR, run=RUN):
    """k*: the smallest k at which |ma| > threshold * sem holds at every grid point from k to run * k; None when there
    is none.

    Inputs:
    k: the grid, increasing.
    ma, sem: the deviation's moving average and its smoothed SEM on the grid.

    Near the grid's end the run is cut by the grid: a k whose [k, run k] reaches past the last point counts when the
    condition holds on the points that are there (at least two), the conservative side.
    """
    beyond = np.abs(ma) > threshold * sem
    for i, ki in enumerate(k):
        j = np.searchsorted(k, run * ki, side="right")
        if j > i + 1 and beyond[i:j].all():
            return ki
    return None


def deviation(small_s, big_s, k, relative):
    """The deviation of the N_SMALL estimate from the N_BIG one on the grid k, paired sample by sample: a dict.

    Inputs:
    small_s, big_s: the two estimates on the same grid, (NTK_SAMPLES, len(k)) each, row s from sample s.
    k: the grid (modes, or window centres).
    relative: True divides the paired differences by the mean N_BIG estimate (for the spectrum).

    Output: dev_s, the paired differences (NTK_SAMPLES, len(k)); dev, their mean; sem, their SEM (sem_over_rows); ma
    and sem_ma, dev and sem through moving_average; k_star, departure(k, ma, sem_ma).
    """
    dev_s = small_s - big_s
    if relative:
        dev_s = dev_s / big_s.mean(axis=0)
    dev, sem = dev_s.mean(axis=0), sem_over_rows(dev_s)
    ma, sem_ma = moving_average(k, dev), moving_average(k, sem)
    return dict(k=k, dev_s=dev_s, dev=dev, sem=sem, ma=ma, sem_ma=sem_ma, k_star=departure(k, ma, sem_ma))


def spectrum_departure(key):
    """The departure of the Richardson spectrum at N_SMALL from the one at N_BIG: deviation (relative) on the modes
    k = 1, ..., N_SMALL / 2, the ones both have."""
    n = N_SMALL // 2
    return deviation(richardson_samples(key, N_SMALL), richardson_samples(key, N_BIG)[:, :n], np.arange(1, n + 1), True)


def alpha_departure(key):
    """The departure of the local exponent a(k) of the Richardson spectrum at N_SMALL from the one at N_BIG:
    deviation (plain) at the window centres inside the N_SMALL estimate's modes, window_centres(N_SMALL / 2); also
    a_small, a_big (the two a_s(k), (NTK_SAMPLES, centres)) and u_small, u_big (each estimate's uncertainty of a(k),
    the larger of the SEM over the samples and u_fit, as the local-exponent figures draw it)."""
    ks = window_centres(N_SMALL // 2)
    a_small, f_small = local_alpha_samples(richardson_samples(key, N_SMALL), ks)
    a_big, f_big = local_alpha_samples(richardson_samples(key, N_BIG), ks)
    out = deviation(a_small, a_big, ks, False)
    out.update(a_small=a_small, a_big=a_big, u_small=np.maximum(sem_over_rows(a_small), f_small),
               u_big=np.maximum(sem_over_rows(a_big), f_big))
    return out


def local_r_samples(lam_samples, T_samples, ks):
    """r_s(k) of each sample at the centres ks, and u_fit at each centre: local_alpha_samples for r(k).

    Inputs:
    lam_samples, T_samples: the spectra and the tails of the same samples, one per row (richardson_samples and
    richardson_tails, or load_spectra and load_tails).
    ks: the centres (window_centres).

    Output: r_s, (rows, len(ks)), row s the local r of sample s (fit_r on each centre's window, window_ranks); u_fit,
    (len(ks),), the slope error of the weighted line through the mean spectrum and the mean tail on the same window,
    as in r_with_uncertainties. The SEM of the rows is local_r's u_samples; their mean differs from local_r's r(k)
    (the fit through the means) by the mean-of-logs against log-of-mean gap, as for a(k).
    """
    r_s, u_fit = np.empty((len(lam_samples), len(ks))), np.empty(len(ks))
    lam, T, T_err = lam_samples.mean(axis=0), T_samples.mean(axis=0), sem_over_rows(T_samples)
    for j, k in enumerate(ks):
        ranks = window_ranks(k)
        lo, hi = ranks[0], ranks[-1]
        w = slice(lo - 1, hi)
        r_s[:, j] = fit_r(lam_samples, T_samples, lo, hi)[0]
        u_fit[j] = weighted_line_fit(np.log(lam[w]), 0.5 * np.log(T[w]), 0.5 * T_err[w] / T[w])[2]
    return r_s, u_fit


def tail_departure(key, target):
    """The departure of a target's Richardson tail T(k) at N_SMALL from the one at N_BIG: deviation (relative) on the
    modes k = 1, ..., N_SMALL / 2, as spectrum_departure for the spectrum.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    n = N_SMALL // 2
    return deviation(richardson_tails(key, N_SMALL, target), richardson_tails(key, N_BIG, target)[:, :n],
                     np.arange(1, n + 1), True)


def r_departure(key, target):
    """The departure of a target's local exponent r(k) of the Richardson estimates at N_SMALL from the one at N_BIG:
    deviation (plain) at window_centres(N_SMALL / 2), as alpha_departure for a(k); also r_small, r_big (the two
    r_s(k), (NTK_SAMPLES, centres)) and u_small, u_big (each estimate's uncertainty of r(k), the larger of the SEM
    over the samples and u_fit).

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    ks = window_centres(N_SMALL // 2)
    r_small, f_small = local_r_samples(richardson_samples(key, N_SMALL), richardson_tails(key, N_SMALL, target), ks)
    r_big, f_big = local_r_samples(richardson_samples(key, N_BIG), richardson_tails(key, N_BIG, target), ks)
    out = deviation(r_small, r_big, ks, False)
    out.update(r_small=r_small, r_big=r_big, u_small=np.maximum(sem_over_rows(r_small), f_small),
               u_big=np.maximum(sem_over_rows(r_big), f_big))
    return out


_trusted = {}  # trusted_range's results by key (the departures take a while)


def trusted_range(key):
    """The last mode trusted at N_BIG for the spectrum and for the local exponent: a dict {"spectrum": k, "alpha": k},
    each (N_BIG / N_SMALL) k* of spectrum_departure or alpha_departure, rounded down; k_star holds the two k*. When
    no departure is found the range is all the modes of the Richardson estimate at N_BIG, N_BIG / 2, and k* None.
    Cached per key in _trusted."""
    name = json.dumps(key, sort_keys=True, default=str)
    if name not in _trusted:
        stars = {"spectrum": spectrum_departure(key)["k_star"], "alpha": alpha_departure(key)["k_star"]}
        scale = N_BIG / N_SMALL
        _trusted[name] = {q: (int(scale * k) if k is not None else N_BIG // 2) for q, k in stars.items()}
        _trusted[name]["k_star"] = stars
    return _trusted[name]


def trusted_at(key, N):
    """trusted_range scaled to the sample size N: {"spectrum": k, "alpha": k} with k = (N / N_SMALL) k*, rounded down
    and at most N / 2, the modes a Richardson estimate at N has; N / 2 where no departure was found."""
    stars = trusted_range(key)["k_star"]
    return {q: (min(int(N / N_SMALL * k), N // 2) if k is not None else N // 2) for q, k in stars.items()}


# Tails


def load_tails(key, N, target):
    """T_{s,k}, a target's tail T(k) = sum_{j >= k} p_j on each sample with N events (pipeline.save_spectra):
    (NTK_SAMPLES, N).

    Inputs:
    N: the sample size or a half's size (files named by their own n).
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    return np.stack([np.load(paths(key)["tails"] / target / f"L{key['depth']}_N{N}_s{s}.npy")
                     for s in range(NTK_SAMPLES)])


def richardson_tails(key, N, target):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from the saved tails of the sample and its half, for
    k <= N/2: (NTK_SAMPLES, N/2); N the sample size, not the half's."""
    return 2 * load_tails(key, N, target)[:, : N // 2] - load_tails(key, N // 2, target)


# KRR


def load_krr_draws(key, target):
    """The saved sets of KRR draws of the key for one target (pipeline.save_krr_draws), one npz per entry of KRR_DRAWS
    (keys.krr_file), as a list of dicts: L_<target> (shape (n_draws, len(P_array))), P_array, seconds, replaced (files
    written from 2026-12-14 on: the degenerate training events each draw replaced), p_max, n_test, n_draws, depth, sb2,
    normalize. Stops while the key has a KRR file of the layout before 2026-12-16 (keys.old_krr_files;
    split_krr_layout.py splits them), and on a file without L_<target>.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    old = old_krr_files(key)
    assert not old, f"{old[0]} and {len(old) - 1} more: KRR files of the layout before 2026-12-16 (split_krr_layout.py)"
    sets = [dict(np.load(krr_file(key, target, p_max))) for p_max, _ in KRR_DRAWS]
    assert all("L_" + target in d for d in sets), f"a KRR file of {target} holds no L_{target}"
    return sets


def krr_table(key, target):
    """All the draws' losses in one table, pooling the sets of draws (load_krr_draws).

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".

    Output:
    P_array: the checkpoints P' of the set with the largest p_max.
    table: (all draws, len(P_array)), a row per draw and a column per P', blank (NaN) where the draw's set has its
        p_max below P'.

    Method: for p_max values that are powers of ten, a smaller p_max's checkpoints are the first ones of a larger
    p_max's (krr_gpu.checkpoints), so a set fills the first columns; checked here.
    Stops: if two sets share a p_max, differ in n_test or depth, have checkpoints that are not the first ones of the
    largest set's, or hold a loss that is not a number.
    """
    sets = sorted(load_krr_draws(key, target), key=lambda d: len(d["P_array"]))  # the set with the largest p_max last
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
    return P_array, np.concatenate(rows)


def KRR_final_loss_fn(key, target):
    """The loss L(P') at each checkpoint P' and its SEM over the draws, pooling the sets of draws that reach P'.

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".

    Output:
    P_array: the checkpoints P' (krr_table).
    L: the mean of the draws' losses at each P'.
    SEM: L's standard error: the sample standard deviation of the draws' losses (1/(n - 1)) over sqrt(n).
    n: the number of draws at each P'.
    """
    P_array, table = krr_table(key, target)
    n = (~np.isnan(table)).sum(axis=0)  # the draws at each P': the column's entries that are not NaN
    # np.nanmean, np.nanstd: the mean and the standard deviation, leaving out NaN
    return P_array, np.nanmean(table, axis=0), np.nanstd(table, axis=0, ddof=1) / np.sqrt(n), n


def trusted_tail(key, target):
    """The last mode trusted at N_BIG for a target's tail T(k) and for its local exponent r(k): a dict
    {"tail": k, "r": k}, each (N_BIG / N_SMALL) k* of tail_departure or r_departure, rounded down, and N_BIG / 2 (all
    the modes of the Richardson estimate) when no departure is found; k_star holds the two k*. The tail's counterpart
    of trusted_range, cached the same way (_trusted_tails).

    Inputs:
    target: a labelled target (thrust, C-parameter, sphericity) or "K-random".
    """
    name = json.dumps(key, sort_keys=True, default=str) + target
    if name not in _trusted_tails:
        stars = {"tail": tail_departure(key, target)["k_star"], "r": r_departure(key, target)["k_star"]}
        _trusted_tails[name] = {q: (int(N_BIG / N_SMALL * k) if k is not None else N_BIG // 2) for q, k in stars.items()}
        _trusted_tails[name]["k_star"] = stars
    return _trusted_tails[name]


_trusted_tails = {}  # trusted_tail's results by key and target (the departures take a while)


def trusted_tail_at(key, target, N):
    """trusted_tail scaled to the sample size N, as trusted_at: {"tail": k, "r": k}, (N / N_SMALL) k* rounded down
    and at most N / 2; N / 2 where no departure was found."""
    stars = trusted_tail(key, target)["k_star"]
    return {q: (min(int(N / N_SMALL * k), N // 2) if k is not None else N // 2) for q, k in stars.items()}
