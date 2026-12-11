from pathlib import Path

import numpy as np

from NTK_spectrum import SAMPLES, tail_sum, trusted_k

PER_DECADE, J_MIN, WINDOW = 1000, 3, np.sqrt(2)


def load_spectra(spec_dir, N, depth=4, device="gpu"):
    """lambda_k(N) of the SAMPLES samples of size N saved in spec_dir, one row per sample.
    Elaboration: lambda_k(N) are the eigenvalues, largest first, of K(x_i, x_j) / N over a sample's N events, K the
    NTK. Sample s (s = 0, ..., SAMPLES - 1) and its half (N/2 other events, not a subset of the sample) are the rows
    rows(N, s) of the feature file (NTK_spectrum.py).

    Inputs:
    spec_dir: the folder of the spectra, data/spectra/<feature type>/<set>/.
    N: the sample size, one of SIZES, or a half's size (the halves' files are named by their own size).
    depth: the number of hidden layers (the L<depth> in the file names).
    device: "gpu" or "cpu": whose files are read, save_spectra_gpu's (NTK_spectrum_gpu.py) or save_spectra's
        (NTK_spectrum.py): L<depth>_N<N>_s<s>_<device>.npy.

    Output: an array of shape (SAMPLES, N) for "cpu" (all eigenvalues), (SAMPLES, int(N'/30)) for "gpu" (the top
    ones only); row s is sample s.
        Elaboration: N' is the sample's size: N itself, or twice a half's size (a half's GPU file holds as many
        eigenvalues as its sample's).
    """
    assert device in ("cpu", "gpu"), f"device is 'cpu' or 'gpu', not {device!r}"
    return np.stack([np.load(Path(spec_dir) / f"L{depth}_N{N}_s{s}_{device}.npy") for s in range(SAMPLES)])


def spectrum_mean(spec_dir, N, depth=4, relative=False, device="gpu"):
    """Mean over the samples of lambda_k(N), and its SEM.

    Inputs:
    spec_dir, N, depth, device: as in load_spectra.
    relative: True to divide each sample's lambda_k by its own lambda_1 first.
        Elaboration: the SEM of lambda_k / lambda_1 then includes lambda_1's scatter.

    Output:
    mean: the mean over the samples, the shape of one row of load_spectra.
    SEM: its SEM, the same shape.

    Method: SEM = (standard deviation over the samples, with 1/(S - 1)) / sqrt(S), S = SAMPLES.
    """
    lam = load_spectra(spec_dir, N, depth, device)
    if relative:
        lam = lam / lam[:, :1]
    return lam.mean(axis=0), lam.std(axis=0, ddof=1) / np.sqrt(len(lam))


def richardson_samples(spec_dir, N, depth=4, device="gpu"):
    """lambda^inf_{s,k} = 2 lambda_{s,k}(N) - lambda_{s,k}(N/2) of each sample, lambda_{s,k}(N/2) from sample s's half.

    Inputs:
    spec_dir, N, depth, device: as in load_spectra (N: the sample size, not the half's).

    Output: an array of shape (SAMPLES, N/2) for "cpu", (SAMPLES, int(N/30)) for "gpu"; row s is sample s.
        Elaboration: k runs up to the half's number of eigenvalues on the CPU (N/2), and up to the GPU files'
        int(N/30) (the half's GPU file has as many as its sample's).

    Method: Richardson extrapolation.
    Elaboration: if the mean over samples of lambda_k(N) is lambda_k + c_k / N + O(1/N^2), lambda_k its limit as
    N -> infinity, then the mean of lambda^inf is lambda_k + O(1/N^2): the 1/N term cancels.
    """
    lam = load_spectra(spec_dir, N, depth, device)[:, : N // 2]
    return 2 * lam - load_spectra(spec_dir, N // 2, depth, device)


def richardson_mean(spec_dir, N, depth=4, relative=False, device="gpu"):
    """Mean over the samples of lambda^inf_{s,k} (richardson_samples), and its SEM.

    Inputs:
    spec_dir, N, depth, device: as in richardson_samples.
    relative: True to divide each sample's lambda^inf_k by its own lambda^inf_1 first (as in spectrum_mean).

    Output:
    mean: the mean over the samples, the shape of one row of richardson_samples.
    SEM: its SEM, the same shape, as in spectrum_mean.
    """
    lam_inf = richardson_samples(spec_dir, N, depth, device)
    if relative:
        lam_inf = lam_inf / lam_inf[:, :1]
    return lam_inf.mean(axis=0), lam_inf.std(axis=0, ddof=1) / np.sqrt(len(lam_inf))


def fit_alpha(lam, k_min=50, k_max=1000):
    """(alpha, ln A) of lambda_k = A k^(-alpha) on k_min <= k <= k_max: the least-squares line
    through the points (ln k, ln lambda_k), one point per k. lam[0] is lambda_1."""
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
    """a(k): alpha of lam over k's window, k/sqrt2 <= k' <= sqrt2 k (fit_alpha on window(k))."""
    w = window(k)
    return fit_alpha(lam, w[0], w[-1])[0]


def sample_exponents(samples, ks):
    """a(k) of each sample (rows of samples) at the centres ks: shape (samples, len(ks))."""
    return np.array([[local_exponent(x, k) for k in ks] for x in samples])


def local_exponents(samples, ks):
    """a(k) of the mean of the samples (rows of samples), and the SEM of the per-sample a(k):
    two arrays, one value per centre in ks."""
    mean = samples.mean(axis=0)
    a = np.array([local_exponent(mean, k) for k in ks])
    a_s = sample_exponents(samples, ks)
    return a, a_s.std(axis=0, ddof=1) / np.sqrt(len(samples))


def fit_r(lam, T, k_min=50, k_max=1000):
    """(r, ln B) of sqrt(T(k)) = B lambda_k^r on k_min <= k <= k_max: the least-squares line through
    the points (ln lambda_k, ln sqrt(T(k))), one point per k. lam[0] is lambda_1, T[0] is T(1)."""
    k = slice(k_min - 1, k_max)
    return tuple(np.polyfit(np.log(lam[k]), 0.5 * np.log(T[k]), 1))


def local_r(lam, T, k):
    """r(k): r of fit_r over k's window, k/sqrt2 <= k' <= sqrt2 k."""
    w = window(k)
    return fit_r(lam, T, w[0], w[-1])[0]


def tail_samples(spec_dir, N, depth=4):
    """T_{s,k}(N) = sum_{j >= k} lambda_{s,j}(N), the K-random target's tail on sample s, from the CPU's spectra.
    Elaboration: the K-random target is a draw of a Gaussian process with covariance K; its mean power in mode j is
    p_j = lambda_j. tail_sum sums all N eigenvalues, which only the CPU's files hold. For the GPU's,
    save_random_tails_pj_equals_lambdaj_method(device="gpu") (NTK_spectrum.py) saves T as the trace minus the head,
    for k <= int(N/30): read them with load_tails.

    Inputs:
    spec_dir, N, depth: as in load_spectra (device "cpu").

    Output: an array of shape (SAMPLES, N); row s is sample s, k = 1, ..., N.
    """
    return np.array([tail_sum(x) for x in load_spectra(spec_dir, N, depth, device="cpu")])


def richardson_tails(spec_dir, N, depth=4):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from tail_samples (the CPU's spectra).
    Elaboration: for the tails from the GPU's spectra, use richardson_saved_tails on the folder
    data/tails/<feature type>/<set>/random_pj_equals_lambdaj_method/ with device="gpu"; its rows stop at int(N/30).

    Inputs:
    spec_dir, N, depth: as in tail_samples (N: the sample size, not the half's).

    Output: an array of shape (SAMPLES, N/2); row s is sample s.
    """
    return 2 * tail_samples(spec_dir, N, depth)[:, : N // 2] - tail_samples(spec_dir, N // 2, depth)


def local_rs(lam_samples, T_samples, ks):
    """r(k) of the mean of the samples (rows of lam_samples and T_samples), and the SEM of the
    per-sample r(k): two arrays, one value per centre in ks."""
    lam, T = lam_samples.mean(axis=0), T_samples.mean(axis=0)
    r = np.array([local_r(lam, T, k) for k in ks])
    r_s = np.array([[local_r(l, t, k) for k in ks] for l, t in zip(lam_samples, T_samples)])
    return r, r_s.std(axis=0, ddof=1) / np.sqrt(len(r_s))


def load_tails(tail_dir, N, depth=4, device="gpu"):
    """T_{s,k} = sum_{j >= k} p_{s,j}, a target's power in the modes j >= k on sample s, as saved by save_tails or
    save_random_tails_pj_equals_lambdaj_method (NTK_spectrum.py), one row per sample.

    Inputs:
    tail_dir: the folder of the tails, data/tails/<feature type>/<set>/<target>/.
        Elaboration: <target> is e.g. thrust, or random_pj_equals_lambdaj_method for the K-random target.
    N: the sample size, one of SIZES, or a half's size (the halves' files are named by their own size).
    depth: the number of hidden layers (the L<depth> in the file names).
    device: "gpu" or "cpu": whose saved eigenpairs the tails came from (files L<depth>_N<N>_s<s>_<device>.npy).
        Elaboration: the eigenvectors for save_tails, the eigenvalues for save_random_tails_pj_equals_lambdaj_method.

    Output: an array of shape (SAMPLES, m), k = 1, ..., m; m = int(N'/30), N' the sample's size (for a half, that of
    its sample).
    """
    assert device in ("cpu", "gpu"), f"device is 'cpu' or 'gpu', not {device!r}"
    return np.stack([np.load(Path(tail_dir) / f"L{depth}_N{N}_s{s}_{device}.npy") for s in range(SAMPLES)])


def richardson_saved_tails(tail_dir, N, depth=4, device="gpu"):
    """T^inf_{s,k} = 2 T_{s,k}(N) - T_{s,k}(N/2) of each sample, from the saved tails of the sample and its half.

    Inputs:
    tail_dir, N, depth, device: as in load_tails (N: the sample size, not the half's).

    Output: an array of shape (SAMPLES, int(N/30)); row s is sample s.
    """
    return 2 * load_tails(tail_dir, N, depth, device) - load_tails(tail_dir, N // 2, depth, device)
