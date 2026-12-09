import numpy as np

from NTK_spectrum import N_STD, standardizer

P_MAX, N_TEST, RUNS = 100_000, 200_000, 10


def krr_rows(r):
    """Rows of KRR run r in the KRR feature file: (training rows, test rows), two slices.

    Run r = 0, ..., RUNS - 1 takes P_MAX + N_TEST consecutive rows: P_MAX training events,
    then N_TEST test events.
    """
    start = r * (P_MAX + N_TEST)
    return slice(start, start + P_MAX), slice(start + P_MAX, start + P_MAX + N_TEST)


def KRRrun_inputFeatures(feature_path, std_path, r):
    """The inputs of KRR run r, its training and its test events from the KRR feature file at
    feature_path: two arrays.

    Each column is shifted and scaled by its mean and standard deviation over the standardization
    rows (the first N_STD) of the spectra's feature file at std_path, so the KRR kernel is the
    spectra's kernel. mmap_mode="r" reads from disk only the rows that are used.
    """
    F = np.load(feature_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(F), f"{feature_path} has {len(F)} rows, run {r} needs {test.stop}"
    mean, sd = standardizer(np.load(std_path, mmap_mode="r")[:N_STD])
    return (F[train] - mean) / sd, (F[test] - mean) / sd


def KRRrun_targets(target_path, std_target_path, r):
    """The labels of KRR run r, y - y_mean on its training and its test events: two arrays.

    y: the target file at target_path, one value per row of the KRR feature file. y_mean: the
    target's mean over the standardization rows (the first N_STD) of the spectra's target file at
    std_target_path, as in save_tails.
    """
    y = np.load(target_path, mmap_mode="r")
    train, test = krr_rows(r)
    assert test.stop <= len(y), f"{target_path} has {len(y)} rows, run {r} needs {test.stop}"
    y_mean = np.load(std_target_path, mmap_mode="r")[:N_STD].mean()
    return y[train] - y_mean, y[test] - y_mean


def checkpoints(P_max=P_MAX, per_decade=60):
    """Training sizes P' where the learning curve is read: geometric, per_decade per decade from 1
    to P_max (included), rounded to distinct integers."""
    grid = np.geomspace(1, P_max, round(np.log10(P_max) * per_decade) + 1)
    return np.unique(np.round(grid).astype(int))
