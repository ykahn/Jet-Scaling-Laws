"""The standardized feature rows of one NTK sample and of its half, for the two event sets (event_sets.py):
<out>/<event name>/rows_N<N>_s<S>.npz with X (N, n0) and X_half (N/2, n0), the rows pipeline.save_spectra gives the
kernel (keys.sample_slices, standardized by the N_STD standardization rows). The standardization is computed once
per event set and kept in <out>/<event name>/standardization.npz (mean, sd).

Runs where the features are (a cluster): python save_rows.py <data folder with features/> <out> <N>.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

import keys  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402

S = 0  # the sample's number
CHUNK = 100_000  # standardization rows read at a time


def standardization(features):
    """The mean and sd of each feature over the standardization rows (keys.standardizer), read in chunks."""
    total, total_sq = 0.0, 0.0
    for start in range(0, keys.N_STD, CHUNK):
        X = keys.read_rows(features, slice(start, start + CHUNK)).astype(np.float64)
        total, total_sq = total + X.sum(axis=0), total_sq + (X**2).sum(axis=0)
    mean = total / keys.N_STD
    return mean, np.sqrt(total_sq / keys.N_STD - mean**2)


if __name__ == "__main__":
    keys.DATA, out, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    for key in selected():
        features = keys.paths(key)["features"]
        folder = out / keys.event_name(key)
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "standardization.npz").exists():
            mean, sd = standardization(features)
            np.savez(folder / "standardization.npz", mean=mean, sd=sd)
        std = np.load(folder / "standardization.npz")
        rows, rows_half = keys.sample_slices(N, S)
        X, X_half = ((keys.read_rows(features, r) - std["mean"]) / std["sd"] for r in (rows, rows_half))
        np.savez(folder / f"rows_N{N}_s{S}.npz", X=X, X_half=X_half)
        print(keys.event_name(key), X.shape, X_half.shape, flush=True)
