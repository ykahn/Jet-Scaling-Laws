"""The momenta of the events of one NTK sample and of its half, for the two event sets (event_sets.py):
<out>/<event name>/momenta_N<N>_s<S>.npz with P (N, M, 4) and P_half (N/2, M, 4), each particle as (E, px, py, pz),
the events of the rows save_rows.py saves, in the same order.

Runs where the events and the features are (a cluster): python save_momenta.py <data folder> <out> <N>.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

import keys  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402


def momenta(key, rows):
    """The M-particle snapshots of the table's rows in the slice `rows`: an array (len(rows), M, 4). Row i of a seed's
    feature file is event i of that seed's snapshot with M particles (snap<M-2>_p in the events file)."""
    p = keys.paths(key)
    files, starts, ends = keys._file_rows(str(p["features"]))
    pieces = []
    for f, start, end in zip(files, starts, ends):
        if end <= rows.start or start >= rows.stop:
            continue
        snapshot = np.load(p["events"] / f"{f.stem}.npz")[f"snap{key['M'] - 2}_p"]
        assert len(snapshot) == end - start, f"{f.stem}: {len(snapshot)} events for {end - start} feature rows"
        pieces.append(snapshot[max(rows.start, start) - start : min(rows.stop, end) - start])
    return np.concatenate(pieces).astype(np.float64)


if __name__ == "__main__":
    keys.DATA, out, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    for key in selected():
        rows, rows_half = keys.sample_slices(N, S)
        P, P_half = momenta(key, rows), momenta(key, rows_half)
        folder = out / keys.event_name(key)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"momenta_N{N}_s{S}.npz", P=P, P_half=P_half)
        print(keys.event_name(key), P.shape, P_half.shape, "total energy:", P[:, :, 0].sum(axis=1).min(), P[:, :, 0].sum(axis=1).max(), flush=True)
