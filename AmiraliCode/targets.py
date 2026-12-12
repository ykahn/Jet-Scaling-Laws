import itertools

import numpy as np


def thrust(events):  # TODO: check
    """T = max over unit vectors n of sum_i |p_i . n| / sum_i |p_i|, for each event: shape (n,).

    events: (n, M, 4), rows (E, px, py, pz); p_i is the 3-momentum. For signs s_i = +-1,
    sum_i s_i p_i . n is largest for n along sum_i s_i p_i, so
    T = max over the signs of |sum_i s_i p_i| / sum_i |p_i|: exact, from 2^(M-1) sign choices
    (s_1 = +1; flipping every sign gives the same length).
    """
    p = events[..., 1:]
    rest = np.array(list(itertools.product((1.0, -1.0), repeat=p.shape[1] - 1))).reshape(-1, p.shape[1] - 1)
    signs = np.hstack([np.ones((len(rest), 1)), rest])
    longest = np.linalg.norm(np.einsum("sm,nmc->nsc", signs, p), axis=2).max(axis=1)
    return longest / np.linalg.norm(p, axis=2).sum(axis=1)


TARGETS = {"thrust": thrust}


def targets_files(paths, M, target="thrust"):
    """paths: event files from gen_Zqq.py; M: the snapshot's multiplicity. Returns the target of
    every event of the snapshot, stacked in the order of paths: row i belongs to row i of the
    feature file efps_files(paths, M, D) makes from the same paths."""
    return np.concatenate([TARGETS[target](np.load(path)[f"snap{M - 2}_p"]) for path in paths])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--target", default="thrust", choices=TARGETS)
    parser.add_argument("--name")
    parser.add_argument("--out-dir", default=Path(__file__).parent.parent / "data" / "targets")
    a = parser.parse_args()
    assert a.name or len(a.events) == 1, "give --name for several event files"
    y = targets_files(a.events, a.M, a.target)
    out = Path(a.out_dir) / a.target / f"{a.name or Path(a.events[0]).stem}_M{a.M}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, y)
    print(out, y.shape)
