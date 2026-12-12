import itertools
from pathlib import Path

import numpy as np

CHUNK_BYTES = 2**28
G = np.diag([1.0, -1.0, -1.0, -1.0])


def graphs(D):
    two_vertex = [("E", m) for m in range(2, D + 1)]
    paths = [("P", p, q) for p in range(2, D + 1) for q in range(p, D + 1 - p)]
    triangles = [
        ("T", p, q, r)
        for p in range(1, D + 1)
        for q in range(p, D + 1)
        for r in range(q, D + 1 - p - q)
    ]
    return two_vertex + paths + triangles


def measure(events):
    E = events[..., 0]
    z = E / E.sum(axis=1, keepdims=True)
    theta = 2 * np.einsum("nia,ab,njb->nij", events, G, events) / np.einsum("ni,nj->nij", E, E)
    return z, theta


def efps(events, D):
    """events: (n, M, 4), every event with the same M particles, rows (E, px, py, pz).
    Returns (n, len(graphs(D))), columns in the order of graphs(D).

    A[m][e, i, j] = z_i theta_ij^m  (z[:, :, None] has shape (n, M, 1) and broadcasts over j)
    s[m][e, j]    = sum_i A[m][e, i, j]
    E_m = sum_j z_j s_m[j],  P_pq = sum_j z_j s_p[j] s_q[j],  T_pqr = trace(A_p A_q A_r)
    Triangles are grouped by (q, r), so one product A_q A_r serves every p.
    """
    z, theta = measure(events)
    A = {m: z[:, :, None] * theta**m for m in range(1, D + 1)}
    s = {m: A[m].sum(axis=1) for m in A}
    columns = {g: c for c, g in enumerate(graphs(D))}
    out = np.empty((len(events), len(columns)))
    for g, c in columns.items():
        if g[0] == "E":
            out[:, c] = np.einsum("nj,nj->n", z, s[g[1]])
        elif g[0] == "P":
            out[:, c] = np.einsum("nj,nj,nj->n", z, s[g[1]], s[g[2]])
    triangles = sorted((g for g in columns if g[0] == "T"), key=lambda g: g[2:])
    for (q, r), group in itertools.groupby(triangles, key=lambda g: g[2:]):
        AqAr = A[q] @ A[r]
        for g in group:
            out[:, columns[g]] = np.einsum("nij,nji->n", A[g[1]], AqAr)
    return out


def efps_chunked(events, D):
    """efps on slices of the events, joined in order; same input and output as efps.

    efps holds about D + 4 arrays of shape (n, M, M) at once (3 GB for 100k events at M = 14),
    so each slice gets at most CHUNK_BYTES of them. Events are independent: slicing changes
    no value.
    """
    n, M = events.shape[:2]
    rows = max(1, CHUNK_BYTES // (8 * M * M * (D + 4)))
    return np.concatenate([efps(events[i : i + rows], D) for i in range(0, n, rows)])


def efps_shower(final_p, final_M, D):
    """final_p: (n, M_max, 4), each event's end of shower padded with zero rows up to M_max;
    final_M: (n,), each event's true number of particles.
    Returns (n, len(graphs(D))), row e = event e.

    Events are grouped by their number of particles M and cut to final_p[rows, :M], which drops
    the padding: a zero row has E = 0, so its theta is 0/0 = NaN, and NaN poisons every sum.
    """
    out = np.empty((len(final_M), len(graphs(D))))
    for M in np.unique(final_M):
        rows = np.where(final_M == M)[0]
        out[rows] = efps_chunked(final_p[rows, :M], D)
    return out


def efps_files(paths, M, D):
    """paths: event files from gen_Zqq.py; M: the snapshot's multiplicity, or None for the end of
    the shower. Returns the features of every file, stacked in the order of paths."""
    blocks = []
    for path in paths:
        data = np.load(path)
        if M is None:
            blocks.append(efps_shower(data["final_p"], data["final_M"], D))
        else:
            blocks.append(efps_chunked(data[f"snap{M - 2}_p"], D))
    return np.concatenate(blocks)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--M", type=int)
    parser.add_argument("--shower", action="store_true")
    parser.add_argument("--D", type=int, default=20)
    parser.add_argument("--name")
    parser.add_argument("--out-dir", default=Path(__file__).parent.parent / "data" / "features")
    a = parser.parse_args()
    assert (a.M is None) == a.shower, "give exactly one of --M and --shower"
    assert a.name or len(a.events) == 1, "give --name for several event files"
    X = efps_files(a.events, a.M, a.D)
    name = (a.name or Path(a.events[0]).stem) + ("_shower" if a.shower else f"_M{a.M}")
    out = Path(a.out_dir) / f"efpV3D{a.D}" / f"{name}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, X)
    print(out, X.shape)
