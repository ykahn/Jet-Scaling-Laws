# To verify. Checked against the EnergyFlow package and matches (2026-12-11: values to 1e-12 relative at (3,20), (4,8); details in
# efp/work/amiralicode-reorg-2026-12-11/efp-vs-energyflow/notes.md).
"""Energy Flow Polynomials (EFPs) of every connected multigraph with at most V vertices and at most
D edges, for events with a fixed number of particles M; on request, without the graphs that vanish at that M.

Measure: z_i = E_i / sum_k E_k and theta_ij = 2 p_i.p_j / (E_i E_j) (Minkowski product), so an edge
of multiplicity m contributes theta_ij^m: the measure of EFP_3vertex_features_generation.py.

V = 3 is passed to EFP_3vertex_features_generation.py (next to this file): its columns are that
file's, bit for bit (minus the dropped ones when dropping is asked for). V = 2 and V >= 4 use the general code
here: graphs lists the graphs by brute force over vertex relabellings, efps_general computes each EFP
as a tensor contraction, with the sum over one vertex (the "star") shared between graphs.

Run:  python EFP_Vvertex_features_generation.py --events <files> --M <M> --V 4 --D 6 [--drop-noncolourable]
Writes data/features/efpV<V>D<D>/<name>_M<M>.npy: rows = events, columns = graphs(V, D, ...).
"""

import functools
import importlib.util
import itertools
from pathlib import Path

import numpy as np

CHUNK_BYTES = 2**28
G = np.diag([1.0, -1.0, -1.0, -1.0])
LETTERS = "abcdefgh"  # einsum indices of the vertices; "n" is the event index


# %% Graphs
# A graph on v vertices is (v, mults): mults has one entry per pair (a, b), a < b, in the order of
# pairs(v), giving the multiplicity of the edge between a and b. Its canonical form is the
# lexicographically smallest mults over all relabellings of the vertices, so that isomorphic
# graphs have the same (v, mults).


def pairs(v):
    """The pairs (a, b), a < b, of v vertices, in lexicographic order: a list of v (v - 1) / 2 tuples."""
    return [(a, b) for a in range(v) for b in range(a + 1, v)]


def relabellings(v):
    """Index arrays that relabel the vertices, one row per permutation: an int array (v!, number of pairs),
    with (relabelled mults) = mults[row]."""
    position = {pair: k for k, pair in enumerate(pairs(v))}
    return np.array(
        [
            [position[tuple(sorted((sigma[a], sigma[b])))] for a, b in pairs(v)]
            for sigma in itertools.permutations(range(v))
        ]
    )


def canonical(v, mults):
    """The canonical form of one graph, the smallest relabelled mults: a tuple of ints.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    """
    mults = np.asarray(mults)
    return min(tuple(mults[idx]) for idx in relabellings(v))


def connected(v, mults):
    """Whether every vertex is reached from vertex 0 along edges of nonzero multiplicity.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    """
    neighbours = {a: set() for a in range(v)}
    for (a, b), m in zip(pairs(v), mults):
        if m:
            neighbours[a].add(b)
            neighbours[b].add(a)
    reached, frontier = {0}, [0]
    while frontier:
        a = frontier.pop()
        new = neighbours[a] - reached
        reached |= new
        frontier += list(new)
    return len(reached) == v


def colourable(v, mults, M):
    """Whether the vertices can be coloured with M colours so that no edge joins two vertices of one colour.

    Inputs:
    v: number of vertices.
    mults: edge multiplicities in the order of pairs(v).
    M: number of colours (of particles).

    Method: for M < v, every colouring with vertex 0 of colour 0 is tried (M^(v-1) of them).
    """
    if M >= v:
        return True
    edges = [(a, b) for (a, b), m in zip(pairs(v), mults) if m]
    return any(
        all(colour[a] != colour[b] for a, b in edges)
        for colour in itertools.product(range(M), repeat=v)
        if colour[0] == 0
    )


def vectors_with_sum_at_most(length, total):
    """All vectors of `length` integers >= 0 with sum <= total: an int16 array (number of vectors, length),
    in lexicographic order, built one entry at a time."""
    rows = np.zeros((1, 0), dtype=np.int16)
    for _ in range(length):
        room = total - rows.sum(axis=1, dtype=np.int64) + 1  # values the next entry may take
        rows = np.repeat(rows, room, axis=0)
        offsets = np.repeat(np.cumsum(room) - room, room)
        rows = np.column_stack([rows, (np.arange(room.sum()) - offsets).astype(np.int16)])
    return rows


@functools.cache
def graphs_on(v, D):
    """The connected multigraphs with exactly v vertices, at most D edges and no vertex of degree 1, one
    canonical form per isomorphism class: a list of graphs (v, mults), ordered by the number of distinct
    edges, then by mults.

    Inputs:
    v: number of vertices, 2 to 5 at D = 20 (the codes below must fit int64).
    D: largest total edge multiplicity.

    Method: all mults with sum <= D are generated (by the multiplicity of pair (0, 1), to bound memory) and
    a graph is kept when no vertex has degree < 2, when it is connected, and when it equals its canonical
    form, tested on the codes mults @ weights, which order vectors with entries <= D as lexicographic
    order does.
    """
    n_pairs = len(pairs(v))
    if (D + 1) ** n_pairs > 2**63 - 1:
        raise ValueError(f"v = {v}, D = {D}: the codes of the graphs overflow int64")
    incidence = np.zeros((n_pairs, v), dtype=np.int16)  # 1 where vertex a is in pair k
    for k, (a, b) in enumerate(pairs(v)):
        incidence[k, a] = incidence[k, b] = 1
    weights = (D + 1) ** np.arange(n_pairs - 1, -1, -1, dtype=np.int64)
    kept = []
    for first in range(D + 1):
        rest = vectors_with_sum_at_most(n_pairs - 1, D - first)
        mults = np.column_stack([np.full(len(rest), first, dtype=np.int16), rest])
        mults = mults[(mults @ incidence >= 2).all(axis=1)]
        code = mults @ weights
        smallest = code.copy()
        for idx in relabellings(v)[1:]:
            np.minimum(smallest, mults[:, idx] @ weights, out=smallest)
        kept += [tuple(row) for row in mults[code == smallest].tolist() if connected(v, row)]
    kept.sort(key=lambda m: (sum(x > 0 for x in m), m))
    return [(v, m) for m in kept]


@functools.cache
def graphs(V, D, M=None, drop_noncolourable=False):
    """All connected multigraphs with 2 to V vertices, at most D edges and no vertex of degree 1, up to
    isomorphism, and only those colourable with M colours if drop_noncolourable: a list of graphs (v, mults),
    by v, then by the number of distinct edges, then by mults (for V = 3, label_v3 maps it onto the 3-vertex
    file's graphs(D)).

    Inputs:
    V: largest number of vertices.
    D: largest total edge multiplicity.
    M: the number of particles; needed only when drop_noncolourable.
    drop_noncolourable: whether to drop the graphs that cannot be coloured with M colours (colourable).

    Method: a graph that cannot be coloured with M colours puts, in every term of the sum over M particles,
    two adjacent vertices on one particle, where theta_ii = 2 m_i^2 / E_i^2, so for massless particles its
    EFP vanishes identically and dropping loses nothing (for a finite set of multiplicities pass the largest M;
    for showers, unbounded in M, keep everything), while for massive particles these EFPs are mass-driven
    features, not zero, and keeping them is a physics choice. A vertex of degree 1 (a leaf on a single edge)
    gives sum_i z_i theta_ij = 2 P.p_j / (E_tot E_j) = 2 for every j when the total 3-momentum is zero,
    whatever the masses, so its graph is twice the graph without the leaf, which is in the list; the
    3-vertex file drops them too (dimers from m = 2, paths from p = 2), and V = 2 here has dimers m = 2..D
    for the same reason.
    """
    if drop_noncolourable and M is None:
        raise ValueError("drop_noncolourable needs M")
    all_graphs = [g for v in range(2, V + 1) for g in graphs_on(v, D)]
    return [g for g in all_graphs if colourable(*g, M)] if drop_noncolourable else all_graphs


def label_v3(graph):
    """The 3-vertex file's label of a graph (v, mults) with v = 2 or 3 in canonical form: ("E", m), ("P", p, q)
    with p <= q the two edge multiplicities, or ("T", p, q, r)."""
    v, mults = graph
    if v == 2:
        return ("E", mults[0])
    if 0 in mults:
        return ("P",) + tuple(m for m in mults if m)
    return ("T",) + tuple(mults)


# %% EFPs


def measure(events):
    """z_i = E_i / sum E and theta_ij = 2 p_i.p_j / (E_i E_j) with the Minkowski product: arrays (n, M) and
    (n, M, M), for events (n, M, 4) with rows (E, px, py, pz)."""
    E = events[..., 0]
    z = E / E.sum(axis=1, keepdims=True)
    theta = 2 * np.einsum("nia,ab,njb->nij", events, G, events) / np.einsum("ni,nj->nij", E, E)
    return z, theta


def efp_one(z, theta, graph):
    """The EFP of one graph as its formula, sum over i_1..i_v of prod_a z_{i_a} prod_{a<b} theta_{i_a i_b}^{m_ab}:
    an array (n,). Costs n M^v; the reference for efps_general.

    Inputs:
    z, theta: measure(events).
    graph: (v, mults).
    """
    v, mults = graph
    subscripts = ["n" + LETTERS[a] for a in range(v)]
    operands = [z] * v
    for (a, b), m in zip(pairs(v), mults):
        if m:
            subscripts.append("n" + LETTERS[a] + LETTERS[b])
            operands.append(theta**m)
    return np.einsum(",".join(subscripts) + "->n", *operands)


def star(graph):
    """The vertex of a graph (v, mults) with the most neighbours (the centre), its neighbours (the legs) and
    the multiplicities of the edges to them: centre (int), legs (list of vertices), leg_mults (tuple,
    nondecreasing)."""
    v, mults = graph
    mult = {}
    for (a, b), m in zip(pairs(v), mults):
        if m:
            mult[a, b] = mult[b, a] = m
    neighbours = {a: [b for b in range(v) if (a, b) in mult] for a in range(v)}
    centre = max(range(v), key=lambda a: (len(neighbours[a]), -a))
    legs = sorted(neighbours[centre], key=lambda b: (mult[centre, b], b))
    return centre, legs, tuple(mult[centre, b] for b in legs)


def star_tensor(z, powers, leg_mults):
    """S[j_1..j_k] = sum_i z_i prod_a theta_{i j_a}^{m_a}, the sum over the centre of a star with legs of
    multiplicities m_1..m_k: an array (n, M, ..., M) with k particle indices.

    Inputs:
    z: measure(events).
    powers: {m: theta^m}, arrays (n, M, M).
    leg_mults: (m_1, ..., m_k).
    """
    legs = LETTERS[: len(leg_mults)]
    subscripts = "ni," + ",".join("ni" + L for L in legs) + "->n" + legs
    return np.einsum(subscripts, z, *[powers[m] for m in leg_mults])


def efp_from_star(S, z, powers, graph):
    """The EFP of a graph given the star tensor of its centre, the sum over the other v - 1 vertices of S
    times their z and the edges among them: an array (n,). Costs n M^(v-1).

    Inputs:
    S: star_tensor(z, powers, leg_mults) for the graph's star.
    z: measure(events).
    powers: {m: theta^m}, arrays (n, M, M).
    graph: (v, mults).
    """
    v, mults = graph
    centre, legs, _ = star(graph)
    letter = {b: LETTERS[k] for k, b in enumerate(b for b in range(v) if b != centre)}
    subscripts = ["n" + "".join(letter[b] for b in legs)] + ["n" + letter[b] for b in letter]
    operands = [S] + [z] * (v - 1)
    for (a, b), m in zip(pairs(v), mults):
        if m and centre not in (a, b):
            subscripts.append("n" + letter[a] + letter[b])
            operands.append(powers[m])
    return np.einsum(",".join(subscripts) + "->n", *operands)


def efps_general(events, V, D, drop_noncolourable=False):
    """The EFPs of graphs(V, D, M, drop_noncolourable) with M the events' number of particles: an array
    (n, number of those graphs), columns in their order.

    Inputs:
    events: (n, M, 4), every event with the same M particles, rows (E, px, py, pz).
    V: largest number of vertices.
    D: largest total edge multiplicity.
    drop_noncolourable: graphs.

    Method: each EFP is efp_from_star, with the star tensor shared by the graphs whose star has the same leg
    multiplicities (checked against efp_one in the tests).
    """
    z, theta = measure(events)
    powers = {m: theta**m for m in range(1, D + 1)}
    column = {g: c for c, g in enumerate(graphs(V, D, events.shape[1], drop_noncolourable))}
    out = np.empty((len(events), len(column)))
    leg_mults = {g: star(g)[2] for g in column}
    for key, group in itertools.groupby(sorted(column, key=leg_mults.get), key=leg_mults.get):
        S = star_tensor(z, powers, key)
        for g in group:
            out[:, column[g]] = efp_from_star(S, z, powers, g)
    return out


def efps(events, V, D, drop_noncolourable=False):
    """The EFPs of graphs(V, D, M, drop_noncolourable) with M the events' number of particles: an array
    (n, number of those graphs), columns in their order; the 3-vertex file's columns for V = 3 (dropping, if
    asked, by a column mask), efps_general otherwise.

    Inputs:
    events: (n, M, 4), every event with the same M particles, rows (E, px, py, pz).
    V: largest number of vertices, >= 2.
    D: largest total edge multiplicity.
    drop_noncolourable: graphs.
    """
    if V < 2:
        raise ValueError("V must be at least 2")
    if V == 3:
        out = three_vertex_module().efps(events, D)
        if not drop_noncolourable:
            return out
        return out[:, [colourable(*g, events.shape[1]) for g in graphs(3, D)]]
    return efps_general(events, V, D, drop_noncolourable)


@functools.cache
def three_vertex_module():
    """EFP_3vertex_features_generation, imported from next to this file."""
    path = Path(__file__).parent / "EFP_3vertex_features_generation.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# %% Events in slices and in files


def efps_chunked(events, V, D, drop_noncolourable=False):
    """efps on slices of the events, joined in order; same input and output as efps.

    Method: efps holds D arrays (n, M, M) and a few of up to (n, M^(V-1)), so each slice gets at most
    CHUNK_BYTES of them; events are independent, so slicing changes no value. For V = 3 the slices are those
    of the 3-vertex file's efps_chunked.
    """
    n, M = events.shape[:2]
    rows = max(1, CHUNK_BYTES // (8 * (D * M**2 + 4 * M ** (V - 1))))
    return np.concatenate(
        [efps(events[i : i + rows], V, D, drop_noncolourable) for i in range(0, n, rows)]
    )


def efps_shower(final_p, final_M, V, D):
    """EFPs of ends of showers with different numbers of particles, every graph kept (a shower is unbounded
    in M): an array (n, len(graphs(V, D))), row e = event e.

    Inputs:
    final_p: (n, M_max, 4), each event padded with zero rows up to M_max.
    final_M: (n,), each event's true number of particles.
    V, D: as in efps.

    Method: the events are grouped by M and the padding is cut before the measure (a zero row has E = 0, so
    its theta is 0/0 = NaN, and NaN poisons every sum).
    """
    out = np.empty((len(final_M), len(graphs(V, D))))
    for M in np.unique(final_M):
        rows = np.where(final_M == M)[0]
        out[rows] = efps_chunked(final_p[rows, :M], V, D)
    return out


def efps_files(paths, M, V, D, drop_noncolourable=False):
    """The EFPs of the events in files from gen_Zqq.py, stacked in the order of the paths: an array (total
    number of events, number of columns of efps or efps_shower).

    Inputs:
    paths: the event files.
    M: the snapshot's multiplicity (array snap<M-2>_p), or None for the end of the shower (which keeps every graph).
    V, D: as in efps.
    drop_noncolourable: efps (snapshots only).
    """
    blocks = []
    for path in paths:
        data = np.load(path)
        if M is None:
            blocks.append(efps_shower(data["final_p"], data["final_M"], V, D))
        else:
            blocks.append(efps_chunked(data[f"snap{M - 2}_p"], V, D, drop_noncolourable))
    return np.concatenate(blocks)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--M", type=int)
    parser.add_argument("--shower", action="store_true")
    parser.add_argument("--V", type=int, default=3)
    parser.add_argument("--D", type=int, default=20)
    parser.add_argument("--drop-noncolourable", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--out-dir", default=Path(__file__).parent.parent / "data" / "features")
    a = parser.parse_args()
    assert (a.M is None) == a.shower, "give exactly one of --M and --shower"
    assert a.name or len(a.events) == 1, "give --name for several event files"
    X = efps_files(a.events, a.M, a.V, a.D, a.drop_noncolourable)
    name = (a.name or Path(a.events[0]).stem) + ("_shower" if a.shower else f"_M{a.M}")
    out = Path(a.out_dir) / f"efpV{a.V}D{a.D}" / f"{name}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, X)
    print(out, X.shape)
