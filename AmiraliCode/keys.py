"""The key of an event type, where its files live, how its events are laid out in one table of rows, and how rows are read.

A key is a dict of the physics choices that define an event type and its kernel:
    dict(process="Zqq", ecm=91.188, alpha_s=0.1365, alpha_s_running=True, massless=True, M=3, features="efpV3D20",
         depth=4, normalize="none", sb2=0.1, gauss=None)
process ("Zqq": Z -> q qbar, q = d, u, s, c, b; "Zuu": Z -> u ubar only; "uniform": gen_uniform.py), ecm, alpha_s and
alpha_s_running set the Pythia events, and massless whether the quarks are massless (Pythia's
masses otherwise: u, d 0.33, s 0.5, c 1.5, b 4.8 GeV); M is the multiplicity of the parton snapshot taken
from each event, or "shower" for the final state of the shower, each event with its own number of partons, at least
pipeline.SHOWER_MIN_M = 3 (a shower without an emission is the same point for every event); features
names the feature set (efpV<V>D<D>: the EFPs of multigraphs of at most V vertices and D edges; Q<nq>: the Q-vectors of
nq quantiles, qvectors.py); depth is the number of hidden layers of the ReLU network whose NTK is used; normalize
says whether each standardized feature vector is then scaled to a fixed norm ("none": no, the default; "1";
"sqrt_n0": sqrt of the number of features); sb2 is the bias variance sigma_b^2 of the network (ntk_gpu.SB2 = 0.1 by
default; 0 to drop the bias). The usual pairs: normalize "1" with sb2 0, or "sqrt_n0" with sb2 0.1. gauss is None for
the events themselves, an integer m for their m-Gaussian or "full" for their full Gaussian (GaussianAndCov/gaussian.py:
rows drawn from a Gaussian with the top m eigenvalues of the covariance of the events' rows, or with their whole
covariance; the rows as the key delivers them, standardized and normalized as its normalize field says, and the drawn
rows are neither standardized nor normalized again). A Gaussian has no events, features or labels of its own. The sizes
of the study are the globals below, the same for every key.

The targets are not part of the key: a run asks for any of KRR_TARGETS (pipeline.py, --targets), the labelled targets
of targets.TARGETS (thrust, C-parameter, sphericity: a function of each event, saved as labels) and K-random (defined by the kernel
alone, no labels). A labelled target needs a fixed M (a shower key's events have no labels) and real events (a Gaussian
key's rows have none). Each target has its own folder in each stage that depends on it (paths).

The events of a key form one table of rows: row i is the i-th M-particle event over the seed files in seed order
(seed file k holds about 1e5 events; the events without M - 2 emissions have no row). Its blocks, in order
(layout): the held-out standardization rows, then the NTK samples (for each N in NTK_SIZES, NTK_SAMPLES samples of
N rows, each followed by its half of N/2 rows), then the KRR draws (for each (p_max, n_draws) in KRR_DRAWS, n_draws
draws of p_max training rows followed by KRR_N_TEST test rows). Features and targets are saved per seed file, and
read_rows reads any row range across them.

Standardized means: each feature column shifted by its mean and scaled by its standard deviation over the
standardization rows; a labelled target is centred by its mean over the same rows.
"""

import argparse
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from targets import TARGETS

DATA = Path(__file__).resolve().parent / "data"

# The sizes of the study
N_STD = 1_000_000  # held-out standardization event count
NTK_SIZES, NTK_SAMPLES = (100_000, 30_000, 10_000, 3_000, 1_000), 10  # NTK sample sizes N, and samples per size (each with its half)
KRR_DRAWS = ((10_000, 2000), (100_000, 200))  # KRR: (p_max, number of draws) per set
KRR_N_TEST = 10_000  # test events per draw
KRR_TARGETS = tuple(TARGETS) + ("K-random",)  # the targets a run can ask for: the labelled ones, then K-random
DEFAULT_TARGETS = ("thrust", "C-parameter", "sphericity", "K-random")  # the targets of a run that names none (run_all, --targets)
OLD_KRR_FOLDERS = ("thrust", "none")  # the KRR folders of the layout before 2026-12-16 (old_krr_files)
EVENTS_PER_SEED = 100_000  # Pythia events per seed file
STEPS = ("events", "features", "targets", "spectra", "krr", "cov", "plots")  # run_all's default steps (pipeline.py)
QVEC_STORED_MAX = 2048  # a Q-vector set Q<nq> with more quantiles is not stored: its rows are computed from the events when
# read (computed_qvec, feature_rows); at M = 3 the row table's Q8192 would fill 1.4 TB and its Q32768 5.7 TB
QVEC_PIECE = 5000  # events per worker task at most when Q-vector rows are computed (feature_rows); fewer when the
# rows are too few to give every worker a piece of that size
STD_BLOCK = 50_000  # rows per block when the standardization rows are too large to hold at once (standardization)

KEY_FIELDS = ("process", "ecm", "alpha_s", "alpha_s_running", "massless", "M", "features", "depth", "normalize", "sb2",
              "gauss")
NORMALIZE = ("none", "1", "sqrt_n0")  # the values of a key's normalize field


def event_name(key):
    """The name of the key's events, the key fields the events depend on: Zqq_E91.188_as0.1365running_massive for
    Pythia's Z -> q qbar (Zuu_... for Z -> u ubar); uniform_E91.188_M3 for uniform events (gen_uniform.py), which exist at one M and depend on
    neither alpha_s nor the quark masses (those key fields are ignored); uniform_E91.188_as0.1365running_massless_shower
    for the uniform shower, whose multiplicities are those of the Z shower with the same ecm, alpha_s and masses
    (zqq_key); the events' name + _gauss<m> or _gaussfull for their m-Gaussian or full Gaussian."""
    if key["process"] == "uniform" and key["M"] != "shower":
        name = f"uniform_E{key['ecm']}_M{key['M']}"
    else:
        name = (f"{key['process']}_E{key['ecm']}_as{key['alpha_s']}" + ("running" if key["alpha_s_running"] else "fixed")
                + ("_massless" if key["massless"] else "_massive") + ("_shower" if key["process"] == "uniform" else ""))
    return name if key["gauss"] is None else f"{name}_gauss{key['gauss']}"


def zqq_key(key):
    """The key of the Z -> q qbar shower that a uniform shower key mirrors: the same key with process "Zqq"."""
    assert key["process"] == "uniform" and key["M"] == "shower", "only a uniform shower mirrors a Z shower"
    return {**key, "process": "Zqq"}


def kernel_name(key):
    """The name of the key's kernel inputs: the normalization and the bias variance, e.g. std_sb0.1 (standardized only,
    sigma_b^2 = 0.1), norm1_sb0, normsqrtn0_sb0.1."""
    assert key["normalize"] in NORMALIZE, key["normalize"]
    norm = {"none": "std", "1": "norm1", "sqrt_n0": "normsqrtn0"}[key["normalize"]]
    return f"{norm}_sb{key['sb2']:g}"


def paths(key):
    """The key's folders, one per stage, each named by the key fields that stage depends on: a dict of Paths. The
    stages that depend on a target hold one subfolder per target, named by it (thrust/, C-parameter/, sphericity/, K-random/).

    Output:
    events: seed<k>.npz, the Pythia events.
    features: seed<k>.npy, the features (EFPs or Q-vectors) of the M-particle snapshot of seed file k, one row per event.
    targets: <target>/seed<k>.npy, a labelled target of the same rows (thrust/, C-parameter/, sphericity/).
    spectra (ends in <kernel_name>): L<depth>_N<n>_s<s>.npy, all n eigenvalues of K / n of the matrix of n events
        (sample s, n = N, or its half, n = N/2), largest first.
    tails (ends in <kernel_name>): <target>/L<depth>_N<n>_s<s>.npy, the target's tail T(1), ..., T(n).
    krr (ends in <kernel_name>): <target>/L<depth>_P<p_max>_NT<n_test>_gpu.npz, the target's losses over a set of KRR
        draws (pipeline.save_krr_draws).
    cov (ends in the normalization part of <kernel_name>: std, norm1 or normsqrtn0): cov_N<n>.npz, the covariance
        spectra of the NTK samples (GaussianAndCov/cov_spectrum.py).
    A Gaussian key (gauss = m) has no events, features or targets; its other folders are named by its own event name.
    """
    ev, M, f = event_name(key), f"M{key['M']}", key["features"]
    kern = kernel_name(key)
    return dict(
        events=DATA / "events" / ev,
        features=DATA / "features" / ev / M / f,
        targets=DATA / "targets" / ev / M,
        spectra=DATA / "spectra" / ev / M / f / kern,
        tails=DATA / "tails" / ev / M / f / kern,
        krr=DATA / "krr" / ev / M / f / kern,
        cov=DATA / "cov" / ev / M / f / kern.split("_sb")[0],  # the covariance depends on the normalization, not on sb2
    )


def krr_file(key, target, p_max):
    """The file of a target's losses over the KRR set with p_max training events per draw (pipeline.save_krr_draws):
    L<depth>_P<p_max>_NT<n_test>_gpu.npz in the target's folder of paths(key)["krr"], a Path."""
    return paths(key)["krr"] / target / f"L{key['depth']}_P{p_max}_NT{KRR_N_TEST}_gpu.npz"


def old_krr_files(key):
    """The key's KRR files of the layout before 2026-12-16, which split_krr_layout.py splits: the files of
    paths(key)["krr"] / thrust or / none (the values of the key's old target field) that hold the losses of another
    target than their folder's (L_K-random, or anything in none/). A list of Paths, [] once the key's files are split.
    The writers and readers of KRR files stop while there is one: such a file holds a target's losses outside that
    target's folder, so a reader would miss them and a writer would compute them again."""
    old = []
    for folder in OLD_KRR_FOLDERS:
        for p_max, _ in KRR_DRAWS:
            f = krr_file(key, folder, p_max)
            if f.exists():
                with np.load(f) as d:
                    if {name for name in d.files if name.startswith("L_")} != {"L_" + folder}:
                        old.append(f)
    return old


def layout():
    """The start row of each block of the row table and the total number of rows: a dict.

    Output:
    std_start, spectra_start, draws_start: the first row of the standardization rows, the NTK samples, the KRR draws.
    end: the number of rows the table needs.
    """
    std_start = 0
    spectra_start = std_start + N_STD
    draws_start = spectra_start + NTK_SAMPLES * sum(N + N // 2 for N in NTK_SIZES)
    end = draws_start + sum(n_draws * (p_max + KRR_N_TEST) for p_max, n_draws in KRR_DRAWS)
    return dict(std_start=std_start, spectra_start=spectra_start, draws_start=draws_start, end=end)


def sample_slices(N, s):
    """The rows of NTK sample s of size N and of its half: two slices of the row table.

    Inputs:
    N: the sample size, one of NTK_SIZES.
    s: the sample, 0, ..., NTK_SAMPLES - 1.
    """
    assert N in NTK_SIZES and 0 <= s < NTK_SAMPLES, (N, s)
    before = sum(NTK_SAMPLES * (n + n // 2) for n in NTK_SIZES[: NTK_SIZES.index(N)])
    start = layout()["spectra_start"] + before + s * (N + N // 2)
    return slice(start, start + N), slice(start + N, start + N + N // 2)


def draw_slices(p_max, k):
    """The training and test rows of draw k of the KRR set with p_max training events: two slices of the row table.

    Inputs:
    p_max: the set's training events per draw, the first entry of an element of KRR_DRAWS.
    k: the draw, 0, ..., the set's n_draws - 1.
    """
    sets = [p for p, _ in KRR_DRAWS]
    assert p_max in sets, f"no KRR set with p_max = {p_max}"
    before = sum(n * (p + KRR_N_TEST) for p, n in KRR_DRAWS[: sets.index(p_max)])
    assert 0 <= k < dict(KRR_DRAWS)[p_max], k
    start = layout()["draws_start"] + before + k * (p_max + KRR_N_TEST)
    return slice(start, start + p_max), slice(start + p_max, start + p_max + KRR_N_TEST)


def save_atomic(save, path, *args, **kwargs):
    """save(path, *args, **kwargs) all or nothing: the file is written under the name part<host>-<pid>_<name> and
    renamed to path at the end, so a job killed while writing leaves no half-written file under the final name (a
    rename is one operation; the part file it leaves never matches seed_files' names), and two jobs writing the same
    file (two keys that share an event set, making its targets, on two nodes) do not write into one part file. save:
    np.save, np.savez, gen_Zqq.save, ...; numpy keeps a name that ends in its own suffix."""
    path = Path(path)
    part = path.with_name(f"part{os.uname().nodename}-{os.getpid()}_{path.name}")
    save(part, *args, **kwargs)
    os.replace(part, path)


def seed_number(path):
    """The seed of a file named seed<k>.<suffix>, or None for any other name (a part file, a stray file)."""
    m = re.fullmatch(r"seed(\d+)", path.stem)
    return int(m[1]) if m else None


def seed_files(folder, suffix, allow_gap=False):
    """The files seed1.<suffix>, seed2.<suffix>, ... in folder, in seed order, other files ignored; the seeds must be
    1, 2, ... with no gap, or, with allow_gap, the run of seeds 1, 2, ... up to the first gap is returned (an events
    job adding files to the set writes a batch out of order: a reader that needs only a prefix takes what is there)."""
    seeds = {seed_number(p): p for p in folder.glob(f"*.{suffix}") if seed_number(p) is not None}
    run = []
    while len(run) + 1 in seeds:
        run.append(seeds[len(run) + 1])
    assert allow_gap or len(run) == len(seeds), f"seeds with a gap in {folder}"
    return run


def computed_qvec(key):
    """nq if the key's features are a Q-vector set computed from the events when read (Q<nq>, nq > QVEC_STORED_MAX),
    else None."""
    m = re.fullmatch(r"Q(\d+)", key["features"])
    return int(m[1]) if m and int(m[1]) > QVEC_STORED_MAX else None


@lru_cache(maxsize=None)
def _file_rows(folder):
    """For the .npy files of folder in seed order: the files, and the row of the table where each starts and ends."""
    files = seed_files(Path(folder), "npy")
    lengths = np.array([np.load(f, mmap_mode="r").shape[0] for f in files])  # mmap: the header only
    ends = np.cumsum(lengths)
    return files, ends - lengths, ends


def read_rows(folder, rows):
    """The table's rows in the slice `rows`, read from the per-seed .npy files of folder: an array (len(rows), ...).

    Inputs:
    folder: paths(key)["features"], or a target's folder in paths(key)["targets"].
    rows: a slice of the row table.
    """
    files, starts, ends = _file_rows(str(folder))
    assert rows.stop <= ends[-1], f"{folder} holds {ends[-1]} rows, {rows.stop} needed"
    pieces = []
    for f, start, end in zip(files, starts, ends):
        if end <= rows.start or start >= rows.stop:
            continue
        a, b = max(rows.start, start) - start, min(rows.stop, end) - start  # the part of this file in rows
        pieces.append(np.load(f, mmap_mode="r")[a:b])  # mmap: only these rows are read from disk
    return np.concatenate(pieces)


@lru_cache(maxsize=None)
def _event_rows(folder, M):
    """For the event seed files of folder in seed order (up to the first gap): the files, and the row of the table
    where each starts and ends; a file's rows are its events with an M-particle snapshot, in order, as the features
    step stores them."""
    files = seed_files(Path(folder), "npz", allow_gap=True)
    lengths = []
    for f in files:
        with np.load(f) as z:
            lengths.append(len(z[f"snap{M - 2}_event"]))
    ends = np.cumsum(lengths)
    return files, ends - lengths, ends


_QVEC_POOL = []  # the worker processes of feature_rows, started at its first call that needs them and kept


def feature_rows(key, rows):
    """The features of the table's rows in the slice `rows`: an array (len(rows), n0).

    Inputs:
    key: the event type; for a Q-vector set computed when read (computed_qvec), its events must exist.
    rows: a slice of the row table.

    Output: read_rows of paths(key)["features"]; for a computed Q-vector set, the Q-vectors (qvectors.qvectors, with
    Steven's qvec_one) of the rows' events, the M-particle snapshot of each seed file in order: the rows the features
    step would store, float32 as stored ones.

    Method: the events of the rows are read in this process and cut into one piece per worker process (QVEC_PIECE
    events at most), whose Q-vectors are computed in the workers, one per core the job holds. The workers are started
    fresh ("spawn"), not forked: the KRR step calls this from a reading thread while its main thread drives the GPU,
    and a forked copy of such a process can hang. A spawned worker imports the script that was started (as
    __mp_main__): a script that reads a computed key's rows must keep its work under `if __name__ == "__main__":`
    (pipeline.py does), or every worker runs it again and the pool breaks.
    """
    nq = computed_qvec(key)
    if nq is None:
        return read_rows(paths(key)["features"], rows)
    from qvectors import qvectors

    M = key["M"]
    assert M != "shower", "Q-vectors are made for a fixed M only"
    files, starts, ends = _event_rows(str(paths(key)["events"]), M)
    assert files, f"no event seed files in {paths(key)['events']}: run the events step first"
    assert rows.stop <= ends[-1], f"{paths(key)['events']} holds {ends[-1]} rows at M = {M}, {rows.stop} needed"
    events = []
    for f, start, end in zip(files, starts, ends):
        if end <= rows.start or start >= rows.stop:
            continue
        a, b = max(rows.start, start) - start, min(rows.stop, end) - start  # the part of this file in rows
        with np.load(f) as z:
            events.append(z[f"snap{M - 2}_p"][a:b])
    events = np.concatenate(events)
    if len(events) <= QVEC_PIECE:
        return qvectors(events, nq, M)
    workers = len(os.sched_getaffinity(0))  # the cores the job holds
    if not _QVEC_POOL:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        _QVEC_POOL.append(ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")))
    size = min(QVEC_PIECE, -(-len(events) // workers))  # -(-a // b): a / b rounded up
    pieces = [events[i : i + size] for i in range(0, len(events), size)]
    return np.concatenate(list(_QVEC_POOL[0].map(qvectors, pieces, [nq] * len(pieces), [M] * len(pieces))))


def standardizer(X_std):
    """Each column's mean and standard deviation over the rows of X_std: two arrays (n0,), computed in float64 whatever
    the rows' type (Q-vector files are float32). Stops on a constant column."""
    mean, sd = X_std.mean(axis=0, dtype=np.float64), X_std.std(axis=0, dtype=np.float64)
    assert (sd > 1e-12 * np.abs(mean)).all(), "constant column"
    return mean, sd


def standardizer_blocks(blocks):
    """standardizer's mean and sd of a set of rows given as blocks of rows (an iterable of arrays (k, n0)), for a set
    too large to hold at once: two float64 arrays (n0,). Stops on a constant column.

    Method: each block's mean and sum of squared deviations from it, merged into those of the blocks before it
    (Chan, Golub and LeVeque's update: with n rows so far of mean m and sum S, a block of k rows of mean mu and sum s
    gives n + k rows of mean m + (mu - m) k / (n + k) and sum S + s + (mu - m)^2 n k / (n + k)); sd = sqrt(S / rows),
    as numpy's std. It agrees with standardizer on the same rows within rounding, not bit for bit."""
    n = 0
    for X in blocks:
        k = len(X)
        mu = X.mean(axis=0, dtype=np.float64)
        s = ((X - mu) ** 2).sum(axis=0)  # X - mu is float64 (mu is), whatever X's type
        if n == 0:
            mean, S = mu, s
        else:
            delta = mu - mean
            mean = mean + delta * (k / (n + k))
            S = S + s + delta**2 * (n * k / (n + k))
        n += k
    sd = np.sqrt(S / n)
    assert (sd > 1e-12 * np.abs(mean)).all(), "constant column"
    return mean, sd


def standardization(key, labelled=()):
    """The key's standardization: the features' mean and sd over the standardization rows, and each labelled target's
    mean there.

    Inputs:
    labelled: the labelled targets whose means are wanted, names in targets.TARGETS (thrust, C-parameter, sphericity); () for none.

    Output:
    mean, sd: standardizer's, over the N_STD standardization rows of the features (standardizer_blocks', block by
        block, for a Q-vector set computed when read: its N_STD rows would not fit in memory, 87 GB at Q32768).
    y_means: {target: its mean over the same rows}, one entry per target in labelled.
    For a Gaussian key, whose rows are drawn, None, None and {}; it stops if labelled targets are asked for, since its
    rows carry no labels.
    """
    if key["gauss"] is not None:
        assert not labelled, f"a Gaussian key's rows carry no labels: no {labelled}"
        return None, None, {}
    p, std = paths(key), slice(layout()["std_start"], layout()["std_start"] + N_STD)
    if computed_qvec(key) is None:
        mean, sd = standardizer(read_rows(p["features"], std))
    else:
        mean, sd = standardizer_blocks(feature_rows(key, slice(a, min(a + STD_BLOCK, std.stop)))
                                       for a in range(std.start, std.stop, STD_BLOCK))
    return mean, sd, {t: read_rows(p["targets"] / t, std).mean() for t in labelled}


def normalize_rows(X, normalize):
    """X with each row scaled to the norm that `normalize` names (a key's field): "none" leaves X as it is, "1" and
    "sqrt_n0" give each row the norm 1 or sqrt(n0), n0 the number of columns. Stops on a zero row."""
    if normalize == "none":
        return X
    c = {"1": 1.0, "sqrt_n0": np.sqrt(X.shape[1])}[normalize]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    assert (norms > 0).all(), "a row of zeros cannot be normalized"
    return X * (c / norms)


def standardized_rows(key, rows, mean, sd, y_means):
    """The standardized, then normalized (normalize_rows, by the key's normalize field), features and the centred
    labels of the table's rows in the slice `rows`.

    Inputs:
    rows: a slice of the row table (sample_slices, draw_slices).
    mean, sd, y_means: standardization(key, labelled)'s; the labels read are those of the targets in y_means.

    Output:
    X: the features, (len(rows), n0). For a Gaussian key, X is drawn instead (GaussianAndCov/gaussian.py).
    Y: {target: its labels minus its mean, (len(rows),)}, one entry per target in y_means ({} for a Gaussian key).
    """
    if key["gauss"] is not None:
        from GaussianAndCov.gaussian import gaussian_rows  # imported here: gaussian.py imports this module

        assert not y_means, "a Gaussian key's rows carry no labels"
        return gaussian_rows(key, rows), {}
    p = paths(key)
    X = normalize_rows((feature_rows(key, rows) - mean) / sd, key["normalize"])
    return X, {t: read_rows(p["targets"] / t, rows) - y_mean for t, y_mean in y_means.items()}


def key_from_args(parser):
    """Adds the key's fields to an argparse parser as required flags (--process, --ecm, --alpha-s, --alpha-s-running or
    --alpha-s-fixed, --massless or --massive, --M (a number or shower), --features, --depth, --normalize, --sb2), and
    --gauss m or --gauss full, optional (absent: the events themselves). --target, a key field until 2026-12-16, is
    still accepted, so that older job scripts run, and ignored (key_of): the targets are pipeline.py's --targets."""
    parser.add_argument("--process", required=True)
    parser.add_argument("--ecm", type=float, required=True)
    parser.add_argument("--alpha-s", type=float, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--alpha-s-running", dest="alpha_s_running", action="store_true")
    group.add_argument("--alpha-s-fixed", dest="alpha_s_running", action="store_false")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--massless", dest="massless", action="store_true")
    group.add_argument("--massive", dest="massless", action="store_false")
    parser.add_argument("--M", type=lambda v: v if v == "shower" else int(v), required=True, metavar="M|shower")
    parser.add_argument("--features", required=True)
    parser.add_argument("--target", default=None, help=argparse.SUPPRESS)  # ignored: key_of
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--normalize", choices=NORMALIZE, required=True)
    parser.add_argument("--sb2", type=float, required=True)
    parser.add_argument("--gauss", type=lambda v: v if v == "full" else int(v), default=None, metavar="m|full")


def key_of(args):
    """The key dict from parsed command-line arguments (key_from_args). An old --target is ignored, with a note."""
    if getattr(args, "target", None) is not None:
        print(f"--target {args.target} ignored: the targets are not part of the key since 2026-12-16 (--targets)")
    return {f: getattr(args, f) for f in KEY_FIELDS}
