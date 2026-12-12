"""The key of an event type, where its files live, how its events are laid out in one table of rows, and how rows are read.

A key is a dict of the physics choices that define an event type:
    dict(process="Zqq", ecm=91.188, alpha_s=0.1365, alpha_s_running=True, massless=False, M=3, features="efpV3D20",
         target="thrust", depth=4)
process, ecm, alpha_s and alpha_s_running set the Pythia events, and massless whether the quarks are massless (Pythia's
masses otherwise: u, d 0.33, s 0.5, c 1.5, b 4.8 GeV); M is the multiplicity of the parton snapshot taken
from each event; features names the EFP set (efpV<V>D<D>: multigraphs of at most V vertices and D edges); target is
the labelled target (thrust; the K-random target, defined by the kernel alone, needs no choice: KRR_TARGETS); depth
is the number of hidden layers of the ReLU network whose NTK is used. The sizes of the study are the globals below, the same for every key.

The events of a key form one table of rows: row i is the i-th M-particle event over the seed files in seed order
(seed file k holds about 1e5 events; the events without M - 2 emissions have no row). Its blocks, in order
(layout): the held-out standardization rows, then the NTK samples (for each N in NTK_SIZES, NTK_SAMPLES samples of
N rows, each followed by its half of N/2 rows), then the KRR draws (for each (p_max, n_draws) in KRR_DRAWS, n_draws
draws of p_max training rows followed by KRR_N_TEST test rows). Features and targets are saved per seed file, and
read_rows reads any row range across them.

Standardized means: each feature column shifted by its mean and scaled by its standard deviation over the
standardization rows; a target is centred by its mean over the same rows.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"

# The sizes of the study
N_STD = 1_000_000  # held-out standardization event count
NTK_SIZES, NTK_SAMPLES = (80_000, 10_000, 3_000, 1_000), 10  # NTK sample sizes N, and samples per size (each with its half)
KRR_DRAWS = ((10_000, 2000), (100_000, 200))  # KRR: (p_max, number of draws) per set
KRR_N_TEST = 10_000  # test events per draw
KRR_TARGETS = ("thrust", "K-random")  # what each draw computes: "thrust" stands for the key's labelled target
EVENTS_PER_SEED = 100_000  # Pythia events per seed file
STEPS = ("events", "features", "targets", "spectra", "tails", "krr")  # run_all's default steps (pipeline.py)

KEY_FIELDS = ("process", "ecm", "alpha_s", "alpha_s_running", "massless", "M", "features", "target", "depth")


def event_name(key):
    """The name of the key's events, e.g. Zqq_E91.188_as0.1365running_massive: the key fields the events depend on."""
    return (f"{key['process']}_E{key['ecm']}_as{key['alpha_s']}" + ("running" if key["alpha_s_running"] else "fixed")
            + ("_massless" if key["massless"] else "_massive"))


def paths(key):
    """The key's folders, one per stage, each named by the key fields that stage depends on: a dict of Paths.

    Output:
    events: seed<k>.npz, the Pythia events.
    features: seed<k>.npy, the EFPs of the M-particle snapshot of seed file k, one row per event.
    targets: seed<k>.npy, the labelled target of the same rows.
    spectra, eigvecs: L<depth>_N<n>_s<s>_onlyTop_gpu.npy, the top eigenvalues and eigenvectors of sample s of size n;
        spectra also holds L<depth>_N<n>_s<s>_full_cpu.npy, all eigenvalues, when asked for.
    tails: <target>/L<depth>_N<n>_s<s>_onlyTop_gpu.npy, the target's tail T(k); K-random/ for the K-random target.
    krr: L<depth>_P<p_max>_NT<n_test>_gpu.npz, the losses of a set of KRR draws.
    """
    ev, M, f, t = event_name(key), f"M{key['M']}", key["features"], key["target"]
    return dict(
        events=DATA / "events" / ev,
        features=DATA / "features" / ev / M / f,
        targets=DATA / "targets" / ev / M / t,
        spectra=DATA / "spectra" / ev / M / f,
        eigvecs=DATA / "eigvecs" / ev / M / f,
        tails=DATA / "tails" / ev / M / f,
        krr=DATA / "krr" / ev / M / f / t,
    )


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


def seed_files(folder, suffix):
    """The files seed1.<suffix>, seed2.<suffix>, ... in folder, in seed order; the seeds must be 1, 2, ... with no gap."""
    files = sorted(folder.glob(f"seed*.{suffix}"), key=lambda p: int(p.stem[4:]))
    assert [int(p.stem[4:]) for p in files] == list(range(1, len(files) + 1)), f"seeds with a gap in {folder}"
    return files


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
    folder: paths(key)["features"] or paths(key)["targets"].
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


def standardizer(X_std):
    """Each column's mean and standard deviation over the rows of X_std: two arrays (n0,). Stops on a constant column."""
    mean, sd = X_std.mean(axis=0), X_std.std(axis=0)
    assert (sd > 1e-12 * np.abs(mean)).all(), "constant column"
    return mean, sd


def standardization(key):
    """The key's standardization: the features' mean and sd over the standardization rows, and the target's mean there.

    Output:
    mean, sd: standardizer's, over the N_STD standardization rows of the features.
    y_mean: the labelled target's mean over the same rows.
    """
    p, std = paths(key), slice(layout()["std_start"], layout()["std_start"] + N_STD)
    mean, sd = standardizer(read_rows(p["features"], std))
    return mean, sd, read_rows(p["targets"], std).mean()


def standardized_rows(key, rows, mean, sd, y_mean):
    """The standardized features and centred labels of the table's rows in the slice `rows`: X (len(rows), n0), y (len(rows),).

    Inputs:
    rows: a slice of the row table (sample_slices, draw_slices).
    mean, sd, y_mean: standardization(key)'s.
    """
    p = paths(key)
    return (read_rows(p["features"], rows) - mean) / sd, read_rows(p["targets"], rows) - y_mean


def key_from_args(parser):
    """Adds the key's fields to an argparse parser as required flags (--process, --ecm, --alpha-s, --alpha-s-running or
    --alpha-s-fixed, --massless or --massive, --M, --features, --target, --depth)."""
    parser.add_argument("--process", required=True)
    parser.add_argument("--ecm", type=float, required=True)
    parser.add_argument("--alpha-s", type=float, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--alpha-s-running", dest="alpha_s_running", action="store_true")
    group.add_argument("--alpha-s-fixed", dest="alpha_s_running", action="store_false")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--massless", dest="massless", action="store_true")
    group.add_argument("--massive", dest="massless", action="store_false")
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--depth", type=int, required=True)


def key_of(args):
    """The key dict from parsed command-line arguments (key_from_args)."""
    return {f: getattr(args, f) for f in KEY_FIELDS}
