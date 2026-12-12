"""Everything for one event type, from its key (keys.py): events, features, targets, NTK spectra, tails, KRR draws.

run_all(key) runs the steps in order; each step writes files into paths(key) and skips a file that exists, so a step
can be run again, or alone (steps=("tails",)). The GPU modules (spectrum.py, krr_gpu.py) and Pythia are imported
inside the steps that need them, so that a CPU job imports neither cupy nor pythia8mc.

Command line (jobs/*.sbatch): python pipeline.py --steps spectra tails --process Zqq --ecm 91.188 --alpha-s 0.1365
--alpha-s-running --massive --M 3 --features efpV3D20 --target thrust --depth 4 [--workers 64] [--part i n]
"""

import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

import numpy as np

from keys import (EVENTS_PER_SEED, KRR_DRAWS, KRR_N_TEST, KRR_TARGETS, NTK_SAMPLES, NTK_SIZES, STEPS, draw_slices,
                  key_from_args, key_of, layout, paths, sample_slices, seed_files, standardization, standardized_rows)
from targets import TARGETS


def run_all(key, steps=STEPS, workers=1, part=(0, 1)):
    """Everything for the event type key: the steps in order, each skipping the files that exist.

    Inputs:
    key: the event type (keys.py).
    steps: which of "events", "features", "targets", "spectra", "tails", "krr", "spectrum_full" to run.
    workers: processes for the CPU steps (events, features, targets).
    part: (i, n): the features and targets steps do seed files i, i + n, i + 2n, ... only (a job array's share).
    """
    if "events" in steps:
        make_events(key, layout()["end"], workers)
    if "features" in steps:
        make_features(key, workers, part)
    if "targets" in steps:
        make_targets(key, workers, part)
    for N in NTK_SIZES:
        for s in range(NTK_SAMPLES):
            if "spectra" in steps:
                save_spectra(key, N, s)
            if "tails" in steps:
                if "K-random" in KRR_TARGETS:
                    save_random_tails(key, N, s)
                if "thrust" in KRR_TARGETS:
                    save_tails(key, N, s)
            if "spectrum_full" in steps:
                save_spectrum_full(key, N, s)
    if "krr" in steps:
        for p_max, n_draws in KRR_DRAWS:
            save_krr_draws(key, p_max, n_draws)


# Events, features, targets: one file per seed


def make_events(key, n_rows, workers=1):
    """Seed files 1, 2, ... of the key's events until they hold n_rows events of M particles: their paths, in order.

    Inputs:
    key: the event type; process, ecm, alpha_s, alpha_s_running and massless set the Pythia run (gen_Zqq.py).
    n_rows: the rows the row table needs (layout()["end"]).
    workers: seed files generated at once, one process each; the last batch may overshoot.
    """
    folder = paths(key)["events"]
    folder.mkdir(parents=True, exist_ok=True)
    files = seed_files(folder, "npz")
    while events_at_M(files, key["M"]) < n_rows:
        batch = range(len(files) + 1, len(files) + 1 + workers)
        with ProcessPoolExecutor(workers) as pool:
            files += list(pool.map(generate_seed, repeat(key), batch))
    return files


def events_at_M(files, M):
    """The number of events with an M-particle snapshot in the seed files (the rows they give at M)."""
    return sum(len(np.load(f)[f"snap{M - 2}_event"]) for f in files)


def generate_seed(key, seed):
    """One seed file of EVENTS_PER_SEED Pythia events of the key's process, seed<seed>.npz: its path (skipped if it exists)."""
    import gen_Zqq  # imported here: it needs pythia8mc, which only the CPU environment has

    path = paths(key)["events"] / f"seed{seed}.npz"
    if not path.exists():
        settings = dict(ecm=key["ecm"], alpha_s=key["alpha_s"], alpha_s_order=int(key["alpha_s_running"]),
                        massless=key["massless"])
        finals, snaps, version = gen_Zqq.generate(EVENTS_PER_SEED, seed, **settings)
        gen_Zqq.save(path, finals, snaps, version, seed, **settings)
        print(path)
    return path


def feature_set(name):
    """V and D of the feature set efpV<V>D<D>: the EFPs of multigraphs with at most V vertices and D edges."""
    m = re.fullmatch(r"efpV(\d+)D(\d+)", name)
    assert m, f"feature set {name!r} is not efpV<V>D<D>"
    return int(m[1]), int(m[2])


def make_features(key, workers=1, part=(0, 1)):
    """The features of each seed file's M-particle snapshot, seed<k>.npy in paths(key)["features"], one row per event.

    Inputs:
    workers: seed files done at once, one process each.
    part: (i, n): only the seed files i, i + n, ... (counting from 0), for a job array.
    """
    files = seed_files(paths(key)["events"], "npz")[part[0] :: part[1]]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(features_of_seed, repeat(key), files))


def features_of_seed(key, event_file):
    """The features of one seed file's M-particle snapshot (EFP_Vvertex_features_generation.efps_chunked), saved. With
    massless quarks the EFPs of graphs that cannot be M-coloured vanish identically and are dropped (drop_noncolourable);
    with masses they are kept (Amir, 2026-12-11)."""
    from EFP_Vvertex_features_generation import efps_chunked

    out = paths(key)["features"] / f"{event_file.stem}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        V, D = feature_set(key["features"])
        np.save(out, efps_chunked(np.load(event_file)[f"snap{key['M'] - 2}_p"], V, D, drop_noncolourable=key["massless"]))
        print(out)


def make_targets(key, workers=1, part=(0, 1)):
    """The labelled target of each seed file's M-particle snapshot, seed<k>.npy in paths(key)["targets"], aligned with
    the feature rows. Inputs as make_features."""
    files = seed_files(paths(key)["events"], "npz")[part[0] :: part[1]]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(target_of_seed, repeat(key), files))


def target_of_seed(key, event_file):
    """The key's target (TARGETS in targets.py) of one seed file's M-particle snapshot, saved."""
    out = paths(key)["targets"] / f"{event_file.stem}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, TARGETS[key["target"]](np.load(event_file)[f"snap{key['M'] - 2}_p"]))
        print(out)


# NTK spectra and tails, per sample


def sample_name(key, n, s, suffix="onlyTop_gpu"):
    """The file name of sample s with n events: L<depth>_N<n>_s<s>_<suffix>.npy; onlyTop_gpu: the top trusted_k(N)
    eigenpairs by the GPU (and what is made from them); full_cpu: all eigenvalues, by the CPU's eigh."""
    return f"L{key['depth']}_N{n}_s{s}_{suffix}.npy"


def save_spectra(key, N, s):
    """The top trusted_k(N) eigenvalues and eigenvectors of NTK sample s of size N and of its half, on the GPU.

    Output: for the sample (n = N) and its half (n = N/2), L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["spectra"] (the
    eigenvalues, (m,)) and in paths(key)["eigvecs"] (their unit eigenvectors, (n, m)); both of a pair must be missing
    for the pair to be computed. The half gets the same m as the sample, so the two combine up to k = m.
    """
    from spectrum import spectrum_gpu, trusted_k  # imported here: cupy

    p, mean, sd = paths(key), *standardization(key)[:2]
    assert N // 2 not in NTK_SIZES, f"the half's file (n = {N // 2}) would clash with the samples of size {N // 2}"
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (p["spectra"] / name).exists() and (p["eigvecs"] / name).exists():
            print(p["spectra"] / name, "and its eigenvectors exist, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        lam, U = spectrum_gpu(X, trusted_k(N), key["depth"])
        for folder, array in ((p["spectra"], lam), (p["eigvecs"], U)):
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / name, array)
        print(p["spectra"] / name, p["eigvecs"] / name)


def save_spectrum_full(key, N, s):
    """All n eigenvalues of NTK sample s of size N and of its half (spectrum_full): L<depth>_N<n>_s<s>_full_cpu.npy in
    paths(key)["spectra"]. Needs a GPU and CPU memory for the full matrix (8 n^2 bytes)."""
    from spectrum import spectrum_full  # imported here: cupy

    p, mean, sd = paths(key), *standardization(key)[:2]
    for rows in sample_slices(N, s):
        out = p["spectra"] / sample_name(key, rows.stop - rows.start, s, "full_cpu")
        if out.exists():
            print(out, "exists, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, spectrum_full(X, key["depth"]))
        print(out)


def save_random_tails(key, N, s):
    """The K-random target's tail T(k) = sum_{j >= k} lambda_j, k = 1, ..., m, on NTK sample s of size N and on its half,
    from the GPU spectra: L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["tails"] / "K-random".

    Method: the n eigenvalues sum to the trace of K / n, the mean of K(x, x) over the events (ntk_diag), so
    T(k) = trace - sum_{j < k} lambda_j (tail_from_head); the GPU spectra hold the top m eigenvalues only.
    """
    from ntk_gpu import ntk_diag
    from spectrum import tail_from_head

    p, mean, sd = paths(key), *standardization(key)[:2]
    out_dir = p["tails"] / "K-random"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        X, _ = standardized_rows(key, rows, mean, sd, 0.0)
        np.save(out_dir / name, tail_from_head(np.load(p["spectra"] / name), ntk_diag(X, key["depth"]).mean()))
        print(out_dir / name)


def save_tails(key, N, s):
    """The labelled target's tail T(k) = sum_{j >= k} p_j, k = 1, ..., m, on NTK sample s of size N and on its half,
    from the GPU eigenvectors: L<depth>_N<n>_s<s>_onlyTop_gpu.npy in paths(key)["tails"] / <target>.

    Method: p_j = (u_j . (y - y_mean))^2 / n (target_power); the n modes' powers sum to mean((y - y_mean)^2), so
    T(k) = that total - sum_{j < k} p_j (tail_from_head).
    """
    from spectrum import tail_from_head, target_power

    p, (mean, sd, y_mean) = paths(key), standardization(key)
    out_dir = p["tails"] / key["target"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for rows in sample_slices(N, s):
        name = sample_name(key, rows.stop - rows.start, s)
        if (out_dir / name).exists():
            print(out_dir / name, "exists, skipped")
            continue
        _, y = standardized_rows(key, rows, mean, sd, y_mean)  # y is centred already
        np.save(out_dir / name, tail_from_head(target_power(np.load(p["eigvecs"] / name), y), np.mean(y**2)))
        print(out_dir / name)


# KRR draws


def draws(key, p_max, n_draws, mean, sd, y_mean):
    """The draws of the KRR set with p_max, one after the other (a generator): (X_train, y_train, X_test, y_test), each
    draw's p_max training and KRR_N_TEST test rows (draw_slices), standardized and centred."""
    for k in range(n_draws):
        train, test = draw_slices(p_max, k)
        X_train, y_train = standardized_rows(key, train, mean, sd, y_mean)
        X_test, y_test = standardized_rows(key, test, mean, sd, y_mean)
        yield X_train, y_train, X_test, y_test


def read_ahead(items):
    """The items of an iterator, each taken from it while the caller works on the one before (a generator).

    Method: a second thread takes the next item while the caller works on the current one; here it reads and
    standardizes the next draw (numpy, which releases Python's lock) while krr_gpu works on the GPU.
    """
    end = object()  # what next returns once items is used up (no item can be this object)
    # a pool of one worker thread: pool.submit(f, *args) starts f(*args) there and returns a "future", whose
    # .result() waits for f's return value
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(next, items, end)
        while (item := future.result()) is not end:  # item := ...: assigns and tests in one step
            future = pool.submit(next, items, end)  # the next item, taken while the caller works on this one
            yield item


def save_krr_draws(key, p_max, n_draws):
    """The losses of the n_draws KRR draws with p_max training and KRR_N_TEST test events each, on the GPU.

    Output: L<depth>_P<p_max>_NT<n_test>_gpu.npz in paths(key)["krr"], holding P_array (the checkpoints P'),
    L_<target> for each target in KRR_TARGETS (shape (n_draws, len(P_array)): row k is draw k's loss at each P'),
    seconds (each draw's time in krr_gpu), p_max, n_test, n_draws and depth. Skipped if it exists.

    Method: krr_gpu on each draw in turn, while the next draw's events are read and standardized (read_ahead).
    """
    from krr_gpu import krr_gpu  # imported here: cupy

    out = paths(key)["krr"] / f"L{key['depth']}_P{p_max}_NT{KRR_N_TEST}_gpu.npz"
    if out.exists():
        print(out, "exists, skipped")
        return
    assert n_draws > 0, n_draws
    mean, sd, y_mean = standardization(key)
    L = {target: [] for target in KRR_TARGETS}  # each draw's loss (not the Cholesky factor), one list per target
    seconds = []
    for X_train, y_train, X_test, y_test in read_ahead(draws(key, p_max, n_draws, mean, sd, y_mean)):
        t = time.perf_counter()
        res = krr_gpu(X_train, y_train, X_test, y_test, key["depth"], KRR_TARGETS)
        seconds.append(time.perf_counter() - t)
        for target in L:
            L[target].append(res["L_" + target])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, P_array=res["P_array"], seconds=np.array(seconds), p_max=p_max, n_test=KRR_N_TEST, n_draws=n_draws,
             depth=key["depth"], **{"L_" + t: np.array(v) for t, v in L.items()})
    print(out, f"{n_draws} draws, {sum(seconds) / 60:.1f} min in krr_gpu")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS + ("spectrum_full",))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    key_from_args(parser)
    a = parser.parse_args()
    run_all(key_of(a), a.steps, a.workers, tuple(a.part))
