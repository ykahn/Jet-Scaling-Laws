"""Everything for one event type, from its key (keys.py): events, features, targets, NTK spectra, tails, KRR draws.

run_all(key) runs the steps in order; each data step writes files into paths(key) and skips a file that exists (the
plots step rewrites its figures in plots/{pdf,png,tables}/NTK-r-KRR), so a step can be run again, or alone (steps=("spectra",)). The
GPU modules (spectrum.py, krr_gpu.py) and Pythia are imported inside the steps that need them, so that a CPU job never
imports cupy and a GPU job never imports pythia8mc.

Command line (jobs/*.sbatch): python pipeline.py --steps spectra --process Zqq --ecm 91.188 --alpha-s 0.1365
--alpha-s-running --massless --M 3 --features efpV3D20 --depth 4 --normalize none --sb2 0.1 [--gauss m|full]
[--targets thrust C-parameter sphericity K-random] [--workers 64] [--part i n]; the spectra step makes the spectra and
the tails.
--targets names the targets of the run, any of KRR_TARGETS (DEFAULT_TARGETS, all of them, if absent): the
targets step makes the labels of the labelled ones, and the spectra and krr steps the tails and the KRR losses of each,
all of them from one eigensolve per sample and one Cholesky factorization per draw. Each target's files go into its
own folder (keys.paths); a file that exists is never rewritten. The runs from 2026-12-13 on ask for K-random only
(jobs/key.sh).
"""

import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from keys import (DEFAULT_TARGETS, EVENTS_PER_SEED, KRR_DRAWS, KRR_N_TEST, KRR_TARGETS, N_STD, NTK_SAMPLES, NTK_SIZES,
                  STEPS, computed_qvec, draw_slices, key_from_args, key_of, krr_file, layout, old_krr_files, paths,
                  sample_slices, save_atomic, seed_files, seed_number, standardization, standardized_rows, zqq_key)

HIST_SEEDS = 10  # seed files of the Z shower whose final multiplicities a uniform shower draws from (1e6 showers)
MAX_REPLACED = 64  # degenerate training events replaced per KRR draw at most (save_krr_draws); more means something else is wrong
SHOWER_MIN_M = 3  # a shower key's rows are the final states with at least this many partons: a shower without an
# emission is the same back-to-back point for every event, and repeated rows make the kernel matrix singular
TRACE_ROWS = 10_000  # rows per GPU call when the spectra step sums K(x, x) (save_spectra)
STALE_SECONDS = 3600  # a part file (keys.save_atomic) older than this was left by a killed job: deleted
from targets import TARGETS

if not __debug__:  # the numerical guards of the steps are asserts, which python -O would skip
    raise SystemExit("pipeline.py refuses to run under python -O: its checks are asserts")


def run_all(key, steps=STEPS, workers=1, part=(0, 1), targets=DEFAULT_TARGETS):
    """Everything for the event type key: the steps in order, each skipping the files that exist.

    Inputs:
    key: the event type (keys.py).
    steps: which of "events", "features", "targets", "spectra" (spectra and tails), "krr", "cov" (the covariance
        spectra, GaussianAndCov/), "plots" to run, or "clean" (not among STEPS: remove_features). For a Gaussian key,
        whose rows are drawn (keys.py), the first three have nothing to make and do nothing.
    workers: processes for the CPU steps (events, features, targets).
    part: (i, n): the features and targets steps do seed files i, i + n, i + 2n, ... only, and the spectra step the
        sample pairs i, i + n, ... of the list (N, s) over NTK_SIZES then NTK_SAMPLES (a job array's share).
    targets: the targets of the run, of KRR_TARGETS: the targets step makes the labels of the labelled ones (those of
        targets.TARGETS: thrust, C-parameter, sphericity), the spectra and krr steps the tails and the KRR losses of each, and the
        clean step waits for all their files.
    """
    gaussian = key["gauss"] is not None
    if "events" in steps and not gaussian:
        make_events(key, layout()["end"], workers)
    if "features" in steps and not gaussian:
        make_features(key, workers, part)
    if "targets" in steps and labelled_targets(key, targets):
        make_targets(key, labelled_targets(key, targets), workers, part)
    if "spectra" in steps:
        pairs = [(N, s) for N in NTK_SIZES for s in range(NTK_SAMPLES)]
        std = None  # the standardization, read once per job by the first sample pair that has work
        for N, s in pairs[part[0] :: part[1]]:
            std = save_spectra(key, N, s, targets, std) or std
    if "krr" in steps:
        for p_max, n_draws in KRR_DRAWS:
            save_krr_draws(key, p_max, n_draws, targets)
    if "cov" in steps:
        from GaussianAndCov.cov_spectrum import save_cov_spectrum  # the covariance spectra of the NTK samples

        save_cov_spectrum(key)
    if "plots" in steps:
        from plots.ntk_r_krr import save_all  # imported here: matplotlib is needed only for this step

        save_all(key)
    if "clean" in steps:
        remove_features(key, targets)


def labelled_targets(key, targets):
    """The labelled targets among `targets` (those of targets.TARGETS, whose labels are computed from the events), in
    the order given: a tuple. Stops if a target is not one of KRR_TARGETS or is repeated, or if a labelled target is
    asked for a key whose rows carry no labels (a shower key, whose events have no fixed M, or a Gaussian key)."""
    assert targets and all(t in KRR_TARGETS for t in targets) and len(set(targets)) == len(targets), targets
    labelled = tuple(t for t in targets if t in TARGETS)
    assert not labelled or (key["M"] != "shower" and key["gauss"] is None), \
        f"the key's rows carry no labels (a shower or a Gaussian key): no {labelled}, ask for K-random only"
    return labelled


def remove_features(key, targets=DEFAULT_TARGETS):
    """Deletes the key's features folder (paths(key)), the large per-seed files, once every spectrum file and every
    tail and KRR file of the targets exists; the clean step (jobs/clean.sbatch), not among STEPS. Stops, deleting
    nothing, if a file is missing: the features are still needed for a rerun. The targets' labels, which keys with
    other feature sets share, stay."""
    import shutil

    labelled_targets(key, targets)  # checks the targets
    p = paths(key)
    names = [sample_name(key, n, s) for N in NTK_SIZES for s in range(NTK_SAMPLES) for n in (N, N // 2)]
    expected = [p["spectra"] / name for name in names]
    expected += [p["tails"] / t / name for t in targets for name in names]
    expected += [krr_file(key, t, p_max) for t in targets for p_max, _ in KRR_DRAWS]
    missing = [f for f in expected if not f.exists()]
    assert not missing, f"{len(missing)} of the key's spectra, tail or KRR files are missing, e.g. {missing[0]}: nothing deleted"
    if p["features"].exists():
        shutil.rmtree(p["features"])
        print(p["features"], "deleted")


# Events, features, targets: one file per seed


def make_events(key, n_rows, workers=1):
    """Seed files 1, 2, ... of the key's events until they hold n_rows events of M particles: their paths, in order.

    Inputs:
    key: the event type; process, ecm, alpha_s, alpha_s_running and massless set the Pythia run (gen_Zqq.py).
    n_rows: the rows the row table needs (layout()["end"]).
    workers: seed files generated at once, one process each; the last batch may overshoot.

    Method: the gaps a killed job left in the seed numbers are filled first, then new seeds follow the last one.
    """
    if key["process"] != "uniform" and key["M"] != "shower":
        from gen_Zqq import SNAPSHOT_MAX

        assert key["M"] <= SNAPSHOT_MAX, f"M = {key['M']}: the seed files keep snapshots up to {SNAPSHOT_MAX} partons only"
    if key["process"] == "uniform" and key["M"] == "shower":
        hist = multiplicity_histogram(key)  # read once here: it stops early if the Z shower's events are missing
    folder = paths(key)["events"]
    folder.mkdir(parents=True, exist_ok=True)
    remove_stale_parts(folder)
    present = {seed_number(p) for p in folder.glob("*.npz") if seed_number(p) is not None}
    missing = [s for s in range(1, max(present, default=0) + 1) if s not in present]  # the gaps a killed job left
    extra = (hist,) if key["process"] == "uniform" and key["M"] == "shower" else ()
    if missing:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(generate_seed, repeat(key), missing, *map(repeat, extra)))
    files = seed_files(folder, "npz")
    have = events_at_M(files, key["M"])  # counted once; each batch adds its own count
    while have < n_rows:
        batch = range(len(files) + 1, len(files) + 1 + workers)
        with ProcessPoolExecutor(workers) as pool:
            new = list(pool.map(generate_seed, repeat(key), batch, *map(repeat, extra)))
        files += new
        have += events_at_M(new, key["M"])
    return files


def remove_stale_parts(folder):
    """Deletes the part files (keys.save_atomic's temporaries) in folder older than STALE_SECONDS: a job killed while
    writing (a time limit) leaves them. The age guard keeps a live writer's file: another key's job may be writing the
    targets of the same event set at the same time."""
    for f in Path(folder).glob("part*_*"):
        try:  # another task of the same step may rename or delete the file between the listing and here
            if time.time() - f.stat().st_mtime > STALE_SECONDS:
                f.unlink(missing_ok=True)
                print(f, "stale, deleted")
        except FileNotFoundError:
            continue


def events_at_M(files, M):
    """The number of events with an M-particle snapshot in the seed files (the rows they give at M); for M = "shower",
    the events with at least SHOWER_MIN_M partons in the final state."""
    if M == "shower":
        return sum(int((np.load(f)["final_M"] >= SHOWER_MIN_M).sum()) for f in files)
    return sum(len(np.load(f)[f"snap{M - 2}_event"]) for f in files)


def files_for_rows(files, M, n_rows):
    """The shortest prefix of the seed files that holds n_rows rows at M (the files the row table uses); stops if all
    of them hold fewer. Every features or targets task works on this same prefix, so a set with more files than
    the table needs (filled for a larger M, or topped up while a task runs) costs nothing extra and leaves no gap."""
    have = 0
    for i, f in enumerate(files):
        have += events_at_M([f], M)
        if have >= n_rows:
            return files[: i + 1]
    raise AssertionError(f"the seed files hold {have} rows at M = {M}, the row table needs {n_rows}: run the events step first")


def multiplicity_histogram(key):
    """The final multiplicities of the Z shower that the uniform shower key mirrors (zqq_key), counted over its first
    HIST_SEEDS seed files, M >= SHOWER_MIN_M only (the rows a shower key uses): a dict M -> count. Stops if those seed
    files are not there yet."""
    folder = paths(zqq_key(key))["events"]
    files = [folder / f"seed{s}.npz" for s in range(1, HIST_SEEDS + 1)]
    assert all(f.exists() for f in files), f"the uniform shower needs seed1-{HIST_SEEDS} of the Z shower in {folder} first"
    M, counts = np.unique(np.concatenate([np.load(f)["final_M"] for f in files]), return_counts=True)
    return {m: n for m, n in zip(M.tolist(), counts.tolist()) if m >= SHOWER_MIN_M}


def generate_seed(key, seed, hist=None):
    """One seed file of EVENTS_PER_SEED events of the key's process (Pythia's Z -> q qbar or Z -> u ubar, or uniform events at the key's
    M, or the uniform shower with the multiplicities drawn from hist), seed<seed>.npz: its path (skipped if it exists)."""
    path = paths(key)["events"] / f"seed{seed}.npz"
    if path.exists():
        return path
    if key["process"] == "uniform" and key["M"] == "shower":  # the uniform shower (gen_uniform.py), no Pythia
        import gen_uniform

        events, M = gen_uniform.generate_shower(EVENTS_PER_SEED, seed, hist, key["ecm"])
        save_atomic(gen_uniform.save_shower, path, events, M, seed, key["ecm"])
    elif key["process"] == "uniform":  # M massless particles uniform in phase space (gen_uniform.py), no Pythia
        import gen_uniform

        events = gen_uniform.generate(EVENTS_PER_SEED, seed, key["M"], key["ecm"])
        save_atomic(gen_uniform.save, path, events, seed, key["M"], key["ecm"])
    else:
        import gen_Zqq  # imported here: it needs pythia8mc, which only the CPU environment has

        settings = dict(ecm=key["ecm"], alpha_s=key["alpha_s"], alpha_s_order=int(key["alpha_s_running"]),
                        massless=key["massless"], quarks=gen_Zqq.QUARKS[key["process"]])
        finals, snaps, version = gen_Zqq.generate(EVENTS_PER_SEED, seed, **settings)
        save_atomic(gen_Zqq.save, path, finals, snaps, version, seed, **settings)
    print(path)
    return path


def feature_set(name):
    """V and D of the feature set efpV<V>D<D>: the EFPs of multigraphs with at most V vertices and D edges."""
    m = re.fullmatch(r"efpV(\d+)D(\d+)", name)
    assert m, f"feature set {name!r} is not efpV<V>D<D>"
    return int(m[1]), int(m[2])


def qvec_set(name):
    """nq of the feature set Q<nq>, the Q-vectors of nq quantiles (qvectors.py); None for any other feature set."""
    m = re.fullmatch(r"Q(\d+)", name)
    return int(m[1]) if m else None


def make_features(key, workers=1, part=(0, 1)):
    """The features of each seed file's M-particle snapshot, seed<k>.npy in paths(key)["features"], one row per event.

    Inputs:
    workers: seed files done at once, one process each.
    part: (i, n): only the seed files i, i + n, ... (counting from 0), for a job array.

    A Q-vector set computed when read (keys.computed_qvec: Q<nq> with nq > keys.QVEC_STORED_MAX) is not stored: nothing
    to do.
    """
    if computed_qvec(key) is not None:
        print(f"{key['features']}: computed from the events when read (keys.feature_rows), not stored")
        return
    p = paths(key)
    files = files_for_rows(seed_files(p["events"], "npz", allow_gap=True), key["M"], layout()["end"])
    p["features"].mkdir(parents=True, exist_ok=True)
    remove_stale_parts(p["features"])
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(features_of_seed, repeat(key), files[part[0] :: part[1]]))


def features_of_seed(key, event_file):
    """The features of one seed file's M-particle snapshot (EFP_Vvertex_features_generation.efps_chunked), saved. With
    massless quarks the EFPs of graphs that cannot be M-coloured vanish identically and are dropped (drop_noncolourable);
    with masses they are kept. For a shower key, the features of the final states with at least SHOWER_MIN_M partons,
    computed by multiplicity (by_multiplicity) with every graph kept. For a Q-vector feature set (qvec_set), the
    Q-vectors of the snapshot (qvectors.qvectors), a fixed M only."""
    from EFP_Vvertex_features_generation import efps_chunked

    out = paths(key)["features"] / f"{event_file.stem}.npy"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with np.load(event_file) as f:
            if qvec_set(key["features"]) is not None:
                from qvectors import qvectors

                assert key["M"] != "shower", "Q-vectors are made for a fixed M only"
                X = qvectors(f[f"snap{key['M'] - 2}_p"], qvec_set(key["features"]), key["M"])
            elif key["M"] == "shower":
                V, D = feature_set(key["features"])
                rows = f["final_M"] >= SHOWER_MIN_M
                X = by_multiplicity(f["final_p"][rows], f["final_M"][rows], lambda events: efps_chunked(events, V, D))
            else:
                V, D = feature_set(key["features"])
                X = efps_chunked(f[f"snap{key['M'] - 2}_p"], V, D, drop_noncolourable=key["massless"])
        save_atomic(np.save, out, X)
        print(out)


def by_multiplicity(p, M, fn):
    """fn applied to the events of each multiplicity in turn, the rows put back in event order: an array (n, columns).

    Inputs:
    p: the final states (n, M_max, 4), event i's M[i] particles first, then rows of zeros (gen_Zqq.pad).
    M: the multiplicities (n,).
    fn: events (m, M, 4) of one multiplicity -> an array (m, columns), the same columns for every M.
    """
    out = None
    for m in np.unique(M):
        rows = np.flatnonzero(M == m)
        block = fn(p[rows, :m])
        if out is None:
            out = np.empty((len(p), block.shape[1]), block.dtype)
        out[rows] = block
    return out


def make_targets(key, labelled, workers=1, part=(0, 1)):
    """The labels of each labelled target of each seed file's M-particle snapshot, <target>/seed<k>.npy in
    paths(key)["targets"], aligned with the feature rows.

    Inputs:
    labelled: the labelled targets, names in targets.TARGETS (thrust, C-parameter, sphericity).
    workers, part: as make_features.

    Stops for a key whose rows carry no labels (labelled_targets).
    """
    labelled = labelled_targets(key, labelled)
    p = paths(key)
    files = files_for_rows(seed_files(p["events"], "npz", allow_gap=True), key["M"], layout()["end"])[part[0] :: part[1]]
    for t in labelled:
        (p["targets"] / t).mkdir(parents=True, exist_ok=True)
        remove_stale_parts(p["targets"] / t)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(targets_of_seed, repeat(key), repeat(labelled), files))


def targets_of_seed(key, labelled, event_file):
    """The labels of the labelled targets (TARGETS in targets.py) of one seed file's M-particle snapshot, each saved
    in its target's folder; a target whose file exists is skipped, and the snapshot is read only if a file is
    missing."""
    outs = {t: paths(key)["targets"] / t / f"{event_file.stem}.npy" for t in labelled}
    missing = {t: out for t, out in outs.items() if not out.exists()}
    if missing:
        with np.load(event_file) as f:
            events = f[f"snap{key['M'] - 2}_p"]
        for t, out in missing.items():
            out.parent.mkdir(parents=True, exist_ok=True)
            save_atomic(np.save, out, TARGETS[t](events))
            print(out)


# NTK spectra and tails, per sample


def sample_name(key, n, s):
    """The file name of sample s with n events: L<depth>_N<n>_s<s>.npy, in paths(key)["spectra"] and under each target in
    paths(key)["tails"]."""
    return f"L{key['depth']}_N{n}_s{s}.npy"


def tail_folders(key, targets):
    """The tails folder of each target in `targets`, paths(key)["tails"] / <target>: a dict target -> Path."""
    labelled_targets(key, targets)  # checks the targets
    return {t: paths(key)["tails"] / t for t in targets}


def save_if_new(save, path, *args, **kwargs):
    """save_atomic(save, path, *args, **kwargs) unless path exists: a file that exists is kept, never rewritten (it
    may have appeared since the caller looked, from another job). Returns whether the file was written."""
    if path.exists():
        print(path, "exists already: kept, not rewritten")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(save, path, *args, **kwargs)
    return True


def save_spectra(key, N, s, targets=DEFAULT_TARGETS, std=None):
    """The spectrum and the targets' tails of NTK sample s of size N and of its half, one dense eigensolve each.

    Inputs:
    targets: the targets whose tails are made, of KRR_TARGETS.
    std: the key's standardization for the labelled targets among `targets` (standardization(key, labelled): mean, sd,
        y_means), read here if None (a read of the N_STD rows, done once per job: run_all passes the first call's
        along).

    Output: for the sample (n = N) and its half (n = N/2), L<depth>_N<n>_s<s>.npy (sample_name) in
    paths(key)["spectra"], all n eigenvalues of K / n largest first (spectrum.all_eigenvalues), and in each target's
    tails folder (tail_folders) T(1), ..., T(n) (spectrum.tail_sum). A file that exists is kept, never rewritten: a
    matrix (the sample or its half) whose spectrum file and tail files all exist is skipped, and one that lacks some
    is solved again and only the missing files are written. Returns the standardization used, or None when both
    matrices were skipped.

    Method: one reduction per matrix (spectrum.reduce_gpu); the eigenvalues from it (all_eigenvalues); the labelled
    targets' powers from Q^T Y, Y holding one target's labels per column (qt_vector_gpu, then the reflectors are
    freed), and T's eigenvectors (target_powers); K-random's powers are the eigenvalues. Two identities are checked on
    the way: the eigenvalues sum to the mean of K(x, x) (the trace), and |Q^T y| = |y| for each labelled target.
    Stops: if a half's size is itself a sample size (its file name would clash), or if an identity fails.
    """
    import cupy as cp
    from ntk_gpu import EPS, ntk_diag
    from spectrum import all_eigenvalues, qt_vector_gpu, reduce_gpu, target_powers, tail_sum

    assert N // 2 not in NTK_SIZES, "a half's size equals a sample size: the files would clash"
    labelled = labelled_targets(key, targets)
    p, folders = paths(key), tail_folders(key, targets)
    todo = []  # the matrices with a file missing, and the targets whose tails they lack: found before any row is read
    for rows in sample_slices(N, s):
        n = rows.stop - rows.start
        name = sample_name(key, n, s)
        missing = [t for t in targets if not (folders[t] / name).exists()]
        if missing or not (p["spectra"] / name).exists():
            todo.append((rows, n, name, missing))
        else:
            print(p["spectra"] / name, "and its tails exist, skipped")
    if not todo:
        return None
    mean, sd, y_means = std = standardization(key, labelled) if std is None else std
    for rows, n, name, missing in todo:
        need = {t: y_means[t] for t in missing if t in labelled}  # the labelled targets whose tails this matrix lacks
        X, Y = standardized_rows(key, rows, mean, sd, need)  # each target's labels centred already
        start = time.perf_counter()
        # mean K(x, x) = sum of the eigenvalues of K / n, TRACE_ROWS rows at a time (X may be too large for the GPU)
        trace = sum(float(ntk_diag(cp.asarray(X[i : i + TRACE_ROWS]), key["depth"], sb2=key["sb2"]).sum())
                    for i in range(0, n, TRACE_ROWS)) / n
        d, e, K, tau = reduce_gpu(X, key["depth"], key["sb2"])
        del X
        lam = all_eigenvalues(d, e) / n
        assert abs(lam.sum() - trace) <= 10 * n * EPS * trace, "the eigenvalues do not sum to the trace"
        tails = {}
        if need:
            Y = np.column_stack([Y[t] for t in need])  # (n, m): column j holds the labels of the j-th target of need
            QY = qt_vector_gpu(K, tau, Y)  # Q^T Y, (n, m)
            norm_y, norm_qy = np.linalg.norm(Y, axis=0), np.linalg.norm(QY, axis=0)
            assert (np.abs(norm_qy - norm_y) <= 10 * n * EPS * norm_y).all(), "Q^T y changed the norm of a target's y"
            T = tail_sum(target_powers(d, e, QY))  # (n, m): column j is the tail of the j-th target
            for j, t in enumerate(need):
                y2 = Y[:, j] @ Y[:, j] / n  # |y|^2 / n, which the powers of target t sum to
                assert abs(T[0, j] - y2) <= 10 * n * EPS * y2, f"{t}: the powers do not sum to |y|^2 / n"
                tails[t] = T[:, j].copy()
        if "K-random" in missing:
            tails["K-random"] = tail_sum(lam)
        del K, tau
        cp.get_default_memory_pool().free_all_blocks()
        for t, T in tails.items():
            save_if_new(np.save, folders[t] / name, T)
        save_if_new(np.save, p["spectra"] / name, lam)
        print(p["spectra"] / name, f"and the tails of {missing}, {time.perf_counter() - start:.0f} s")
    return std


# KRR draws


def draws(key, p_max, n_draws, mean, sd, y_means):
    """The draws of the KRR set with p_max, one after the other (a generator): (X_train, Y_train, X_test, Y_test), each
    draw's p_max training and KRR_N_TEST test rows (draw_slices), the features standardized and the labels of the
    targets in y_means centred (standardized_rows: Y a dict target -> labels, {} for no labelled target)."""
    for k in range(n_draws):
        train, test = draw_slices(p_max, k)
        X_train, Y_train = standardized_rows(key, train, mean, sd, y_means)
        X_test, Y_test = standardized_rows(key, test, mean, sd, y_means)
        yield X_train, Y_train, X_test, Y_test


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


def save_krr_draws(key, p_max, n_draws, targets=DEFAULT_TARGETS):
    """The losses of the n_draws KRR draws with p_max training and KRR_N_TEST test events each, on the GPU, for each
    target in `targets` (of KRR_TARGETS); all the targets of a draw come from one Cholesky factorization.

    Output: for each target, its file krr_file(key, target, p_max), L<depth>_P<p_max>_NT<n_test>_gpu.npz in the
    target's folder of paths(key)["krr"], holding L_<target> (shape (n_draws, len(P_array)): row k is draw k's loss at
    each P'), P_array (the checkpoints P'), seconds (each draw's time in krr_gpu, redone attempts included, for all
    the targets computed with it), replaced (the training events each draw replaced, shape (n_draws,)), p_max, n_test,
    n_draws, depth, sb2 and normalize. A target whose file exists is not computed again, and its file is never
    rewritten. Stops if such a file holds another number of draws than n_draws or no L_<target>, and if the key has
    a KRR file of the layout before 2026-12-16 (keys.old_krr_files: every target in one file, in the folder of the
    key's old target field; split_krr_layout.py splits those).

    Method: krr_gpu on each draw in turn, while the next draw's events are read and standardized (read_ahead). A
    training event that adds nothing to the events before it within rounding (krr_gpu.DegenerateEvent: the ridgeless
    fit does not exist) is replaced, at the same position and in every target's labels, by an event from the
    standardization block (replacement_row), so that the fit at every checkpoint P' still uses P' events, and the draw
    is redone; each file records how many events each draw replaced ("replaced", shape (n_draws,)). The replacements
    depend on the training events only, not on the targets, so a target computed in a later run gets the same ones.
    """
    from krr_gpu import DegenerateEvent, krr_gpu  # imported here: cupy

    labelled = labelled_targets(key, targets)
    old = old_krr_files(key)
    assert not old, f"{old[0]} and {len(old) - 1} more: KRR files of the layout before 2026-12-16 (split_krr_layout.py)"
    todo = []  # the targets whose file is missing
    for t in targets:
        out = krr_file(key, t, p_max)
        if not out.exists():
            todo.append(t)
            continue
        with np.load(out) as f:  # the file's draw count must be the one KRR_DRAWS asks for, and it must hold its target
            assert [n for n in f.files if n.startswith("L_")] == ["L_" + t], f"{out} holds other losses than L_{t}"
            assert int(f["n_draws"]) == n_draws, f"{out} holds {int(f['n_draws'])} draws; KRR_DRAWS asks for {n_draws}"
        print(out, "exists, skipped")
    if not todo:
        return
    assert n_draws > 0, n_draws
    mean, sd, y_means = standardization(key, tuple(t for t in labelled if t in todo))
    L = {t: [] for t in todo}  # each draw's loss (not the Cholesky factor), one list per target
    seconds, replaced = [], []
    for k, (X_train, Y_train, X_test, Y_test) in enumerate(read_ahead(draws(key, p_max, n_draws, mean, sd, y_means))):
        start = time.perf_counter()
        events = []  # the training positions replaced in this draw, in order
        while True:
            try:
                res = krr_gpu(X_train, Y_train, X_test, Y_test, key["depth"], key["sb2"], tuple(todo))
                break
            except DegenerateEvent as e:
                assert len(events) < MAX_REPLACED, f"draw {k}: {len(events)} events replaced already ({e})"
                row = replacement_row(p_max, k, len(events))
                X_row, Y_row = standardized_rows(key, slice(row, row + 1), mean, sd, y_means)
                X_train[e.event] = X_row[0]
                for t in Y_train:  # the same event's labels, for every labelled target
                    Y_train[t][e.event] = Y_row[t][0]
                events.append(e.event)
                print(f"draw {k}: {e}; replaced by row {row} of the standardization block, draw redone")
        seconds.append(time.perf_counter() - start)
        replaced.append(len(events))
        for t in L:
            L[t].append(res["L_" + t])
    for t in todo:
        save_if_new(np.savez, krr_file(key, t, p_max), **{"L_" + t: np.array(L[t])}, P_array=res["P_array"],
                    seconds=np.array(seconds), replaced=np.array(replaced), p_max=p_max, n_test=KRR_N_TEST,
                    n_draws=n_draws, depth=key["depth"], sb2=key["sb2"], normalize=key["normalize"])
    print(paths(key)["krr"], f"{todo}: {n_draws} draws of p_max = {p_max}, {sum(seconds) / 60:.1f} min in krr_gpu, "
          f"{sum(replaced)} training events replaced in {sum(r > 0 for r in replaced)} draws")


def replacement_row(p_max, k, j):
    """The row of the table that replaces the j-th degenerate training event of draw k of the KRR set with p_max
    (save_krr_draws): a row of the standardization block (the first N_STD rows, used by no spectrum or draw; they only
    set the mean and sd), MAX_REPLACED rows per draw, the sets one after the other in KRR_DRAWS's order, so that no two
    draws of any set share a replacement. The replacement is an event of the same sample at the same position, so
    that the fit at each checkpoint P' still uses P' events."""
    assert 0 <= j < MAX_REPLACED, j
    sets = [p for p, _ in KRR_DRAWS]
    before = sum(n for _, n in KRR_DRAWS[: sets.index(p_max)])  # the draws of the earlier sets
    assert sum(n for _, n in KRR_DRAWS) * MAX_REPLACED <= N_STD, "the standardization block cannot hold every draw's replacements"
    return layout()["std_start"] + (before + k) * MAX_REPLACED + j


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS + ("clean",))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS, choices=KRR_TARGETS)
    key_from_args(parser)
    a = parser.parse_args()
    run_all(key_of(a), a.steps, a.workers, tuple(a.part), tuple(a.targets))
