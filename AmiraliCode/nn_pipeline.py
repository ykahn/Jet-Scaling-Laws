"""The networks of a key (keys.py): the events they see, their training (nn_gpu.py) and their summary.

The key must have sb2 0 and normalize "1" (a network without biases; feature vectors standardized, then scaled to
norm 1, which alpha below assumes), so that the networks' infinite-width kernel is the key's KRR kernel. The targets
are the labelled ones (thrust, C-parameter, sphericity), centred like the KRR's and not scaled.

The events. Network draw d = 0 ... N_DRAWS - 1 uses the rows of the KRR set with P_KRR = 10^5 training events per
draw (keys.KRR_DRAWS, keys.draw_slices):
  training    the first P training rows of KRR draw d: the rows of that draw's KRR fit at P' = P, except where the
              KRR step replaced a training event that adds nothing to those before it by a row of the
              standardization block (pipeline.save_krr_draws; the KRR file's `replaced` counts them per draw): the
              networks keep the row as it is;
  test        KRR draw d's test rows (keys.KRR_N_TEST = 10^4);
  validation  the 10^5 training rows of KRR draw N_DRAWS + d, on which the stopping rule (nn_stop.py) reads its
              loss: a draw no network trains or tests on.
The events step writes them, standardized and normalized as the KRR reads them (keys.standardized_rows), one file per
draw, so that training needs neither the features nor the row table. It reads the key's features and the label
files of the three labelled targets, whichever targets are trained later.

The networks. Network e = 0 ... N_NETS - 1 of draw d has the seed 10 d + e, WIDTH units per hidden layer and the
key's depth. Its model is g = alpha (f - f_0) (nn_gpu.py), with alpha = ALPHA_0 sd(target) / sqrt(2 / n0) (alpha_of):
n0 is the number of features, sqrt(2 / n0) the standard deviation of f at the start on a feature vector of norm 1,
and sd(target) the target's standard deviation over the standardization events. So ALPHA_0 = 1 would mean: f moving
by its own starting size moves g by the target's spread; the larger ALPHA_0, the less the weights move to fit the
target and the nearer the network stays to its linearized model. The learning rate is S P / mu_max (nn_gpu.py's
docstring has the training).

The sizes. The train step trains what it is asked for (--sizes, --draws, --nets). The summary and the plots expect:
at the sizes SIZES_SMALL, N_DRAWS draws of N_NETS networks; at the sizes SIZES_BIG (above 10^4 events, trained without
a linearized model), the draws 0 ... N_DRAWS_BIG - 1 and the networks 0 ... N_NETS_BIG - 1 of each. An events file
holds the first p_max training rows of its draw, 10^4 unless the events step is given --p-max 100000, which the
sizes above 10^4 need; an existing events file is not rewritten, so delete it to change p_max.

The files, under data/NN/<event name>/M<M>/<features>/<network>/ (nn_folder), <network> being e.g.
norm1_sb0_L4_W2048_alpha16_s1.5 (the key's kernel name, its depth, WIDTH, ALPHA_0, S):
  optimizationSchedule.txt                        how the folder's networks are trained and stopped (SCHEDULE_TEXT)
  events/draw<d>.npz                              the events of draw d: X_train (p_max, n0), X_test (10^4, n0), X_val
                                                  (10^5, n0), Y_train, Y_test, Y_val (one column per target, in the
                                                  order of `targets`, the targets' names), y_sd (per target),
                                                  rows_train, rows_test, rows_val (each set's first and last + 1 row
                                                  of the row table)
  <target>/networks/P<P>_draw<d>_net<e>.npz       one network: what nn_gpu.train returns, and seed, draw, net, target
  <target>/summary.npz                            the summary step's file, with P over SIZES, d over the draws
                                                  0 ... N_DRAWS - 1 and e over the networks 0 ... N_NETS - 1:
      P (21,); n_draws, n_networks (21,)          the sizes; the draws and the networks per draw expected at each
      done (21, 10, 10)                           1 where the network's file is there and finished
      stop_step, end_step, test_error, gap_stop, kernel_move_stop (21, 10, 10)   nn_gpu.train's; nan where not done
                                                  (gap_stop also above 10^4 events, where no linearized model runs)
      stop_reason (21, 10, 10)                    nn_stop.stop's reason; "" where not done
      E_avg (21, 10)                              the test MSE of the average of the predictions of the draw's
                                                  networks 0 ... n_networks - 1, each taken at its stop; nan while
                                                  one of them is missing
      E_one (21, 10)                              the mean of those networks' own test MSEs; nan likewise
      E_avg7, E_one7 (21, 10)                     the same two with the networks 0 ... N_NETS_BIG - 1 (7 of them) at
                                                  every size, to compare the sizes above 10^4 with those below

Changing the settings. WIDTH, ALPHA_0 and S are in <network>: after a change the steps start again in a new folder
(the events do not depend on them: copy or link the old events/ folder, since the clean step has removed the
features). The sizes, N_DRAWS and N_NETS are not in <network>: after a change use a new data folder, and mind that
jobs/nn_tasks.py (CUTS), plots/nn.py (P_FEW) and the shapes above assume them, that every size must be a checkpoint
of the KRR set, that the seed 10 d + e needs N_NETS <= 10, and that the validation draw is N_DRAWS + d. SCHEDULE_TEXT
says in words what the train step checks against the constants of nn_gpu and nn_stop.

Command line, the key's flags as pipeline.py's:
  python nn_pipeline.py --steps events <key flags> [--draws 0 1 2] [--p-max 100000]
  python nn_pipeline.py --steps train <key flags> --targets thrust --draws 0 --nets 0-9 --sizes 1 2 3 6 10
  python nn_pipeline.py --steps summary <key flags> [--targets thrust sphericity]
The events and summary steps run on a CPU without torch; nn_gpu (torch) is imported inside the train step.
"""

import os

import numpy as np

import keys
from targets import TARGETS

if not __debug__:  # the guards of the steps are asserts, which python -O would skip
    raise SystemExit("nn_pipeline.py refuses to run under python -O: its checks are asserts")

WIDTH, ALPHA_0, S = 2048, 16.0, 1.5  # units per hidden layer; alpha = ALPHA_0 sd(target) / sqrt(2 / n0); lr = S P / mu_max
SIZES_SMALL = (1, 2, 3, 6, 10, 18, 32, 56, 100, 178, 316, 562, 1000, 1778, 3162, 5623, 10000)
SIZES_BIG = (17783, 31623, 56234, 100000)
SIZES = SIZES_SMALL + SIZES_BIG  # the training sizes P: four per decade
N_DRAWS, N_NETS = 10, 10  # at SIZES_SMALL: the draws, and the networks per draw
N_DRAWS_BIG, N_NETS_BIG = 3, 7  # at SIZES_BIG
P_KRR = 100_000  # the KRR set whose draws the networks use
LABELLED = tuple(sorted(TARGETS))  # the columns of an events file's labels: C-parameter, sphericity, thrust
STEPS = ("events", "train", "summary")

SCHEDULE_TEXT = """optimizer: heavy ball, full batch
momentum: 0.9 for steps 1 to 1000; 0.99 for steps 1001 to 10000; 0.999 from step 10001
learning rate: constant, eta = s P / mu_max; mu_max from the P x P kernel for P <= 10000, by power iteration above
precision: 64-bit for P < 1000; fast products (3xTF32) for P >= 1000
stop: train to step 10000; taken at the noise floor of the training loss, or where the validation loss has not
      improved by 1% over the last half of the steps; cap 1000000 steps
stop reads: 100000 validation events
linearized model: trained next to the network for P <= 10000; not above
"""


def save_events(key, draws=range(N_DRAWS), p_max=10_000):
    """The events step: writes events_file(key, d) for each draw d in `draws` (module docstring), from the key's
    features and targets. A file that exists is not rewritten.

    Inputs:
    draws: the network draws, numbers in 0 ... N_DRAWS - 1.
    p_max: the training events kept per draw, the first p_max of the KRR draw's: 10,000 for the sizes up to 10^4,
        P_KRR for all of them.
    Stops if a draw or p_max is out of range, if a file that exists holds fewer than p_max training events (delete
    it to have it rewritten), if the three sets of a draw share a row or have other sizes than the KRR set's, or if a
    feature vector's norm is not 1.
    """
    check_key(key)
    assert 1 <= p_max <= P_KRR and dict(keys.KRR_DRAWS)[P_KRR] >= 2 * N_DRAWS, p_max
    mean, sd, y_means = keys.standardization(key, LABELLED)
    std = slice(keys.layout()["std_start"], keys.layout()["std_start"] + keys.N_STD)
    y_sd = np.array([keys.read_rows(keys.paths(key)["targets"] / t, std).std() for t in LABELLED])
    print(key["features"], "label means", y_means, "sds", y_sd, flush=True)
    for d in draws:
        assert 0 <= d < N_DRAWS, d
        if events_file(key, d).exists():
            with np.load(events_file(key, d)) as old:
                held = int(old["rows_train"][1] - old["rows_train"][0])
            assert held >= p_max, f"{events_file(key, d)} holds {held} training events, fewer than p_max = {p_max}"
            print(events_file(key, d), "exists", flush=True)
            continue
        train, test = keys.draw_slices(P_KRR, d)
        val, _ = keys.draw_slices(P_KRR, N_DRAWS + d)
        assert (train.stop - train.start, val.stop - val.start, test.stop - test.start) == (P_KRR, P_KRR, keys.KRR_N_TEST)
        train = slice(train.start, train.start + p_max)
        ranges = [(r.start, r.stop) for r in (train, test, val)]  # the three sets share no row
        assert all(a[1] <= b[0] or b[1] <= a[0] for i, a in enumerate(ranges) for b in ranges[i + 1 :]), ranges
        parts = {}
        for name, rows in (("train", train), ("test", test), ("val", val)):
            X, Y = keys.standardized_rows(key, rows, mean, sd, y_means)
            assert np.allclose(np.linalg.norm(X, axis=1), 1, rtol=0, atol=1e-9), "feature vectors of norm 1"
            parts["X_" + name] = X
            parts["Y_" + name] = np.column_stack([Y[t] for t in LABELLED])
            parts["rows_" + name] = np.array([rows.start, rows.stop])
        events_file(key, d).parent.mkdir(parents=True, exist_ok=True)
        keys.save_atomic(np.savez, events_file(key, d), **parts, targets=np.array(LABELLED), y_sd=y_sd)
        print(f"{key['features']} draw {d}: train rows {train}, test {test}, validation {val}; n0 = {X.shape[1]}", flush=True)


def train_networks(key, target, draw, nets, sizes):
    """The train step: trains the networks `nets` of draw `draw` for `target` at each size P of `sizes`, one after
    another, on the draw's events file, each into network_file(key, target, P, draw, net). A finished network is
    skipped; one that was cut resumes from its checkpoint.

    Inputs:
    target: one of LABELLED.
    draw: the network draw.
    nets: the networks, numbers in 0 ... N_NETS - 1.
    sizes: the training sizes P, each at most the events file's training events.
    Stops on a size above the events file's training events, on a network number out of range, if a feature vector's
    norm is not 1, if the folder holds another optimization schedule, or if SCHEDULE_TEXT no longer describes the
    constants of nn_gpu and nn_stop.
    """
    import torch

    import nn_gpu
    import nn_stop

    check_key(key)
    assert ((nn_gpu.BETA_WARM, nn_gpu.SCHEDULE, nn_gpu.P_FAST, nn_gpu.P_KERNEL, nn_stop.T_MIN, nn_stop.T_MAX, nn_stop.EPS)
            == (0.9, ((1000, 0.99), (10_000, 0.999)), 1000, 10**4, 10_000, 10**6, 0.01)), "SCHEDULE_TEXT is out of date"
    write_schedule(key)
    d = np.load(events_file(key, draw))
    o = d["targets"].tolist().index(target)
    tensor = lambda a: torch.tensor(a, dtype=nn_gpu.F64, device=nn_gpu.DEV)
    X_all, Xt, Xv = tensor(d["X_train"]), tensor(d["X_test"]), tensor(d["X_val"])
    y_all, yt, yv = tensor(d["Y_train"][:, o]), tensor(d["Y_test"][:, o]), tensor(d["Y_val"][:, o])
    for A in (X_all, Xt, Xv):
        assert torch.allclose(A.norm(dim=1), torch.ones_like(A[:, 0]), rtol=0, atol=1e-6), "feature vectors of norm 1"
    alpha = alpha_of(X_all.shape[1], float(d["y_sd"][o]))
    print(f"events={events_file(key, draw)} target={target} draw={draw} alpha={alpha:.6g} n0={X_all.shape[1]} "
          f"device={nn_gpu.DEV} validation events={len(Xv)}", flush=True)
    for P in sizes:
        assert P <= len(X_all), f"the events file holds {len(X_all)} training events: no P = {P} (save_events' p_max)"
        for e in nets:
            assert 0 <= e < N_NETS, e
            seed, out = 10 * draw + e, network_file(key, target, P, draw, e)
            if out.exists():
                with np.load(out) as old:
                    if int(old["done"]):
                        print(out, "is done, skipped", flush=True)
                        continue
            out.parent.mkdir(parents=True, exist_ok=True)
            fast = P >= nn_gpu.P_FAST
            print(f"start P={P} draw={draw} net={e} seed={seed} fast={int(fast)}", flush=True)
            theta0 = [W.to(nn_gpu.DEV) for W in nn_gpu.init_theta(X_all.shape[1], WIDTH, key["depth"], seed)]
            r = nn_gpu.train(theta0, X_all[:P], y_all[:P], Xt, yt, alpha, S, fast, Xv, yv, out=out,
                             info=dict(seed=seed, draw=draw, net=e, target=target))
            print(f"done P={P} draw={draw} net={e}: taken at step {r['stop_step']} ({r['stop_reason']}), training "
                  f"ended at {r['end_step']}, test error {r['test_error']:.6g}, {1e3 * r['sec_per_step']:.2f} ms per step",
                  flush=True)


def save_summary(key, targets=LABELLED):
    """The summary step: writes <target>/summary.npz for each target in `targets` that has a networks/ folder,
    rewriting it (the networks may still be training)."""
    for target in targets:
        if not (nn_folder(key) / target / "networks").is_dir():
            continue
        s = summary(key, target)
        keys.save_atomic(np.savez, nn_folder(key) / target / "summary.npz", **s)
        full = (~np.isnan(s["E_avg"])).sum(axis=1)
        print(f"{key['features']} {target}: {s['done'].sum()} networks done; draws complete per size: {full.tolist()}")


def summary(key, target):
    """The dict saved as <target>/summary.npz (module docstring), from the files in the target's networks/ folder.
    Stops on a network file whose P, seed or stopping loss is not what its name and the pipeline say."""
    shape = (len(SIZES), N_DRAWS, N_NETS)
    out = {k: np.full(shape, np.nan) for k in ("stop_step", "end_step", "test_error", "gap_stop", "kernel_move_stop")}
    done, why = np.zeros(shape, dtype=int), np.full(shape, "", dtype="U24")
    E_avg, E_one, E_avg7, E_one7 = (np.full(shape[:2], np.nan) for _ in range(4))
    big = np.array(SIZES) > SIZES_SMALL[-1]
    n_draws, n_networks = np.where(big, N_DRAWS_BIG, N_DRAWS), np.where(big, N_NETS_BIG, N_NETS)
    for a, P in enumerate(SIZES):
        for d in range(N_DRAWS):
            preds = {}
            for e in range(N_NETS):
                f = network_file(key, target, P, d, e)
                if not f.exists():
                    continue
                with np.load(f) as z:
                    if not int(z["done"]):
                        continue
                    assert (int(z["P"]), int(z["seed"]), str(z["stop_on"])) == (P, 10 * d + e, "validation"), f
                    done[a, d, e], why[a, d, e] = 1, str(z["stop_reason"])
                    for k in out:
                        out[k][a, d, e] = float(z[k])
                    preds[e] = z["pred_test"]
                    y = z["y_test"]
            for n, avg, one in ((n_networks[a], E_avg, E_one), (N_NETS_BIG, E_avg7, E_one7)):
                if all(e in preds for e in range(n)):
                    avg[a, d] = ((np.mean([preds[e] for e in range(n)], axis=0) - y) ** 2).mean()
                    one[a, d] = out["test_error"][a, d, :n].mean()
    return dict(P=np.array(SIZES), n_draws=n_draws, n_networks=n_networks, done=done, stop_reason=why, E_avg=E_avg,
                E_one=E_one, E_avg7=E_avg7, E_one7=E_one7, **out)


def write_schedule(key):
    """Writes the <network> folder's optimizationSchedule.txt if it is not there (whole or not at all: many trainers
    start at once); stops if the folder holds another schedule."""
    f = nn_folder(key) / "optimizationSchedule.txt"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_name(f"part{os.uname().nodename}-{os.getpid()}_{f.name}")
        part.write_text(SCHEDULE_TEXT)
        os.replace(part, f)
    assert f.read_text() == SCHEDULE_TEXT, f"{f} holds another schedule"


def alpha_of(n0, y_sd):
    """The model's scale alpha = ALPHA_0 sd(target) / sqrt(2 / n0), for feature vectors of norm 1 (module docstring).
    n0: the number of features; y_sd: the target's standard deviation."""
    return ALPHA_0 * (n0 / 2) ** 0.5 * y_sd


def check_key(key):
    """Stops unless the key is one the networks are defined for: feature vectors of norm 1, no biases, real events."""
    assert key["normalize"] == "1", "alpha assumes feature vectors of norm 1: --normalize 1"
    assert key["sb2"] == 0, "the network has no biases: --sb2 0"
    assert key["gauss"] is None, "a Gaussian key's rows carry no labels"


def network_file(key, target, P, draw, net):
    """The file of network `net` of draw `draw` trained on P events for `target`: a Path."""
    return nn_folder(key) / target / "networks" / f"P{P}_draw{draw}_net{net}.npz"


def events_file(key, draw):
    """The file of the events of network draw `draw` (save_events): a Path."""
    return nn_folder(key) / "events" / f"draw{draw}.npz"


def nn_folder(key):
    """The folder of the key's networks, data/NN/<events>/M<M>/<features>/<network>: a Path."""
    return keys.DATA / "NN" / keys.event_name(key) / f"M{key['M']}" / key["features"] / network_name(key)


def network_name(key):
    """The <network> part of the path: the key's kernel name, its depth, and the networks' width, alpha_0 and s,
    e.g. norm1_sb0_L4_W2048_alpha16_s1.5."""
    return f"{keys.kernel_name(key)}_L{key['depth']}_W{WIDTH}_alpha{ALPHA_0:g}_s{S:g}"


def parse_nets(text):
    """"0-9" -> range(0, 10); "3" -> range(3, 4)."""
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", required=True, choices=STEPS)
    parser.add_argument("--targets", nargs="+", default=LABELLED, choices=LABELLED)
    parser.add_argument("--draws", nargs="+", type=int, default=list(range(N_DRAWS)))
    parser.add_argument("--nets", type=parse_nets, default=range(N_NETS), metavar="0-9")
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES_SMALL)
    parser.add_argument("--p-max", type=int, default=10_000)
    keys.key_from_args(parser)
    a = parser.parse_args()
    key = keys.key_of(a)
    if "events" in a.steps:
        save_events(key, a.draws, a.p_max)
    if "train" in a.steps:
        for target in a.targets:
            for draw in a.draws:
                train_networks(key, target, draw, a.nets, a.sizes)
    if "summary" in a.steps:
        save_summary(key, a.targets)
