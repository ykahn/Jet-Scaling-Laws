"""The networks' check on a GPU: two networks whose results are known.

    python perimeter_jobs/check_trainer.py     from AmiraliCode/, in the networks' environment, on a GPU; a few minutes

Trains two networks of the production's shape (width, depth, alpha_0 and s of nn_pipeline.py) on made-up events, one
with 10 training events (64-bit products) and one with 1000 (the fast products), each until the stopping rule takes
it, and compares why it was taken and its test error with reference.json's "trainer" entry, which comes from the
same script on an H100. Tolerances: 1e-4 of the test error with 10 events, where two GPUs differ by rounding only;
2% with 1000 events, where the fast products depend on the kind of GPU. Both networks are taken at the rounding
floor of their training loss, where the test error no longer moves; the step at which the floor is seen can differ
by a recorded step between two kinds of GPU, so the step is printed and not compared.
The made-up events are built from a hash in integer arithmetic, with no random number generator, so that they are
the same on every machine up to the rounding of a few floating-point operations.
Stops with FAIL if torch finds no GPU (the two networks take most of an hour on a CPU); `--cpu` as the first
argument runs it there all the same. Further arguments: the sizes to run, 10 and 1000 if absent.
Prints PASS or FAIL as its last line; the exit status is 1 on FAIL.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import nn_gpu  # noqa: E402
import nn_pipeline  # noqa: E402

N0, DEPTH, N_TRAIN, N_TEST, N_VAL = 337, 4, 1000, 2000, 5000


def table(rows, cols, salt):
    """A (rows, cols) table of numbers in [-0.5, 0.5), from a hash of (row, column, salt) in 64-bit integers."""
    i = np.arange(rows, dtype=np.uint64)[:, None]
    j = np.arange(cols, dtype=np.uint64)[None, :]
    h = (i * np.uint64(2654435761) + j * np.uint64(40503) + np.uint64(salt)) & np.uint64(0xFFFFFFFF)
    for shift, mult in ((15, 2246822519), (13, 3266489917), (16, 668265263)):
        h ^= h >> np.uint64(shift)
        h = (h * np.uint64(mult)) & np.uint64(0xFFFFFFFF)
    return h.astype(np.float64) / 2**32 - 0.5


def events(n, salt):
    """n made-up events: feature vectors of norm 1, (n, N0), and labels (n,): a smooth function of the features plus
    noise of the same size, so that the validation loss stops improving early."""
    X = table(n, N0, salt)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = table(1, N0, 7)[0]
    y = 0.05 * np.tanh(4 * X @ w) + 0.05 * table(n, 1, salt + 1)[:, 0]
    return X, y


if __name__ == "__main__":
    print("device:", nn_gpu.DEV, nn_gpu.GPU, "torch", torch.__version__)
    args = sys.argv[1:]
    if nn_gpu.DEV != "cuda" and args[:1] != ["--cpu"]:
        print("torch finds no GPU here (torch.cuda.is_available() is False): the wrong torch build for this driver?\nFAIL")
        sys.exit(1)
    args = [a for a in args if a != "--cpu"]
    tensor = lambda a: torch.tensor(a, dtype=nn_gpu.F64, device=nn_gpu.DEV)
    (X, y), (Xt, yt), (Xv, yv) = events(N_TRAIN, 100), events(N_TEST, 200), events(N_VAL, 300)
    alpha = nn_pipeline.alpha_of(N0, float(y.std()))
    ref = json.load(open(Path(__file__).resolve().parent / "reference.json")).get("trainer", {})
    sizes = [int(P) for P in args] or [10, 1000]
    ok = True
    for P in sizes:
        theta0 = [W.to(nn_gpu.DEV) for W in nn_gpu.init_theta(N0, nn_pipeline.WIDTH, DEPTH, seed=P)]
        r = nn_gpu.train(theta0, tensor(X[:P]), tensor(y[:P]), tensor(Xt), tensor(yt), alpha, nn_pipeline.S,
                         P >= nn_gpu.P_FAST, tensor(Xv), tensor(yv))
        got = dict(stop_step=int(r["stop_step"]), stop_reason=str(r["stop_reason"]), test_error=float(r["test_error"]))
        print(f"P = {P}: {json.dumps(got)}, {1e3 * float(r['sec_per_step']):.2f} ms per step")
        want = ref.get(str(P))
        if want is None:
            print(f"P = {P}: no reference")
            continue
        tol = 1e-4 if P < nn_gpu.P_FAST else 0.02
        same = got["stop_reason"] == want["stop_reason"] and abs(got["test_error"] / want["test_error"] - 1) <= tol
        print(f"P = {P}: reference {json.dumps(want)}: {'equal within' if same else 'NOT equal within'} {tol:g}")
        ok = ok and same
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
