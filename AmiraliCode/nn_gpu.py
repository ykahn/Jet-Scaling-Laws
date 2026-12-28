"""One network trained on P events until the stopping rule takes it (torch, on a GPU when there is one).

The network. f(theta, x), x a feature vector of n0 numbers, is a ReLU network with `depth` hidden layers of `width`
units and no biases: h_0 = x, h_l = relu(sqrt(2 / n_{l-1}) h_{l-1} W_l), f = sqrt(2 / width) h_depth v, every weight
drawn from N(0, 1) (init_theta). At infinite width its kernel is ntk_gpu's with sb2 = 0.

The model. g(x) = alpha (f(theta, x) - f(theta_0, x)), theta_0 the weights at the start, so g = 0 at the start. The
scale alpha is the caller's (nn_pipeline.alpha_of). The larger alpha, the less the weights have to move for g to fit
the labels, and the nearer g stays to its linearized model (below).

The training. Loss sum_i (g(x_i) - y_i)^2 / (2 P) over the P training events, all of them in every step (full batch).
Heavy ball (gradient descent with momentum): b <- beta b + grad, theta <- theta - lr b, with momentum beta = 0.9 for
steps 1 to 1000, 0.99 up to step 10^4, 0.999 after (momentum_at). The learning rate is constant, lr = s P / mu_max,
with mu_max the top eigenvalue of g's own kernel at the start on the training events (mu_max / P is the largest
curvature of the loss at the start, so s is the step in units of its inverse; s is the caller's). mu_max comes from
the P x P kernel up to P_KERNEL = 10^4 events, and from a power iteration without the matrix above (mu_max).

Precision. 64-bit below P_FAST = 1000 training events: there the training loss falls to its rounding floor within
the run (nn_stop's noise floor), and 64-bit puts that floor lowest. From P_FAST on the network's matrix products,
forward and backward, are done in 32-bit (f_fast), each as three products in TF32, the mode in which the GPU's
products are fastest, which keeps only the top 10 mantissa bits of each factor: with each factor split into those
bits and the rest, the three products add up to the product at 32-bit accuracy (mm3_parts). The weights, the
optimizer and the losses stay 64-bit.

The linearized model. Up to P_KERNEL training events the network's linearized model, g to first order in
theta - theta_0, is trained next to it by the same optimizer (Linearized). Above, it is not run.

Recorded steps: round(2^(j/8)), and 5000, 10^4 and 10^6 (recorded_steps). At a recorded step the network's test
predictions, its errors and the other curves below are computed.

The stop: nn_stop.py, whose words are used here: the network is "taken" at a recorded step (its predictions there
are its result), and training "ends" at a step that can be later. The rule is applied to the curves so far at every
recorded step t >= 10^4. The stopping loss V is the loss on the validation events (the test error, when no validation
events are given), computed from step 5000 on: the step that V at 10^4 is compared with.

What train returns and saves, for one network:
  stop_step            the step at which the network is taken ("its stop", in the names below and in the plots)
  stop_reason          why: nn_stop.stop's reason
  end_step             the step at which training ended: the recorded step at which the rule, asked at every recorded
                       step, first named a step to take. That is stop_step itself; or 10^4, for a noise floor before
                       10^4; or the recorded step after stop_step, for a noise floor whose window of 100 steps was
                       not complete yet at stop_step
  pred_test (N,)       g on the test events at stop_step;  y_test (N,);  test_error = their mean squared difference
  gap_stop, kernel_move_stop         the two below at stop_step
  loss (end_step + 1,) the training MSE after t steps, t = 0 ... end_step, in the target's units squared (twice
                       the loss that is minimized); "the training loss" of nn_stop.py
  steps (n,)           the recorded steps up to end_step
  test_net, test_lin   the test MSE of the network and of its linearized model, at the recorded steps
  V                    the stopping loss at the recorded steps (nan before step 5000)
  gap                  mean over the test events of (g - g_lin)^2, divided by test_net
  kernel_move          ||Theta_t - Theta_0||_F / ||Theta_0||_F, Theta the kernel of g on the first 1000 test events
  alpha, lr, P         the model's scale, the learning rate, the number of training events
  mu                   mu_max
  fast                 1 with the fast products, 0 in 64-bit
  stop_on              "validation" or "test": the events V is computed on
  schedule             SCHEDULE, the momentum's steps
  sec_per_step         seconds per step, over the steps since the start or the last resume
  done                 1 when training has ended, 0 in the file of a network still training: that file has no
                       stop_step, pred_test, test_error, gap_stop, kernel_move_stop yet, its stop_reason is "" and
                       its end_step the last recorded step
test_lin, gap and gap_stop are nan above P_KERNEL training events. The caller's `info` entries are saved with these.
While it trains, a checkpoint <file>.ckpt is written every CKPT_EVERY seconds; the same call resumes from it. The
checkpoint holds the linearized model's state in the eigenbasis of its kernel, which the resumed call computes again,
so a network with a linearized model resumes only on the kind of GPU that wrote its checkpoint (GPU), where the
eigenvectors come out the same; on another kind the call stops, and the network starts again once its checkpoint is
deleted.

Selftest, on any device: python nn_gpu.py selftest
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nn_stop import T_MAX, T_MIN, stop

DEV = "cuda" if torch.cuda.is_available() else "cpu"
GPU = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"  # the kind of GPU, recorded in a checkpoint
F32, F64 = torch.float32, torch.float64
BETA_WARM, SCHEDULE = 0.9, ((1000, 0.99), (10_000, 0.999))  # momentum: BETA_WARM, then each entry's from the step after its own
N_PROBE = 1000  # test events on which the kernel's movement is measured
P_FAST = 1000  # fast products from this many training events on; 64-bit below
P_KERNEL = 10**4  # above this many training events the P x P kernel is not built: mu_max by power iteration, no linearized model
GRAD_CHUNK = 10**5  # training events per gradient pass; all of them at once up to this many
V_FROM = T_MIN // 2  # the stopping loss is computed from this step on
FORWARD_CHUNK = 20_000  # events per forward pass on the test and validation events
KERNEL_CHUNK, KERNEL_ROWS, TOL, MAX_IT = 4096, 20_000, 1e-6, 60  # the power iteration (kernel_times, layer_signals, top_eigenvalue)
TF32_MASK = -8192  # as int32: the sign, the exponent and the 10 mantissa bits that TF32 keeps
CKPT_EVERY = 180  # seconds between checkpoints


# The training

def train(theta0, X, y, Xt, yt, alpha, s, fast, Xv=None, yv=None, out=None, info=None, interrupt_at=None):
    """Trains one network until the stopping rule takes it (module docstring).

    Inputs (tensors in 64-bit on DEV; feature vectors of norm 1):
    theta0: the weights at the start (init_theta).
    X (P, n0), y (P,): the training events and their labels.
    Xt (N, n0), yt (N,): the test events and their labels.
    Xv (M, n0), yv (M,): the validation events and their labels, on which V is computed; None: V is the test error.
    alpha: the model's scale.
    s: the learning rate is s P / mu_max.
    fast: True for the fast products, False for 64-bit.
    out: the file to save in (its checkpoint is written next to it); None: nothing is saved and nothing resumed.
    info: more entries for the saved file, a dict; None for none.
    interrupt_at: for the selftest: the call returns None after that step.

    Output: the dict of the module docstring's list, which is also what the file holds.
    Stops if the checkpoint is of a run with another alpha, s, fast, P or V, or holds a linearized model and comes
    from another kind of GPU; and if the power iteration does not settle (top_eigenvalue).
    """
    net = f_fast if fast else f
    P, Xp = len(y), Xt[:N_PROBE]
    Kp = alpha**2 * ntk(theta0, Xp, Xp)
    ckpt = Path(str(out) + ".ckpt") if out else None
    # weights_only=False: the checkpoint holds a dict of lists, written by this function below
    c = torch.load(ckpt, map_location=DEV, weights_only=False) if ckpt and ckpt.exists() else None
    if P <= P_KERNEL:
        K, Kx = (alpha**2 * ntk(theta0, a, X) for a in (X, Xt))
        mu = torch.linalg.eigvalsh(K)[-1].item()
        lin = Linearized(K, Kx, y, s)
        del K, Kx
    else:
        # measured once per network: a resumed run takes it from its checkpoint
        mu, lin = c["mu"] if c and "mu" in c else alpha**2 * mu_max(theta0, X), None
    lr = s * P / mu

    def f_of(theta, rows):
        """the network on the events `rows`, FORWARD_CHUNK at a time"""
        return torch.cat([net(theta, rows[i : i + FORWARD_CHUNK]) for i in range(0, len(rows), FORWARD_CHUNK)])

    def f_train(theta):
        """the network on the training events: all at once up to GRAD_CHUNK, as the gradient passes them"""
        return net(theta, X) if P <= GRAD_CHUNK else f_of(theta, X)

    def g_of(theta, rows, f0):
        """g = alpha (f(theta) - f_0) on the events `rows`"""
        return alpha * (f_of(theta, rows) - f0)

    with torch.no_grad():
        f0, f0t, f0v = f_train(theta0), f_of(theta0, Xt), None if Xv is None else f_of(theta0, Xv)
    delta, b = [torch.zeros_like(W) for W in theta0], [torch.zeros_like(W) for W in theta0]
    loss, t0 = torch.zeros(T_MAX + 1, dtype=F64, device=DEV), 0
    rec = {k: [] for k in ("steps", "pred_test", "test_net", "test_lin", "V", "gap", "kernel_move")}
    if c:
        assert c["stop_on"] == ("test" if Xv is None else "validation"), "the checkpoint is of a run with another V"
        for k, v in (("alpha", alpha), ("s", s), ("fast", int(fast)), ("P", P)):
            assert c.get(k, v) == v, f"the checkpoint is of a run with another {k}"
        delta, b, loss, rec, t0 = c["delta"], c["b"], c["loss"], c["rec"], c["t"]
        if lin:
            assert c.get("gpu", GPU) == GPU, f"the checkpoint's linearized model is in the eigenbasis of another kind of GPU ({c['gpu']})"
            lin.w, lin.v = c["lin_w"], c["lin_v"]
        print("resumed at step", t0, flush=True)

    def result(t, taken, sec):
        """what is saved: the curves up to step t, and the network taken at recorded index `taken` (None: not yet)"""
        i, why = taken if taken else (None, "")
        arrays = {k: np.array(v) for k, v in rec.items() if k != "pred_test"}
        at_stop = {} if i is None else dict(
            stop_step=rec["steps"][i], pred_test=rec["pred_test"][i], test_error=rec["test_net"][i],
            gap_stop=rec["gap"][i], kernel_move_stop=rec["kernel_move"][i])
        return dict(loss=loss[: t + 1].cpu().numpy(), y_test=yt.cpu().numpy(), alpha=alpha, mu=mu, lr=lr, P=P,
                    fast=int(fast), sec_per_step=sec, done=int(i is not None), stop_reason=why, end_step=t,
                    stop_on="test" if Xv is None else "validation", schedule=np.array(SCHEDULE),
                    **arrays, **at_stop, **(info or {}))

    def save(res):
        """writes the dict res into the file `out`"""
        tmp = Path(str(out) + ".tmp")  # written whole, then renamed: a job killed while writing leaves no cut file
        with open(tmp, "wb") as fh:
            np.savez(fh, **res)
        tmp.replace(out)

    def record(t):
        """the network after step t: its test predictions, errors, gap, kernel movement and V; and loss[t]"""
        theta = [W + D for W, D in zip(theta0, delta)]
        with torch.no_grad():
            pt = g_of(theta, Xt, f0t)
            loss[t] = ((alpha * (f_train(theta) - f0) - y) ** 2).mean()  # the training MSE after step t
            test_net, pl = ((pt - yt) ** 2).mean().item(), lin.test() if lin else torch.full_like(pt, float("nan"))
            if t < V_FROM:
                V = float("nan")
            else:
                V = test_net if Xv is None else ((g_of(theta, Xv, f0v) - yv) ** 2).mean().item()
        vals = dict(steps=t, pred_test=pt.cpu().numpy(), test_net=test_net, test_lin=((pl - yt) ** 2).mean().item(), V=V,
                    gap=((pt - pl) ** 2).mean().item() / test_net,
                    kernel_move=(torch.linalg.norm(alpha**2 * ntk(theta, Xp, Xp) - Kp) / torch.linalg.norm(Kp)).item())
        for k, v in vals.items():
            rec[k].append(v)
        print(" ".join(f"{k}={v:.4g}" for k, v in vals.items() if k != "pred_test"), f"train={loss[t].item():.4g}",
              flush=True)

    marks, start, last_ckpt, taken = set(recorded_steps().tolist()), time.perf_counter(), time.perf_counter(), None
    for t in range(t0 + 1, T_MAX + 1):
        theta = [(W + D).requires_grad_(True) for W, D in zip(theta0, delta)]
        loss[t - 1], grad = loss_and_grad(net, theta, X, y, f0, alpha, GRAD_CHUNK)  # the MSE after t - 1 steps
        for D, B, G in zip(delta, b, grad):
            B.mul_(momentum_at(t)).add_(G)
            D.sub_(B, alpha=lr)
        if lin:
            lin.step(t)
        if t in marks:
            record(t)
            if t >= T_MIN:  # the rule, on the curves so far
                i, why, end = stop(np.array(rec["steps"]), np.array(rec["V"]), loss[: t + 1].cpu().numpy())
                if i is not None:
                    # a floor is seen once its window of 100 steps is complete, so the recorded step at which the
                    # network is taken can lie before t (then stop_step < end_step in the file)
                    assert end <= t, (end, t)
                    taken = (i, why)
                    break
            if out:
                save(result(t, None, (time.perf_counter() - start) / (t - t0)))
        if ckpt and time.perf_counter() - last_ckpt > CKPT_EVERY:
            torch.save(dict(delta=delta, b=b, loss=loss, rec=rec, t=t, mu=mu, lin_w=lin.w if lin else None,
                            lin_v=lin.v if lin else None, stop_on="test" if Xv is None else "validation",
                            alpha=alpha, s=s, fast=int(fast), P=P, gpu=GPU), str(ckpt) + ".tmp")
            Path(str(ckpt) + ".tmp").replace(ckpt)
            last_ckpt = time.perf_counter()
        if t == interrupt_at:
            return None
    res = result(t, taken, (time.perf_counter() - start) / max(t - t0, 1))
    if out:
        save(res)
        if ckpt.exists():
            ckpt.unlink()
    return res


def loss_and_grad(f, theta, X, y, f0, alpha, chunk):
    """The training MSE at theta, and the gradient in theta of the loss sum_i (g(x_i) - y_i)^2 / (2 P).

    Inputs:
    f: the network function, f or f_fast; theta: the weights, with requires_grad.
    X: (P, n0), y: (P,), f0: (P,), f(theta_0) on X; alpha: the model's scale.
    chunk: the events are passed `chunk` at a time and their gradients summed (one pass when P <= chunk).
    Output: (the MSE, a 0-dimensional tensor; the gradient, a list like theta).
    """
    P = len(y)
    if P <= chunk:
        res = alpha * (f(theta, X) - f0) - y
        return (res.detach() ** 2).mean(), torch.autograd.grad((res**2).sum() / (2 * P), theta)
    sq, G = 0.0, None
    for i in range(0, P, chunk):
        res = alpha * (f(theta, X[i : i + chunk]) - f0[i : i + chunk]) - y[i : i + chunk]
        sq = sq + (res.detach() ** 2).sum()
        g = torch.autograd.grad((res**2).sum() / (2 * P), theta)
        G = list(g) if G is None else [a.add_(b) for a, b in zip(G, g)]
    return sq / P, G


class Linearized:
    """g's linearized model, g_lin(x) = (theta - theta_0) . J_0(x), with J_0(x) the gradient of g in the weights at
    theta_0, trained by the same heavy ball on the same loss. Its weights stay in the span of the training events'
    gradients, theta - theta_0 = sum_i a_i J_0(x_i), so g_lin on the training events is K a, and a obeys the same
    heavy ball with the gradient (K a - y) / P. It is run on a, in the eigenbasis of K (mode by mode), one step at a
    time next to the network's.

    Inputs:
    K (P, P): g's kernel at the start on the training events. Kx (N, P): the same, test events x training events.
    y (P,): the labels.
    s: as train's. On a, with the gradient K a - y, the step is s / (K's top eigenvalue): the network's
        lr = s P / mu_max times the loss's 1 / P.
    State: w, v (P,), the modes' coefficients and their heavy-ball sums after the steps taken so far.
    """

    def __init__(self, K, Kx, y, s):
        # lam: K's eigenvalues; B: from the modes' coefficients to g_lin on the test events; c: the labels in the
        # modes; lr: the step
        self.lam, U = torch.linalg.eigh(K)
        self.B, self.c, self.lr = Kx @ U, U.T @ y, s / self.lam[-1]
        self.w, self.v = torch.zeros_like(self.c), torch.zeros_like(self.c)

    def step(self, t):
        """takes step t"""
        self.v = momentum_at(t) * self.v + (self.lam * self.w - self.c)
        self.w = self.w - self.lr * self.v

    def test(self):
        """g_lin on the test events, (N,)"""
        return self.B @ self.w


def momentum_at(t):
    """The momentum of step t: BETA_WARM up to SCHEDULE's first step, then the last entry whose step is below t."""
    beta = BETA_WARM
    for after, b in SCHEDULE:
        if t > after:
            beta = b
    return beta


def recorded_steps(t_max=T_MAX):
    """The steps at which a network is recorded: round(2^(j/8)) up to t_max, and V_FROM, T_MIN and t_max."""
    j = np.arange(int(8 * np.log2(t_max)) + 1)
    return np.unique(np.concatenate([np.round(2 ** (j / 8)).astype(int), [V_FROM, T_MIN, t_max]]))


# The kernel's top eigenvalue on many events, without the matrix

def mu_max(theta, X):
    """The top eigenvalue of f's kernel at theta on the events X (P, n0), without the P x P matrix (g's is alpha^2
    times it)."""
    hs, ds = layer_signals(theta, X)
    return top_eigenvalue(hs, ds)[0]


def top_eigenvalue(hs, ds, n=None):
    """The top eigenvalue of f's kernel on the first n events (all of them for None), by power iteration from the
    constant vector, stopped when the Rayleigh quotient v^T K v changes by less than TOL (relative).
    hs, ds: layer_signals'.
    Output: (the eigenvalue, the iterations used). Stops if MAX_IT iterations do not settle it."""
    n = len(hs[0]) if n is None else n
    v, last = torch.full((n,), n**-0.5, dtype=F32, device=hs[0].device), 0.0
    for it in range(1, MAX_IT + 1):
        w = kernel_times(hs, ds, v)
        lam = (v.double() @ w.double()).item()
        v = w / w.norm()
        if abs(lam - last) <= TOL * lam:
            return lam, it
        last = lam
    raise RuntimeError(f"the power iteration did not settle in {MAX_IT} iterations")


def kernel_times(hs, ds, v):
    """K v for f's kernel (ntk) on the first n = len(v) events, KERNEL_CHUNK rows of K at a time, so that the largest
    array is KERNEL_CHUNK x n. hs, ds: layer_signals'; v: (n,), 32-bit. Output: (n,), 32-bit."""
    n = len(v)
    hL = hs[-1][:n]
    out = (2 / hL.shape[1]) * (hL @ (hL.T @ v))
    for h, d in zip(hs, ds):
        for i in range(0, n, KERNEL_CHUNK):
            j = min(i + KERNEL_CHUNK, n)
            G = h[i:j] @ h[:n].T
            G.mul_(d[i:j] @ d[:n].T)
            out[i:j] += (2 / h.shape[1]) * (G @ v)
    return out


def layer_signals(theta, X):
    """The signals (signals) of all the events X, in 32-bit, for kernel_times. X: (P, n0), in 64-bit; signals is
    called KERNEL_ROWS events at a time, in 64-bit, and each part goes to 32-bit before the next is made.
    Output: hs, ds as signals', each over the P events."""
    parts = []
    for i in range(0, len(X), KERNEL_ROWS):
        hs, ds = signals(theta, X[i : i + KERNEL_ROWS])
        parts.append(([h.to(F32) for h in hs], [d.to(F32) for d in ds]))
    return ([torch.cat([p[0][l] for p in parts]) for l in range(len(parts[0][0]))],
            [torch.cat([p[1][l] for p in parts]) for l in range(len(parts[0][1]))])


# The network's own kernel

def ntk(theta, x1, x2):
    """The kernel of f at theta, sum over the weights w of (d f(x1) / d w)(d f(x2) / d w):
        K = (2 / width) h_depth h_depth^T + sum_l (2 / n_{l-1}) (h_{l-1} h_{l-1}^T) o (d_l d_l^T),
    o the entrywise product, h and d from signals (d f / d W_l[i, j] = sqrt(2 / n_{l-1}) h_{l-1}[i] d_l[j]).
    x1: (N1, n0); x2: (N2, n0). Output: (N1, N2). The kernel of g is alpha^2 times this."""
    (h1, d1), (h2, d2) = signals(theta, x1), signals(theta, x2)
    K = 2 / h1[-1].shape[1] * h1[-1] @ h2[-1].T  # the readout v
    for a1, a2, b1, b2 in zip(h1, h2, d1, d2):  # the layers W_l
        K += 2 / a1.shape[1] * (a1 @ a2.T) * (b1 @ b2.T)
    return K


def signals(theta, x):
    """What f's kernel is made of, per event: the inputs of each layer and the derivatives of f in each layer's
    pre-activations z_l = sqrt(2 / n_{l-1}) h_{l-1} W_l.

    Inputs: theta: the weights; x: (N, n0).
    Output: hs = [h_0 (N, n0), h_1 ... h_depth (N, width)]; ds = [d f / d z_l (N, width)], l = 1 ... depth.
    """
    *Ws, v = theta
    hs, zs, h = [], [], x
    for W in Ws:
        hs.append(h)
        # the first z is made a leaf, so that the graph has the later ones (x and the weights carry no gradient here)
        z = dense(h, W).requires_grad_(True) if not hs[1:] else dense(h, W)
        zs.append(z)
        h = torch.relu(z)
    hs.append(h)
    deltas = torch.autograd.grad(dense(h, v).sum(), zs)  # the events are independent: the sum's gradient is per event
    return [h.detach() for h in hs], [d.detach() for d in deltas]


# The fast products: a product at 32-bit accuracy from three TF32 products

def f_fast(theta, x):
    """f with the fast products: computed in 32-bit. theta, x: as f's, in 64-bit. Output: (N,), as 64-bit numbers."""
    *Ws, v = [W.to(F32) if W.dtype != F32 else W for W in theta]
    h = x.to(F32)
    for W in Ws:
        h = torch.relu((2 / h.shape[1]) ** 0.5 * MM3.apply(h, W))
    return ((2 / h.shape[1]) ** 0.5 * MM3.apply(h, v[:, None])[:, 0]).to(F64)


class MM3(torch.autograd.Function):
    """a @ b by mm3_parts, and its gradients (g b^T and a^T g) by mm3_parts too."""

    @staticmethod
    def forward(ctx, a, b):
        parts = (*split(a), *split(b))
        ctx.save_for_backward(*parts)
        return mm3_parts(*parts)

    @staticmethod
    def backward(ctx, g):
        ah, al, bh, bl = ctx.saved_tensors
        gh, gl = split(g)
        ga = mm3_parts(gh, gl, bh.T, bl.T) if ctx.needs_input_grad[0] else None
        gb = mm3_parts(ah.T, al.T, gh, gl) if ctx.needs_input_grad[1] else None
        return ga, gb


def mm3_parts(ah, al, bh, bl):
    """ah bh + ah bl + al bh, three TF32 products: (ah + al)(bh + bl) without al bl. With ah, bh the top mantissa bits
    of a and b, which TF32 keeps, and al, bl the rest (split), each below 2^-10 of its number: ah bh loses nothing to
    TF32's rounding of the factors, the cross terms keep the top bits of al and bl, and the al bl left out is below
    2^-20 of |a| |b|, entry by entry."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        return (al @ bh).addmm_(ah, bl).addmm_(ah, bh)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def split(a):
    """a (32-bit) -> hi, lo with a = hi + lo: hi holds a's top 10 mantissa bits, which a TF32 product keeps exactly."""
    hi = (a.contiguous().view(torch.int32) & TF32_MASK).view(F32)
    return hi, a - hi


# The network

def f(theta, x):
    """The network's output (module docstring). theta: init_theta's list; x: (N, n0). Output: (N,)."""
    *Ws, v = theta
    h = x
    for W in Ws:
        h = torch.relu(dense(h, W))
    return dense(h, v)


def dense(h, W):
    """sqrt(2 / n) h W. h: (N, n); W: (n, m) or (n,). Output: (N, m) or (N,)."""
    return (2 / h.shape[1]) ** 0.5 * h @ W


def init_theta(n0, width, depth, seed):
    """The weights at the start: [W_1 (n0, width), W_2 ... W_depth (width, width), v (width,)], every entry N(0, 1),
    in 64-bit on the CPU. seed: the network's seed."""
    gen = torch.Generator().manual_seed(seed)
    shapes = [(n0, width)] + [(width, width)] * (depth - 1) + [(width,)]
    return [torch.randn(shape, generator=gen, dtype=F64) for shape in shapes]


# The selftest

def selftest():
    """A network of width 32 with 3 hidden layers, on any device.
    The pieces: ntk is the product of the Jacobians; f_fast and its gradient are f's to 1e-4; the momentum's steps.
    Runs with a large alpha (1e4): each ends where nn_stop.stop says on its own saved curves (at a noise floor with 12
    training events, on V with 3000), sits on its linearized model, and its saved predictions give its saved test
    error; V is computed on the validation events when there are some.
    Around them: a rerun resumes from a checkpoint to the same numbers; the gradient summed over chunks trains to the
    same curves; above P_KERNEL events mu_max comes from the power iteration and equals the full kernel's top
    eigenvalue, and no linearized model is run."""
    global N_PROBE, CKPT_EVERY, FORWARD_CHUNK, P_KERNEL, GRAD_CHUNK, KERNEL_CHUNK, KERNEL_ROWS, mu_max
    import tempfile

    was = N_PROBE, CKPT_EVERY, FORWARD_CHUNK, P_KERNEL, GRAD_CHUNK, KERNEL_CHUNK, KERNEL_ROWS
    assert {V_FROM, T_MIN, T_MAX} <= set(recorded_steps().tolist()) and len(recorded_steps()) == len(set(recorded_steps()))
    assert [momentum_at(t) for t in (1, 1000, 1001, 10**4, 10**4 + 1, 10**6)] == [0.9, 0.9, 0.99, 0.99, 0.999, 0.999]
    torch.manual_seed(0)
    d, P, N, M = 7, 12, 20, 50
    unit = lambda a: a / a.norm(dim=1, keepdim=True)
    X, Xt, Xv = (unit(torch.randn(n, d, dtype=F64, device=DEV)) for n in (P, N, M))
    w = torch.randn(d, dtype=F64, device=DEV)
    y, yt, yv = ((A @ w) ** 2 + 0.3 * torch.randn(len(A), dtype=F64, device=DEV) for A in (X, Xt, Xv))
    theta0 = [W.to(DEV) for W in init_theta(d, 32, 3, seed=1)]
    J = lambda x: torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(f(th, r[None]).sum(), th)])
                               for r in x for th in [[W.clone().requires_grad_(True) for W in theta0]]])
    err = (ntk(theta0, Xt, X) - J(Xt) @ J(X).T).abs().max().item()
    assert err < 1e-10, err
    grads = lambda net: torch.autograd.grad(net(th := [W.clone().requires_grad_(True) for W in theta0], X).sum(), th)
    err_f = ((f_fast(theta0, X) - f(theta0, X)).norm() / f(theta0, X).norm()).item()
    err_g = max(((a - b).norm() / b.norm()).item() for a, b in zip(grads(f_fast), grads(f)))
    assert err_f < 1e-4 and err_g < 1e-4, (err_f, err_g)
    print(f"ntk against the Jacobian: {err:.1e}; fast products: relative error of f {err_f:.1e}, of its gradient "
          f"{err_g:.1e}", flush=True)
    N_PROBE, FORWARD_CHUNK = N, 16  # FORWARD_CHUNK < N, M: the passes in chunks are exercised
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for fast, on_val in ((0, True), (0, False), (1, True)):
                out = Path(tmp) / f"{fast}{on_val}.npz"
                r = train(theta0, X, y, Xt, yt, 1e4, 1.5, fast, *((Xv, yv) if on_val else (None, None)), out=out)
                s = dict(np.load(out))
                i, why, end = stop(s["steps"], s["V"], s["loss"])  # the rule on the saved curves
                assert int(s["done"]) and (s["steps"][i], why, end) == (s["stop_step"], str(s["stop_reason"]), s["end_step"])
                assert end == s["steps"][-1] == len(s["loss"]) - 1 >= T_MIN and np.isnan(s["V"][s["steps"] < V_FROM]).all()
                assert np.isclose(((s["pred_test"] - s["y_test"]) ** 2).mean(), s["test_error"], rtol=1e-12)
                assert s["test_error"] == s["test_net"][i] and s["gap_stop"] == s["gap"][i]
                assert s["gap_stop"] < (1e-3 if not fast else 0.5) and s["kernel_move_stop"] < 1e-2, (fast, s["gap_stop"])
                late = s["steps"] >= V_FROM
                assert on_val != np.array_equal(s["V"][late], s["test_net"][late])
                assert str(s["stop_on"]) == ("validation" if on_val else "test")
                print(f"fast={fast} stop_on={s['stop_on']}: taken at {s['stop_step']} ({why}), ended at {end}", flush=True)
                if not fast and on_val:
                    first = r
            CKPT_EVERY = 0  # a checkpoint at every step
            assert train(theta0, X, y, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "b.npz", interrupt_at=7000) is None
            CKPT_EVERY = was[1]
            again = train(theta0, X, y, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "b.npz")
            assert all(np.array_equal(first[k], again[k], equal_nan=True)
                       for k in ("loss", "pred_test", "V", "test_net", "steps", "gap"))
            assert again["stop_step"] == first["stop_step"] and not (Path(tmp) / "b.npz.ckpt").exists()
            # more training events (3000) than the small network has weights (2304): no noise floor, so V ends it
            Xb = unit(torch.randn(3000, d, dtype=F64, device=DEV))
            yb = (Xb @ w) ** 2 + 0.3 * torch.randn(3000, dtype=F64, device=DEV)
            r = train(theta0, Xb, yb, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "c.npz")
            i, why, end = stop(r["steps"], r["V"], r["loss"])
            assert why in ("flat at 1e4", "flat later")
            assert (r["steps"][i], why, end) == (r["stop_step"], r["stop_reason"], r["end_step"])
            assert r["stop_step"] == r["end_step"] == r["steps"][-1]
            print(f"3000 events: taken at {r['stop_step']} ({why})", flush=True)
            # the gradient summed over chunks of events is the gradient of all of them at once
            th = [W.clone().requires_grad_(True) for W in theta0]
            with torch.no_grad():
                f0b = f(theta0, Xb)
            (l1, g1), (l2, g2) = (loss_and_grad(f, th, Xb, yb, f0b, 1e4, c) for c in (3000, 700))
            assert torch.isclose(l1, l2, rtol=1e-12, atol=0) and all((a - b).norm() <= 1e-10 * a.norm() for a, b in zip(g1, g2))
            GRAD_CHUNK = 700
            c = train(theta0, Xb, yb, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "f.npz")
            assert c["stop_step"] == r["stop_step"] and np.allclose(c["loss"], r["loss"], rtol=1e-6, atol=0)
            assert np.allclose(c["test_net"], r["test_net"], rtol=1e-6, atol=0)
            # above P_KERNEL training events (1000 here): mu_max by power iteration (in several chunks and parts), no
            # linearized model; a rerun resumes from the checkpoint and takes mu from it
            P_KERNEL, CKPT_EVERY, KERNEL_CHUNK, KERNEL_ROWS = 1000, 0, 700, 1100
            assert train(theta0, Xb, yb, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "g.npz", interrupt_at=300) is None
            CKPT_EVERY = was[1]
            c = torch.load(Path(tmp) / "g.npz.ckpt", weights_only=False)
            assert c["t"] == 300 and c["lin_w"] is None
            c["loss"][0] = -1.0  # a mark: the rerun must start from the checkpoint, and take mu from it
            torch.save(c, Path(tmp) / "g.npz.ckpt")
            measure, mu_max = mu_max, None  # calling it now would fail
            try:
                big = train(theta0, Xb, yb, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "g.npz")
            finally:
                mu_max = measure
            once = train(theta0, Xb, yb, Xt, yt, 1e4, 1.5, 0, Xv, yv, out=Path(tmp) / "h.npz")
            assert big["loss"][0] == -1.0 and big["mu"] == c["mu"] == once["mu"]
            big["loss"][0] = once["loss"][0]
            exact = torch.linalg.eigvalsh(1e4**2 * ntk(theta0, Xb, Xb))[-1].item()  # what the run r above used
            assert r["mu"] == exact and np.isclose(big["mu"], exact, rtol=1e-5, atol=0)
            assert np.isclose(big["lr"], 1.5 * 3000 / big["mu"], rtol=1e-12)
            assert big["stop_step"] == r["stop_step"] and np.allclose(big["loss"], r["loss"], rtol=1e-3, atol=0)
            assert np.allclose(big["test_net"], r["test_net"], rtol=1e-3, atol=0)
            assert np.isnan(big["gap"]).all() and np.isnan(big["test_lin"]).all() and np.isnan(big["gap_stop"])
            i, why, end = stop(big["steps"], big["V"], big["loss"])
            assert (big["steps"][i], why, end) == (big["stop_step"], big["stop_reason"], big["end_step"])
            assert all(np.array_equal(big[k], once[k], equal_nan=True) for k in ("loss", "pred_test", "V", "steps", "kernel_move"))
            print(f"3000 events above P_KERNEL: mu_max by power iteration / the full kernel's = {big['mu'] / exact:.8f}, "
                  f"taken at {big['stop_step']} ({why})", flush=True)
    finally:
        N_PROBE, CKPT_EVERY, FORWARD_CHUNK, P_KERNEL, GRAD_CHUNK, KERNEL_CHUNK, KERNEL_ROWS = was
    print("selftest passed", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
