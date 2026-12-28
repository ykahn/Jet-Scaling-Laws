"""The stopping rule of the networks (nn_gpu.train), as functions of one network's curves.

Two words. A network is "taken" at a recorded step: its test predictions at that step are the network's result.
Training "ends" at a step that can be later than the step taken. The curves: the training loss after every step, and
the stopping loss V (the loss on validation events) at the recorded steps.

The rule, for one network:
  1. It is trained to step T_MIN = 10^4 in every case.
  2. V. At a recorded step t >= T_MIN, V has "improved" if V(t) < (1 - EPS) V(t'), with t' the last recorded step
     <= t / 2 and EPS = 1%: the last doubling of the steps still brought V down by more than 1%. The network is taken
     at the first recorded step t >= T_MIN where V has not improved, and training ends there.
  3. The noise floor. If the training loss hits its noise floor (below) at a step h, the network is taken at the
     first recorded step >= h instead, in two cases: when h <= T_MIN, and when that recorded step comes before the
     step at which rule 2 takes the network. From the floor on, the computed training loss is rounding noise.
     Training ends at the step taken, or at T_MIN if that is later.
  4. If neither happens by T_MAX = 10^6 steps, training ends there and the network is taken at that step.

The noise floor. Rounding gives the computed training loss an error of a fixed size, so the nearer the loss is to that
size the more it jumps from one step to the next. In windows of W = 100 steps:
  level(k)  := the median of the loss over window k,
  jitter(k) := the median over window k of |ln L(t) - ln L(t - 1)|.
The loss is on its floor in window k when jitter(k) >= JUMP = 0.1 (in half of the steps it changes by 10% or more) and
level(k) >= FALL x level(k - 1), FALL = 0.5 (it is not coming down fast: this leaves out the first few hundred steps,
where the loss also jumps while it falls by orders of magnitude). The floor is hit at the first step of the first such
window.

Selftest: python nn_stop.py selftest
"""
import sys

import numpy as np

T_MIN, T_MAX, EPS = 10_000, 10**6, 0.01  # training goes at least to step T_MIN and at most to T_MAX; V must improve by EPS
W, JUMP, FALL = 100, 0.1, 0.5  # the noise floor: the window (steps), the jitter and the fall of the level


def stop(t, V, loss):
    """Where the rule takes a network, from its curves so far.

    Inputs:
    t: the recorded steps, increasing, (n,).
    V: the stopping loss at the recorded steps, (n,).
    loss: (T + 1,), the training loss after every step up to the last recorded one.

    Output: (i, reason, end).
    i: the index into t of the step at which the network is taken; None if the rule has not ended the run yet.
    reason: "floor" (rule 3), "flat at 1e4" (rule 2 at the first recorded step >= T_MIN), "flat later" (rule 2 at a
        later step), "cap" (rule 4); None with i None.
    end: the step at which the rule ends training: t[i], or the first recorded step >= T_MIN if that is later. (A
        floor shows only once its window of W steps is complete, so a caller that asks at every recorded step can
        learn of it one recorded step after t[i]: nn_gpu.train's end_step is the step at which it learnt.)
    Stops if the last recorded step is below T_MIN.
    """
    assert t[-1] >= T_MIN, f"the run has not reached T_MIN = {T_MIN} (last recorded step {t[-1]})"
    i0 = int(np.flatnonzero(t >= T_MIN)[0])
    flat = next((i for i in range(i0, len(t)) if not improved(t, V, i)), None)
    floor = noise_floor_step(loss, upto=None if flat is None else int(t[flat]))  # a floor after the flat step is not looked for
    if floor is not None and floor <= t[-1]:
        i = int(np.flatnonzero(t >= floor)[0])
        if flat is None or i < flat or floor <= T_MIN:  # rule 3's two cases; at the same recorded step after T_MIN, rule 2 names it
            return i, "floor", int(max(t[i], t[i0]))
    if flat is None:
        return (len(t) - 1, "cap", int(t[-1])) if t[-1] >= T_MAX else (None, None, None)
    return flat, "flat at 1e4" if flat == i0 else "flat later", int(t[flat])


def noise_floor_step(loss, upto=None):
    """The step at which the training loss first hits its noise floor (module docstring), or None if it does not.

    Inputs:
    loss: (T + 1,), loss[t] the training loss after step t (loss[0] at the start).
    upto: only the steps <= upto are used; None for all of them.
    """
    T = (len(loss) - 1) if upto is None else min(upto, len(loss) - 1)
    n = T // W
    if n < 2:
        return None
    logs = np.log(np.maximum(loss[: n * W + 1], 1e-300))
    level = np.median(loss[1 : n * W + 1].reshape(n, W), axis=1)
    jitter = np.median(np.abs(np.diff(logs)).reshape(n, W), axis=1)
    hit = np.flatnonzero((jitter[1:] >= JUMP) & (level[1:] >= FALL * level[:-1]))
    return None if len(hit) == 0 else int((hit[0] + 1) * W + 1)


def improved(t, V, i):
    """True if V at the recorded step t[i] is below (1 - EPS) x V at the step it is compared with (compared_with).
    t: the recorded steps, (n,); V: the stopping loss at them, (n,)."""
    return V[i] < (1 - EPS) * V[compared_with(t, i)]


def compared_with(t, i):
    """The index of the recorded step that V at t[i] is compared with: the last recorded step <= t[i] / 2.
    t: the recorded steps, increasing, (n,)."""
    return np.flatnonzero(t <= t[i] / 2)[-1]


def selftest():
    """Made-up curves: a smooth loss and a loss that falls steeply while it jumps have no floor; a loss with rounding
    noise has one where the noise sets in; stop gives each reason on curves built for it."""
    rng = np.random.default_rng(0)
    s = np.arange(0, 30_001, dtype=float)
    smooth = 1e-6 * np.exp(-s / 300) + 1e-12 / (1 + s / 1000)             # falls fast, then a slow smooth plateau
    assert noise_floor_step(smooth) is None
    noisy = np.abs(smooth + 1e-16 * rng.standard_normal(len(s)))          # the same with a little noise: no floor
    assert noise_floor_step(noisy) is None
    floor = np.abs(1e-6 * np.exp(-s / 300) + 3e-14 * rng.standard_normal(len(s)) ** 2)   # reaches 3e-14 near step 5200
    f = noise_floor_step(floor)
    assert f is not None and 4000 < f < 6000, f
    assert noise_floor_step(floor, upto=3000) is None
    wobble = 1e-3 * np.exp(-s / 20) * (1.2 + np.cos(s)) + 1e-9            # jumps while it falls steeply, then smooth
    assert noise_floor_step(wobble) is None
    t = np.unique(np.round(2 ** (np.arange(0, 200) / 8)).astype(int))
    i, why, end = stop(t, 1 + 50 / t, smooth)                            # V flat by 1e4
    assert why == "flat at 1e4" and t[i] == end == t[t >= T_MIN][0]
    i, why, end = stop(t, 1 + 3e3 / t, smooth)                           # V still falling at 1e4, flat later
    assert why == "flat later" and t[i] == end > 2 * T_MIN and not improved(t, 1 + 3e3 / t, i)
    assert improved(t, 1 + 3e3 / t, i - 1)
    i, why, end = stop(t, 1 + 3e3 / t, floor)                            # floor before 1e4 wins over V
    assert why == "floor" and t[i - 1] < f <= t[i] and end == t[t >= T_MIN][0]
    ts = t[t <= 30_000]
    assert stop(ts, 1e9 / ts, smooth) == (None, None, None)              # V halves at every doubling, run of 3e4 steps
    tc, big = np.append(t[t < T_MAX], T_MAX), np.append(smooth, np.full(T_MAX - 30_000, smooth[-1]))
    assert stop(tc, 1e9 / tc, big) == (len(tc) - 1, "cap", T_MAX)        # the same to 1e6 steps: the last step
    late = np.abs(1e-6 * np.exp(-np.arange(0, 60_001.0) / 1500) + 3e-14 * rng.standard_normal(60_001) ** 2)
    f = noise_floor_step(late)                                           # reaches the floor near step 26,000
    assert 20_000 < f < 32_000, f
    i, why, end = stop(t, 1 + 3e3 / t, late)                             # V would go flat near 3e5: the floor comes first
    assert why == "floor" and t[i - 1] < f <= t[i] == end
    i, why, end = stop(t, 1 + 50 / t, late)                              # V flat at 1e4 comes first
    assert why == "flat at 1e4" and t[i] == end == t[t >= T_MIN][0]
    i, why, end = stop(t, 1e9 / t, late)                                 # V never flat: the floor ends it
    assert why == "floor" and t[i - 1] < f <= t[i] == end
    print("selftest passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
