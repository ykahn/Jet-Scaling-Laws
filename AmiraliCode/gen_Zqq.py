from pathlib import Path

import numpy as np
import pythia8mc


def settings(seed, ecm=91.188, alpha_s=0.1365, alpha_s_order=1, pT_min=0.5, massless=False):
    """Pythia's settings for e+ e- -> gamma*/Z -> q qbar (q = d, u, s, c, b) with a final-state parton shower only; massless
    sets the five quark masses to 0 (otherwise Pythia's: u, d 0.33, s 0.5, c 1.5, b 4.8 GeV)."""
    massless_quarks = [f"{q}:m0 = 0" for q in (1, 2, 3, 4, 5)] if massless else []
    return massless_quarks + [
        "Beams:idA = 11",
        "Beams:idB = -11",
        f"Beams:eCM = {ecm}",
        "PDF:lepton = off",
        "WeakSingleBoson:ffbar2gmZ = on",
        "23:onMode = off",
        "23:onIfAny = 1 2 3 4 5",
        "PartonLevel:ISR = off",
        "PartonLevel:MPI = off",
        "PartonLevel:FSR = on",
        "TimeShower:QEDshowerByQ = off",
        "TimeShower:QEDshowerByL = off",
        "TimeShower:QEDshowerByGamma = off",
        f"TimeShower:alphaSvalue = {alpha_s}",
        f"TimeShower:alphaSorder = {alpha_s_order}",
        f"TimeShower:pTmin = {pT_min}",
        "HadronLevel:all = off",
        "Random:setSeed = on",
        f"Random:seed = {seed}",
        "Init:showProcesses = off",
        "Init:showChangedSettings = off",
        "Init:showChangedParticleData = off",
        "Next:numberCount = 0",
        "Next:numberShowEvent = 0",
        "Next:numberShowProcess = 0",
        "Next:numberShowInfo = 0",
    ]


def make_pythia(seed, **kwargs):
    pythia = pythia8mc.Pythia("", False)
    for line in settings(seed, **kwargs):
        assert pythia.readString(line), line
    assert pythia.init()
    return pythia


def momenta_and_ids(event, indices):
    p = np.array([[event[i].e(), event[i].px(), event[i].py(), event[i].pz()] for i in indices])
    pdg = np.array([event[i].id() for i in indices])
    return p, pdg


def final_indices(event):
    return [i for i in range(event.size()) if event[i].isFinal()]


def final_state(event):
    return momenta_and_ids(event, final_indices(event))


def primary_quarks(event):
    found = [
        i
        for i in range(event.size())
        if event[i].statusAbs() == 23
        and abs(event[i].id()) in (1, 2, 3, 4, 5)
        and abs(event[event[i].mother1()].id()) in (22, 23)
    ]
    assert len(found) == 2, found
    return found


def snapshots(event):
    active = set(primary_quarks(event))
    out = []
    i = max(active) + 1
    while i < event.size():
        assert i + 2 < event.size(), i
        assert [event[j].statusAbs() for j in (i, i + 1, i + 2)] == [51, 51, 52], i
        emitter, recoiler = event[i].mother1(), event[i + 2].mother1()
        assert event[i + 1].mother1() == emitter, i
        assert emitter in active and recoiler in active and emitter != recoiler, i
        active = active - {emitter, recoiler} | {i, i + 1, i + 2}
        splitting = (event[emitter].id(), event[i].id(), event[i + 1].id())
        out.append((*momenta_and_ids(event, sorted(active)), splitting))
        i += 3
    assert sorted(active) == final_indices(event)
    return out


def generate(n_events, seed, **kwargs):
    pythia = make_pythia(seed, **kwargs)
    finals, snaps = [], {}
    for e in range(n_events):
        assert pythia.next()
        finals.append(final_state(pythia.event))
        for k, (p, pdg, splitting) in enumerate(snapshots(pythia.event), start=1):
            snaps.setdefault(k, []).append((e, p, pdg, splitting))
    return finals, snaps, pythia.settings.parm("Pythia:versionNumber")


def pad(arrays):
    out = np.zeros((len(arrays), max(map(len, arrays))) + arrays[0].shape[1:], arrays[0].dtype)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return out


def save(path, finals, snaps, version, seed, **kwargs):
    data = {
        "final_p": pad([p for p, _ in finals]),
        "final_pdg": pad([pdg for _, pdg in finals]).astype(np.int16),
        "final_M": np.array([len(p) for p, _ in finals]),
    }
    for k, rows in snaps.items():
        data[f"snap{k}_event"] = np.array([r[0] for r in rows])
        data[f"snap{k}_p"] = np.array([r[1] for r in rows])
        data[f"snap{k}_pdg"] = np.array([r[2] for r in rows]).astype(np.int16)
        data[f"snap{k}_splitting"] = np.array([r[3] for r in rows]).astype(np.int16)
    data["seed"] = np.array(seed)
    data["n_events"] = np.array(len(finals))
    data["settings"] = np.array(settings(seed, **kwargs))
    data["pythia_version"] = np.array(version)
    np.savez_compressed(path, **data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--n-events", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ecm", type=float, default=91.188)
    parser.add_argument("--alpha-s", type=float, default=0.1365)
    parser.add_argument("--alpha-s-order", type=int, default=1)
    parser.add_argument("--pT-min", type=float, default=0.5)
    parser.add_argument("--out")
    a = parser.parse_args()
    kwargs = dict(ecm=a.ecm, alpha_s=a.alpha_s, alpha_s_order=a.alpha_s_order, pT_min=a.pT_min)
    running = "run" if a.alpha_s_order else "fixed"
    name = f"Zqq_E{a.ecm}_as{a.alpha_s}_{running}_n{a.n_events}_seed{a.seed}.npz"
    out = Path(a.out) if a.out else Path(__file__).parent.parent / "data" / "events" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    finals, snaps, version = generate(a.n_events, a.seed, **kwargs)
    save(out, finals, snaps, version, a.seed, **kwargs)
    print(out)
