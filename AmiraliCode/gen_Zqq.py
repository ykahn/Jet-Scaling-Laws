import faulthandler

import numpy as np
import pythia8mc

QUARKS = {"Zqq": (1, 2, 3, 4, 5), "Zuu": (2,)}  # the quarks the Z decays to, by the key's process: d, u, s, c, b; u only
SNAPSHOT_MAX = 12  # a seed file keeps the snapshots with at most this many partons (and always the final state)
WATCHDOG_EVENTS, WATCHDOG_SECONDS = 1000, 600  # if 1000 showers take longer than 10 min, the settings do not shower
# (alpha_s = 0.5 running: Pythia raises pTmin to the GeV range and never returns): the process exits (faulthandler's
# watchdog thread, which fires while Pythia is inside C code, where a Python signal handler would not), and the job
# stops instead of running to its limit. Armed once per WATCHDOG_EVENTS: arming it per event costs 10% of Pythia's time


def settings(seed, ecm=91.188, alpha_s=0.1365, alpha_s_order=1, pT_min=0.5, massless=False, quarks=QUARKS["Zqq"]):
    """Pythia's settings for e+ e- -> gamma*/Z -> q qbar (q among `quarks`, PDG ids: QUARKS) with a final-state parton
    shower only; massless sets the five quark masses to 0 (otherwise Pythia's: u, d 0.33, s 0.5, c 1.5, b 4.8 GeV)."""
    massless_quarks = [f"{q}:m0 = 0" for q in (1, 2, 3, 4, 5)] if massless else []
    return massless_quarks + [
        "Beams:idA = 11",
        "Beams:idB = -11",
        f"Beams:eCM = {ecm}",
        "PDF:lepton = off",
        "WeakSingleBoson:ffbar2gmZ = on",
        "23:onMode = off",
        "23:onIfAny = " + " ".join(map(str, quarks)),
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
    """A Pythia instance initialized with settings(seed, **kwargs). TimeShower:alphaSvalue is set with forceParm:
    readString refuses a value outside Pythia's range 0.06 to 0.25, which is a guard on the tune, not a limit of the
    shower; the value Pythia then uses is checked to be the key's (the seed file's settings array records it)."""
    pythia = pythia8mc.Pythia("", False)
    for line in settings(seed, **kwargs):
        name, value = (s.strip() for s in line.split("="))
        if name == "TimeShower:alphaSvalue":
            pythia.settings.forceParm(name, float(value))
        else:
            assert pythia.readString(line), line
    assert pythia.init()
    assert pythia.settings.parm("TimeShower:alphaSvalue") == kwargs.get("alpha_s", 0.1365), "alpha_s not set"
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


def snapshots(event, max_partons=None):
    """The parton snapshots after each emission, in order: (momenta, ids, splitting) per emission, the active partons'
    momenta and ids (momenta_and_ids) and the ids (emitter, daughter 1, daughter 2) of the splitting. With max_partons,
    only the snapshots with at most that many partons are built (the walk over the emissions, with its checks, goes to
    the end either way)."""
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
        if max_partons is None or len(active) <= max_partons:
            splitting = (event[emitter].id(), event[i].id(), event[i + 1].id())
            out.append((*momenta_and_ids(event, sorted(active)), splitting))
        i += 3
    assert sorted(active) == final_indices(event)
    return out


def generate(n_events, seed, **kwargs):
    """n_events showers: the final states, the snapshots after each emission up to SNAPSHOT_MAX partons (snapshot k has
    k + 2 partons), and Pythia's version."""
    pythia = make_pythia(seed, **kwargs)
    finals, snaps = [], {}
    for e in range(n_events):
        if e % WATCHDOG_EVENTS == 0:
            faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=True)  # a traceback on stderr, then the process exits
        assert pythia.next()
        finals.append(final_state(pythia.event))
        for k, (p, pdg, splitting) in enumerate(snapshots(pythia.event, SNAPSHOT_MAX), start=1):
            snaps.setdefault(k, []).append((e, p, pdg, splitting))
    faulthandler.cancel_dump_traceback_later()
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
