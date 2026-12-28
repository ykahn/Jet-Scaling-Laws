"""The CPU environment's check: Pythia makes the reference's events.

    python perimeter_jobs/check_cpu.py        from AmiraliCode/, in the CPU environment; a few seconds

Generates the first N events of seed 1 of Z -> u ubar at 1 TeV (the settings of the 1 TeV key) and compares them
with reference.json's "events" entry, from the same call on another machine:
  the mean number of final-state particles must agree within 5 standard errors (the same physics);
  the list of the events' numbers of final-state particles, as a hash: if it is the reference's, this machine makes
  the reference's events (up to rounding of the momenta); if not, it makes other events of the same kind, which is
  fine too. Which of the two is reported.
Prints PASS or FAIL as its last line; the exit status is 1 on FAIL.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gen_Zqq  # noqa: E402

N = 2000

finals, _, version = gen_Zqq.generate(N, 1, ecm=1000.0, alpha_s=0.1365, alpha_s_order=1, massless=False,
                                      quarks=gen_Zqq.QUARKS["Zuu"])
counts = np.array([len(p) for p, _ in finals], dtype=np.int64)
digest = hashlib.sha256(counts.tobytes()).hexdigest()
mean, se = counts.mean(), counts.std(ddof=1) / N**0.5
print(f"Pythia {version}: {N} events, mean number of final-state particles {mean:.4f} +- {se:.4f}, hash {digest[:16]}")
ref = json.load(open(Path(__file__).resolve().parent / "reference.json")).get("events")
if ref is None:
    print("no reference yet")
    sys.exit(0)
same = digest == ref["hash"]
print("the reference's events: the same number of particles in every event" if same else
      f"not the reference's events (its hash: {ref['hash'][:16]}): other events of the same kind")
ok = same or abs(mean - ref["mean_particles"]) <= 5 * (se**2 + ref["se_particles"] ** 2) ** 0.5
print(f"reference: mean {ref['mean_particles']:.4f} +- {ref['se_particles']:.4f}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
