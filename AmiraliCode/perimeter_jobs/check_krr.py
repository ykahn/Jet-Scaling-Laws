"""A key's KRR losses, printed, and at 1 TeV compared with the reference's: the last step of krr.sbatch.

    python perimeter_jobs/check_krr.py <ecm> <features>    from AmiraliCode/; 1000 or 10000; efpV3D20 or Q2048

For each target and each of the two KRR sets, at a few P': the mean of the loss over the draws and its standard
error, and the number of training events the draws replaced. At 1 TeV each mean is compared with reference.json's
"krr" entry, from other events of the same kind: "ok" within 5 combined standard errors or within 10%, else "LOOK".
A few LOOKs among the smallest losses (C-parameter and sphericity with efpV3D20, whose losses have heavy tails over
the draws) are expected; LOOKs for thrust or K-random are not. The last line counts them. The exit status is 0:
this check stops nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import keys  # noqa: E402

ecm, features = float(sys.argv[1]), sys.argv[2]
key = dict(process="Zuu", ecm=ecm, alpha_s=0.1365, alpha_s_running=True, massless=False, M=3, features=features,
           depth=4, normalize="1", sb2=0.0, gauss=None)
ref = json.load(open(Path(__file__).resolve().parent / "reference.json"))["krr"][features] if ecm == 1000 else {}
looks = compared = 0
for t in ("thrust", "C-parameter", "sphericity", "K-random"):
    for p_max, sizes in ((10_000, (100, 1000, 10_000)), (100_000, (31_623, 100_000))):
        f = keys.krr_file(key, t, p_max)
        if not f.exists():
            print(f"{t}, p_max = {p_max}: no file yet")
            continue
        with np.load(f) as d:
            L, P_array, replaced = d[f"L_{t}"], d["P_array"], int(d["replaced"].sum())
        for P in sizes:
            col = L[:, int(np.flatnonzero(P_array == P)[0])]
            mean, se = col.mean(), col.std(ddof=1) / len(col) ** 0.5
            text = f"{t}, p_max = {p_max}, P' = {P}: {mean:.4g} +- {se:.2g} over {len(col)} draws ({replaced} events replaced)"
            if t in ref:
                m, s = ref[t][f"{p_max}:{P}"]
                near = abs(mean - m) <= max(5 * (se**2 + s**2) ** 0.5, 0.1 * m)
                compared, looks = compared + 1, looks + (not near)
                text += f"; reference {m:.4g} +- {s:.2g}: {'ok' if near else 'LOOK'}"
            print(text)
print(f"{compared} numbers compared with the reference, {looks} to look at" if ref else "no reference at this energy")
