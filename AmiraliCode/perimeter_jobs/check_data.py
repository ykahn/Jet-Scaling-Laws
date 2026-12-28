"""The data check of one energy, the last step of data.sbatch: the labels are the reference's kind, and the files
the networks and the KRR read are all there.

    python perimeter_jobs/check_data.py <ecm>      from AmiraliCode/, in the CPU environment; 1000 or 10000

Checks:
  labels    each target's mean over the 1e6 standardization events is within 5 standard errors of reference.json's
            (the two samples are independent), and its standard deviation within 2%;
  features  efpV3D20 has 337 columns and Q2048 has 1365, and each holds the whole row table (keys.layout);
  events    the 10 event files of each feature set are there, with 10^4 training, 10^4 test and 10^5 validation
            events each.
Prints one line per check and PASS or FAIL as its last line; the exit status is 1 on FAIL, which keeps the jobs
that wait for the data from starting.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import keys  # noqa: E402
import nn_pipeline  # noqa: E402

COLUMNS = {"efpV3D20": 337, "Q2048": 1365}

ecm = float(sys.argv[1])
ref = json.load(open(Path(__file__).resolve().parent / "reference.json"))["labels"][f"{ecm:g}"]
ok = True


def report(passed, text):
    """Prints one check's line, "ok" or "BAD" and the text, and notes a failure in ok."""
    global ok
    ok = ok and passed
    print("ok  " if passed else "BAD ", text, flush=True)


def key_of(features):
    """The key (keys.py) of this energy with the feature set `features`: a dict."""
    return dict(process="Zuu", ecm=ecm, alpha_s=0.1365, alpha_s_running=True, massless=False, M=3, features=features,
                depth=4, normalize="1", sb2=0.0, gauss=None)


end = keys.layout()["end"]
std = slice(keys.layout()["std_start"], keys.layout()["std_start"] + keys.N_STD)
for t, (mean, sd) in ref.items():
    y = keys.read_rows(keys.paths(key_of("efpV3D20"))["targets"] / t, std)
    se = (sd**2 / keys.N_STD + y.var() / len(y)) ** 0.5
    report(abs(y.mean() - mean) <= 5 * se and abs(y.std() / sd - 1) <= 0.02,
           f"{t}: mean {y.mean():.6f} (reference {mean:.6f}, {abs(y.mean() - mean) / se:.1f} standard errors apart), "
           f"sd {y.std():.6f} (reference {sd:.6f})")
for features, n0 in COLUMNS.items():
    key = key_of(features)
    row = keys.read_rows(keys.paths(key)["features"], slice(end - 1, end))  # stops if the table is not full
    report(row.shape == (1, n0), f"{features}: the row table is full ({end} rows), {row.shape[1]} columns")
    for d in range(nn_pipeline.N_DRAWS):
        f = nn_pipeline.events_file(key, d)
        if not f.exists():
            report(False, f"{f} is missing")
            continue
        with np.load(f) as e:
            shapes = e["X_train"].shape, e["X_test"].shape, e["X_val"].shape
        report(shapes == ((10_000, n0), (10_000, n0), (100_000, n0)), f"{features} draw {d}: events {shapes}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
