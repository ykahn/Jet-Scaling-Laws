"""The tent rule on the SEMD between events (semd.py), for each event set (event_sets.selected) and one NTK sample of N
events and its half: from ROOT/<folder>/momenta_N<N>_s<S>.npz writes tent_semd_N<n>_s<S>.npz (lam, k), n = N and N/2,
with reconstruct_tent.py's grid of lam and the tent rule's b. A file that exists is not made again. The distances are
computed in row blocks in parallel threads and the tent rule with fast.py (the same numbers as tent.k_tent).

python semd_run.py <N> <ROOT> [p]: with p = 1, the deviation semd.semd_rows(p=1), written to tent_semd1_N<n>_s<S>.npz.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # AmiraliCode

from dimensionArgument import fast, reconstruct, semd  # noqa: E402
from dimensionArgument.event_sets import selected  # noqa: E402
from dimensionArgument.reconstruct_tent import B, LAM_MIN_NEIGHBOUR, LAM_POINTS  # noqa: E402
from dimensionArgument.save_rows import S  # noqa: E402

if __name__ == "__main__":
    N = int(sys.argv[1])
    reconstruct.ROOT = Path(sys.argv[2])
    p = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    for key in selected():
        momenta = np.load(reconstruct.folder(key) / f"momenta_N{N}_s{S}.npz")
        for P in (momenta["P"], momenta["P_half"]):
            out = reconstruct.folder(key) / f"tent_semd{'' if p == 2 else p}_N{len(P)}_s{S}.npz"
            if out.exists():
                continue
            theta, end = semd.staircase(P)
            block = max(1, 2**24 // (len(P) * theta.shape[1] ** 2))  # temporaries of about 2^24 numbers per thread
            D = np.concatenate(fast.in_parallel(lambda A: semd.semd_rows(theta, end, A, p),
                                                [slice(a, a + block) for a in range(0, len(P), block)]))
            D /= D.max() / 2
            lams = np.geomspace(*fast.lam_range(D, B, LAM_MIN_NEIGHBOUR), LAM_POINTS)
            k = fast.k_tent(D, lams, B)
            np.savez(out, lam=lams, k=k)
            print(reconstruct.folder(key).name, len(P), "lam", lams[0], lams[-1], "k", k[0], k[-1], flush=True)
