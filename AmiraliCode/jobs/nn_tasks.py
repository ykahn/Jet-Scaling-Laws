"""The task list of a set of network runs: one line per task of nn_worker.sbatch, each line the arguments of
`python nn_pipeline.py --steps train`: the key's flags, --targets, --draws, --nets, --sizes.

The workers take the lines in order, so the order is the priority: target by target as given, inside a target draw
by draw (so that whole draws complete early), inside a draw key by key, and for each key the CUTS: a draw's networks
at nn_pipeline's sizes up to 10^4, split so that no task is much longer than the others (the sizes from 1000 on run
with the fast products, so a task of theirs holds more networks than one just below). The sizes above 10^4 are not
listed; a line of theirs, written by hand: "<key flags> --targets thrust --draws 0 --nets 0-6 --sizes 17783" (draws
0 ... 2, networks 0 ... 6: nn_pipeline's N_DRAWS_BIG, N_NETS_BIG), after the events step with --p-max 100000.

    python nn_tasks.py --targets thrust C-parameter sphericity --keys "<key flags>" ["<key flags>" ...] > tasks.txt
with each key's flags as pipeline.py's, in quotes: "--process Zuu --ecm 1000 --alpha-s 0.1365 --alpha-s-running
--massive --M 3 --features efpV3D20 --depth 4 --normalize 1 --sb2 0".
"""
import argparse

N_DRAWS = 10  # nn_pipeline's
CUTS = (  # (networks, sizes): every network 0 ... 9 at every size of nn_pipeline.SIZES_SMALL once
    ("0-4", "1 2 3 6 10 18 32 56 100"), ("5-9", "1 2 3 6 10 18 32 56 100"), ("0-9", "178"),
    ("0-4", "316"), ("5-9", "316"), ("0-4", "562"), ("5-9", "562"), ("0-9", "1000"), ("0-9", "1778"),
    ("0-4", "3162"), ("5-9", "3162"), ("0-4", "5623"), ("5-9", "5623"),
    ("0-1", "10000"), ("2-3", "10000"), ("4-5", "10000"), ("6-7", "10000"), ("8-9", "10000"),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--keys", nargs="+", required=True, metavar='"<key flags>"')
    parser.add_argument("--draws", nargs="+", type=int, default=list(range(N_DRAWS)))
    a = parser.parse_args()
    for target in a.targets:
        for draw in a.draws:
            for key in a.keys:
                for nets, sizes in CUTS:
                    print(f"{key} --targets {target} --draws {draw} --nets {nets} --sizes {sizes}")
