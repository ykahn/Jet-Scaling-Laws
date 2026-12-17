"""Splits the KRR files of the layout before 2026-12-16 into one file per target, the layout of keys.krr_file.

Before 2026-12-16 the key had a field `target` (thrust, or none for a shower or Gaussian key), and one KRR file per
set of draws, krr/<ev>/M<M>/<features>/<kernel>/<target field>/L<depth>_P<p_max>_NT<n_test>_gpu.npz, held the losses
of every target the run computed: L_thrust (the labelled target, named "thrust" whatever the field said) and/or
L_K-random. Now each target has its own folder, krr/.../<kernel>/<target>/, and its file holds L_<target> alone, with
the same shared fields (P_array, seconds, replaced, p_max, n_test, n_draws, depth, sb2, normalize).

For each old file F in <data>/krr/*/*/*/*/{thrust,none}/ that holds a loss of another target than its folder's
(keys.old_krr_files finds the same files for one key):
1. F is copied, byte for byte, to <data>/krr-before-split/ under the same path (never deleted by this script).
2. Its K-random losses go to krr/.../<kernel>/K-random/<same name>, with the shared fields.
3. F is replaced by a file that holds only L_thrust and the shared fields if it held L_thrust (folder thrust), and is
   deleted otherwise (the losses are all in K-random/ and in the backup); an old folder left empty is removed.
A destination that exists already is kept, never rewritten. It must agree with what F would put there (agree: the same
fields, equal but for seconds and, within AGREE_RTOL, the losses: two runs of the same draws); otherwise F is a
conflict: it is left as it is, reported, and the script ends with an error once the other files are split. Every
written file is read back and compared. A file in the new layout (its folder's target and no other) is left as it is,
so the script can be run again (after a crash, or on files a cluster job wrote in the old layout since). Files
elsewhere under krr/ (the older layouts, krr/efpV3D20/...) are not touched.

Command line: python split_krr_layout.py [--data DIR] [--yes]: without --yes it only prints what it would do.
"""

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

import numpy as np

from keys import DATA, KRR_TARGETS, OLD_KRR_FOLDERS, save_atomic

BACKUP = "krr-before-split"  # the backup folder, next to krr/ in the data folder
AGREE_RTOL = 1e-6  # two KRR files of the same draws agree if their losses differ by at most this, relatively


def losses(f):
    """The targets whose losses an open npz holds: the names after "L_" of its arrays, a set."""
    return {name[2:] for name in f.files if name.startswith("L_")}


def agree(have, want):
    """Whether an existing KRR file's arrays (have, a dict) agree with the arrays another file would put there (want):
    the same names; every array but the losses and seconds equal; the losses (L_<target>) equal within AGREE_RTOL,
    relatively; seconds (the run's time) not compared."""
    if have.keys() != want.keys():
        return False
    for k in have:
        if k == "seconds":
            continue
        if k.startswith("L_"):
            if have[k].shape != want[k].shape or not np.allclose(have[k], want[k], rtol=AGREE_RTOL, atol=0):
                return False
        elif not np.array_equal(have[k], want[k]):
            return False
    return True


def plan(data):
    """What to do with each old file under data/krr (module docstring).

    Inputs:
    data: the data folder (keys.DATA, or a copy of it).

    Output:
    todo: a list of (F, {destination: contents}, F's fate), F's fate being "keep thrust" or "delete".
    conflicts: a list of (F, why), the old files left as they are: a destination exists, or another old file would
        write it, with arrays that do not agree; or F holds losses this script cannot place.
    """
    todo, conflicts, planned = [], [], {}  # planned: the new files of the files before, to catch a shared destination
    for F in sorted((data / "krr").glob("*/*/*/*/*/L*_P*_NT*_gpu.npz")):
        folder = F.parent.name
        with np.load(F) as f:
            have = losses(f)
            if folder in KRR_TARGETS and have == {folder}:
                continue  # the new layout already
            if folder not in OLD_KRR_FOLDERS or not have or not have <= {"thrust", "K-random"} or (
                    "thrust" in have and folder != "thrust"):
                conflicts.append((F, f"holds {sorted(have)} in the folder {folder}: not placed"))
                continue
            shared = {k: f[k] for k in f.files if not k.startswith("L_")}
            outputs, why = {}, None
            if "K-random" in have:
                D = F.parent.parent / "K-random" / F.name
                outputs[D] = {"L_K-random": f["L_K-random"], **shared}
                if D in planned and not agree(planned[D], outputs[D]):
                    why = f"another old file gives {D} other arrays"
                elif D.exists():
                    with np.load(D) as d:
                        if not agree(dict(d), outputs[D]):
                            why = f"{D} exists with other arrays"
            if "thrust" in have:
                outputs[F] = {"L_thrust": f["L_thrust"], **shared}
        if why:
            conflicts.append((F, why))
            continue
        planned.update({D: c for D, c in outputs.items() if D != F})
        todo.append((F, outputs, "keep thrust" if "thrust" in have else "delete"))
    return todo, conflicts


def write_checked(path, contents):
    """contents (a dict of arrays) saved as the npz path, all or nothing (keys.save_atomic), then read back and
    compared; stops if the file read back differs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(np.savez, path, **contents)
    with np.load(path) as f:
        assert set(f.files) == set(contents) and all(np.array_equal(f[k], contents[k]) for k in contents), \
            f"{path}: read back with other arrays"


def split(data, todo):
    """Carries out plan's todo list (module docstring, steps 1 to 3), file by file."""
    for F, outputs, fate in todo:
        backup = data / BACKUP / F.relative_to(data / "krr")
        if backup.exists():  # from an earlier run that stopped: it must be this same file
            assert filecmp.cmp(F, backup, shallow=False), f"{backup} exists and differs from {F}: stopped"
        else:
            backup.parent.mkdir(parents=True, exist_ok=True)
            save_atomic(lambda part: shutil.copy2(F, part), backup)  # all or nothing, as every write here
            assert filecmp.cmp(F, backup, shallow=False), f"{backup}: the copy differs from {F}"
        for D, contents in outputs.items():
            if D == F:
                continue  # F itself: below, once its other losses are safe
            if D.exists():
                with np.load(D) as d:
                    assert agree(dict(d), contents), f"{D} exists with other arrays than {F}'s: stopped"
                print(D, "exists and agrees: kept")
            else:
                write_checked(D, contents)
                print(D, "written")
        if fate == "keep thrust":
            write_checked(F, outputs[F])
            print(F, "now holds L_thrust alone")
        else:
            F.unlink()
            print(F, "deleted (its losses are in K-random/ and in the backup)")
            if not any(F.parent.iterdir()):
                F.parent.rmdir()
                print(F.parent, "empty, removed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA, help="the data folder (default: keys.DATA)")
    parser.add_argument("--yes", action="store_true", help="act; without it, only print what would be done")
    a = parser.parse_args()
    todo, conflicts = plan(a.data)
    for F, outputs, fate in todo:
        new = ", ".join(str(D.relative_to(a.data / "krr")) for D in outputs if D != F)
        print(f"{F.relative_to(a.data / 'krr')}: {new or 'nothing new'}; the old file: {fate}")
    for F, why in conflicts:
        print(f"CONFLICT, left as it is: {F.relative_to(a.data / 'krr')}: {why}")
    others = [p for p in (a.data / "krr").rglob("*.npz") if len(p.relative_to(a.data / "krr").parts) != 6]
    print(f"{len(todo)} old files to split, {len(conflicts)} conflicts; {len(others)} files elsewhere under krr/ left "
          "as they are")
    if a.yes:
        split(a.data, todo)
        assert not plan(a.data)[0], "old files remain after the split"
        print("done; the old files are in", a.data / BACKUP)
    elif todo:
        print("a dry run: nothing written (--yes to act)")
    if conflicts:
        sys.exit(f"{len(conflicts)} old files were not split: see the CONFLICT lines")
