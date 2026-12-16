# EFP d_eff and gamma: the work that is left (paused 2026-12-16)

The campaign behind the figures `plots/EFPsets/deffFit_vsD-V` and `plots/CMEnergies/deffFit_vsE` (and the
`KRRd_4E_*` panels) was paused on 2026-12-16. This folder says what is done, what is left, and the exact `run_key.sh`
commands that finish it. Everything here is generated from the campaign's records; the cluster-side facts marked
"to check" could not be verified on the day (an Alliance-wide login-node outage that afternoon).

## What a key is

One key is one point of a figure: an event set (process, sqrt(s), alpha_s and whether it runs, massless quarks),
the particle number M (3, 4, 5, 6, 7, or `shower` for the whole final state with at least 3 partons), and an EFP
set `efpV<V>D<D>`; always depth 4, standardized features, sigma_b^2 = 0.1, the K-random target. A key is done when
its 100 spectra files, 100 K-random tail files and 2 KRR files exist (`data/spectra`, `data/tails`, `data/krr`:
the repo's `README.md`, section "The data"). The chain of one key is `jobs/run_key.sh` (events -> features -> spectra and krr -> clean).

The groups, in the campaign's order (`keys.tsv` lists every key with its group):

- A, the M scan at 91.188 GeV, alpha_s = 0.1365 running, efpV3D20: Z -> q qbar and uniform at M = 4, 5, 6 and the
  showers (M = 3 of both were done before the campaign). 8 keys.
- B, the V and D scans on A's event sets: efpV2D10, V4D10, V5D10, V6D10 (the V scan at D = 10) and efpV3D5, V3D10,
  V3D15, V3D25 (the D scan at V = 3), each for Z and uniform at M = 3, 4, 5 and the shower. 64 keys.
- C, the energy scan of the showers at efpV3D20: 14 energies from 91.188 to 2000 GeV, alpha_s in {0.05, 0.1365,
  0.25} fixed and running and 0.5 fixed (the one-loop running at 0.5 does not shower), Z shower and uniform shower.
  196 keys, of which 2 are A's.
- D (second priority), Z at fixed M at every energy and alpha_s of C: M = 3 to 7 (3 to 5 at alpha_s = 0.05) on C's
  event sets, topped up to the M they need. 430 keys.

## What is done

| group | done | left |
|---|---|---|
| A | 8 of 8 | 0 |
| B | 0 of 64 | 64 (28 with the features computed) |
| C | 6 of 194 | 188 (3 with the features computed) |
| D | 0 of 430 | 430 |

The 14 done keys (plus the two M = 3 keys of before the campaign): the 8 of group A, and C's six 151 GeV showers at
alpha_s = 0.05, 0.1365 and 0.25 running (Z and uniform). Their files are in the `data/` folder next to the code on the
machine that drew the figures (`data/` is not in git) and in the /project data folder of the cluster that computed
them (Nibi for all 14; the table below). `deffFit_vsD-V` has 8 of its 72 keys drawn (80 points: efpV3D10 is in both
panels), `deffFit_vsE` 8 of its 196 points.

## What is on the clusters

Nothing was deleted when the campaign paused, so the resume starts from the files there. Spectra, tails, KRR files
and logs are under `/project` (safe); events, features and targets are links into `/scratch/amira7/AmiraliCode/`,
which the clusters purge after 60 days without access: resume within that time, or the features (and the event
sets) are computed again, which the same commands do (every step skips the output files that exist).

| cluster | data folder | features complete | event sets present |
|---|---|---|---|
| Rorqual | /project/def-yfkahn/amira7/jsl-amirali/AmiraliCode/data | B's 16 keys at V5D10 and V6D10 (spectra complete for B-zqq-M3-V5D10) | Zqq 91 GeV 0.1365 running (filled to M = 6), uniform M3, M4, M5, uniform shower |
| Fir | /project/def-yfkahn/amira7/AmiraliCode/data | B's 12 keys at V2D10 and zqq V4D10 (spectra tasks 0-5 of B-zqq-M3-V2D10) | the same five sets, and uniform M6 |
| Nibi | /project/def-yfkahn/amira7/AmiraliCode/data | C's 3 keys at 151 GeV, alpha_s fixed: Z and uniform at 0.05 (spectra complete), Z at 0.1365 | the 151 GeV sets at 0.05 fixed (Z, uniform shower) and 0.1365 fixed (Z) |

To check when the login nodes are back: which spectra tasks of the Rorqual and Nibi keys ran before the pause (the
default `--spectra-array 0-9` in the commands is right either way: a task whose files exist ends in seconds), and
whether jobs of the campaign are still queued there: `squeue -u amira7 -o '%i %j %T'`; the job names end in the
key's tag (`krr-B-zqq-M3-V5D10`). 17 keys had jobs queued at the pause (`campaign status` = `submitted` in keys.tsv:
Rorqual's 14 at V5D10 and V6D10, Nibi's 3 at 151 GeV fixed); let them finish or cancel them before running those
keys' lines. The Fir queue was emptied on 2026-12-16 at 13:53.

The features were computed with this repo's working tree of 2026-12-16, kept on every cluster as
`/scratch/amira7/campaign-2026-12-14/code-0d83fd6b7095` (its `data/` links to the data folder, so the commands can
also be run from its `jobs/`). The row table of `keys.py` is what the features and the spectra samples are aligned
on: if it changes, the features on the clusters no longer match and must be made again.

## How to resume

`resume_<cluster>.sh` holds, for each cluster, the `run_key.sh` command of every key left there (groups B and C),
in the campaign's order; `resume_D.sh` the same for group D (430 keys; see the warning below). They are not meant to
be run whole: copy a few commands at a time. Each command is run from `jobs/` of a clone of this repo on the
cluster whose `data/` links to the data folder above (the environments the sbatch files source are in `jobs/`;
`CC_CLUSTER` is set on the Alliance clusters).

- A key whose features are complete gets `--features-tasks 1` (the one task finds its files and only counts the
  rows: minutes, up to 2 h on Rorqual's slow /scratch, hence 3:00 there) and `--spectra-array <the missing tasks>`
  (`0` when the spectra are complete: a 10-s task, so that the clean job has its dependency).
- A key whose event set is not on the cluster comes after the set's events job (`--events-only`, its ID in a shell
  variable, then `--after $ID` for the chains that use it): run a chain line in the same shell as its set's `EV_...=`
  line, or paste the ID in place of the variable (an empty variable makes `--after` swallow the next option and
  `run_key.sh` stops with "unknown option"). A uniform shower draws its M from its Z shower's first seed files, so
  its events job needs the Z set there first (`--after-any` when both are new in one file).
- The clean step at the end of a chain deletes the key's features, not its event set: event sets are deleted by
  hand (Nibi needs it).
- The GPU limits (spectra 0:45, 1:00 for V6D10; KRR 3:00, 6:00 above 400 columns, 12:00 for V6D10) are about twice
  the measured run times, so that Slurm backfills the jobs: with longer limits they waited a day on every cluster
  while 20- to 40-minute jobs started. Measured: a spectra task 15 to 25 min (30 min once on Rorqual's slow
  /scratch: V5D10 keys whose files sit on one slow disk server there timed out at 0:30), a KRR 46 to 94 min at
  efpV3D20 (1:36 for the alpha_s = 0.05 Z shower, whose near-duplicate 3-parton events make the KRR redo draws).
- Fir: every job gets `--exclude=fc10611,fc20632` (a GPU cupy cannot see; a node that fails every job in 2 s).
- Nibi's /scratch quota is 1 TiB: at most 3 keys of efpV3D20 at a time (176 GB of features each), and delete the
  event sets of finished keys as you go. Rorqual's scratch holds 20 TB, Fir's 8 TB. Rorqual and Nibi cap a user at
  1000 submitted jobs, array tasks counted.
- Group D: `resume_D.sh` mixes the three clusters (each comment says which; keys.tsv has the column). Its commands
  top the event sets of group C up to the M needed (`--events-only` with `--M 7`, or 5 at alpha_s = 0.05); a set
  that is not on the cluster yet is made by that job. Never run a D events line while C's events job for the same
  set is live (two jobs would write the same seed files): run it after that job has ended, or add
  `--after-any $EV_<set>` with the variable of the C file. The events-time and the number of seed files were sized
  with a multiplicity model that holds for running alpha_s; a fixed-coupling shower at 0.1365 is about three times
  shorter (mean final multiplicity 5.6 against 17 in the model), so at fixed alpha_s = 0.1365 the top-ups to M = 7
  need about 3 times the planned seed files (about 2200 files, 165 GB per set): raise `--events-time` there.

## Files

- `keys.tsv`: every key (tag, group, priority, cluster, done or left, its last campaign status, what is there).
- `resume_rorqual.sh`, `resume_fir.sh`, `resume_nibi.sh`: the commands of groups B and C, per cluster.
- `resume_D.sh`: the commands of group D.
