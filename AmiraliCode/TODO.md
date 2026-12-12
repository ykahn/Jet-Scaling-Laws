# AmiraliCode: to-do list

Amir (2026-12-11): "rn we're going through stuff methodically and configuring and organizing. some bits and pieces
may come up for later. so we'll put them cleanly into one list." Three sections; each item says where it came from.

## Must do

(nothing at the moment)

## Would be nice to do

1. **`CHUNK_BYTES` in the feature code** (256 MiB): a chosen budget, not measured; test a larger chunk if wanted
   (matters only at M >= 5).
2. **A better numerical uncertainty for rho** (Amir, 2026-12-10, in the rho comment: "We might add a better numerical
   uncertainty term later"): the floor P EPS in cholesky_train_gpu is preliminary; the measured noise of the smallest
   rho was about 60 times it (the KRR speed study's column-permutation yardstick).
3. **Unbuffered job logs**: `export PYTHONUNBUFFERED=1` in `jobs/*.sbatch`, so that a log fills while the job runs
   (full check, 2026-12-11).
4. **Features and targets inside the events job** (`--steps events features targets`, about 1 min more): the 16
   two-minute array tasks of `features.sbatch` are below the Alliance's one-hour guideline (full check).
5. **Atomic writes**: save to a `.part` name and rename, so that a job killed mid-write leaves no truncated file that a
   rerun skips (full check; also noted 2026-12-10).
6. **Cache `standardization(key)`**: recomputed three times per sample pair, about a third of the spectra job (full
   check; the 15-minute spectra job would take about 10).
7. **Features on CPU nodes only**: on an H100 node's CPU the EFPs differ in the last bit (MKL), so `features.sbatch`
   stays a CPU job (full check).

## Will do when the error or the need announces itself

1. **If `info > 0` ever fires** in cholesky_train_gpu (Amir, 2026-12-09): "we will together implement the code that
   'remove that data point. If happens again in same spectrum do it again' and see what happens in live time."
2. **Noise thresholds in units of EPS** (Amir, 2026-12-09): check that every threshold is written with EPS:
   standardizer's 1e-12, window's 1e-9 in the post-processing, the rho floor (done).
