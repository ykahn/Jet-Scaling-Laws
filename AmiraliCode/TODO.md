# AmiraliCode reorg: running to-do list

Amir (2026-12-11): "rn we're going through stuff methodically and configuring and organizing. some bits and pieces
may come up for later. so we'll put them cleanly into one list." Items in the order they came up; each with where
it came from and its state.

1. **`thrust` carries "# TODO: check"** (targets.py, line 6): the exact thrust over the 2^(M-1) sign choices has
   never been checked against an independent computation. For the final check.
2. **Old event files** have the old names (`Zqq_E91.188_as0.1365_run_n100000_seed<k>.npz`, seeds 1-56 and
   2001-2660); regenerate under the new layout at the final check (his option A), or rename: decide then.
3. **`CHUNK_BYTES` in the feature code** (256 MiB): a chosen budget, not measured; test a larger chunk at the final
   check if wanted (matters only at M >= 5).
4. **A README with the call tree** at the very end (Amir, 2026-12-11, on the call tree of run_all: "ok this is just
   amazing :)! lets put it in a readme at the very end."): the tree as sent (roadmap "The call tree"), updated to the
   final file names, in `AmiraliCode/README.md`.

5. **A better numerical uncertainty for rho** (Amir, 2026-12-10, in the rho comment: "We might add a better numerical
   uncertainty term later"): the floor P EPS in cholesky_train_gpu is preliminary; the measured noise of the smallest
   rho was about 60 times it (the KRR speed study's column-permutation yardstick).
6. **If `info > 0` ever fires** in cholesky_train_gpu (Amir, 2026-12-09): "we will together implement the code that
   'remove that data point. If happens again in same spectrum do it again' and see what happens in live time."
7. **Noise thresholds in units of EPS** (Amir, 2026-12-09, "as one of our final clean up tasks"): check that every
   threshold is written with EPS: standardizer's 1e-12, window's 1e-9 in the post-processing, the rho floor (done).

## Done

- `make_events`' last batch overshooting by up to one batch of seeds: harmless, the layout uses only the rows it
  needs and the extra seed files sit unused (Amir, 2026-12-11: "we can let it create extra events").

- `EFP_Vvertex_features_generation.py` (asked 2026-12-11 at make_features; written by an agent in
  `efp/work/amiralicode-reorg-2026-12-11/drafts/FeatureGeneration/`, 42 tests; Amir, 2026-12-11: "this looks great. i
  confirm it"). Goes into FeatureGeneration/ with the file split (step 3).
