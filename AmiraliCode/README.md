# AmiraliCode

NTK spectra and kernel-regression learning curves of jet events. One function does everything for one event type:
`run_all(key, targets=...)` in `pipeline.py`, with `key` a dict of the physics choices (`keys.py`): the process, energy,
alpha_s and quark masses of the Pythia events, M, the feature set, the network's depth, whether the standardized
feature vectors are normalized (`normalize`: none, 1 or sqrt(n0)) and its bias variance (`sb2`). The targets are not
part of the key: a run computes any of thrust, C-parameter, sphericity (labelled targets, `targets.py`) and K-random
(`--targets`; all four by default), all of them from one eigensolve per sample and one Cholesky factorization per KRR
draw, each into its own folder. Everything else is what it calls. The finite-width networks trained on a key's
events have their own steps, `nn_pipeline.py`: "The networks", below.

## The call tree

```
run_all(key)                                          pipeline.py
├─ make_events(key, n_rows)                           seed files of 1e5 Pythia events until the row table is full
│  └─ generate_seed → gen_Zqq.generate, save         Z → q q̄ with a parton shower; the partons after each emission, up to SNAPSHOT_MAX = 12 partons; alpha_s forced (make_pythia)
├─ make_features(key)                                 one feature file per seed file
│  └─ features_of_seed → EFP_Vvertex_features_generation.efps_chunked → efps → graphs, measure   (V = 3: EFP_3vertex_...)
│                       Q<nq>: qvectors.qvectors → q_vector_features.qvec_one
├─ make_targets(key, labelled)                        one label file per seed file and labelled target
│  └─ targets_of_seed → targets.TARGETS[target]       thrust, c_parameter, sphericity → targets/<target>/
├─ save_spectra(key, N, s)                            the sample and its half, standardized (keys.standardized_rows)
│  ├─ spectrum.reduce_gpu(X)                          one dense reduction per matrix
│  │  ├─ ntk_gpu.kernel_full_gpu → ntk_gpu            K(x_i, x_j) on the GPU: K's lower triangle, n × n in memory
│  │  └─ spectrum.sytrd_gpu                           K = Q T Qᵀ, T tridiagonal (cuSOLVER); Q's reflectors stay in K's memory
│  ├─ spectrum.all_eigenvalues (LAPACK sterf, CPU)    all n eigenvalues of K, divided by n (λ_k) → spectra/L4_N<n>_s<s>.npy
│  ├─ spectrum.qt_vector_gpu                          Qᵀ Y on the GPU, one labelled target per column of Y; then K's memory is freed
│  ├─ spectrum.target_powers (LAPACK stemr, CPU)      p_j = (z_j · Qᵀy)² / n from T's eigenvectors z_j, in index ranges (stemr_cuts), every column at once
│  └─ spectrum.tail_sum                               T(k) = Σ_{j ≥ k} p_j → tails/<target>/; K-random: p_j = λ_j → tails/K-random/
├─ save_krr_draws(key, p_max, n_draws)                one set of KRR draws; a degenerate training event (krr_gpu.DegenerateEvent) is replaced by a row of the standardization block (replacement_row) at the same position and the draw redone
│  ├─ draws → keys.draw_slices, standardized_rows     each draw's training and test rows
│  ├─ read_ahead                                      the next draw read while the GPU works
│  └─ krr_gpu.krr_gpu(X_train, Y_train, X_test, Y_test, depth, sb2, targets)   Y: one label array per labelled target
│     ├─ checkpoints                                  the P' grid, 60 per decade
│     ├─ cholesky_train_gpu → kernel_panels_gpu, potrf_gpu      K_P = L Lᵀ in panels; rho
│     ├─ train_labels_gpu → forward_solve_gpu                   Z = L⁻¹ Y, one column per labelled target
│     └─ test_errors_gpu → ntk_gpu, forward_solve_gpu           each test event's e² at every P', every target
│        → L(P') per draw → krr/<target>/L4_P<p_max>_NT<n_test>_gpu.npz (keys.krr_file), one file per target
├─ plots.ntk_r_krr.save_all(key)                     the figures and the exponent tables → plots/{pdf,png}/NTK-r-KRR/<ev>/…
└─ remove_features(key, targets)                     the clean step (not in STEPS): deletes the key's features once every spectrum file, and every tail and KRR file of the targets, exists

post_processing.py, beside it: load_spectra, spectrum_mean, richardson_*, the plain fits fit_alpha, fit_r, fit_gamma (exponent
and intercept of one curve), the exponents of the mean curve with their two uncertainties alpha_with_uncertainties,
r_with_uncertainties, gamma_with_uncertainties (each the triple (value, u_samples, u_fit)), and their local versions on the
windows of window_centres: local_alpha (a(k)), local_r (r(k)), local_gamma (γ(P')); the trusted range: local_alpha_samples,
moving_average, departure, deviation, spectrum_departure, alpha_departure, trusted_range (k* and (N_BIG / N_SMALL) k*); load_tails, load_krr_draws, krr_table,
KRR_final_loss_fn (L(P') and its SEM over the draws).
```

## The files

| file | holds |
|---|---|
| `keys.py` | the key, `event_name`, `kernel_name`, `paths`, the sizes of the study (globals), the row table (`layout`, `sample_slices`, `draw_slices`), the readers (`read_rows`, `standardization`, `normalize_rows`, `standardized_rows`), the command-line flags |
| `ntk_gpu.py` | the NTK: its recursion (module docstring), `EPS`, `SW2`, `SB2`, `ntk_gpu`, `ntk_diag`, `kernel_panels_gpu` (KRR), `kernel_full_gpu` (the spectrum) |
| `spectrum.py` | the dense eigensolver: `spectrum_gpu` (all eigenvalues), `reduce_gpu`, `sytrd_gpu`, `all_eigenvalues`, `qt_vector_gpu`, `target_powers` (dstemr in index ranges, `stemr_ranges`, `stemr_cuts`), `tail_sum` |
| `krr_gpu.py` | one KRR run: `krr_gpu`, `checkpoints`, `cholesky_train_gpu`, `potrf_gpu`, `train_labels_gpu`, `forward_solve_gpu`, `test_errors_gpu` |
| `pipeline.py` | `run_all`, the `make_*` and `save_*` steps, the command line |
| `post_processing.py` | reading the saved files; the means, SEMs, Richardson extrapolations; the fits and local exponents, each with its two uncertainties (over the samples, of the fit); the pooled KRR loss |
| `gen_Zqq.py` | Pythia: `settings`, `generate` (final state and the snapshots after each emission, up to `SNAPSHOT_MAX` partons), `save` |
| `gen_uniform.py` | uniform events: `generate` (RAMBO at a fixed M), `generate_shower` (M drawn from a Z shower's final multiplicities), `save`, `save_shower` |
| `EFP_Vvertex_features_generation.py` | the EFPs of multigraphs with at most V vertices and D edges, optionally without the graphs that cannot be M-coloured; V = 3 is passed to `EFP_3vertex_features_generation.py` |
| `qvectors.py` | the feature set `Q<nq>` (any nq): `qvectors`, the Q-vectors of a set of M-particle events, the columns that are 0 for every M-particle event dropped (`first_column`) |
| `q_vector_features.py` | Steven's `qvec_one` (the Q-vector of one event: nq quantiles of the energy-weighted distribution of the angles between its particles) and `qvec` (several events), taken from `StevensCode/Make_Features.ipynb` |
| `targets.py` | the labelled targets: `thrust`, `c_parameter` (Eq. (10) of arXiv:1411.6633, for massive partons), `sphericity` (arXiv:hep-ex/9511011; `sphericity_aplanarity_planarity` gives aplanarity and planarity too), `TARGETS` |
| `split_krr_layout.py` | splits the KRR files of the layout before 2026-12-16 (every target in one file, in the folder of the key's old `target` field) into one file per target (`--yes` to act; a dry run without it) |
| `ETC/LEGACY_ntk_cpu.py`, `ETC/LEGACY_krr_cpu.py` | the CPU NTK, spectrum and KRR on the old event layout; nothing live imports them (`ntk_gpu` = `ntk` bit for bit; the GPU KRR = the CPU KRR to rounding) |
| `ETC/LEGACY_spectrum_krylov.py` | the block-Krylov top-N/30 spectrum, the CPU full spectrum and the tails from eigenvectors, with their pipeline steps, as they ran until 2026-12-12; a record, not imported by anything |
| `jobs/` | the sbatch files (`events`, `features`, `spectra`, `krr`, `clean`), the key they pass (`key.sh`), the environments of each cluster (`<cluster>_env.sh`, `<cluster>_gpu_env.sh`), and `run_key.sh`, which submits one key's whole chain; the networks' job files are in "The networks" |
| `perimeter_jobs/` | one run on Perimeter's cluster, complete: the data of the Zuu keys at 1 TeV and 10 TeV, their C-parameter and sphericity networks and their KRR, with the cluster's settings in one file, checks against reference numbers, and `readmeForClaude.md`, the instructions |
| `ETC/` | the LEGACY files and the experiments as they were run (SEM_Experimentation, Richardson_Exploration, the whitened-ridge notebooks, the old spectrum-plot notebook `NTK_spectrum_plots.ipynb`). Records: their imports point at the old layout, and they do not run as they are |
| `plots/ntk_r_krr.py` | the figures of a key: the departure figure (k* and the trusted ranges), then one panel each: the NTK spectrum (with and without its fit) and a(k), up to their trusted ranges, and the two side by side, the r plot and r(k) per target, the KRR learning curve and γ(P'), the local exponents of the three laws on one axis, the two uncertainties of each local exponent; the exponent tables; `save_all` |
| `plots/style.py` | the figures' look: printed size, colours, the banded legend handle; `save` (a figure to `pdf/`, `png/` and `by-plot-type/`) |
| `plots/pdf/`, `plots/png/` | the saved figures, the exponent tables among them (one tree of PDFs, the same tree of PNGs): `NTK-r-KRR/<event name>/M<M>_<features>_<kernel>_L<depth>/{NTK, r/<target>, KRR, exponents, misc}/` |
| `plots/by-plot-type/` | the same PNGs, one folder per plot type (`ntk-spectrum/`, `ntk-departure-4-panels/`, `r-plot-thrust/`, …; `PLOT_TYPES` in `plots/ntk_r_krr.py`), each file named `<event name>__<key folder>.png`, to compare one figure across keys |
| `plots/<narrative>/` | a narrative's own figures, .pdf and .png side by side, outside the folders above: `plots/GaussianAndCov/<event name>/<key>/` (`plots/ntk_vs_gaussians.py`), `plots/NN/<event name>/<key and network>/<target>/` (`plots/nn.py`) |
| `notebooks/NTK-r-KRR.ipynb` | the same figures for a list of keys, with fit windows chosen live, and a table of the exponents |

A job: `python pipeline.py --steps spectra --process Zqq --ecm 91.188 --alpha-s 0.1365 --alpha-s-running --massive --M 3
--features efpV3D20 --depth 4 --normalize none --sb2 0.1 --targets thrust C-parameter sphericity K-random`. A CPU job never imports cupy, and a GPU job never imports Pythia: the GPU modules and
Pythia are imported inside the steps that need them.

## The data

`data/<stage>/<event name>/M<M>/<features>/<kernel>/<target>/…`: each stage's folder is named by the key fields it
depends on, and by the target for the stages that depend on one (`Mshower` for the showers' final states, which have no
labelled target: `--M shower --targets K-random`). The event name is `Zqq_E91.188_as0.1365running_massive` (process, ecm, alpha_s and whether it runs,
massless or massive quarks). With massless quarks the EFPs of graphs that cannot be coloured with M colours vanish and
are dropped from the features; with Pythia's masses they are kept (`drop_noncolourable` in the EFP code). The kernel
name (`keys.kernel_name`) is the normalization and the bias variance: `std_sb0.1` (standardized only, σ_b² = 0.1,
the default), `norm1_sb0`, `normsqrtn0_sb0.1`. With `normalize` "1" or "sqrt_n0" each standardized feature vector is
scaled to that norm (`keys.normalize_rows`) before the kernel sees it.

```
events/<ev>/seed<k>.npz                        the Pythia events: the final state, and the snapshots with at most SNAPSHOT_MAX = 12 partons
features/<ev>/M3/efpV3D20/seed<k>.npy          (events at M, 337) for efpV3D20
targets/<ev>/M3/thrust/seed<k>.npy, C-parameter/…, sphericity/…   (events at M,)
spectra/<ev>/M3/efpV3D20/std_sb0.1/L4_N<n>_s<s>.npy    all n eigenvalues of K / n of sample s with n events, largest first
tails/<ev>/M3/efpV3D20/std_sb0.1/thrust/…, C-parameter/…, sphericity/…, K-random/…  T(1), …, T(n)
krr/<ev>/M3/efpV3D20/std_sb0.1/thrust/L4_P<p_max>_NT<n_test>_gpu.npz, C-parameter/…, sphericity/…, K-random/…
```

The figures: `plots/pdf/NTK-r-KRR/<ev>/M3_efpV3D20_std_sb0.1_L4/` (the PNGs under `plots/png/`) with `NTK/{departure,spectrum,local_alpha,spectrum_and_local_alpha,spectrum_fit,alpha_r_table}`, `r/<target>/{r_plot,r_local}`, `KRR/{krr,local_gamma}`, `exponents/{local_exponents,summary_table}` and `misc/uncertainties`.

The row table (`keys.py`): row i is the i-th M-particle event over the seed files in seed order. Blocks, in order:
the N_STD standardization rows; the NTK samples (for each N in NTK_SIZES, NTK_SAMPLES samples of N rows, each followed
by its half of N/2); the KRR draws (for each (p_max, n_draws) in KRR_DRAWS, n_draws draws of p_max training rows then
KRR_N_TEST test rows). Not every Pythia event reaches M particles (99.3% do at M = 3, 87.6% at M = 7), so
`make_events` generates seed files until the table is full.

On the clusters (Rorqual, Fir, Nibi) the large folders (events, features, targets) are links into
`/scratch/amira7/AmiraliCode/` (purged after 60 days unused); spectra, tails, krr and logs stay in `/project`.
A shower key (`--M shower`) uses the final states with at least `pipeline.SHOWER_MIN_M` = 3 partons: a shower without
an emission is the same point for every event, and repeated rows make the kernel matrix singular. `TimeShower:alphaSvalue`
is set with Pythia's `forceParm` (`gen_Zqq.make_pythia`): Pythia's own range, 0.06 to 0.25, is a guard on its tune.

A KRR draws file, `krr/…/<target>/L4_P<p_max>_NT<n_test>_gpu.npz`, holds `L_<target>` (shape (n_draws,
len(P_array))), `P_array` (the checkpoints), `seconds`, `replaced` (the degenerate training events each draw replaced),
`p_max`, `n_test`, `n_draws`, `depth`, `sb2`, `normalize`. Until 2026-12-16 one file held every target, `L_thrust` and
`L_K-random`, in the folder of the key's `target` field (`thrust` or `none`); `split_krr_layout.py` splits those. `krr_gpu` itself returns `P_array`, `P_array_coarse`, `rho`,
`L_<target>`, `SEM_L_<target>` and, with `skip_e2=False`, `e2_<target>`.

## The networks

`nn_pipeline.py`, beside `pipeline.py`, trains finite-width networks on a key's events, so that their learning curves
can be laid on the key's KRR curves. The key must have `--normalize 1 --sb2 0`: then the networks' infinite-width
kernel is the key's KRR kernel. A network is a ReLU network f of the key's depth, `WIDTH` units per hidden layer and
no biases. It is trained on a labelled target through the model g = alpha (f − f₀), f₀ being f at its start, by
full-batch gradient descent with momentum (heavy ball), until a stopping rule ends the training; the network is then
*taken* at one of its recorded steps (a fixed grid of steps, `nn_gpu.recorded_steps`): its test predictions at that
step are its result. The rule stops a network early, on its loss on validation events, or at the rounding floor of
its training loss; the KRR it is compared with is the fit without a ridge. The definitions are in the module
docstrings: the network, the model and the training in `nn_gpu.py`, the rule in `nn_stop.py`, the events, alpha and
the files in `nn_pipeline.py`.

The events: network draw d trains on the first P training rows of KRR draw d (of the set with 10⁵ training events per
draw) and is tested on that draw's test rows, so a draw's networks and its KRR fit see the same events, except where
the KRR step replaced a degenerate training event (the KRR file's `replaced`). The stopping rule reads its loss on
the training rows of KRR draw 10 + d, the validation events.

```
nn_pipeline.py --steps events <key flags>             save_events: one file per network draw, cut from the key's features and targets (so before the clean step, which removes the features)
nn_pipeline.py --steps train <key flags> --targets thrust --draws 0 --nets 0-9 --sizes 1 2 3 …     train_networks: one file per network
└─ nn_gpu.train(theta0, X, y, Xt, yt, alpha, s, fast, Xv, yv)   one network, with the learning rate s P / mu_max, until the rule takes it
   ├─ ntk, signals                                    the network's own kernel on the training events, whose top eigenvalue is mu_max (above 10⁴ events by power iteration: mu_max, top_eigenvalue)
   ├─ Linearized                                      the network's linearized model under the same optimizer (up to 10⁴ events)
   ├─ loss_and_grad → f or f_fast                     64-bit below P = 1000; from there the matrix products in 32-bit, each from three products in the GPU's fast TF32 mode (MM3)
   └─ nn_stop.stop → noise_floor_step, improved       the stopping rule on the curves so far, at every recorded step ≥ 10⁴
nn_pipeline.py --steps summary <key flags>            save_summary: per target, the stops and test errors of its networks, and the test error of each draw's averaged prediction
plots/nn.py <key flags> [--training]                  the figures → plots/NN/<ev>/M<M>_<features>_<network>/<target>/ (the learning curves need the key's KRR file of the set with 10⁵ training events)
```

| file | holds |
|---|---|
| `nn_gpu.py` | one network's training (torch): `train`, `loss_and_grad`, `Linearized`, `momentum_at`, `recorded_steps`; the kernel's top eigenvalue without the matrix (`mu_max`, `top_eigenvalue`, `kernel_times`, `layer_signals`); the network's kernel (`ntk`, `signals`); the fast products (`f_fast`, `MM3`, `mm3_parts`, `split`); the network (`f`, `dense`, `init_theta`); `selftest` |
| `nn_stop.py` | the stopping rule: `stop`, `noise_floor_step`, `improved`, `compared_with`; `selftest` |
| `nn_pipeline.py` | the steps `save_events`, `train_networks`, `save_summary` (`summary`); the networks' settings (`WIDTH`, `ALPHA_0`, `S`, the sizes, the draws and the networks per draw); the paths (`nn_folder`, `events_file`, `network_file`); the command line |
| `plots/nn.py` | the networks' figures: the gap to the linearized model and the kernel's movement against P, the learning curves next to KRR's, and with `--training` the training curves of each size |
| `jobs/nn_events.sbatch` | the events job (CPU) |
| `jobs/nn_worker.sbatch`, `jobs/nn_tasks.py`, `jobs/nn_release_stale.sh` | the workers: jobs with one GPU each, all alike, that take the lines of a task file in its order, each line a `--steps train` call, run by a trainer, a process of the job (`nn_tasks.py` writes the file). A job that reaches its time limit gives its line back, and the line's unfinished network resumes from its checkpoint in a later job. A line whose trainer fails is recorded and left alone. `nn_release_stale.sh` frees the lines of jobs that died |
| `jobs/<cluster>_nn_env.sh` | a cluster's Python environment with torch and numpy, for the two jobs: `trillium_nn_env.sh` is the one there is; another cluster needs its own (the key's own chain uses `<cluster>_env.sh` and `<cluster>_gpu_env.sh`) |

```
NN/<ev>/M3/efpV3D20/norm1_sb0_L4_W2048_alpha16_s1.5/                 <network>: the kernel name, the depth, WIDTH, ALPHA_0, S
    optimizationSchedule.txt                                           how the folder's networks are trained and stopped
    events/draw<d>.npz                                                 the training, test and validation events of draw d, standardized and normalized, with their labels
    <target>/networks/P<P>_draw<d>_net<e>.npz                          network e of draw d on P events (seed 10 d + e): its stop, its test predictions there, its curves
    <target>/summary.npz                                               per P, draw and network: the stop and the test error; per P and draw: the test error of the averaged prediction
NN/queue/<task file's name>/{claims,done,failed}/<line>                the workers' record of a task file's lines (and `tasks`, their copy of the file)
logs/nn/<task file's name>/line<line>.out                              the log of a line's trainers
```

A run on a cluster, from `jobs/` (with `../data/logs` made, as `run_key.sh` makes it):

1. The key's own chain first, with the three labelled targets among its `--targets` (the events step reads their
   label files, and the learning-curve figures the target's KRR file). Its clean job must wait until step 2 is done:
   `run_key.sh` submits it with the chain, so hold it (`scontrol hold <job>`), and release it afterwards.
2. The events, once per key: `sbatch nn_events.sbatch <key flags>` (with `--p-max 100000` after the flags if sizes
   above 10⁴ will be trained).
3. The task file, under a name of its own for each set of runs (its queue is named after it):
   `python nn_tasks.py --targets thrust --keys "<key flags>" > tasks_thrust.txt`.
4. The workers: `sbatch --array=1-20 nn_worker.sbatch tasks_thrust.txt`, any number of jobs of any length, also while
   others run. A line whose trainer fails is recorded in `failed/` and left alone; delete that file to have it taken
   again. After jobs died without Slurm's signal: `bash nn_release_stale.sh tasks_thrust.txt`.
5. At any time, also while the workers run, from `AmiraliCode/`: `python nn_pipeline.py --steps summary <key flags>`
   (numpy) and `python plots/nn.py <key flags>` (matplotlib).

## Symbols

Overloaded letters, and the names used throughout:

| symbol | meaning |
|---|---|
| `L` | the Cholesky factor of K_P (`cholesky_train_gpu`), or the loss L(P') (`L_<target>`); `depth` is written out, and `L<depth>` appears only in file names |
| `k` | a mode index (λ_k, T(k)); in `test_errors_gpu` also the kernel block k[a, i] = K(x_a, x_i); in the panel code a panel's index, with `k0` its first column; a draw's index (`draw_slices`, `draws`) and a seed file's number (`seed<k>`) |
| `n` | the number of events of a sample or its half (spectra), or of test events (KRR); `n0` the number of features |
| `N` | a sample's size (one of NTK_SIZES); `N_STD` the standardization rows |
| `P`, `P'` | the training events of a KRR draw, and a checkpoint (a training size where the loss is read) |
| `rows` | a slice of the row table (keys, pipeline); in the GPU functions, the rows of a block computed at once; in `krr_gpu` the positions of the coarse checkpoints in `P_array`; in the EFP code the events per slice |
| `rho` | rho_a = L_aa² / K(x_a, x_a): how much training event a adds to the events before it (1 new, 0 repeat) |
| `EPS` | 2⁻⁵³, float64 rounding; in `nn_stop.py` the 1% by which the stopping loss must improve |
| `SW2`, `SB2`, `sb2` | the network's weight variance σ_w² = 2 (fixed) and bias variance σ_b²; `SB2` = 0.1 is the default, the key's `sb2` is what a run uses |
| `n0` | the number of features; a key's `normalize` "sqrt_n0" scales each standardized feature vector to the norm √n0 |
| `T(k)`, `p_k` | a target's tail Σ_{j≥k} p_j and its power in mode k; for K-random p_k = λ_k |
| `λ^inf` | the Richardson extrapolation 2 λ_k(N) − λ_k(N/2) |
| `a(k)`, `r(k)` | the local exponents: minus the slope of ln λ against ln k (a local α, positive), and the slope of ln √T against ln λ, over the window k/√2 … √2 k (`WINDOW_FACTOR` = √2, `window_ranks`) |
| `u_samples`, `u_fit` | the two uncertainties of a fitted exponent (`post_processing`, "Fits and their two uncertainties"): the SEM of the fits on the single samples or draws, and the slope error of the weighted fit to the mean curve; "over the samples" and "of the fit" in the tables |
| `k*`, `trusted_range(key)` | k*: the mode from which the Richardson estimate at N_SMALL = NTK_SIZES[1] departs from the one at N_BIG = NTK_SIZES[0] (`post_processing.departure`: its deviation's moving average stays beyond 2 SEMs for a factor 2 in k); the trusted range at N_BIG is (N_BIG / N_SMALL) k*, one for the spectrum λ_k and one for the local exponent a(k); the figures of the spectra, the tails and the local exponents stop there |
| `T`, `Q`, `d`, `e` | the tridiagonal form K = Q T Qᵀ of the kernel matrix (`sytrd_gpu`): `d` its diagonal, `e` its off-diagonal; Q is kept only as Householder reflectors |
| `z_j`, `u_j` | the eigenvectors of T and of K, u_j = Q z_j; the powers use u_j · y = z_j · (Qᵀ y) |
| `alpha`, `ALPHA_0` | in the networks' files: the scale of the model g = alpha (f − f₀), alpha = `ALPHA_0` sd(target) / √(2/n0) (`nn_pipeline.alpha_of`); not the spectrum's exponent α |
| `theta`, `theta0`, `f`, `g` | a network's weights, and those at its start; the network and the model g = alpha (f − f₀) (`nn_gpu.py`) |
| `d`, `e` (networks) | a network draw (0 … 9, the KRR draw whose events it uses) and a network of that draw (seed 10 d + e); not the tridiagonal's `d`, `e` |
| `s`, `S`, `mu_max` | the networks' learning rate is s P / mu_max, s = `S`, mu_max the top eigenvalue of g's kernel at the start on the training events (saved as `mu`); in a spectrum's file name `_s<s>` is the sample |
| `V`, taken | a network's stopping loss, its MSE on the validation events, and the word for the recorded step whose test predictions are the network's result (`nn_stop.py`); in the EFP code V is the number of vertices |
| `gap`, `kernel_move` | of a network at a recorded step: the mean squared difference between it and its linearized model on the test events over its test MSE; and the relative change of its own kernel on 1000 test events since the start |

## Comments

Docstrings: a one-sentence gist (what the function returns); Inputs one line each, naming the defining function; Output
with shapes, the defining formula only where the object is created; Method at most two sentences, when not obvious;
Stops one line. Each object is defined once, where it is created, and later docstrings name it. Callers come before
callees. No numbers from checks or timings, no dates, nothing that points outside AmiraliCode. Open items: `TODO.md`.
