# perimeter_jobs: one run on Perimeter's cluster, for the Claude that runs it

You are asked to run one set of jobs on Perimeter's cluster (Symmetry) and send back the results. This
file is all you need: what the run is, how to set it up, how to test it, how to start it, how to watch it and what
to send back. Everything it names is in this folder or in `AmiraliCode/`, the folder above it. `AmiraliCode/README.md`
describes the code itself; you do not need it to do this run.

Speed matters: the whole run takes about a day and a half once it starts, and its results are waited for. So set up,
test, start, and tell your user at the four points listed under "What to tell your user".

## The run

Events: Z → u ū showers from Pythia at two energies, 1 TeV and 10 TeV, taken when they have 3 partons. Each event
has a feature vector, of one of two kinds (`efpV3D20`, 337 numbers; `Q2048`, 1365 numbers), and three labels: thrust,
C-parameter and sphericity. Two energies and two kinds of features make four *keys*. For each key the run does two
things, on the same events:

1. **The networks** (first priority). Finite-width networks trained to predict C-parameter, and others trained to
   predict sphericity, from the features: 17 training sizes from 1 to 10⁴ events, 10 draws of events, 10 networks per
   draw. That is 1,440 tasks, the lines of `tasks_C_sphericity.txt`, each about 10 minutes of one GPU. (Thrust is
   trained elsewhere.)
2. **The KRR** (second priority). Kernel ridge regression without a ridge on the same features, for thrust,
   C-parameter, sphericity and a random target: 2000 draws with up to 10⁴ training events and 200 draws with up to
   10⁵. One job per key.

Before both, the data is made here: the events, their features and their labels.

| step | job | where it runs | time | 
|---|---|---|---|
| test | `test_gpu.sbatch` | one GPU | 10 minutes |
| data, per energy | `data.sbatch` | one whole CPU node | about 1 hour on 64 cores |
| networks | `nn_worker.sbatch`, 7 jobs, later 8 | one GPU each | about 230 GPU-hours in all: 30 to 35 hours |
| KRR, per key | `krr.sbatch`, 4 jobs, one after another | one GPU | 1 to 10 hours each, 10 to 17 hours in all |

The times were measured on H100 GPUs and on nodes with 192 cores, and scaled.

Disk: **1.7 TB** (1.55 TiB): the events 0.55 TB, the features 1.06 TB, the networks' event files 0.03 TB, the
results a few GB, in about 30,000 files. Everything is written under `AmiraliCode/data/`. A GPU job needs 64 GB of
host memory; the KRR was run on GPUs with 80 GB of memory.

## Rules

- What you may change: `site.sh`; the `--time` in a job file's header; a version in a requirements file that
  cannot be installed (not Pythia's). Nothing else: not the code, the task file, or the key flags inside the job
  files. The results are laid next to results made elsewhere with exactly these.
- If a check below fails, stop and tell your user what failed, with the lines of the log. Do not work around a
  failed check.
- Do not delete anything under `AmiraliCode/data/` unless this file says you may.
- Every job can be submitted again as it is: each step skips what is already done, and a network that was cut
  resumes from its checkpoint. One exception: a data job whose events you deleted (see "If something is in the
  way") must not be submitted again, since it would make the events again.
- Run `./submit.sh all` once. If it stops with "sbatch refused", it has cancelled what it had submitted: fix
  `site.sh` and run it again. Never run it while its jobs are in the queue.

## Setting up

1. **The data folder.** `AmiraliCode/data` must be on a file system with 1.7 TB free that the compute nodes can
   read and write fast (the cluster's scratch or project space). If the repository is not on one, make the folder
   there and link it: `ln -s /path/on/big/disk/jsl_data AmiraliCode/data`. Check the quota first, also the quota
   on the number of files (the run writes about 30,000). If there is less than 1.7 TB, see "If something is in the
   way" before you start.
2. **`site.sh`**, the cluster's settings. Find out, with `sinfo -o "%P %l %D %c %m %G"` and `scontrol show node
   <the GPU node>`:
   - the partition of the CPU nodes and of the GPU node, and their time limits (the public documentation says: one
     queue `defq`, up to 7 days; one GPU node with 8 H200 GPUs);
   - how one GPU is asked for (`--gres=gpu:1`, `--gpus=1`, ...), whether an account is needed (`--account=...`),
     and whether a user may hold all 8 GPUs at once: set `N_GPUS` to what you may hold;
   - the cores and memory of the GPU node: a GPU job needs 8 cores and 64 GB of host memory; if the node has fewer
     than 64 cores, give each job the node's cores divided by 8;
   - the cores and memory of a CPU node: `WORKERS` = its cores, as long as that many times 2.5 GB fits in its
     memory; `WORKERS_Q` = as many as fit at 4 GB each, at most its cores. The data job must get the node's whole
     memory: `--mem=0` asks for it on most Slurm setups; check with `scontrol show job <id>` once it runs;
   - whether Python 3.12 and CUDA come from modules: then put the `module load` line in `modules()`.
   Check the GPU options with `srun $GPU_OPTS nvidia-smi` (after `source site.sh`).
3. **The environments**: `bash setup_envs.sh`, on a node with internet access. It builds three Python 3.12
   environments from the `requirements_*.txt` files: `cpu` (numpy, scipy, Pythia), `krr` (cupy), `nn` (torch).
   - `pythia8mc` must be 8.317.2. For the other packages, if a pinned version cannot be installed, take the nearest
     one and say so in your report.
   - `requirements_krr.txt` and `requirements_nn.txt` say in their headers what to change if the GPU node's
     driver or CUDA does not fit the pinned packages. The test below tells: it fails if cupy or torch finds no GPU.
   - If the cluster has no Python 3.12, install one without root (for example with `uv python install 3.12`) and
     name it: `PYTHON=/path/to/python3.12 bash setup_envs.sh`.

## The test

`./submit.sh test` submits `test_gpu.sbatch`: about 10 minutes on one GPU. Its log, `AmiraliCode/data/logs/
test-gpu-<job>.out`, must end with `ALL TESTS PASSED`. It runs, in order:

- `check_cpu.py`: Pythia makes 2000 events and compares them with ours. It says whether Pythia makes our events
  here too (the same seeds giving the same showers) or other events of the same kind; both pass. Copy that line
  into your report: we want to know which.
- cupy factorizes a matrix on the GPU, and the KRR's modules import.
- torch finds the GPU (if not, the torch build does not fit the driver: `requirements_nn.txt`'s header).
- the code's own selftests (`nn_stop.py selftest`, `nn_gpu.py selftest`), which print `selftest passed`.
- `check_trainer.py`: two networks of the production's shape on made-up events, whose results we know (why each
  is taken and its test error). It also prints the milliseconds per training step: 0.9 ms with 10 events and 2.3 ms
  with 1000 on an H100. Copy those two numbers into your report: they tell how long the run
  will take here.

Nothing else is submitted until this passes.

## The run

`./submit.sh all` submits everything, chained:

- two data jobs, one per energy, side by side on two CPU nodes. Each ends with `check_data.py`, which compares the
  labels' means with ours and counts the files; if it fails, the job fails and nothing after it starts;
- once both have ended well: 7 network workers (`N_GPUS` − 1), which take the lines of `tasks_C_sphericity.txt` in
  order, and on the last GPU the four KRR jobs, one after another: 1 TeV `efpV3D20` first, then 10 TeV `efpV3D20`,
  1 TeV `Q2048`, 10 TeV `Q2048`;
- after the last KRR job, one more worker on that GPU.

A worker ends by itself when no line is left, or after a line of its own has failed. The run is over when
`./status.sh` ends with `COMPLETE`: all 1,440 tasks done, none failed, and 8 KRR files for each of the four keys.
An empty queue is not enough: if the queue is empty and the verdict is `NOT COMPLETE`, see "Watching".

## Watching

`./status.sh` prints the jobs, the network tasks done of 1,440, the failed lines with the end of their logs, the
KRR files per key (8 when a key is complete), the last line of each data and KRR log, and the verdict, `COMPLETE` or
`NOT COMPLETE` with what is missing. Look twice a day, and once about an hour after the start.

- **The data check.** Each data log ends with one `ok` line per check, then `PASS`, then `done`.
- **The first KRR job** (1 TeV `efpV3D20`, about an hour after the data): its log ends with `check_krr.py`'s table,
  which compares its losses with ours from other events of the same kind. Its last line counts the numbers "to look
  at". None, or a few among C-parameter and sphericity, is the expected result; any for thrust or K-random is not:
  tell your user, and let the run go on meanwhile.
- **KRR at 10 TeV** replaces a few hundred degenerate training events and redoes those draws: its log says so, and
  that is expected. A KRR job saves a set of draws only when the set is complete, so a job that is cut loses the
  unfinished set: resubmit it with `./submit.sh krr <ecm> <features>`.
- **A failed line** (a network task whose trainer ended with an error) is recorded and left alone, and the worker
  that ran it ends, so one GPU goes idle. Its log is `data/logs/nn/tasks_C_sphericity/line<n>.out`. Read the log
  and fix the cause if it is the cluster's (a full disk, a lost GPU). Then delete
  `data/NN/queue/tasks_C_sphericity/failed/<n>` and run `./submit.sh workers 1`: the running workers do not go
  back to an earlier line, the new one takes it. Several failed lines with the same error in the code: stop and
  tell your user.
- **A worker that died** without Slurm's signal (a node failure) leaves its lines claimed. When workers have died:
  `bash ../jobs/nn_release_stale.sh tasks_C_sphericity.txt`, then `./submit.sh workers <n>` for as many as died.
- **Time limits.** The workers ask for 3 days, the KRR jobs for 1 day each, the data jobs for 8 hours. If the
  cluster allows less, lower the `--time` in the job file's header; workers that reach their limit give their lines
  back, and `./submit.sh workers <n>` sends new ones.
- **The queue is empty and the verdict is `NOT COMPLETE`.** Tasks not done: `bash ../jobs/nn_release_stale.sh
  tasks_C_sphericity.txt --none-running` (frees the lines of dead workers), handle the failed lines as above, then
  `./submit.sh workers <n>`, n the GPUs you may hold. KRR files missing for a key: `./submit.sh krr <ecm>
  <features>` for that key. Never send more workers than there are free GPUs.

## Sending back

When `./status.sh` says `COMPLETE` (and also before, if asked: it packs what is there): `bash pack.sh`. It writes
the networks' summaries and `AmiraliCode/perimeter_results.tar.gz`, about 60 MB: the KRR files, the summaries, the
logs. Give it to your user. `bash pack.sh --networks` also writes `perimeter_networks.tar`, a few GB, with every
network's own file (its training loss at every step and its curves): it is wanted too. Make it at the end, and ask
your user how to send it.

Leave `AmiraliCode/data/` as it is until your user says it can go.

## What to tell your user

1. After the test: passed or not; `check_cpu.py`'s line on whether the events are ours; the two times per step.
2. After the data jobs (about an hour after `./submit.sh all`): the `ok` lines and `PASS` of both.
3. After the first KRR job: `check_krr.py`'s table.
4. At the end: `perimeter_results.tar.gz`, `./status.sh`'s output, and anything you changed (versions, time limits,
   number of GPUs).

In between, if asked: `./status.sh`'s counts. At 7 to 8 GPUs about 45 tasks finish per hour.

## If something is in the way

- **Less than 1.7 TB of disk.** Once a data job has ended with `PASS`, its events are not read again, and you may
  delete that energy's `data/events/Zuu_E<ecm>.0_as0.1365running_massive/` (then never submit that data job
  again). What is left for the rest of the run is 1.1 TB.
  - With 1.4 to 1.7 TB: do not run `./submit.sh all`. Run one energy at a time: `./submit.sh data 10000`; after
    its `PASS` delete its events; `./submit.sh data 1000`; after its `PASS` delete its events; `./submit.sh train`.
    The peak is 1.4 TB.
  - With less than 1.4 TB the run does not fit as it is, because the KRR reads all the features of both energies:
    stop and tell your user how much there is.
- **Fewer GPUs than 8**, or others use them: set `N_GPUS`; the run only takes longer (230 GPU-hours for the
  networks, about 15 for the KRR).
- **A data job is cut or fails** (time limit, node failure, memory): the jobs that wait for it will never start.
  Cancel them (`scancel` the worker array, the KRR jobs and the last worker that `./submit.sh all` printed), submit
  `./submit.sh data <ecm>` again, which goes on where it stopped, and when both data jobs have ended with `PASS`
  run `./submit.sh train`.
- **A data job runs out of memory**: lower `WORKERS` (or `WORKERS_Q` if it was in the Q2048 step) and submit it
  again.
- **The compute nodes cannot write to `$HOME`**: point the caches elsewhere in `site.sh`'s `modules()`, for
  example `export CUPY_CACHE_DIR=/scratch/$USER/.cache/cupy XDG_CACHE_HOME=/scratch/$USER/.cache`.
- **A KRR job reads slowly** (minutes between the draws its log prints, the GPU idle): it is the file system; let
  it run, its time limit is long.

## The files

| file | what it is |
|---|---|
| `site.sh` | the cluster's settings: the one file to edit |
| `setup_envs.sh`, `requirements_cpu.txt`, `requirements_krr.txt`, `requirements_nn.txt` | the three Python environments |
| `submit.sh` | submits the jobs: `test`, `all`, and the single steps `data`, `train`, `workers`, `krr` |
| `test_gpu.sbatch`, `check_cpu.py`, `check_trainer.py` | the test |
| `data.sbatch`, `check_data.py` | one energy's data and its check |
| `nn_worker.sbatch`, `tasks_C_sphericity.txt` | a network worker and the 1,440 tasks (written by `../jobs/nn_tasks.py`; C-parameter first, then sphericity; inside a target draw by draw) |
| `krr.sbatch`, `check_krr.py` | one key's KRR and its table |
| `status.sh`, `pack.sh` | where the run stands; the results to send back |
| `reference.json` | our numbers that the checks compare with |
| `../jobs/perimeter_nn_env.sh` | read by `../jobs/nn_worker.sbatch`: `site.sh`'s network environment |
