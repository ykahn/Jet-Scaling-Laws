#!/bin/bash
#SBATCH --job-name=nn-worker
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:TERM@240
#SBATCH --output=../data/logs/%x-%j.out
# One worker of the networks on one GPU (site.sh: GPU_OPTS), from this folder:
#   sbatch $GPU_OPTS --array=1-<jobs> nn_worker.sbatch [task file]      tasks_C_sphericity.txt if absent; submit.sh does it
# It is ../jobs/nn_worker.sbatch with one trainer, run in that file's place (exec, so that Slurm's signal before the
# time limit reaches it): the workers take the lines of the task file in order until none is left, and that file's
# header says how lines are claimed, given back and resumed. A job whose torch finds no GPU stops at once: it would
# train on the CPU, a thousand times slower.
( cd "$SLURM_SUBMIT_DIR" && set +u && source site.sh && env_nn && python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" ) \
    || { echo "nn_worker.sbatch: torch finds no GPU in this job" >&2; exit 1; }
export CC_CLUSTER=perimeter   # ../jobs/nn_worker.sbatch then reads ../jobs/perimeter_nn_env.sh, which reads site.sh
TASKS=$(realpath "$SLURM_SUBMIT_DIR/${1:-tasks_C_sphericity.txt}")
cd "$SLURM_SUBMIT_DIR/../jobs" && exec bash nn_worker.sbatch "$TASKS" 1
