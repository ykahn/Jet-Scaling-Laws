#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_sem_draws
#SBATCH --array=0-2
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../../data/logs/%x-%A_%a.out
# UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at; this code has not been reviewed.
# sem_draws.py, one H100 per test size N_T (Amir: the most draws possible in less than an hour): task 0, N_T = 1e4,
# groups 0-21 (up to 220 draws); task 1, N_T = 1e5, groups 22-33 (up to 60); task 2, N_T = 1e6, groups 34-39 (up to
# 6). N_T = 1e7 is left out: one draw takes about 1.6 h. Submit from this folder, after sem_draws_features.sbatch.
set -euo pipefail
source ../../rorqual_gpu_env.sh
case $SLURM_ARRAY_TASK_ID in
    0) python sem_draws.py --n-test 10000 --groups $(seq 0 21) ;;
    1) python sem_draws.py --n-test 100000 --groups $(seq 22 33) ;;
    2) python sem_draws.py --n-test 1000000 --groups $(seq 34 39) ;;
esac
