#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_draws
#SBATCH --array=0-1
#SBATCH --time=1:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../data/logs/%x-%A_%a.out
# Amir's default KRR draws (2026-12-11), one H100 per set: task 0, 2000 draws of p_max = 1e4 from groups 0-33 (about
# 59 draws each, so 6 spare); task 1, 200 draws of p_max = 1e5 from groups 34-54 (10 each: groups 34-53 are read,
# 54 is spare); 1e4 test events per draw. About 5 and 35 min. Submit from this folder, after
# KRR_draws_features.sbatch (--dependency=afterok:<its id>).
set -euo pipefail
source ../rorqual_gpu_env.sh
case $SLURM_ARRAY_TASK_ID in
    0) python KRR_draws.py --p-max 10000 --n-test 10000 --groups $(seq 0 33) --n-draws 2000 ;;
    1) python KRR_draws.py --p-max 100000 --n-test 10000 --groups $(seq 34 54) --n-draws 200 ;;
esac
