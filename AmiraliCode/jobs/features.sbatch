#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=features
#SBATCH --array=0-15
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=../data/logs/%x-%A_%a.out
# The key's features and targets, one file per seed file: task i of 16 does the seed files i, i + 16, ... Submit from
# this folder, after events.sbatch (--dependency=afterok:<its id>).
set -euo pipefail
source rorqual_env.sh; source key.sh
cd .. && python pipeline.py --steps features targets --part $SLURM_ARRAY_TASK_ID 16 $KEY
