#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_sem_experiments
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../../data/logs/%x-%j.out
# UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at; this code has not been reviewed.
# sem_experiments.py's three experiments on one H100 (about 35 min). Submit from this folder.
set -euo pipefail
source ../../rorqual_gpu_env.sh
python sem_experiments.py
