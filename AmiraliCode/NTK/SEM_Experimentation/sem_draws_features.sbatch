#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_sem_draws_features
#SBATCH --array=0-39
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=../../data/logs/%x-%A_%a.out
# UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at; this code has not been reviewed.
# The features (efpV3D20, M = 3) and thrust labels of group g = the array index: the events of seeds 1001 + 12 g, ...,
# 1012 + 12 g, by the scripts that made the production runs' files. Output: data/sem_draws/features/efpV3D20/g<g>_M3.npy
# and data/sem_draws/targets/thrust/g<g>_M3.npy. Submit from this folder, after sem_draws_events.sbatch
# (--dependency=afterok:<its id>).
set -euo pipefail
source ../../rorqual_env.sh
G=$SLURM_ARRAY_TASK_ID
EVENTS=$(printf "../../data/sem_draws/events/Zqq_E91.188_as0.1365_run_n100000_seed%d.npz " $(seq $((1001 + 12 * G)) $((1012 + 12 * G))))
python ../../FeatureGeneration/EFP_3vertex_features_generation.py --events $EVENTS --M 3 --name g$G \
    --out-dir ../../data/sem_draws/features
python ../../TargetFunctions/targets.py --events $EVENTS --M 3 --name g$G --target thrust \
    --out-dir ../../data/sem_draws/targets
