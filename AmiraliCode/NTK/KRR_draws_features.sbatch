#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_draws_features
#SBATCH --array=0-54
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=../data/logs/%x-%A_%a.out
# The features (efpV3D20, M = 3) and thrust labels of KRR_draws.py's group g = the array index: the events of seeds
# 2001 + 12 g, ..., 2012 + 12 g (KRR_draws_events.sbatch), by the scripts that made the production runs' files.
# Output: data/draws/features/efpV3D20/g<g>_M3.npy and data/draws/targets/thrust/g<g>_M3.npy. Submit from this
# folder, after KRR_draws_events.sbatch (--dependency=afterok:<its id>).
set -euo pipefail
source ../rorqual_env.sh
# the features are large (about 3 GB per group): they go to /scratch, through the link data/draws
[ -L ../data/draws ] || { echo "data/draws must be a link to a folder in /scratch"; exit 1; }
G=$SLURM_ARRAY_TASK_ID
EVENTS=$(printf "$SCRATCH/AmiraliCode/draws/events/Zqq_E91.188_as0.1365_run_n100000_seed%d.npz " $(seq $((2001 + 12 * G)) $((2012 + 12 * G))))
python ../FeatureGeneration/EFP_3vertex_features_generation.py --events $EVENTS --M 3 --name g$G \
    --out-dir ../data/draws/features
python ../TargetFunctions/targets.py --events $EVENTS --M 3 --name g$G --target thrust --out-dir ../data/draws/targets
