#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgSemd
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out
# The tent rule on the SEMD (semd_run.py) for the sample sizes NS of one group of event sets:
# sbatch --export=ALL,OUT=<out>,NS="10000 30000",EVENT_GROUP=main semd.sbatch, from this folder (P=1: semd_run.py's deviation).
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
for N in ${NS:?}; do python semd_run.py $N ${OUT:?} ${P:-2}; done
