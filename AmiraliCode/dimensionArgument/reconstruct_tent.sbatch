#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgTent
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --output=%x-%j.out
# The tent rule's spectrum of one sample size N for the two event sets, from the distances
# reconstruct.sbatch saved: sbatch --export=ALL,N=30000,OUT=<out> reconstruct_tent.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python reconstruct_tent.py ${N:?} ${OUT:?}
