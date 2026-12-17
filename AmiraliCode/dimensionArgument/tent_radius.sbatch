#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgRadius
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
# The tent rule's mean radius from stored distances (tent_radius.py), for the two event sets:
# sbatch --export=ALL,OUT=<out>,NS="30000 15000" tent_radius.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python tent_radius.py ${OUT:?} ${NS:?}
