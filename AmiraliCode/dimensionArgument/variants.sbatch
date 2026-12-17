#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgVar
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --output=%x-%j.out
# The two variants of variants.py: sbatch --export=ALL,OUT=<out>,N=100000 variants.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python variants.py ${N:?} ${OUT:?}
